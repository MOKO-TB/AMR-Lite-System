"""P1 进阶实验脚本：PET 相位补偿消融实验 + 1D-ResNet 静态 INT8 (PTQ+QDQ) 量化对比。"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
import seaborn as sns
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import (
    DEFAULT_DATA_PATH,
    MOD_CLASSES,
    MOD_TO_IDX,
    SNRS,
    get_dataloaders,
    load_rml2016a_splits,
    normalize_iq_l2,
)
from src.evaluate import compute_metrics, evaluate_model, load_trained_model
from src.export_onnx import (
    benchmark_ort_cpu,
    benchmark_pytorch_cpu,
    create_cpu_ort_session,
    evaluate_ort_testset,
    evaluate_pytorch_testset,
    load_pet_cgdnn_cpu,
)


class StratifiedCalibrationReader(CalibrationDataReader):
    """为静态 PTQ 提供按 (调制方式, SNR) 分层采样的 L2 归一化校准数据集。"""

    def __init__(
        self,
        input_name: str,
        data_path: str | Path = DEFAULT_DATA_PATH,
        samples_per_key: int = 5,
        batch_size: int = 22,
        seed: int = 42,
    ) -> None:
        splits = load_rml2016a_splits(data_path=data_path, seed=seed)["train"]
        x_train = splits["x"]
        y_train = splits["y"]
        snr_train = splits["snr"]

        calib_list: list[np.ndarray] = []
        for mod_idx in range(len(MOD_CLASSES)):
            for snr in SNRS:
                idxs = np.where((y_train == mod_idx) & (snr_train == snr))[0]
                chosen = idxs[:samples_per_key]
                calib_list.append(x_train[chosen])

        calib_raw = np.concatenate(calib_list, axis=0)
        calib_norm = normalize_iq_l2(calib_raw)
        self._batches: list[dict[str, np.ndarray]] = [
            {input_name: np.ascontiguousarray(calib_norm[i : i + batch_size], dtype=np.float32)}
            for i in range(0, len(calib_norm), batch_size)
        ]
        self._iter = iter(self._batches)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = iter(self._batches)


def select_pet_visualization_sample(
    pet_model: nn.Module,
    data_path: str | Path = DEFAULT_DATA_PATH,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """从高信噪比 QPSK 测试集中挑选预测正确且 PET 相位补偿角最显著的样本。"""
    test_split = load_rml2016a_splits(data_path=data_path, seed=seed)["test"]
    qpsk_idx = MOD_TO_IDX["QPSK"]

    best_tuple: tuple[np.ndarray, np.ndarray, float, int] | None = None
    best_abs_theta = -1.0

    pet_cpu = pet_model.cpu().eval()
    for target_snr in (18, 10):
        indices = np.where((test_split["y"] == qpsk_idx) & (test_split["snr"] == target_snr))[0][:50]
        if len(indices) == 0:
            continue
        x_norm = normalize_iq_l2(test_split["x"][indices])
        x_tensor = torch.from_numpy(x_norm)
        with torch.no_grad():
            x_rot, theta = pet_cpu.transform_iq(x_tensor)  # type: ignore[operator]
            preds = pet_cpu(x_tensor).argmax(dim=1)

        for local_i in range(len(indices)):
            if int(preds[local_i].item()) != qpsk_idx:
                continue
            theta_val = float(theta[local_i, 0].item())
            if abs(theta_val) > best_abs_theta:
                best_abs_theta = abs(theta_val)
                best_tuple = (
                    x_norm[local_i],
                    x_rot[local_i].numpy(),
                    theta_val,
                    target_snr,
                )
        if best_tuple is not None:
            break

    if best_tuple is None:
        raise RuntimeError("未在高信噪比 QPSK 测试样本中找到可用 PET 展示样本。")
    return best_tuple


def plot_pet_ablation(
    metrics_map: dict[str, dict[str, Any]],
    iq_before: np.ndarray,
    iq_after: np.ndarray,
    theta_rad: float,
    sample_snr: int,
    save_path: Path,
) -> None:
    """绘制 PET 消融实验双联图（左：Acc-SNR 对比曲线；右：PET 相位旋转前后星座对比）。"""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)

    fig, (ax_curve, ax_const) = plt.subplots(
        1, 2, figsize=(14, 5.6), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    styles = {
        "pet_cgdnn": {
            "label": "PET-CGDNN (72.1K)",
            "color": "#1f77b4",
            "marker": "o",
            "linestyle": "-",
        },
        "cgdnn_no_pet": {
            "label": "CGDNN w/o PET (71.8K)",
            "color": "#2ca02c",
            "marker": "^",
            "linestyle": "-.",
        },
        "resnet1d": {
            "label": "1D-ResNet (73.0K)",
            "color": "#d62728",
            "marker": "s",
            "linestyle": "--",
        },
    }

    for key in ("pet_cgdnn", "cgdnn_no_pet", "resnet1d"):
        m = metrics_map[key]
        st = styles[key]
        accs_pct = [m["per_snr_acc"][str(s)] * 100.0 for s in SNRS]
        legend_lbl = (
            f"{st['label']} | Avg: {m['overall_acc'] * 100:.2f}%, "
            f">=4dB: {m['high_snr_acc_ge_4db'] * 100:.2f}%"
        )
        ax_curve.plot(
            SNRS,
            accs_pct,
            label=legend_lbl,
            color=st["color"],
            marker=st["marker"],
            linestyle=st["linestyle"],
            linewidth=2.0,
            markersize=5.8,
        )

    ax_curve.set_title("PET Phase-Compensation Ablation (Acc vs. SNR)", fontsize=12.5, fontweight="bold", pad=10)
    ax_curve.set_xlabel("Signal-to-Noise Ratio (SNR, dB)", fontsize=11)
    ax_curve.set_ylabel("Classification Accuracy (%)", fontsize=11)
    ax_curve.set_xticks(SNRS)
    ax_curve.tick_params(axis="x", labelsize=8.5)
    ax_curve.set_xlim(-21, 19)
    ax_curve.set_ylim(0, 100)
    ax_curve.set_yticks(range(0, 101, 10))
    ax_curve.grid(True, linestyle="--", alpha=0.5)
    ax_curve.legend(loc="upper left", frameon=True, fontsize=9.2)

    # 右图：PET 旋转前后 I/Q 星座对比
    theta_deg = float(np.degrees(theta_rad))
    ax_const.scatter(
        iq_before[0],
        iq_before[1],
        c="#ff7f0e",
        alpha=0.6,
        s=28,
        marker="o",
        label="Before PET (Raw Normalized)",
    )
    ax_const.scatter(
        iq_after[0],
        iq_after[1],
        c="#1f77b4",
        alpha=0.8,
        s=28,
        marker="^",
        label=f"After PET (Rotated, theta={theta_deg:+.1f} deg)",
    )
    ax_const.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    ax_const.axvline(0.0, color="gray", linestyle=":", linewidth=1.0)
    max_lim = float(max(np.max(np.abs(iq_before)), np.max(np.abs(iq_after))) * 1.15)
    ax_const.set_xlim(-max_lim, max_lim)
    ax_const.set_ylim(-max_lim, max_lim)
    ax_const.set_aspect("equal", adjustable="box")
    ax_const.set_title(
        f"PET Rotation on QPSK Test Sample (SNR = +{sample_snr} dB)",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax_const.set_xlabel("In-Phase (I)", fontsize=11)
    ax_const.set_ylabel("Quadrature (Q)", fontsize=11)
    ax_const.grid(True, linestyle="--", alpha=0.5)
    ax_const.legend(loc="upper right", frameon=True, fontsize=9.2)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def export_resnet1d_fp32_onnx(model: nn.Module, fp32_path: Path) -> None:
    """导出 1D-ResNet 为动态 Batch FP32 ONNX，并校验 L2 归一化输入数值对齐。"""
    fp32_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.cpu().eval()
    dummy_input = torch.randn(1, 2, 128, dtype=torch.float32)

    torch.onnx.export(
        model_cpu,
        (dummy_input,),
        str(fp32_path),
        opset_version=17,
        dynamo=False,
        export_params=True,
        do_constant_folding=True,
        input_names=["iq_input"],
        output_names=["logits"],
        dynamic_axes={"iq_input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    onnx_model = onnx.load(str(fp32_path))
    onnx.checker.check_model(onnx_model)

    sess = create_cpu_ort_session(fp32_path)
    input_name = sess.get_inputs()[0].name
    rng = np.random.default_rng(42)
    for batch_size in (1, 16):
        test_np = normalize_iq_l2(rng.standard_normal((batch_size, 2, 128), dtype=np.float32))
        with torch.no_grad():
            pt_out = model_cpu(torch.from_numpy(test_np)).numpy()
        ort_out = sess.run(None, {input_name: test_np})[0]
        max_err = float(np.max(np.abs(pt_out - ort_out)))
        print(f"[1D-ResNet ONNX FP32 校验] batch={batch_size:<2d} | 最大绝对误差: {max_err:.3e}")
        if max_err >= 1e-5:
            raise AssertionError(f"1D-ResNet ONNX FP32 误差超限: {max_err:.3e}")


def quantize_resnet1d_static_int8(
    fp32_path: Path,
    int8_path: Path,
    data_path: str | Path = DEFAULT_DATA_PATH,
) -> None:
    """对 1D-ResNet 执行 quant_pre_process + QDQ 静态 INT8 量化，并校验动态 Batch 推理。"""
    prep_path = fp32_path.parent / "_resnet1d_prep.onnx"
    try:
        quant_pre_process(
            input_model=str(fp32_path),
            output_model_path=str(prep_path),
            skip_symbolic_shape=True,
        )
        calib_reader = StratifiedCalibrationReader(
            input_name="iq_input",
            data_path=data_path,
            samples_per_key=5,
            batch_size=22,
            seed=42,
        )
        quantize_static(
            model_input=str(prep_path),
            model_output=str(int8_path),
            calibration_data_reader=calib_reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=CalibrationMethod.MinMax,
        )
    finally:
        if prep_path.exists():
            prep_path.unlink()

    onnx_model = onnx.load(str(int8_path))
    onnx.checker.check_model(onnx_model)

    sess = create_cpu_ort_session(int8_path)
    input_name = sess.get_inputs()[0].name
    for batch_size in (1, 16):
        out = sess.run(None, {input_name: np.zeros((batch_size, 2, 128), dtype=np.float32)})[0]
        assert out.shape == (batch_size, len(MOD_CLASSES)), f"Static INT8 输出异常: {out.shape}"
    print("[1D-ResNet Static INT8 QDQ] 校准量化及动态 Batch (1, 16) 校验通过")


def benchmark_pytorch_cpu_batch(
    model: nn.Module,
    batch_x: torch.Tensor,
    warmup: int = 30,
    iters: int = 200,
) -> float:
    """测量 PyTorch CPU 批量推理平均耗时（ms/batch）。"""
    model_cpu = model.cpu().eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model_cpu(batch_x)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model_cpu(batch_x)
        t1 = time.perf_counter()
    return ((t1 - t0) / iters) * 1000.0


def benchmark_ort_cpu_batch(
    sess: ort.InferenceSession,
    batch_np: np.ndarray,
    warmup: int = 30,
    iters: int = 200,
) -> float:
    """测量 ONNX Runtime CPU 批量推理平均耗时（ms/batch）。"""
    input_name = sess.get_inputs()[0].name
    feed = {input_name: batch_np}
    for _ in range(warmup):
        _ = sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = sess.run(None, feed)
    t1 = time.perf_counter()
    return ((t1 - t0) / iters) * 1000.0


def main() -> None:
    """执行 P1 消融实验与 1D-ResNet 静态 INT8 量化对比主流程。"""
    weights_dir = PROJECT_ROOT / "weights"
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    gpu_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Part A: PET 消融评估与可视化 ----
    _, _, test_loader_gpu = get_dataloaders(
        batch_size=256,
        data_path=DEFAULT_DATA_PATH,
        seed=42,
        num_workers=0,
        return_snr=True,
    )

    ablation_metrics: dict[str, dict[str, Any]] = {}
    for model_key in ("pet_cgdnn", "cgdnn_no_pet", "resnet1d"):
        ckpt_path = weights_dir / f"{model_key}_best.pth"
        model = load_trained_model(model_key, ckpt_path, gpu_device)
        yt, yp, snrs = evaluate_model(model, test_loader_gpu, gpu_device)
        ablation_metrics[model_key] = compute_metrics(yt, yp, snrs)

    ablation_json_path = results_dir / "ablation_metrics.json"
    with ablation_json_path.open("w", encoding="utf-8") as f:
        json.dump(ablation_metrics, f, ensure_ascii=False, indent=2)

    pet_cpu = load_pet_cgdnn_cpu(weights_dir / "pet_cgdnn_best.pth")
    iq_before, iq_after, theta_rad, sample_snr = select_pet_visualization_sample(
        pet_cpu, DEFAULT_DATA_PATH, seed=42
    )
    ablation_fig_path = results_dir / "pet_ablation.png"
    plot_pet_ablation(
        ablation_metrics, iq_before, iq_after, theta_rad, sample_snr, ablation_fig_path
    )

    # ---- Part B: 1D-ResNet ONNX 导出与静态 INT8 (PTQ + QDQ) ----
    resnet_pth = weights_dir / "resnet1d_best.pth"
    resnet_fp32_onnx = weights_dir / "resnet1d_fp32.onnx"
    resnet_int8_onnx = weights_dir / "resnet1d_int8_static.onnx"

    resnet_cpu = load_trained_model("resnet1d", resnet_pth, torch.device("cpu"))
    export_resnet1d_fp32_onnx(resnet_cpu, resnet_fp32_onnx)
    quantize_resnet1d_static_int8(resnet_fp32_onnx, resnet_int8_onnx, DEFAULT_DATA_PATH)

    # ---- 统一 CPU 单线程基准测试（覆盖 6 种模型版本） ----
    torch.set_num_threads(1)
    sample_pt_1 = torch.randn(1, 2, 128, dtype=torch.float32)
    sample_np_1 = sample_pt_1.numpy()
    batch_pt_64 = torch.randn(64, 2, 128, dtype=torch.float32)
    batch_np_64 = batch_pt_64.numpy()

    _, _, test_loader_cpu = get_dataloaders(
        batch_size=256,
        data_path=DEFAULT_DATA_PATH,
        seed=42,
        num_workers=0,
        pin_memory=False,
        return_snr=True,
    )

    pet_pth = weights_dir / "pet_cgdnn_best.pth"
    pet_fp32_onnx = weights_dir / "pet_cgdnn_fp32.onnx"
    pet_int8_onnx = weights_dir / "pet_cgdnn_int8.onnx"

    variants: list[dict[str, Any]] = [
        {"arch": "PET-CGDNN", "variant": "PyTorch FP32 (.pth)", "kind": "pt", "model": pet_cpu, "path": pet_pth, "ref_onnx": pet_fp32_onnx},
        {"arch": "PET-CGDNN", "variant": "ONNX FP32 (.onnx)", "kind": "ort", "path": pet_fp32_onnx, "ref_onnx": pet_fp32_onnx},
        {"arch": "PET-CGDNN", "variant": "ONNX INT8 Weight-Only (.onnx)", "kind": "ort", "path": pet_int8_onnx, "ref_onnx": pet_fp32_onnx},
        {"arch": "1D-ResNet", "variant": "PyTorch FP32 (.pth)", "kind": "pt", "model": resnet_cpu, "path": resnet_pth, "ref_onnx": resnet_fp32_onnx},
        {"arch": "1D-ResNet", "variant": "ONNX FP32 (.onnx)", "kind": "ort", "path": resnet_fp32_onnx, "ref_onnx": resnet_fp32_onnx},
        {"arch": "1D-ResNet", "variant": "ONNX INT8 Static QDQ (.onnx)", "kind": "ort", "path": resnet_int8_onnx, "ref_onnx": resnet_fp32_onnx},
    ]

    bench_rows: list[dict[str, Any]] = []
    pt_baseline_acc: dict[str, float] = {}

    for item in variants:
        size_kb = item["path"].stat().st_size / 1024.0
        ref_kb = item["ref_onnx"].stat().st_size / 1024.0

        if item["kind"] == "pt":
            m_pt = item["model"]
            lat_b1 = benchmark_pytorch_cpu(m_pt, sample_pt_1, warmup=100, iters=1000)
            lat_b64 = benchmark_pytorch_cpu_batch(m_pt, batch_pt_64, warmup=30, iters=200)
            acc_all, acc_high = evaluate_pytorch_testset(m_pt, test_loader_cpu)
            pt_baseline_acc[item["arch"]] = acc_all
        else:
            sess = create_cpu_ort_session(item["path"])
            lat_b1 = benchmark_ort_cpu(sess, sample_np_1, warmup=100, iters=1000)
            lat_b64 = benchmark_ort_cpu_batch(sess, batch_np_64, warmup=30, iters=200)
            acc_all, acc_high = evaluate_ort_testset(sess, test_loader_cpu)

        throughput_b64 = 64.0 / (lat_b64 / 1000.0)
        delta_acc = acc_all - pt_baseline_acc[item["arch"]]
        bench_rows.append(
            {
                "arch": item["arch"],
                "variant": item["variant"],
                "size_kb": size_kb,
                "size_ratio": f"{size_kb / ref_kb * 100:.1f}%",
                "lat_b1": lat_b1,
                "lat_b64": lat_b64,
                "throughput_b64": throughput_b64,
                "acc_all": acc_all,
                "acc_high": acc_high,
                "delta_acc": f"{delta_acc * 100:+.2f}%",
            }
        )

    # ---- 生成 Markdown 报告 ----
    ablation_labels = {
        "pet_cgdnn": "PET-CGDNN (完整版)",
        "cgdnn_no_pet": "CGDNN (w/o PET)",
        "resnet1d": "1D-ResNet (基线)",
    }
    param_counts = {
        "pet_cgdnn": 72071,
        "cgdnn_no_pet": 71814,
        "resnet1d": 73003,
    }

    md_lines = [
        "# P1 消融实验与量化机制对比报告",
        "",
        "## 1. PET 相位补偿消融实验（44,000 条测试集）",
        "",
        "| 模型 | Params | 全信噪比均值 (-20~+18 dB) | 高信噪比均值 (>=4 dB) | 峰值准确率 (SNR) | 0 dB | 10 dB |",
        "| :--- | ---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key in ("pet_cgdnn", "cgdnn_no_pet", "resnet1d"):
        m = ablation_metrics[key]
        md_lines.append(
            f"| **{ablation_labels[key]}** | {param_counts[key]:,} | "
            f"{m['overall_acc'] * 100:.2f}% | {m['high_snr_acc_ge_4db'] * 100:.2f}% | "
            f"{m['peak_acc'] * 100:.2f}% ({m['peak_snr']:+d}dB) | "
            f"{m['acc_0db'] * 100:.2f}% | {m['acc_10db'] * 100:.2f}% |"
        )

    md_lines.extend(
        [
            "",
            "## 2. PET-CGDNN (GRU Weight-Only INT8) vs 1D-ResNet (纯卷积 Static QDQ INT8) 部署对比",
            "",
            "| 架构 | 部署版本 | 体积 (KB) | 相对 FP32 ONNX | B=1 延迟 (ms) | B=64 延迟 (ms) | B=64 吞吐 (samples/s) | 整体准确率 | >=4dB 准确率 | 精度变化 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |",
        ]
    )
    for r in bench_rows:
        md_lines.append(
            f"| {r['arch']} | {r['variant']} | {r['size_kb']:.2f} | {r['size_ratio']} | "
            f"{r['lat_b1']:.3f} | {r['lat_b64']:.3f} | {r['throughput_b64']:,.0f} | "
            f"{r['acc_all'] * 100:.2f}% | {r['acc_high'] * 100:.2f}% | {r['delta_acc']} |"
        )
    md_lines.append("")

    report_path = results_dir / "ablation_and_ptq.md"
    report_text = "\n".join(md_lines)
    report_path.write_text(report_text, encoding="utf-8")

    print("\n" + report_text)
    print(f"[消融与量化报告已保存] {report_path}")
    print(f"[消融对比图已保存] {ablation_fig_path}")


if __name__ == "__main__":
    main()
