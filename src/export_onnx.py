"""AMR-Lite-System ONNX 导出、INT8 动态量化、复杂度统计与 CPU 推理基准测试脚本。"""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from thop import profile
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import DEFAULT_DATA_PATH, MOD_CLASSES, get_dataloaders, normalize_iq_l2
from src.models import PETCGDNN, ResNet1D


def load_pet_cgdnn_cpu(ckpt_path: Path) -> PETCGDNN:
    """加载已训练的 PET-CGDNN 最优权重并切换至 CPU 评估模式。"""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"未找到模型权重文件: {ckpt_path}")

    model = PETCGDNN(num_classes=len(MOD_CLASSES))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    return model


def export_fp32_onnx(model: nn.Module, fp32_path: Path) -> None:
    """导出支持动态 Batch 的单文件 FP32 ONNX 模型，并校验与 PyTorch 输出一致性。"""
    fp32_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.randn(1, 2, 128, dtype=torch.float32)

    torch.onnx.export(
        model,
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

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(fp32_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    input_name = sess.get_inputs()[0].name

    rng = np.random.default_rng(42)
    for batch_size in (1, 16):
        test_np = normalize_iq_l2(rng.standard_normal((batch_size, 2, 128), dtype=np.float32))
        with torch.no_grad():
            pt_out = model(torch.from_numpy(test_np)).numpy()
        ort_out = sess.run(None, {input_name: test_np})[0]
        max_err = float(np.max(np.abs(pt_out - ort_out)))
        print(f"[ONNX FP32 校验] batch={batch_size:<2d} | 最大绝对误差: {max_err:.3e}")
        if max_err >= 1e-5:
            raise AssertionError(
                f"ONNX FP32 数值误差超限 (batch={batch_size}): {max_err:.3e} >= 1e-5"
            )


def quantize_gru_weights_int8(onnx_path: Path) -> int:
    """对 ONNX 模型中的 GRU 权重（W 与 R）执行逐通道对称 INT8 量化并插入 DequantizeLinear。

    说明：onnxruntime 默认 ``quantize_dynamic`` 会量化 Conv/MatMul/LSTM，但不覆盖 GRU。
    对占模型 80%+ 参数量的 GRU 权重补充标准 ONNX ``DequantizeLinear`` 节点可实现真实体积压缩。

    返回:
        被量化的 GRU 权重张量个数。
    """
    model = onnx.load(str(onnx_path))
    graph = model.graph
    init_map = {init.name: init for init in graph.initializer}

    target_inputs: list[tuple[int, int, str]] = []
    for node_idx, node in enumerate(graph.node):
        if node.op_type != "GRU":
            continue
        for input_slot in (1, 2):
            if input_slot < len(node.input):
                tensor_name = node.input[input_slot]
                if tensor_name in init_map and init_map[tensor_name].data_type == TensorProto.FLOAT:
                    target_inputs.append((node_idx, input_slot, tensor_name))

    if not target_inputs:
        return 0

    new_nodes: list[onnx.NodeProto] = []
    quantized_names: set[str] = set()
    dequant_cache: dict[str, str] = {}
    new_initializers: list[onnx.TensorProto] = []

    target_by_node: dict[int, list[tuple[int, str]]] = {}
    for node_idx, input_slot, tensor_name in target_inputs:
        target_by_node.setdefault(node_idx, []).append((input_slot, tensor_name))

    for node_idx, node in enumerate(graph.node):
        if node_idx in target_by_node:
            for input_slot, orig_name in target_by_node[node_idx]:
                if orig_name not in dequant_cache:
                    arr = numpy_helper.to_array(init_map[orig_name]).astype(np.float32)
                    if arr.ndim != 3:
                        continue

                    max_abs = np.max(np.abs(arr), axis=(0, 2))
                    scale = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
                    q_arr = np.clip(
                        np.round(arr / scale[None, :, None]), -127, 127
                    ).astype(np.int8)
                    zp_arr = np.zeros_like(scale, dtype=np.int8)

                    q_name = f"{orig_name}_int8"
                    s_name = f"{orig_name}_scale"
                    zp_name = f"{orig_name}_zp"
                    dq_out_name = f"{orig_name}_dequant"

                    new_initializers.extend(
                        [
                            numpy_helper.from_array(q_arr, name=q_name),
                            numpy_helper.from_array(scale, name=s_name),
                            numpy_helper.from_array(zp_arr, name=zp_name),
                        ]
                    )
                    dq_node = helper.make_node(
                        "DequantizeLinear",
                        inputs=[q_name, s_name, zp_name],
                        outputs=[dq_out_name],
                        name=f"Dequantize_{orig_name}",
                        axis=1,
                    )
                    new_nodes.append(dq_node)
                    dequant_cache[orig_name] = dq_out_name
                    quantized_names.add(orig_name)

                node.input[input_slot] = dequant_cache[orig_name]

        new_nodes.append(node)

    del graph.node[:]
    graph.node.extend(new_nodes)

    still_used_names = {
        inp for node in graph.node for inp in node.input if inp
    }
    remaining_inits = [
        init
        for init in graph.initializer
        if init.name not in quantized_names or init.name in still_used_names
    ]
    remaining_inits.extend(new_initializers)
    del graph.initializer[:]
    graph.initializer.extend(remaining_inits)

    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))
    return len(quantized_names)


def export_int8_onnx(fp32_path: Path, int8_path: Path) -> None:
    """对 FP32 ONNX 执行 INT8 动态量化并补充 GRU 权重量化，校验动态 Batch 推理。"""
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )
    n_gru_quant = quantize_gru_weights_int8(int8_path)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    input_name = sess.get_inputs()[0].name
    for batch_size in (1, 16):
        out = sess.run(None, {input_name: np.zeros((batch_size, 2, 128), dtype=np.float32)})[0]
        assert out.shape == (batch_size, len(MOD_CLASSES)), f"INT8 输出维度异常: {out.shape}"
    print(f"[ONNX INT8 量化完成] 已量化 GRU 权重张量数: {n_gru_quant} | 动态 Batch (1, 16) 校验通过")


def profile_model_complexity(model: nn.Module) -> tuple[int, float, float]:
    """使用 thop 统计模型拷贝的参数量、MACs 与 FLOPs（避免钩子污染原模型）。"""
    model_copy = copy.deepcopy(model).cpu().eval()
    dummy_input = torch.randn(1, 2, 128, dtype=torch.float32)
    macs, params = profile(model_copy, inputs=(dummy_input,), verbose=False)
    flops = 2.0 * float(macs)
    return int(params), float(macs), flops


def create_cpu_ort_session(onnx_path: Path) -> ort.InferenceSession:
    """创建单线程 CPU ONNX Runtime 推理会话。"""
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )


def benchmark_pytorch_cpu(
    model: nn.Module,
    sample_x: torch.Tensor,
    warmup: int = 100,
    iters: int = 1000,
) -> float:
    """测量 PyTorch FP32 单线程 CPU 单样本平均推理延迟（ms）。"""
    model_cpu = model.cpu().eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model_cpu(sample_x)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model_cpu(sample_x)
        t1 = time.perf_counter()
    return ((t1 - t0) / iters) * 1000.0


def benchmark_ort_cpu(
    sess: ort.InferenceSession,
    sample_np: np.ndarray,
    warmup: int = 100,
    iters: int = 1000,
) -> float:
    """测量 ONNX Runtime 单线程 CPU 单样本平均推理延迟（ms）。"""
    input_name = sess.get_inputs()[0].name
    feed = {input_name: sample_np}
    for _ in range(warmup):
        _ = sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = sess.run(None, feed)
    t1 = time.perf_counter()
    return ((t1 - t0) / iters) * 1000.0


@torch.no_grad()
def evaluate_pytorch_testset(
    model: nn.Module, test_loader: Any
) -> tuple[float, float]:
    """在 CPU 上评估 PyTorch 模型在完整测试集上的整体准确率及 >=4dB 准确率。"""
    model_cpu = model.cpu().eval()
    y_true_list: list[np.ndarray] = []
    y_pred_list: list[np.ndarray] = []
    snr_list: list[np.ndarray] = []

    for x, y, snr in test_loader:
        preds = model_cpu(x).argmax(dim=1).numpy()
        y_true_list.append(y.numpy())
        y_pred_list.append(preds)
        snr_list.append(snr.numpy())

    y_true = np.concatenate(y_true_list)
    y_pred = np.concatenate(y_pred_list)
    snrs = np.concatenate(snr_list)
    overall = float(np.mean(y_true == y_pred))
    high_snr = float(np.mean(y_true[snrs >= 4] == y_pred[snrs >= 4]))
    return overall, high_snr


def evaluate_ort_testset(
    sess: ort.InferenceSession, test_loader: Any
) -> tuple[float, float]:
    """评估 ONNX 模型在完整测试集上的整体准确率及 >=4dB 准确率。"""
    input_name = sess.get_inputs()[0].name
    y_true_list: list[np.ndarray] = []
    y_pred_list: list[np.ndarray] = []
    snr_list: list[np.ndarray] = []

    for x, y, snr in test_loader:
        logits = sess.run(None, {input_name: x.numpy()})[0]
        preds = np.argmax(logits, axis=1)
        y_true_list.append(y.numpy())
        y_pred_list.append(preds)
        snr_list.append(snr.numpy())

    y_true = np.concatenate(y_true_list)
    y_pred = np.concatenate(y_pred_list)
    snrs = np.concatenate(snr_list)
    overall = float(np.mean(y_true == y_pred))
    high_snr = float(np.mean(y_true[snrs >= 4] == y_pred[snrs >= 4]))
    return overall, high_snr


def main() -> None:
    """执行 ONNX 导出、INT8 动态量化、thop 复杂度统计与 CPU 基准测试主流程。"""
    weights_dir = PROJECT_ROOT / "weights"
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    pth_path = weights_dir / "pet_cgdnn_best.pth"
    fp32_onnx_path = weights_dir / "pet_cgdnn_fp32.onnx"
    int8_onnx_path = weights_dir / "pet_cgdnn_int8.onnx"
    benchmark_md_path = results_dir / "benchmark.md"

    pet_model = load_pet_cgdnn_cpu(pth_path)

    # 1. 先导出 FP32 ONNX 并量化 INT8（避免 thop 钩子影响导出图）
    export_fp32_onnx(pet_model, fp32_onnx_path)
    export_int8_onnx(fp32_onnx_path, int8_onnx_path)

    # 2. 使用 deepcopy 统计双模型 Params / MACs / FLOPs
    pet_params, pet_macs, pet_flops = profile_model_complexity(pet_model)
    resnet_model = ResNet1D(num_classes=len(MOD_CLASSES))
    res_params, res_macs, res_flops = profile_model_complexity(resnet_model)

    # 3. CPU 单线程单样本延迟基准测试（100 次预热 + 1000 次迭代）
    torch.set_num_threads(1)
    sample_pt = torch.randn(1, 2, 128, dtype=torch.float32)
    sample_np = sample_pt.numpy()

    ort_fp32_sess = create_cpu_ort_session(fp32_onnx_path)
    ort_int8_sess = create_cpu_ort_session(int8_onnx_path)

    pt_ms = benchmark_pytorch_cpu(pet_model, sample_pt, warmup=100, iters=1000)
    fp32_ms = benchmark_ort_cpu(ort_fp32_sess, sample_np, warmup=100, iters=1000)
    int8_ms = benchmark_ort_cpu(ort_int8_sess, sample_np, warmup=100, iters=1000)

    # 4. 测试集全量准确率验证（44,000 条样本）
    _, _, test_loader = get_dataloaders(
        batch_size=256,
        data_path=DEFAULT_DATA_PATH,
        seed=42,
        num_workers=0,
        pin_memory=False,
        return_snr=True,
    )
    pt_acc, pt_high_acc = evaluate_pytorch_testset(pet_model, test_loader)
    fp32_acc, fp32_high_acc = evaluate_ort_testset(ort_fp32_sess, test_loader)
    int8_acc, int8_high_acc = evaluate_ort_testset(ort_int8_sess, test_loader)

    # 5. 统计文件体积与压缩/加速指标
    pth_kb = pth_path.stat().st_size / 1024.0
    fp32_kb = fp32_onnx_path.stat().st_size / 1024.0
    int8_kb = int8_onnx_path.stat().st_size / 1024.0

    rows = [
        {
            "name": "PyTorch FP32 (.pth)",
            "size_kb": pth_kb,
            "size_ratio": "100.0%",
            "latency_ms": pt_ms,
            "speedup": "1.00x (基准)",
            "overall_acc": pt_acc,
            "high_acc": pt_high_acc,
            "acc_delta": "0.00%",
        },
        {
            "name": "ONNX FP32 (.onnx)",
            "size_kb": fp32_kb,
            "size_ratio": f"{fp32_kb / fp32_kb * 100:.1f}%",
            "latency_ms": fp32_ms,
            "speedup": f"{pt_ms / fp32_ms:.2f}x (-{(1 - fp32_ms / pt_ms) * 100:.1f}%)",
            "overall_acc": fp32_acc,
            "high_acc": fp32_high_acc,
            "acc_delta": f"{(fp32_acc - pt_acc) * 100:+.2f}%",
        },
        {
            "name": "ONNX INT8 (.onnx)",
            "size_kb": int8_kb,
            "size_ratio": f"{int8_kb / fp32_kb * 100:.1f}%",
            "latency_ms": int8_ms,
            "speedup": f"{pt_ms / int8_ms:.2f}x (-{(1 - int8_ms / pt_ms) * 100:.1f}%)",
            "overall_acc": int8_acc,
            "high_acc": int8_high_acc,
            "acc_delta": f"{(int8_acc - pt_acc) * 100:+.2f}%",
        },
    ]

    md_lines = [
        "# PET-CGDNN 部署基准测试报告",
        "",
        "## 1. 模型复杂度统计 (`thop`)",
        "",
        "| 模型 | Params | MACs | FLOPs |",
        "| :--- | ---: | ---: | ---: |",
        f"| **PET-CGDNN** | {pet_params:,} | {pet_macs / 1e6:.2f}M | {pet_flops / 1e6:.2f}M |",
        f"| **1D-ResNet** | {res_params:,} | {res_macs / 1e6:.2f}M | {res_flops / 1e6:.2f}M |",
        "",
        "## 2. 推理精度、体积与 CPU 单线程延迟对比（1,000 次单样本推理均值）",
        "",
        "| 部署版本 | 模型体积 (KB) | 相对 ONNX FP32 体积 | 平均延迟 (ms) | 相对 PyTorch 加速比 | 测试集整体准确率 | 高信噪比 (>=4dB) 准确率 | 整体精度变化 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['name']} | {r['size_kb']:.2f} | {r['size_ratio']} | "
            f"{r['latency_ms']:.3f} | {r['speedup']} | "
            f"{r['overall_acc'] * 100:.2f}% | {r['high_acc'] * 100:.2f}% | {r['acc_delta']} |"
        )
    md_lines.append("")

    report_text = "\n".join(md_lines)
    benchmark_md_path.write_text(report_text, encoding="utf-8")

    print("\n" + report_text)
    print(f"[基准报告已保存] {benchmark_md_path}")


if __name__ == "__main__":
    main()
