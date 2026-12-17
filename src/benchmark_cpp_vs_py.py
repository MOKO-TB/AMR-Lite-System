"""P2 压测脚本：同口径对比 Python ONNX Runtime 与 C++17 ONNX Runtime 的延迟、P99 与吞吐。"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import MOD_CLASSES, normalize_iq_l2


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    return (exp_vals / np.sum(exp_vals)).astype(np.float32)


def benchmark_python_ort(
    model_path: Path,
    iq_raw: np.ndarray,
    warmup: int = 200,
    iters: int = 2000,
) -> dict[str, Any]:
    """测量 Python ONNX Runtime 单线程单样本 Mean / P50 / P95 / P99 延迟与吞吐。"""
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        str(model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    input_name = sess.get_inputs()[0].name

    def run_once() -> tuple[str, float]:
        iq_norm = normalize_iq_l2(iq_raw)
        batch = np.ascontiguousarray(iq_norm[np.newaxis, ...], dtype=np.float32)
        logits = sess.run(None, {input_name: batch})[0][0]
        probs = softmax(logits)
        idx = int(np.argmax(probs))
        return MOD_CLASSES[idx], float(probs[idx])

    for _ in range(warmup):
        _ = run_once()

    latencies_ms: list[float] = []
    pred_label = ""
    conf = 0.0
    for _ in range(iters):
        t0 = time.perf_counter()
        pred_label, conf = run_once()
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "pred_label": pred_label,
        "confidence": conf,
        "mean_ms": mean_ms,
        "p50_ms": float(np.percentile(arr, 50.0)),
        "p95_ms": float(np.percentile(arr, 95.0)),
        "p99_ms": float(np.percentile(arr, 99.0)),
        "throughput_fps": 1000.0 / mean_ms,
    }


def benchmark_cpp_ort(
    exe_path: Path,
    model_path: Path,
    sample_path: Path,
    warmup: int = 200,
    iters: int = 2000,
) -> dict[str, Any]:
    """调用 Release 编译的 C++17 amr_infer.exe 获取精确延迟分布。"""
    cmd = [
        str(exe_path),
        "--model",
        str(model_path),
        "--sample",
        str(sample_path),
        "--warmup",
        str(warmup),
        "--iters",
        str(iters),
        "--json",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, encoding="utf-8")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> None:
    """运行 Python vs C++17 同口径对比基准并保存 Markdown 报告。"""
    exe_path = PROJECT_ROOT / "cpp_infer" / "build" / "amr_infer.exe"
    sample_path = PROJECT_ROOT / "data" / "sample_iq" / "QPSK_10dB.npy"
    report_path = PROJECT_ROOT / "results" / "cpp_vs_python_benchmark.md"

    if not exe_path.is_file():
        raise FileNotFoundError(f"未找到 C++ 可执行文件: {exe_path}")

    iq_raw = np.load(sample_path).astype(np.float32)

    models = [
        ("PET-CGDNN FP32", PROJECT_ROOT / "weights" / "pet_cgdnn_fp32.onnx"),
        ("PET-CGDNN INT8 (Weight-Only)", PROJECT_ROOT / "weights" / "pet_cgdnn_int8.onnx"),
        ("1D-ResNet FP32", PROJECT_ROOT / "weights" / "resnet1d_fp32.onnx"),
        ("1D-ResNet INT8 (Static QDQ)", PROJECT_ROOT / "weights" / "resnet1d_int8_static.onnx"),
    ]

    md_lines = [
        "# P2 端侧推理基准对比：Python ONNX Runtime vs C++17 ONNX Runtime",
        "",
        f"- 测试样本：`{sample_path.relative_to(PROJECT_ROOT)}` (`(2, 128)` `float32`)",
        "- 压测条件：单线程 CPU (`intra_op_num_threads=1`)，`200` 次预热 + `2,000` 次单帧端到端推理（含 L2 归一化 + ORT 推理 + Softmax）",
        "",
        "| 模型 | 运行时 | 预测类别 (置信度) | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | 吞吐 (Frames/s) | C++ vs Py 加速比 |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for label, model_path in models:
        py_res = benchmark_python_ort(model_path, iq_raw, warmup=200, iters=2000)
        cpp_res = benchmark_cpp_ort(exe_path, model_path, sample_path, warmup=200, iters=2000)

        if py_res["pred_label"] != cpp_res["pred_label"]:
            raise AssertionError(f"{label} C++/Python 预测类别不一致: {cpp_res} vs {py_res}")
        conf_diff = abs(py_res["confidence"] - cpp_res["confidence"])
        if conf_diff >= 1e-4:
            raise AssertionError(f"{label} C++/Python 置信度误差超限: {conf_diff:.6f}")

        speedup = py_res["mean_ms"] / cpp_res["mean_ms"]
        p99_speedup = py_res["p99_ms"] / cpp_res["p99_ms"]

        md_lines.append(
            f"| {label} | Python ORT 1.32 | {py_res['pred_label']} ({py_res['confidence'] * 100:.2f}%) | "
            f"{py_res['mean_ms']:.4f} | {py_res['p50_ms']:.4f} | {py_res['p95_ms']:.4f} | {py_res['p99_ms']:.4f} | "
            f"{py_res['throughput_fps']:,.0f} | 1.00x |"
        )
        md_lines.append(
            f"| **{label}** | **C++17 ORT 1.32** | {cpp_res['pred_label']} ({cpp_res['confidence'] * 100:.2f}%) | "
            f"**{cpp_res['mean_ms']:.4f}** | **{cpp_res['p50_ms']:.4f}** | **{cpp_res['p95_ms']:.4f}** | **{cpp_res['p99_ms']:.4f}** | "
            f"**{cpp_res['throughput_fps']:,.0f}** | **{speedup:.2f}x** (P99 {p99_speedup:.2f}x) |"
        )

    md_lines.append("")
    report_text = "\n".join(md_lines)
    report_path.write_text(report_text, encoding="utf-8")
    print("\n" + report_text)
    print(f"[C++ vs Python 压测报告已保存] {report_path}")


if __name__ == "__main__":
    main()
