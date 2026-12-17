"""AMR-Lite-System Streamlit 交互式信号可视化与 ONNX 实时推理界面。"""

from __future__ import annotations

import io
from pathlib import Path
import re
import time

import numpy as np
import onnxruntime as ort
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
SAMPLE_DIR: Path = PROJECT_ROOT / "data" / "sample_iq"
WEIGHTS_DIR: Path = PROJECT_ROOT / "weights"

MOD_CLASSES: list[str] = [
    "8PSK",
    "AM-DSB",
    "AM-SSB",
    "BPSK",
    "CPFSK",
    "GFSK",
    "PAM4",
    "QAM16",
    "QAM64",
    "QPSK",
    "WBFM",
]
L2_EPS: float = 1e-8
SAMPLE_NAME_PATTERN = re.compile(r"^(?P<mod>.+)_(?P<snr>-?\d+)dB\.npy$")

MODEL_OPTIONS: dict[str, Path] = {
    "ONNX FP32": WEIGHTS_DIR / "pet_cgdnn_fp32.onnx",
    "ONNX INT8": WEIGHTS_DIR / "pet_cgdnn_int8.onnx",
}


def normalize_iq_l2(iq: np.ndarray, eps: float = L2_EPS) -> np.ndarray:
    """对单条 `(2, 128)` I/Q 信号执行单样本 L2 能量归一化。"""
    arr = np.asarray(iq, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return (arr / (norm + eps)).astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    """对一维 Logits 执行数值稳定的 Softmax 概率映射。"""
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    return (exp_vals / np.sum(exp_vals)).astype(np.float32)


def discover_builtin_samples(sample_dir: Path) -> dict[str, dict[int, Path]]:
    """扫描内置演示样本目录并按 ``{调制方式: {SNR: 路径}}`` 组织索引。"""
    catalog: dict[str, dict[int, Path]] = {}
    if not sample_dir.is_dir():
        return catalog

    for file_path in sorted(sample_dir.glob("*.npy")):
        match = SAMPLE_NAME_PATTERN.match(file_path.name)
        if not match:
            continue
        mod = match.group("mod")
        snr = int(match.group("snr"))
        catalog.setdefault(mod, {})[snr] = file_path

    return {
        mod: dict(sorted(snr_map.items(), key=lambda item: item[0]))
        for mod, snr_map in sorted(catalog.items(), key=lambda item: item[0])
    }


@st.cache_resource(show_spinner=False)
def load_ort_session(model_path_str: str) -> ort.InferenceSession:
    """加载并缓存单线程 CPU ONNX Runtime 推理会话（含 1 次预热）。"""
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        model_path_str, sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    input_name = sess.get_inputs()[0].name
    sess.run(None, {input_name: np.zeros((1, 2, 128), dtype=np.float32)})
    return sess


def run_inference(
    sess: ort.InferenceSession, iq_raw: np.ndarray
) -> tuple[str, np.ndarray, float]:
    """对原始 `(2, 128)` 信号执行 L2 归一化并调用 ONNX Runtime 完成实时推理。

    返回:
        ``(预测调制类别, 11 维概率数组, 单次推理耗时 ms)``。
    """
    iq_norm = normalize_iq_l2(iq_raw)
    batch_input = np.ascontiguousarray(iq_norm[np.newaxis, ...], dtype=np.float32)
    input_name = sess.get_inputs()[0].name

    t0 = time.perf_counter()
    logits = sess.run(None, {input_name: batch_input})[0][0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    probs = softmax(logits)
    pred_idx = int(np.argmax(probs))
    return MOD_CLASSES[pred_idx], probs, latency_ms


def parse_uploaded_npy(raw_bytes: bytes) -> np.ndarray:
    """解析并校验用户上传的 `.npy` 文件为 `(2, 128)` ``float32`` 数组。"""
    arr = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = np.squeeze(arr, axis=0)
    if arr.shape != (2, 128):
        raise ValueError(f"要求数组形状为 (2, 128) 或 (1, 2, 128)，实际为 {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("上传信号包含 NaN 或 Inf 异常数值。")
    return arr


def build_waveform_figure(iq: np.ndarray) -> go.Figure:
    """构建时域 I/Q 双通道波形交互图。"""
    sample_idx = np.arange(iq.shape[1])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sample_idx,
            y=iq[0],
            mode="lines",
            name="I (同相路)",
            line={"color": "#1f77b4", "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sample_idx,
            y=iq[1],
            mode="lines",
            name="Q (正交路)",
            line={"color": "#ff7f0e", "width": 2},
        )
    )
    fig.update_layout(
        title="时域 I/Q 波形图 (Time-Domain)",
        xaxis_title="采样点索引 (n)",
        yaxis_title="幅度",
        height=360,
        margin={"l": 20, "r": 20, "t": 48, "b": 35},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    return fig


def build_constellation_figure(iq: np.ndarray) -> go.Figure:
    """构建 I/Q 星座散点图（1:1 纵横比）。"""
    sample_idx = np.arange(iq.shape[1])
    fig = go.Figure(
        data=[
            go.Scatter(
                x=iq[0],
                y=iq[1],
                mode="markers",
                marker={
                    "size": 7,
                    "color": sample_idx,
                    "colorscale": "Viridis",
                    "opacity": 0.85,
                    "showscale": False,
                },
                text=[f"n={i}<br>I={iq[0, i]:.4f}<br>Q={iq[1, i]:.4f}" for i in sample_idx],
                hoverinfo="text",
                name="I/Q 采样点",
            )
        ]
    )
    fig.update_layout(
        title="I/Q 星座图 (Constellation)",
        xaxis_title="同相分量 (I)",
        yaxis_title="正交分量 (Q)",
        height=360,
        margin={"l": 20, "r": 20, "t": 48, "b": 35},
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def build_fft_spectrum_figure(iq: np.ndarray) -> go.Figure:
    """构建复基带信号归一化 FFT 功率谱图（峰值对齐 0 dB）。"""
    complex_sig = iq[0].astype(np.float64) + 1j * iq[1].astype(np.float64)
    spectrum = np.fft.fftshift(np.fft.fft(complex_sig))
    power = np.abs(spectrum) ** 2
    power_norm = power / (np.max(power) + 1e-12)
    power_db = 10.0 * np.log10(power_norm + 1e-8)
    freqs = np.fft.fftshift(np.fft.fftfreq(iq.shape[1], d=1.0))

    fig = go.Figure(
        data=[
            go.Scatter(
                x=freqs,
                y=power_db,
                mode="lines",
                fill="tozeroy",
                line={"color": "#2ca02c", "width": 2},
                fillcolor="rgba(44, 160, 44, 0.18)",
                name="归一化功率谱",
            )
        ]
    )
    fig.update_layout(
        title="归一化 FFT 功率谱 (Normalized PSD)",
        xaxis_title="归一化频率 (f / fs)",
        yaxis_title="相对功率 (dB)",
        yaxis={"range": [-50, 3]},
        height=360,
        margin={"l": 20, "r": 20, "t": 48, "b": 35},
    )
    return fig


def build_top3_bar_figure(probs: np.ndarray) -> go.Figure:
    """构建 Top-3 预测置信度横向条形图。"""
    top3_idx = np.argsort(probs)[::-1][:3]
    top3_labels = [MOD_CLASSES[i] for i in top3_idx][::-1]
    top3_scores = [float(probs[i] * 100.0) for i in top3_idx][::-1]

    fig = go.Figure(
        data=[
            go.Bar(
                x=top3_scores,
                y=top3_labels,
                orientation="h",
                text=[f"{s:.2f}%" for s in top3_scores],
                textposition="outside",
                marker={"color": ["#9ecae1", "#4292c6", "#08519c"]},
            )
        ]
    )
    fig.update_layout(
        title="Top-3 调制类别置信度",
        xaxis_title="置信度 (%)",
        xaxis={"range": [0, 112]},
        height=240,
        margin={"l": 10, "r": 20, "t": 40, "b": 30},
    )
    return fig


def main() -> None:
    """Streamlit 主界面入口。"""
    st.set_page_config(
        page_title="AMR-Lite 无线信号调制识别系统",
        page_icon="📡",
        layout="wide",
    )

    st.title("📡 AMR-Lite 无线信号自动调制识别与分析平台")
    st.caption(
        "基于轻量级 PET-CGDNN（72.1K 参数）与 ONNX Runtime 推理引擎 | RadioML2016.10a 11 类调制信号"
    )

    # ---- 侧边栏：模型与数据源配置 ----
    with st.sidebar:
        st.header("推理与信号配置")

        selected_model_name = st.radio(
            "选择 ONNX 推理模型版本",
            options=list(MODEL_OPTIONS.keys()),
            index=0,
        )
        model_path = MODEL_OPTIONS[selected_model_name]
        if not model_path.is_file():
            st.error(f"未找到模型文件：{model_path}，请先运行 src/export_onnx.py")
            st.stop()

        model_kb = model_path.stat().st_size / 1024.0
        st.info(f"当前模型：`{model_path.name}`（**{model_kb:.2f} KB**）")

        st.divider()
        input_mode = st.radio(
            "选择信号输入方式",
            options=["内置测试样本 (data/sample_iq)", "上传本地 .npy 文件"],
            index=0,
        )

        iq_raw: np.ndarray | None = None
        true_mod: str | None = None
        true_snr: int | None = None
        sample_desc = ""

        if input_mode == "内置测试样本 (data/sample_iq)":
            catalog = discover_builtin_samples(SAMPLE_DIR)
            if not catalog:
                st.error(f"目录 `{SAMPLE_DIR}` 中暂无 .npy 演示样本，请先运行 src/evaluate.py")
                st.stop()

            mod_list = list(catalog.keys())
            default_mod_idx = mod_list.index("QPSK") if "QPSK" in mod_list else 0
            selected_mod = st.selectbox("调制方式", options=mod_list, index=default_mod_idx)

            snr_list = list(catalog[selected_mod].keys())
            default_snr_idx = snr_list.index(10) if 10 in snr_list else len(snr_list) - 1
            selected_snr = st.selectbox(
                "信噪比 (SNR)",
                options=snr_list,
                index=default_snr_idx,
                format_func=lambda s: f"{s:+d} dB",
            )

            sample_path = catalog[selected_mod][selected_snr]
            iq_raw = np.load(sample_path).astype(np.float32)
            true_mod = selected_mod
            true_snr = selected_snr
            sample_desc = f"`{sample_path.name}`"

            st.download_button(
                label="下载当前样本 (.npy)",
                data=sample_path.read_bytes(),
                file_name=sample_path.name,
                mime="application/octet-stream",
            )
        else:
            uploaded_file = st.file_uploader(
                "上传 I/Q 信号文件 (.npy，形状 (2, 128))",
                type=["npy"],
            )
            if uploaded_file is None:
                st.warning("请在左侧上传一个形状为 `(2, 128)` 的 `.npy` 文件。")
                st.stop()
            try:
                iq_raw = parse_uploaded_npy(uploaded_file.getvalue())
                sample_desc = f"上传文件 `{uploaded_file.name}`"
            except Exception as exc:
                st.error(f"文件解析失败：{exc}")
                st.stop()

        st.divider()
        use_norm_for_plot = st.checkbox(
            "图表使用 L2 归一化后信号",
            value=False,
            help="模型推理前始终自动执行 L2 能量归一化；勾选此项可将图表切换为归一化后的波形与星座。",
        )

    assert iq_raw is not None
    iq_norm = normalize_iq_l2(iq_raw)
    iq_for_plot = iq_norm if use_norm_for_plot else iq_raw

    # ---- 执行 ONNX Runtime 推理 ----
    ort_session = load_ort_session(str(model_path))
    pred_label, probs, latency_ms = run_inference(ort_session, iq_raw)
    top_conf_pct = float(np.max(probs) * 100.0)

    # ---- 主界面三栏信号可视化 ----
    st.subheader(f"信号多域特征可视化 — {sample_desc}")
    col_wave, col_const, col_fft = st.columns(3)
    with col_wave:
        st.plotly_chart(build_waveform_figure(iq_for_plot), width="stretch")
    with col_const:
        st.plotly_chart(build_constellation_figure(iq_for_plot), width="stretch")
        st.caption("注：RadioML2016.10a 含 8 倍过采样与成形滤波，原始星座呈连续轨迹/点云形态。")
    with col_fft:
        st.plotly_chart(build_fft_spectrum_figure(iq_for_plot), width="stretch")

    # ---- 底部实时推理结果卡片 ----
    st.divider()
    st.subheader("实时调制识别结果")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        if true_mod is not None:
            hit_text = "✅ 预测正确" if pred_label == true_mod else f"❌ 真实: {true_mod}"
            st.metric(
                label=f"预测调制类别（真实 SNR: {true_snr:+d} dB）",
                value=pred_label,
                delta=hit_text,
                delta_color="normal" if pred_label == true_mod else "inverse",
            )
        else:
            st.metric(label="预测调制类别", value=pred_label)
    with m2:
        st.metric(label="最高置信度", value=f"{top_conf_pct:.2f}%")
    with m3:
        st.metric(label="单次 CPU 推理耗时", value=f"{latency_ms:.3f} ms")
    with m4:
        st.metric(label="模型版本与体积", value=selected_model_name, delta=f"{model_kb:.2f} KB", delta_color="off")

    st.plotly_chart(build_top3_bar_figure(probs), width="stretch")

    with st.expander("查看全 11 类 Softmax 概率分布与信号能量统计"):
        raw_energy = float(np.linalg.norm(iq_raw))
        st.write(
            f"- 输入张量维度：`{iq_raw.shape}` (`float32`) | "
            f"原始 L2 范数：`{raw_energy:.6f}` | "
            f"归一化后 L2 范数：`{float(np.linalg.norm(iq_norm)):.6f}`"
        )
        prob_rows = [
            {
                "调制方式": mod,
                "置信度 (%)": f"{float(probs[i]) * 100.0:.2f}%",
            }
            for i, mod in sorted(enumerate(MOD_CLASSES), key=lambda item: probs[item[0]], reverse=True)
        ]
        st.dataframe(prob_rows, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
