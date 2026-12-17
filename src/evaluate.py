"""AMR-Lite-System 测试集全信噪比评估、论文级图表生成与演示样本导出脚本。"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix
import torch
from torch import nn
from torch.utils.data import DataLoader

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
)
from src.models import build_model

DEMO_MODS: list[str] = ["BPSK", "QPSK", "QAM16", "QAM64", "WBFM"]
DEMO_SNRS: list[int] = [-6, 0, 10, 18]


def load_trained_model(
    model_name: str,
    ckpt_path: Path,
    device: torch.device,
) -> nn.Module:
    """加载已训练的模型检查点并切换为评估模式。

    参数:
        model_name: 模型名称（``"pet_cgdnn"`` 或 ``"resnet1d"``）。
        ckpt_path: ``.pth`` 检查点文件路径。
        device: 运行设备。

    返回:
        加载权重后的 ``nn.Module`` 实例。
    """
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"未找到模型权重文件: {ckpt_path}")

    model = build_model(model_name, num_classes=len(MOD_CLASSES)).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    return model


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader[tuple[torch.Tensor, ...]],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """在测试集上执行前向推理并返回真实标签、预测标签与 SNR 数组。

    参数:
        model: 已切换为 ``eval()`` 模式的模型。
        test_loader: 开启 ``return_snr=True`` 的测试集加载器。
        device: 计算设备。

    返回:
        ``(y_true, y_pred, snrs)`` 三个一维 NumPy 数组。
    """
    y_true_list: list[np.ndarray] = []
    y_pred_list: list[np.ndarray] = []
    snr_list: list[np.ndarray] = []

    for x, y, snr in test_loader:
        x_dev = x.to(device, non_blocking=True)
        logits = model(x_dev)
        preds = logits.argmax(dim=1).cpu().numpy()

        y_true_list.append(y.numpy())
        y_pred_list.append(preds)
        snr_list.append(snr.numpy())

    return (
        np.concatenate(y_true_list, axis=0),
        np.concatenate(y_pred_list, axis=0),
        np.concatenate(snr_list, axis=0),
    )


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    snrs: np.ndarray,
) -> dict[str, Any]:
    """统计整体、高信噪比及各 SNR 维度的识别准确率指标。"""
    per_snr_acc: dict[int, float] = {}
    for snr in SNRS:
        mask = snrs == snr
        per_snr_acc[snr] = float(np.mean(y_true[mask] == y_pred[mask]))

    overall_acc = float(np.mean(y_true == y_pred))
    high_snr_mask = snrs >= 4
    high_snr_acc = float(np.mean(y_true[high_snr_mask] == y_pred[high_snr_mask]))

    peak_snr = max(per_snr_acc, key=lambda s: per_snr_acc[s])
    peak_acc = per_snr_acc[peak_snr]

    return {
        "overall_acc": overall_acc,
        "high_snr_acc_ge_4db": high_snr_acc,
        "peak_acc": peak_acc,
        "peak_snr": int(peak_snr),
        "acc_0db": per_snr_acc[0],
        "acc_10db": per_snr_acc[10],
        "per_snr_acc": {str(k): v for k, v in per_snr_acc.items()},
    }


def plot_acc_vs_snr(
    metrics_map: dict[str, dict[str, Any]],
    save_path: Path,
) -> None:
    """绘制双模型全信噪比（-20dB ~ +18dB）准确率对比折线图。"""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)

    styles = {
        "pet_cgdnn": {
            "label": "PET-CGDNN (72.1K)",
            "color": "#1f77b4",
            "marker": "o",
            "linestyle": "-",
        },
        "resnet1d": {
            "label": "1D-ResNet (73.0K)",
            "color": "#d62728",
            "marker": "s",
            "linestyle": "--",
        },
    }

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    for model_key, metrics in metrics_map.items():
        st = styles[model_key]
        accs_pct = [metrics["per_snr_acc"][str(s)] * 100.0 for s in SNRS]
        legend_text = (
            f"{st['label']} | Avg: {metrics['overall_acc'] * 100:.2f}%, "
            f">=4dB: {metrics['high_snr_acc_ge_4db'] * 100:.2f}%"
        )
        ax.plot(
            SNRS,
            accs_pct,
            label=legend_text,
            color=st["color"],
            marker=st["marker"],
            linestyle=st["linestyle"],
            linewidth=2.2,
            markersize=6.5,
        )

    ax.set_title(
        "Recognition Accuracy vs. SNR on RadioML2016.10a Test Set",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Signal-to-Noise Ratio (SNR, dB)", fontsize=12)
    ax.set_ylabel("Classification Accuracy (%)", fontsize=12)
    ax.set_xticks(SNRS)
    ax.set_xlim(-21, 19)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 10))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", frameon=True, fontsize=10.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    snrs: np.ndarray,
    target_snr: int,
    model_title: str,
    save_path: Path,
) -> None:
    """绘制指定信噪比下的行归一化混淆矩阵热力图。"""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    mask = snrs == target_snr
    yt = y_true[mask]
    yp = y_pred[mask]
    acc = float(np.mean(yt == yp))

    cm = confusion_matrix(yt, yp, labels=list(range(len(MOD_CLASSES))))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), np.maximum(row_sums, 1))

    fig, ax = plt.subplots(figsize=(10, 8.5), dpi=300)
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        square=True,
        xticklabels=MOD_CLASSES,
        yticklabels=MOD_CLASSES,
        cbar_kws={"shrink": 0.82, "label": "Normalized Recall"},
        annot_kws={"size": 9},
        ax=ax,
    )

    ax.set_title(
        f"{model_title} Confusion Matrix at SNR = {target_snr} dB (Acc: {acc * 100:.2f}%)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Predicted Modulation", fontsize=11.5, labelpad=8)
    ax.set_ylabel("True Modulation", fontsize=11.5, labelpad=8)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def export_demo_samples(
    data_path: str | Path,
    out_dir: Path,
    seed: int = 42,
) -> list[Path]:
    """从测试集中导出 5 种典型调制 × 4 个 SNR 的未归一化演示样本 (.npy)。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    test_split = load_rml2016a_splits(data_path=data_path, seed=seed)["test"]
    x_test = test_split["x"]
    y_test = test_split["y"]
    snr_test = test_split["snr"]

    saved_paths: list[Path] = []
    for mod in DEMO_MODS:
        mod_idx = MOD_TO_IDX[mod]
        for snr in DEMO_SNRS:
            matches = np.where((y_test == mod_idx) & (snr_test == snr))[0]
            if len(matches) == 0:
                raise RuntimeError(f"测试集中未找到样本: ({mod}, {snr}dB)")
            sample = np.asarray(x_test[matches[0]], dtype=np.float32)
            assert sample.shape == (2, 128), f"样本维度异常: {sample.shape}"

            file_path = out_dir / f"{mod}_{snr}dB.npy"
            np.save(file_path, sample)
            saved_paths.append(file_path)

    return saved_paths


def main() -> None:
    """执行测试集评估、图表绘制与典型样本导出主流程。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_dir = PROJECT_ROOT / "weights"
    results_dir = PROJECT_ROOT / "results"
    sample_dir = PROJECT_ROOT / "data" / "sample_iq"
    results_dir.mkdir(parents=True, exist_ok=True)

    _, _, test_loader = get_dataloaders(
        batch_size=256,
        data_path=DEFAULT_DATA_PATH,
        seed=42,
        num_workers=0,
        return_snr=True,
    )
    print(f"[测试集评估] 样本数: {len(test_loader.dataset)} | 设备: {device}")

    metrics_map: dict[str, dict[str, Any]] = {}
    predictions_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for model_name in ("pet_cgdnn", "resnet1d"):
        ckpt_path = weights_dir / f"{model_name}_best.pth"
        model = load_trained_model(model_name, ckpt_path, device)
        y_true, y_pred, snrs = evaluate_model(model, test_loader, device)
        metrics = compute_metrics(y_true, y_pred, snrs)

        metrics_map[model_name] = metrics
        predictions_map[model_name] = (y_true, y_pred, snrs)

    print("\n=== 测试集性能对比汇总 ===")
    print(
        f"{'Model':<12} | {'Overall':>8} | {'>=4dB Avg':>9} | "
        f"{'Peak (SNR)':>15} | {'0 dB':>7} | {'10 dB':>7}"
    )
    print("-" * 74)
    for model_name, m in metrics_map.items():
        peak_str = f"{m['peak_acc'] * 100:5.2f}% ({m['peak_snr']:+d}dB)"
        print(
            f"{model_name:<12} | {m['overall_acc'] * 100:7.2f}% | "
            f"{m['high_snr_acc_ge_4db'] * 100:8.2f}% | {peak_str:>15} | "
            f"{m['acc_0db'] * 100:6.2f}% | {m['acc_10db'] * 100:6.2f}%"
        )

    metrics_json_path = results_dir / "eval_metrics.json"
    with metrics_json_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_map, f, ensure_ascii=False, indent=2)

    acc_fig_path = results_dir / "acc_vs_snr.png"
    plot_acc_vs_snr(metrics_map, acc_fig_path)

    pet_true, pet_pred, pet_snrs = predictions_map["pet_cgdnn"]
    cm_0_path = results_dir / "cm_0db.png"
    cm_10_path = results_dir / "cm_10db.png"
    plot_confusion_matrix(
        pet_true, pet_pred, pet_snrs, target_snr=0, model_title="PET-CGDNN", save_path=cm_0_path
    )
    plot_confusion_matrix(
        pet_true, pet_pred, pet_snrs, target_snr=10, model_title="PET-CGDNN", save_path=cm_10_path
    )

    saved_samples = export_demo_samples(DEFAULT_DATA_PATH, sample_dir, seed=42)

    print(f"\n[评估完成] 指标文件: {metrics_json_path}")
    print(f"[图表生成] {acc_fig_path}, {cm_0_path}, {cm_10_path}")
    print(f"[样本导出] 已导出 {len(saved_samples)} 个 .npy 演示样本至: {sample_dir}")


if __name__ == "__main__":
    main()
