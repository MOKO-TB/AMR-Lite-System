"""RadioML2016.10a 数据集加载、分层划分与 PyTorch DataLoader 构建模块。"""

from __future__ import annotations

from pathlib import Path
import pickle
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

DEFAULT_DATA_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data" / "raw" / "RML2016.10a_dict.pkl"
)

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
MOD_TO_IDX: dict[str, int] = {mod: idx for idx, mod in enumerate(MOD_CLASSES)}
SNRS: list[int] = list(range(-20, 20, 2))
L2_EPS: float = 1e-8


def normalize_iq_l2(iq: np.ndarray, eps: float = L2_EPS) -> np.ndarray:
    """对单条或批量 I/Q 信号执行单样本 L2 能量归一化。

    参数:
        iq: 输入 I/Q 数组，形状为 ``(2, 128)`` 或 ``(N, 2, 128)``。
        eps: 防止除零的数值稳定项，默认 ``1e-8``。

    返回:
        归一化后的 ``np.float32`` 数组，形状与输入保持一致。
    """
    arr = np.asarray(iq, dtype=np.float32)
    if arr.ndim == 2:
        norm = float(np.linalg.norm(arr))
        return (arr / (norm + eps)).astype(np.float32)
    if arr.ndim == 3:
        norms = np.linalg.norm(arr, axis=(1, 2), keepdims=True)
        return (arr / (norms + eps)).astype(np.float32)
    raise ValueError(f"期望输入维度为 2 或 3，实际得到 shape={arr.shape}")


def _decode_key(key: tuple[Any, Any]) -> tuple[str, int]:
    """将 RadioML 字典键规范化为 ``(调制方式字符串, SNR整数)``。"""
    mod_raw, snr_raw = key
    mod = mod_raw.decode("utf-8") if isinstance(mod_raw, bytes) else str(mod_raw)
    return mod, int(snr_raw)


def load_rml2016a_splits(
    data_path: str | Path = DEFAULT_DATA_PATH,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> dict[str, dict[str, np.ndarray]]:
    """读取 ``RML2016.10a_dict.pkl`` 并按 ``(调制方式, SNR)`` 独立分层划分为 6:2:2。

    参数:
        data_path: ``RML2016.10a_dict.pkl`` 文件路径。
        seed: 固定随机种子，默认 ``42``。
        ratios: 训练/验证/测试划分比例，默认 ``(0.6, 0.2, 0.2)``。

    返回:
        包含 ``"train"``、``"val"``、``"test"`` 三个子字典的集合，每个子字典含：
        - ``"x"``: 未归一化的原始 I/Q 信号，shape ``(N, 2, 128)``，``float32``
        - ``"y"``: 调制类别索引，shape ``(N,)``，``int64``
        - ``"snr"``: 信噪比数组，shape ``(N,)``，``int32``
    """
    if len(ratios) != 3 or not np.isclose(sum(ratios), 1.0, atol=1e-6):
        raise ValueError(f"ratios 必须为和为 1 的三元组，当前为 {ratios}")

    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"未找到数据集文件: {path}")

    with path.open("rb") as f:
        raw_obj: dict[tuple[Any, Any], np.ndarray] = pickle.load(f, encoding="latin1")

    raw_dict: dict[tuple[str, int], np.ndarray] = {
        _decode_key(k): np.asarray(v, dtype=np.float32) for k, v in raw_obj.items()
    }

    rng = np.random.default_rng(seed)
    buckets: dict[str, dict[str, list[np.ndarray]]] = {
        split: {"x": [], "y": [], "snr": []} for split in ("train", "val", "test")
    }

    for mod in MOD_CLASSES:
        label_idx = MOD_TO_IDX[mod]
        for snr in SNRS:
            key = (mod, snr)
            if key not in raw_dict:
                raise KeyError(f"数据集中缺少键 {key}")

            samples = raw_dict[key]
            n_total = samples.shape[0]
            perm = rng.permutation(n_total)

            n_train = int(round(n_total * ratios[0]))
            n_val = int(round(n_total * ratios[1]))

            split_indices = {
                "train": perm[:n_train],
                "val": perm[n_train : n_train + n_val],
                "test": perm[n_train + n_val :],
            }

            for split_name, idxs in split_indices.items():
                count = len(idxs)
                buckets[split_name]["x"].append(samples[idxs])
                buckets[split_name]["y"].append(
                    np.full(count, label_idx, dtype=np.int64)
                )
                buckets[split_name]["snr"].append(
                    np.full(count, snr, dtype=np.int32)
                )

    splits: dict[str, dict[str, np.ndarray]] = {}
    for split_name, data_lists in buckets.items():
        splits[split_name] = {
            "x": np.concatenate(data_lists["x"], axis=0).astype(np.float32, copy=False),
            "y": np.concatenate(data_lists["y"], axis=0).astype(np.int64, copy=False),
            "snr": np.concatenate(data_lists["snr"], axis=0).astype(
                np.int32, copy=False
            ),
        }
    return splits


class RML2016Dataset(Dataset[tuple[torch.Tensor, ...]]):
    """RadioML2016.10a PyTorch 数据集封装，默认对每条样本做 L2 能量归一化。"""

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        snrs: np.ndarray,
        normalize: bool = True,
        return_snr: bool = False,
    ) -> None:
        """初始化数据集张量。

        参数:
            x: 原始或预处理后的 I/Q 数组，shape ``(N, 2, 128)``。
            y: 标签索引数组，shape ``(N,)``。
            snrs: 信噪比数组，shape ``(N,)``。
            normalize: 是否执行单样本 L2 能量归一化，默认 ``True``。
            return_snr: ``__getitem__`` 是否额外返回信噪比，默认 ``False``。
        """
        x_proc = normalize_iq_l2(x) if normalize else np.asarray(x, dtype=np.float32)
        self.x: torch.Tensor = torch.from_numpy(np.ascontiguousarray(x_proc))
        self.y: torch.Tensor = torch.from_numpy(np.asarray(y, dtype=np.int64))
        self.snrs: torch.Tensor = torch.from_numpy(np.asarray(snrs, dtype=np.int32))
        self.return_snr: bool = return_snr

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        if self.return_snr:
            return self.x[idx], self.y[idx], self.snrs[idx]
        return self.x[idx], self.y[idx]


def get_dataloaders(
    batch_size: int = 256,
    data_path: str | Path = DEFAULT_DATA_PATH,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool | None = None,
    return_snr: bool = False,
) -> tuple[DataLoader[Any], DataLoader[Any], DataLoader[Any]]:
    """构建训练、验证与测试 ``DataLoader``。

    参数:
        batch_size: 每个 Batch 的样本数量，默认 ``256``。
        data_path: ``RML2016.10a_dict.pkl`` 路径。
        seed: 划分与训练集打乱的固定随机种子，默认 ``42``。
        num_workers: DataLoader 工作进程数，Windows 下默认 ``0``。
        pin_memory: 是否启用页锁定内存；为 ``None`` 时自动根据 CUDA 可用性决定。
        return_snr: 是否随样本返回对应的 SNR 标签，默认 ``False``。

    返回:
        ``(train_loader, val_loader, test_loader)`` 三元组。
    """
    splits = load_rml2016a_splits(data_path=data_path, seed=seed)
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    train_ds = RML2016Dataset(
        splits["train"]["x"],
        splits["train"]["y"],
        splits["train"]["snr"],
        normalize=True,
        return_snr=return_snr,
    )
    val_ds = RML2016Dataset(
        splits["val"]["x"],
        splits["val"]["y"],
        splits["val"]["snr"],
        normalize=True,
        return_snr=return_snr,
    )
    test_ds = RML2016Dataset(
        splits["test"]["x"],
        splits["test"]["y"],
        splits["test"]["snr"],
        normalize=True,
        return_snr=return_snr,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=256)
    print(f"MOD_CLASSES ({len(MOD_CLASSES)}): {MOD_CLASSES}")
    print(
        f"样本总数 -> 训练集: {len(train_loader.dataset)}, "
        f"验证集: {len(val_loader.dataset)}, 测试集: {len(test_loader.dataset)}"
    )

    batch_x, batch_y = next(iter(train_loader))
    sample_norms = torch.linalg.vector_norm(batch_x.flatten(start_dim=1), dim=1)
    print(f"Batch X shape: {batch_x.shape}, dtype: {batch_x.dtype}")
    print(f"Batch Y shape: {batch_y.shape}, dtype: {batch_y.dtype}")
    print(
        f"Batch 单样本 L2 范数范围: [{sample_norms.min().item():.6f}, "
        f"{sample_norms.max().item():.6f}]"
    )

    raw_splits = load_rml2016a_splits()
    for split_name, expected_per_key in (("train", 600), ("val", 200), ("test", 200)):
        y_arr = raw_splits[split_name]["y"]
        snr_arr = raw_splits[split_name]["snr"]
        for mod_idx, mod_name in enumerate(MOD_CLASSES):
            for snr in SNRS:
                cnt = int(np.sum((y_arr == mod_idx) & (snr_arr == snr)))
                assert cnt == expected_per_key, (
                    f"{split_name} 中 ({mod_name}, {snr}dB) 数量异常: {cnt}"
                )
    print("分层划分校验通过：全部 220 个 (调制方式, SNR) 组合均严格按 600 / 200 / 200 划分。")
