"""AMR-Lite-System 模型训练脚本（支持全量训练与 --fast_dev_run 快速连通性验证）。"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import DEFAULT_DATA_PATH, MOD_CLASSES, get_dataloaders
from src.models import build_model


def set_seed(seed: int) -> None:
    """固定随机种子以保证实验可复现性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, ...]],
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    max_batches: int | None = None,
    grad_clip_norm: float = 5.0,
) -> tuple[float, float]:
    """执行单个训练或验证轮次。

    参数:
        model: 待训练或评估的 PyTorch 模型。
        loader: 数据加载器。
        criterion: 损失函数。
        device: 计算设备（CPU / CUDA）。
        optimizer: 若提供则执行训练与参数更新；为 ``None`` 时执行纯验证。
        max_batches: 最大执行批次数，用于 ``--fast_dev_run`` 快速验证。
        grad_clip_norm: 梯度裁剪最大范数。

    返回:
        ``(平均损失, 分类准确率)`` 二元组。
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            x = batch[0].to(device, non_blocking=True)
            y = batch[1].to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss = criterion(logits, y)

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                optimizer.step()

            batch_size = int(y.size(0))
            total_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            total_correct += int((preds == y).sum().item())
            total_samples += batch_size

    avg_loss = total_loss / max(total_samples, 1)
    acc = total_correct / max(total_samples, 1)
    return avg_loss, acc


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="AMR-Lite-System 模型训练脚本")
    parser.add_argument(
        "--model",
        type=str,
        default="pet_cgdnn",
        choices=["pet_cgdnn", "cgdnn_no_pet", "resnet1d"],
        help="选择训练的模型架构",
    )
    parser.add_argument("--epochs", type=int, default=80, help="训练轮数（默认 80）")
    parser.add_argument("--batch_size", type=int, default=256, help="批大小（默认 256）")
    parser.add_argument("--lr", type=float, default=1e-3, help="初始学习率（默认 1e-3）")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="AdamW 权重衰减")
    parser.add_argument("--patience", type=int, default=15, help="早停容忍轮数（默认 15）")
    parser.add_argument("--seed", type=int, default=42, help="固定随机种子（默认 42）")
    parser.add_argument(
        "--data_path",
        type=str,
        default=str(DEFAULT_DATA_PATH),
        help="RML2016.10a_dict.pkl 数据集路径",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=str(PROJECT_ROOT / "weights"),
        help="最优模型权重保存目录",
    )
    parser.add_argument(
        "--fast_dev_run",
        action="store_true",
        help="仅运行 1 个 Epoch 的前 2 个 Batch 以快速验证代码连通性",
    )
    return parser.parse_args()


def main() -> None:
    """主训练入口。"""
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_label = (
        f"cuda ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "cpu"
    )

    train_loader, val_loader, _ = get_dataloaders(
        batch_size=args.batch_size,
        data_path=args.data_path,
        seed=args.seed,
        num_workers=0,
    )

    model = build_model(args.model, num_classes=len(MOD_CLASSES)).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    total_epochs = 1 if args.fast_dev_run else args.epochs
    max_batches = 2 if args.fast_dev_run else None

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-5)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{args.model}_best.pth"

    print(
        f"[启动训练] 模型: {args.model} | 参数量: {num_params:,} | "
        f"设备: {device_label} | 轮数: {total_epochs} | fast_dev_run={args.fast_dev_run}"
    )

    best_val_acc = -1.0
    no_improve_epochs = 0

    for epoch in range(1, total_epochs + 1):
        t0 = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            max_batches=max_batches,
        )
        val_loss, val_acc = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            optimizer=None,
            max_batches=max_batches,
        )
        scheduler.step()
        elapsed = time.perf_counter() - t0

        improved = val_acc > best_val_acc
        if improved:
            best_val_acc = val_acc
            no_improve_epochs = 0
            torch.save(
                {
                    "model_name": args.model,
                    "state_dict": model.state_dict(),
                    "val_acc": float(best_val_acc),
                    "epoch": epoch,
                    "mod_classes": MOD_CLASSES,
                    "num_params": num_params,
                },
                save_path,
            )
        else:
            no_improve_epochs += 1

        mark = "*" if improved else " "
        print(
            f"Epoch {epoch:03d}/{total_epochs:03d} | LR {current_lr:.2e} | "
            f"Train Loss {train_loss:.4f} Acc {train_acc * 100:6.2f}% | "
            f"Val Loss {val_loss:.4f} Acc {val_acc * 100:6.2f}% | "
            f"Best {best_val_acc * 100:6.2f}% {mark} | {elapsed:.2f}s"
        )

        if not args.fast_dev_run and no_improve_epochs >= args.patience:
            print(f"[早停触发] 验证集准确率连续 {args.patience} 轮未提升，提前结束训练。")
            break

    print(f"[训练完成] 最优权重已保存至: {save_path} (Best Val Acc: {best_val_acc * 100:.2f}%)")


if __name__ == "__main__":
    main()
