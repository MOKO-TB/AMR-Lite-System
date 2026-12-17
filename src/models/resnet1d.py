"""轻量级对比基线模型 1D-ResNet 实现模块。"""

from __future__ import annotations

import torch
from torch import nn


class ResidualBlock1D(nn.Module):
    """一维卷积残差基础块（Conv1d-BN-ReLU-Dropout-Conv1d-BN + Skip Connection）。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 1,
        dropout: float = 0.1,
    ) -> None:
        """初始化 1D 残差块。

        参数:
            in_channels: 输入通道数。
            out_channels: 输出通道数。
            kernel_size: 卷积核尺寸，默认 ``5``。
            stride: 首层卷积步长，默认 ``1``。
            dropout: 残差块内部 Dropout 比例，默认 ``0.1``。
        """
        super().__init__()
        padding = kernel_size // 2

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=dropout)

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """残差块前向计算。"""
        identity = self.shortcut(x)

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))

        out = self.relu(out + identity)
        return out


class ResNet1D(nn.Module):
    """与 PET-CGDNN 参数量同量级（<100K）的 1D-ResNet 基线模型。"""

    def __init__(self, num_classes: int = 11, dropout: float = 0.2) -> None:
        """初始化 1D-ResNet 网络。

        参数:
            num_classes: 调制类别数量，默认 ``11``。
            dropout: 分类头前 Dropout 比例，默认 ``0.2``。
        """
        super().__init__()
        self.num_classes = num_classes

        self.stem = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )

        self.stage1 = ResidualBlock1D(32, 32, kernel_size=5, stride=2, dropout=0.1)
        self.stage2 = ResidualBlock1D(32, 48, kernel_size=5, stride=2, dropout=0.1)
        self.stage3 = ResidualBlock1D(48, 64, kernel_size=5, stride=2, dropout=0.1)

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten(start_dim=1)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播，输出未经 Softmax 的类别 Logits。

        参数:
            x: 输入张量，shape 为 ``(Batch, 2, 128)``，数据类型 ``torch.float32``。

        返回:
            分类 Logits，shape 为 ``(Batch, 11)``。
        """
        feat = self.stem(x)
        feat = self.stage1(feat)
        feat = self.stage2(feat)
        feat = self.stage3(feat)

        pooled = self.flatten(self.pool(feat))
        logits = self.classifier(self.dropout(pooled))
        return logits


if __name__ == "__main__":
    model = ResNet1D()
    sample_x = torch.randn(4, 2, 128)
    sample_out = model(sample_x)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"1D-ResNet 输入 shape: {sample_x.shape}, 输出 shape: {sample_out.shape}")
    print(f"1D-ResNet 可训练参数量: {num_params:,}")
