"""轻量级自动调制识别网络 PET-CGDNN 实现模块。"""

from __future__ import annotations

import torch
from torch import nn


class PETCGDNN(nn.Module):
    """基于参数估计与变换（PET）的轻量级卷积-门控循环网络。

    结构组成：
    1. PET 相位估计与旋转补偿层：预测载波相位偏移 ``theta`` 并对输入 I/Q 信号进行二维旋转补偿；
    2. 空间卷积特征提取层：2 层轻量级 2D 卷积（含 BatchNorm 与 ReLU）提取通道交互与局部时序特征；
    3. 时序建模与分类头：单层 128 维 GRU 提取符号上下文依赖，末步输出接全连接分类头。
    """

    def __init__(
        self,
        num_classes: int = 11,
        seq_len: int = 128,
        gru_hidden_size: int = 128,
        dropout: float = 0.2,
        use_pet: bool = True,
    ) -> None:
        """初始化 PET-CGDNN 网络。

        参数:
            num_classes: 调制类别数量，默认 ``11``。
            seq_len: 单样本 I/Q 序列长度，默认 ``128``。
            gru_hidden_size: 单层 GRU 隐藏状态维度，默认 ``128``。
            dropout: 分类头前的 Dropout 比例，默认 ``0.2``。
            use_pet: 是否启用 PET 相位旋转补偿层，默认 ``True``（消融实验设为 ``False``）。
        """
        super().__init__()
        self.num_classes = num_classes
        self.seq_len = seq_len
        self.gru_hidden_size = gru_hidden_size
        self.use_pet = use_pet

        self.pet_fc: nn.Linear | None = nn.Linear(2 * seq_len, 1) if use_pet else None

        self.conv1 = nn.Conv2d(1, 75, kernel_size=(2, 8))
        self.bn1 = nn.BatchNorm2d(75)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(75, 25, kernel_size=(1, 5))
        self.bn2 = nn.BatchNorm2d(25)
        self.relu2 = nn.ReLU(inplace=True)

        self.gru = nn.GRU(
            input_size=25,
            hidden_size=gru_hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(gru_hidden_size, num_classes)

    def transform_iq(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """估计载波相位偏移并对原始 I/Q 信号执行旋转补偿。

        参数:
            x: 输入 I/Q 张量，shape 为 ``(Batch, 2, 128)``。

        返回:
            ``(x_rot, theta)``：旋转补偿后的 ``(Batch, 2, 128)`` 张量与估计相位角 ``(Batch, 1)``。
        """
        if self.pet_fc is None:
            zeros_theta = torch.zeros((x.size(0), 1), device=x.device, dtype=x.dtype)
            return x, zeros_theta

        theta = self.pet_fc(x.reshape(x.size(0), -1))
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)

        i_ch = x[:, 0, :]
        q_ch = x[:, 1, :]
        i_rot = i_ch * cos_t + q_ch * sin_t
        q_rot = -i_ch * sin_t + q_ch * cos_t

        x_rot = torch.stack((i_rot, q_rot), dim=1)
        return x_rot, theta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播，输出未经 Softmax 的类别 Logits。

        参数:
            x: 输入张量，shape 为 ``(Batch, 2, 128)``，数据类型 ``torch.float32``。

        返回:
            分类 Logits，shape 为 ``(Batch, 11)``。
        """
        x_rot, _ = self.transform_iq(x)

        feat = x_rot.unsqueeze(1)
        feat = self.relu1(self.bn1(self.conv1(feat)))
        feat = self.relu2(self.bn2(self.conv2(feat)))

        seq = feat.squeeze(2).permute(0, 2, 1)
        gru_out, _ = self.gru(seq)
        last_hidden = gru_out[:, -1, :]

        logits = self.classifier(self.dropout(last_hidden))
        return logits


if __name__ == "__main__":
    model = PETCGDNN()
    sample_x = torch.randn(4, 2, 128)
    sample_out = model(sample_x)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"PET-CGDNN 输入 shape: {sample_x.shape}, 输出 shape: {sample_out.shape}")
    print(f"PET-CGDNN 可训练参数量: {num_params:,}")
