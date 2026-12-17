"""模型定义模块，统一导出 PET-CGDNN 与 1D-ResNet 及工厂构造方法。"""

from __future__ import annotations

from torch import nn

from src.models.pet_cgdnn import PETCGDNN
from src.models.resnet1d import ResNet1D

__all__ = ["PETCGDNN", "ResNet1D", "build_model"]


def build_model(model_name: str, num_classes: int = 11) -> nn.Module:
    """根据名称构建指定调制识别模型。

    参数:
        model_name: 模型标识，支持 ``"pet_cgdnn"``、``"cgdnn_no_pet"`` 与 ``"resnet1d"``。
        num_classes: 分类类别数，默认 ``11``。

    返回:
        对应的 PyTorch ``nn.Module`` 实例。
    """
    key = model_name.lower().strip()
    if key == "pet_cgdnn":
        return PETCGDNN(num_classes=num_classes, use_pet=True)
    if key == "cgdnn_no_pet":
        return PETCGDNN(num_classes=num_classes, use_pet=False)
    if key == "resnet1d":
        return ResNet1D(num_classes=num_classes)
    raise ValueError(
        f"未知模型名称: {model_name}，可选: ['pet_cgdnn', 'cgdnn_no_pet', 'resnet1d']"
    )
