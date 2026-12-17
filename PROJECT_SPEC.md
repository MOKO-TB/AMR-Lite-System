# AMR-Lite-System 项目技术规范

## 1. 目录结构

本项目以当前工作区根目录作为项目根路径，模块划分如下：

```text
.
├── data/
│   ├── raw/
│   │   └── RML2016.10a_dict.pkl      # 原始 RadioML2016.10a 数据集（人工放置）
│   └── sample_iq/                    # 导出的典型测试样本 (.npy)，形状为 (2, 128)
├── src/
│   ├── __init__.py
│   ├── dataset.py                    # 数据加载、按 (调制方式, SNR) 分层 6:2:2 划分与 DataLoader
│   ├── models/
│   │   ├── __init__.py
│   │   ├── pet_cgdnn.py              # 核心轻量级模型：PET-CGDNN
│   │   └── resnet1d.py               # 对比基线模型：1D-ResNet
│   ├── train.py                      # 训练主脚本（支持 --epochs 和 --fast_dev_run）
│   ├── evaluate.py                   # 生成全信噪比 Acc-SNR 曲线、混淆矩阵与演示样本
│   └── export_onnx.py                # 导出 FP32/INT8 ONNX 模型并做 CPU 延迟基准测试
├── app/
│   └── streamlit_app.py              # Streamlit 信号可视化与 ONNX 实时推理界面
├── weights/                          # 存放 .pth 和 .onnx 模型权重
├── results/                          # 存放评估图表与 benchmark.md
├── requirements.txt                  # 依赖清单
├── PROJECT_SPEC.md                   # 全局接口与工程规范
└── README.md                         # 项目说明、实验结果表与使用指南
```

---

## 2. 数据与接口契约

- **数据集规格**：RadioML2016.10a 包含 **11 种调制方式**、**20 个信噪比**（`-20dB` 到 `+18dB`，步长 `2dB`），共 `220,000` 条样本，每条样本原始形状为 `(2, 128)`、`float32`（2 路 I/Q 基带信号，128 个采样点）。
- **Pickle 兼容性**：`RML2016.10a_dict.pkl` 为 Python 2 格式序列化文件，在 `src/dataset.py` 中必须使用 `pickle.load(f, encoding="latin1")` 读取，并将键统一解析为 `(str, int)`。
- **固定标签与信噪比映射**：
  - `MOD_CLASSES = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']`（严格按字母顺序固定，确保训练、评估与 ONNX 推理标签索引完全一致）。
  - `SNRS = list(range(-20, 20, 2))`（即 `[-20, -18, ..., 18]`）。
- **分层划分协议**：对每一个 `(mod, snr)` 键下的 1,000 条样本独立按 `6:2:2` 划分为训练集、验证集和测试集（600 / 200 / 200），总计 `132,000 / 44,000 / 44,000` 条，固定随机种子 `42`。
- **预处理统一口径（L2 能量归一化）**：
  - 单条样本预处理公式统一为：`x = x / (np.linalg.norm(x) + 1e-8)`。
  - `data/sample_iq/*.npy` 中保存**未归一化的原始 `(2, 128)` `float32` 信号**（用于保留信号真实幅度与可视化一致性），所有模型推理入口（含 `dataset.py` 与 `app/streamlit_app.py`）在送入网络前统一执行上述 L2 能量归一化。
- **模型输入输出契约**：
  - 输入张量 shape：`(Batch, 2, 128)`，数据类型 `torch.float32`（或 ONNX `float32`）。
  - 输出张量 shape：`(Batch, 11)`，数据类型 `torch.float32`（未经 Softmax 的原始 Logits）。

---

## 3. 双模型架构与轻量化约束

### 3.1 核心模型：`PET-CGDNN` (`src/models/pet_cgdnn.py`)
- **PET 模块（相位估计与旋转补偿）**：基于小型特征提取网络估计每个样本的载波相位偏移 $\hat{\theta}$，利用二维旋转矩阵对原始 I/Q 两路信号进行相位旋转补偿。
- **空间卷积特征提取**：2 层轻量级 2D 卷积（配合 `BatchNorm2d` 与 `ReLU`），提取 I/Q 通道交互及局部时序空间特征。
- **时序建模与分类头**：特征序列送入单层 `GRU(hidden_size=128)`，取最后时间步输出接全连接分类头输出 11 维 Logits。
- **轻量化约束**：通过合理设计卷积通道宽度，总参数量严格控制在 **`< 100K`**（目标区间 `65K ~ 85K`），且所有算子需兼容标准 ONNX 导出与动态量化。

### 3.2 对比基线：`1D-ResNet` (`src/models/resnet1d.py`)
- 基于 1D 残差块（`Conv1d` + `BatchNorm1d` + `ReLU` + Skip Connection）+ 全局池化 + 分类头。
- 参数量设计为与 `PET-CGDNN` 同量级（`< 100K`），用于消融与对比实验。

---

## 4. 各模块工程约定

1. **训练脚本 (`src/train.py`)**：
   - 命令行参数：`--model`（可选 `pet_cgdnn` / `resnet1d`）、`--epochs`（默认 `80`）、`--batch_size`（默认 `256`）、`--lr`（默认 `1e-3`）、`--fast_dev_run`（开启时仅运行 2 个 Batch 验证链路并保存临时权重）。
   - 优化策略：`AdamW` 优化器 + `CosineAnnealingLR` 余弦退火调度 + 早停机制（Early Stopping），按验证集最高准确率保存至 `weights/{model}_best.pth`。
   - Windows 兼容：`DataLoader` 及主执行逻辑必须包裹在 `if __name__ == "__main__":` 中。

2. **评估与图表生成 (`src/evaluate.py`)**：
   - 加载 `weights/pet_cgdnn_best.pth` 与 `weights/resnet1d_best.pth`，在测试集（44,000 条）上完成全信噪比评估。
   - 输出高清图表：`results/acc_vs_snr.png`（双模型 `-20dB ~ +18dB` 对比折线图）、`results/cm_0db.png` 与 `results/cm_10db.png`（`PET-CGDNN` 归一化混淆矩阵热力图）。
   - 导出前端演示样本：从测试集中抽取 5 种典型调制（`BPSK`, `QPSK`, `QAM16`, `QAM64`, `WBFM`）在 4 个典型信噪比（`-6`, `0`, `10`, `18` dB）下的样本各 1 条，共 20 个 `.npy` 文件保存至 `data/sample_iq/{MOD}_{SNR}dB.npy`。

3. **ONNX 导出与量化基准 (`src/export_onnx.py`)**：
   - 将 `weights/pet_cgdnn_best.pth` 导出为支持动态 Batch 维度的 `weights/pet_cgdnn_fp32.onnx`，并使用 `onnxruntime` 校验与 PyTorch 原模型输出的最大绝对误差 `< 1e-5`。
   - 使用 `onnxruntime.quantization.quantize_dynamic` 对线性层和 GRU 进行 INT8 动态量化，生成 `weights/pet_cgdnn_int8.onnx`。
   - 复杂度统计：**在完成 ONNX 导出后**，对 `copy.deepcopy(model)` 使用 `thop.profile` 统计 Params 与 FLOPs（避免 `thop` 钩子污染导出图）。
   - CPU 延迟基准测试：设置 `onnxruntime.SessionOptions()` 的 `intra_op_num_threads=1`（对应 PyTorch `torch.set_num_threads(1)`），充分预热后连续进行 1,000 次单样本推理，对比 `PyTorch FP32`、`ONNX FP32`、`ONNX INT8` 的文件体积（KB）、单样本平均耗时（ms）与测试集整体准确率，输出 Markdown 表格并保存至 `results/benchmark.md`。

4. **交互式前端 (`app/streamlit_app.py`)**：
   - 纯 `onnxruntime` 独立推理（无需强依赖 PyTorch），支持在侧边栏切换 `ONNX FP32` / `ONNX INT8`。
   - 支持两种输入：选择内置 `data/sample_iq/` 演示样本（按调制方式与 SNR 筛选），或上传本地 `.npy` 文件（校验形状为 `(2, 128)`）。
   - 主界面使用 Plotly 分三栏绘制交互式图表：**时域 I/Q 波形图**、**I/Q 星座图**、**归一化 FFT 功率谱**；底部展示预测调制类别、Top-3 置信度横向条形图及单次推理耗时（ms）。

---

## 5. 编程与环境规范

- **运行环境**：Python `3.9+`（本机为 Python `3.12.10`，配备 NVIDIA GeForce RTX 5070 12GB；阶段 1 建议使用 `.venv` 虚拟环境并安装支持 CUDA 12.8+ / Blackwell 架构的 PyTorch）。
- **代码质量**：所有 `.py` 文件须包含完整的 Python Type Hints 与清晰的中文 docstring / 关键逻辑注释。
