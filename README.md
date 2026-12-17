# AMR-Lite-System：轻量级无线信号自动调制识别与可视化系统

基于 PyTorch、ONNX Runtime 与 Streamlit 构建的轻量级无线通信基带 I/Q 信号自动调制识别（Automatic Modulation Recognition, AMR）端到端工程项目，在 **RadioML2016.10a**（11 种调制方式 × 20 档信噪比，共 220,000 条样本）上完成建模、基线对比、INT8 量化部署与交互式多域信号分析。

---

## 核心亮点

- **极致轻量高精**：实现 **PET-CGDNN**（参数量 **`72,071`**），相比同参数量级 **1D-ResNet** 基线（`73,003` 参数）全指标占优，高信噪比（$\ge 4\text{dB}$）平均识别率 **`91.52%`**，峰值达 **`92.32%`（`+14 dB`）**。
- **ONNX 加速与 INT8 极致压缩**：通过 ONNX 导出与 GRU/线性层 INT8 动态量化，CPU 单线程单样本平均推理延迟从 **`2.110 ms`** 降至 **`0.321 ms`（6.58× 加速）**；INT8 模型体积仅 **`88.21 KB`**（压缩至 FP32 ONNX 的 **`30.9%`**），高信噪比准确率零损失（`91.52%`）。
- **交互式多域信号分析平台**：纯 `onnxruntime` 轻量级 Streamlit 前端，支持内置多 SNR 演示样本切换与本地 `.npy` 上传，实时联动绘制 **时域 I/Q 波形图**、**I/Q 星座图**、**归一化 FFT 功率谱** 及 **Top-3 置信度**。

---

## 系统与模型架构

```mermaid
flowchart LR
    A["基带 I/Q 信号 (2, 128)"] --> B["L2 能量归一化"]
    B --> C["PET 相位估计与旋转补偿层"]
    C --> D["2 层轻量级 2D 空间卷积 (Conv2d+BN+ReLU)"]
    D --> E["单层 GRU (hidden=128)"]
    E --> F["全连接分类头 (11 类 Logits)"]
    F --> G["ONNX FP32 / INT8 导出部署"]
    G --> H["Streamlit + Plotly 多域可视化与实时推理"]
```

---

## 实验对比与量化基准

### 1. 测试集识别准确率对比（44,000 条分层测试集）

| 模型 | Params | MACs | FLOPs | 全信噪比均值 (-20~+18 dB) | 高信噪比均值 ($\ge 4\text{dB}$) | 峰值准确率 (SNR) | `0 dB` | `10 dB` |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| **PET-CGDNN** | `72,071` | `8.36M` | `16.72M` | **`61.38%`** | **`91.52%`** | **`92.32%` (`+14 dB`)** | **`87.64%`** | **`91.50%`** |
| **1D-ResNet** | `73,003` | `2.14M` | `4.28M` | `61.07%` | `90.95%` | `91.27%` (`+18 dB`) | `86.23%` | `90.68%` |

### 2. ONNX 导出与 INT8 量化 CPU 基准（单线程，预热后 1,000 次单样本推理均值）

| 部署版本 | 模型体积 (KB) | 相对 ONNX FP32 体积 | 平均延迟 (ms) | 相对 PyTorch 加速比 | 测试集整体准确率 | 高信噪比 ($\ge 4\text{dB}$) 准确率 | 整体精度变化 |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **PyTorch FP32 (`.pth`)** | `289.15` | `100.0%` | `2.110` | `1.00x`（基准） | `61.38%` | `91.52%` | `0.00%` |
| **ONNX FP32 (`.onnx`)** | `285.73` | `100.0%` | **`0.321`** | **`6.58x (-84.8%)`** | `61.38%` | `91.52%` | `+0.00%` |
| **ONNX INT8 (`.onnx`)** | **`88.21`** | **`30.9%`** | `0.341` | `6.19x (-83.9%)` | `61.35%` | `91.52%` | **`-0.04%`** |

---

## 实验图表与结果分析

### 全信噪比准确率对比曲线
![Acc vs SNR](results/acc_vs_snr.png)

### PET-CGDNN 混淆矩阵（`0 dB` 与 `10 dB`）
| `0 dB`（整体准确率 `87.64%`） | `10 dB`（整体准确率 `91.50%`） |
| :---: | :---: |
| ![Confusion Matrix 0dB](results/cm_0db.png) | ![Confusion Matrix 10dB](results/cm_10db.png) |

**物理层面混淆分析**：
1. **`WBFM` 与 `AM-DSB` 混淆**：RadioML2016.10a 中的语音模拟调制在静默间隙退化为无调制纯载波段，导致 `10 dB` 下仍有部分 `WBFM` 样本被识别为 `AM-DSB`。
2. **`QAM16` 与 `QAM64` 混淆**：在 128 个采样点（约 16 个过采样符号）的短观察窗内，高阶 QAM 内圈星座子结构高度相似；随着 SNR 从 `0 dB` 提升至 `10 dB`，两者互混率明显下降。

### Streamlit 实时推理界面展示
> 启动应用后可截取运行页面替换此处占位图（例如保存为 `results/ui_demo.png`）：
>
> `<!-- ![Streamlit Demo](results/ui_demo.png) -->`

---

## 项目目录结构

```text
.
├── app/
│   └── streamlit_app.py              # Streamlit 多域信号可视化与 ONNX 实时推理界面
├── data/
│   ├── raw/
│   │   └── RML2016.10a_dict.pkl      # 原始 RadioML2016.10a 数据集（Git 已忽略）
│   └── sample_iq/                    # 导出的 20 个典型 .npy 演示样本 (2, 128)
├── results/
│   ├── acc_vs_snr.png                # 全信噪比准确率对比折线图
│   ├── cm_0db.png                    # 0 dB 归一化混淆矩阵
│   ├── cm_10db.png                   # 10 dB 归一化混淆矩阵
│   ├── eval_metrics.json             # 全测试集详细评估指标
│   └── benchmark.md                  # 复杂度与 CPU 推理基准测试报告
├── src/
│   ├── dataset.py                    # 数据解析、6:2:2 分层划分与 L2 能量归一化
│   ├── models/
│   │   ├── pet_cgdnn.py              # PET-CGDNN 轻量级网络
│   │   └── resnet1d.py               # 1D-ResNet 基线网络
│   ├── train.py                      # 训练脚本（AdamW + CosineAnnealingLR + 早停）
│   ├── evaluate.py                   # 测试集评估、绘图与样本导出
│   └── export_onnx.py                # ONNX 导出、INT8 量化与 CPU 延迟基准
├── weights/
│   ├── pet_cgdnn_best.pth            # PET-CGDNN 最优 PyTorch 权重
│   ├── resnet1d_best.pth             # 1D-ResNet 最优 PyTorch 权重
│   ├── pet_cgdnn_fp32.onnx           # ONNX FP32 模型
│   └── pet_cgdnn_int8.onnx           # ONNX INT8 量化模型
├── PROJECT_SPEC.md                   # 项目全局技术规范
└── requirements.txt                  # 依赖清单
```

---

## 快速开始

### 1. 环境准备
```powershell
python -m venv .venv
# RTX 50 系列 / CUDA 12.8+ 环境请先安装 CUDA 版 PyTorch：
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. 一键启动 Web 可视化平台（开箱即用，含预训练 ONNX 权重与演示样本）
```powershell
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

### 3. 从头训练、评估与量化复现（需在 `data/raw/` 放置 `RML2016.10a_dict.pkl`）
```powershell
# 数据加载自测
.venv\Scripts\python.exe src/dataset.py

# 全量训练双模型
.venv\Scripts\python.exe src/train.py --model pet_cgdnn --epochs 80
.venv\Scripts\python.exe src/train.py --model resnet1d --epochs 80

# 生成评估图表并导出演示样本
.venv\Scripts\python.exe src/evaluate.py

# 导出 FP32/INT8 ONNX 模型并运行 CPU 基准测试
.venv\Scripts\python.exe src/export_onnx.py
```
