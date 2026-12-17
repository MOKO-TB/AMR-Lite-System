# AMR-Lite-System：轻量级无线信号自动调制识别与可视化系统

基于 PyTorch、ONNX Runtime 与 Streamlit 构建的轻量级无线通信基带 I/Q 信号自动调制识别（Automatic Modulation Recognition, AMR）端到端工程项目，在 **RadioML2016.10a**（11 种调制方式 × 20 档信噪比，共 220,000 条样本）上完成建模、基线对比、INT8 量化部署与交互式多域信号分析。

---

## 核心亮点

- **通信物理先验 + 消融实证**：实现 **PET-CGDNN**（`72,071` 参数），在 44,000 条测试集上全面优于同参数量 **1D-ResNet**（`73,003` 参数），高信噪比（$\ge 4\text{dB}$）均值达 **`91.52%`**（`+14 dB` 峰值 **`92.32%`**）；`w/o PET` 消融证明仅 `+257` 参数的相位旋转层即带来 `0 dB` **`+0.91%`** / `10 dB` **`+0.82%`** 增益并提前 15 轮收敛。
- **量化机制选型与 C++17 零堆分配部署**：
  - **GRU 混合网络（`PET-CGDNN`）**：补充 `DequantizeLinear` 手写量化 GRU 权重后，ONNX INT8 Weight-Only 模型压至 **`88.21 KB`（仅 FP32 的 `30.9%`）** 且高信噪比零精度损失；ONNX FP32 消除 PyTorch 调度开销带来 **6.58×** CPU 加速。
  - **纯卷积网络（`1D-ResNet`）**：经分层校准的 **Static QDQ INT8** 命中 CPU SIMD 内核，**C++17 零堆分配推理引擎**端到端单帧均值低至 **`0.0414 ms`（`24,179 FPS`）**、**P99 尾延迟较 Python ORT 降低 1.51×**，批量吞吐达 **`72,642 samples/s`（提速 3.65×）**。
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

### 1. 测试集识别准确率与 PET 消融对比（44,000 条分层测试集）

| 模型 | Params | MACs | FLOPs | 全信噪比均值 (-20~+18 dB) | 高信噪比均值 ($\ge 4\text{dB}$) | 峰值准确率 (SNR) | `0 dB` | `10 dB` |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| **PET-CGDNN (完整版)** | `72,071` | `8.36M` | `16.72M` | **`61.38%`** | **`91.52%`** | **`92.32%` (`+14 dB`)** | **`87.64%`** | **`91.50%`** |
| **CGDNN (`w/o PET`)** | `71,814` | `8.36M` | `16.72M` | `61.21%` | `91.11%` | `91.86%` (`+14 dB`) | `86.73%` | `90.68%` |
| **1D-ResNet (基线)** | `73,003` | `2.14M` | `4.28M` | `61.07%` | `90.95%` | `91.27%` (`+18 dB`) | `86.23%` | `90.68%` |

> **PET 消融结论**：仅增加 **257 个参数（+0.36%）**，PET 相位旋转补偿层便在 `0 dB` 和 `10 dB` 分别带来 **`+0.91%`** 和 **`+0.82%`** 的识别率提升（高信噪比均值提升 `+0.41%`），且训练收敛更早（第 34 轮达到最优 vs 消融版第 49 轮）。

### 2. ONNX 导出与 INT8 量化机制对比（单线程 CPU 实测）

| 架构 | 部署版本 | 体积 (KB) | 相对 FP32 ONNX | `B=1` 延迟 (ms) | `B=64` 延迟 (ms) | `B=64` 吞吐 (samples/s) | 整体准确率 | $\ge 4\text{dB}$ 准确率 | 精度变化 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **PET-CGDNN** | PyTorch FP32 (`.pth`) | `289.15` | `101.2%` | `2.196` | `15.755` | `4,062` | `61.38%` | `91.52%` | `+0.00%` |
| **PET-CGDNN** | ONNX FP32 (`.onnx`) | `285.73` | `100.0%` | `0.323` | `15.033` | `4,257` | `61.38%` | `91.52%` | `+0.00%` |
| **PET-CGDNN** | ONNX INT8 Weight-Only | **`88.21`** | **`30.9%`** | `0.341` | `18.013` | `3,553` | `61.35%` | `91.52%` | **`-0.04%`** |
| **1D-ResNet** | PyTorch FP32 (`.pth`) | `309.94` | `107.9%` | `0.382` | `3.454` | `18,528` | `61.07%` | `90.94%` | `+0.00%` |
| **1D-ResNet** | ONNX FP32 (`.onnx`) | `287.37` | `100.0%` | `0.079` | `3.217` | `19,897` | `61.07%` | `90.94%` | `+0.00%` |
| **1D-ResNet** | ONNX INT8 Static QDQ | `99.03` | `34.5%` | **`0.041`** | **`0.881`** | **`72,642`** | `60.93%` | `90.89%` | `-0.14%` |

> **部署选型洞察**：
> - **GRU 混合网络（`PET-CGDNN`）**：Weight-Only INT8 核心收益在于 **69.1% 体积压缩**（`88.21 KB`，极度适配 Flash 受限端侧）且高信噪比零精度损失；由于循环步间需 `DequantizeLinear` 反量化回 FP32 执行，单样本/批量计算不比 ONNX FP32 更快。
> - **纯卷积网络（`1D-ResNet`）**：经过分层校准（`1,100` 条训练样本）的 **Static QDQ INT8** 能够触发 CPU INT8 SIMD 卷积内核——`B=1` 延迟降至 **`0.041 ms`**（比 ONNX FP32 快 **1.93×**，比 PyTorch 快 **9.3×**），`B=64` 吞吐飙升至 **`72,642 samples/s`（提速 3.65×）**，精度仅下降 `0.14%`。

### 3. C++17 vs Python ONNX Runtime 端到端压测（单线程 CPU，`2,000` 次迭代）

`cpp_infer/` 采用 **C++17 + CMake + ONNX Runtime C++ API** 实现预分配 `Ort::Value` 零拷贝/零堆分配推理引擎与连续 I/Q 滑窗检测（测试样本：`QPSK_10dB.npy`，含 L2 归一化 + ORT 推理 + Softmax）：

| 模型 | 运行时 | Mean (ms) | P50 (ms) | P99 (ms) | 吞吐 (Frames/s) | C++ vs Py 加速比 |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **PET-CGDNN FP32** | Python ORT 1.32 | `0.3860` | `0.3615` | `0.5136` | `2,590` | `1.00x` |
| **PET-CGDNN FP32** | **C++17 ORT 1.32** | **`0.3300`** | **`0.3130`** | **`0.4667`** | **`3,030`** | **`1.17x`** |
| **PET-CGDNN INT8 (Weight-Only)** | Python ORT 1.32 | `0.3908` | `0.3706` | `0.6322` | `2,559` | `1.00x` |
| **PET-CGDNN INT8 (Weight-Only)** | **C++17 ORT 1.32** | **`0.3615`** | **`0.3428`** | **`0.5058`** | **`2,767`** | **`1.08x`** (P99 `1.25x`) |
| **1D-ResNet FP32** | Python ORT 1.32 | `0.0925` | `0.0818` | `0.1521` | `10,816` | `1.00x` |
| **1D-ResNet FP32** | **C++17 ORT 1.32** | **`0.0695`** | **`0.0608`** | `0.1713` | **`14,396`** | **`1.33x`** |
| **1D-ResNet INT8 (Static QDQ)** | Python ORT 1.32 | `0.0586` | `0.0513` | `0.1061` | `17,053` | `1.00x` |
| **1D-ResNet INT8 (Static QDQ)** | **C++17 ORT 1.32** | **`0.0414`** | **`0.0350`** | **`0.0704`** | **`24,179`** | **`1.42x`** (P99 `1.51x`) |

---

## 实验图表与结果分析

### 全信噪比准确率对比曲线与 PET 消融可视化
![Acc vs SNR](results/acc_vs_snr.png)

![PET Ablation](results/pet_ablation.png)

### PET-CGDNN 混淆矩阵（`0 dB` 与 `10 dB`）
| `0 dB`（整体准确率 `87.64%`） | `10 dB`（整体准确率 `91.50%`） |
| :---: | :---: |
| ![Confusion Matrix 0dB](results/cm_0db.png) | ![Confusion Matrix 10dB](results/cm_10db.png) |

**物理层面混淆分析**：
1. **`WBFM` 与 `AM-DSB` 混淆**：RadioML2016.10a 中的语音模拟调制在静默间隙退化为无调制纯载波段，导致 `10 dB` 下仍有部分 `WBFM` 样本被识别为 `AM-DSB`。
2. **`QAM16` 与 `QAM64` 混淆**：在 128 个采样点（约 16 个过采样符号）的短观察窗内，高阶 QAM 内圈星座子结构高度相似；随着 SNR 从 `0 dB` 提升至 `10 dB`，两者互混率明显下降。

### Streamlit 实时推理界面展示
![Streamlit Demo](results/ui_demo.png)

---

## 项目目录结构

```text
.
├── app/
│   └── streamlit_app.py              # Streamlit 多域信号可视化与 ONNX 实时推理界面
├── cpp_infer/
│   ├── CMakeLists.txt                # C++17 + ONNX Runtime CMake 构建脚本
│   ├── include/amr_engine.hpp        # 预分配 Tensor 零堆分配推理引擎接口
│   └── src/
│       ├── amr_engine.cpp            # L2 归一化、ORT 推理与连续 I/Q 滑窗流式检测
│       └── main.cpp                  # .npy 读取、Mean/P50/P95/P99 延迟压测 CLI
├── data/
│   ├── raw/
│   │   └── RML2016.10a_dict.pkl      # 原始 RadioML2016.10a 数据集（Git 已忽略）
│   └── sample_iq/                    # 导出的 20 个典型 .npy 演示样本 (2, 128)
├── results/
│   ├── acc_vs_snr.png                # 全信噪比准确率对比折线图
│   ├── pet_ablation.png              # PET 相位补偿消融与旋转前后星座对比图
│   ├── cm_0db.png                    # 0 dB 归一化混淆矩阵
│   ├── cm_10db.png                   # 10 dB 归一化混淆矩阵
│   ├── ui_demo.png                   # Streamlit Web 实时推理界面实机截图
│   ├── eval_metrics.json             # 全测试集详细评估指标
│   ├── ablation_metrics.json         # PET 消融实验详细指标
│   ├── benchmark.md                  # PET-CGDNN 复杂度与 CPU 延迟基准
│   ├── ablation_and_ptq.md           # PET 消融与 Static QDQ 对比报告
│   └── cpp_vs_python_benchmark.md    # C++17 vs Python ORT P99 压测报告
├── src/
│   ├── dataset.py                    # 数据解析、6:2:2 分层划分与 L2 能量归一化
│   ├── models/
│   │   ├── pet_cgdnn.py              # PET-CGDNN 轻量级网络（支持 use_pet 消融）
│   │   └── resnet1d.py               # 1D-ResNet 基线网络
│   ├── train.py                      # 训练脚本（AdamW + CosineAnnealingLR + 早停）
│   ├── evaluate.py                   # 测试集评估、绘图与样本导出
│   ├── export_onnx.py                # ONNX 导出、INT8 量化与 CPU 延迟基准
│   ├── ablation_and_ptq.py           # PET 消融与 1D-ResNet Static QDQ 量化对比
│   └── benchmark_cpp_vs_py.py        # C++17 vs Python ONNX Runtime 同口径压测
├── weights/
│   ├── pet_cgdnn_best.pth            # PET-CGDNN 最优 PyTorch 权重
│   ├── cgdnn_no_pet_best.pth         # w/o PET 消融对照权重
│   ├── resnet1d_best.pth             # 1D-ResNet 最优 PyTorch 权重
│   ├── pet_cgdnn_fp32.onnx           # PET-CGDNN ONNX FP32 模型
│   ├── pet_cgdnn_int8.onnx           # PET-CGDNN ONNX INT8 Weight-Only 模型
│   ├── resnet1d_fp32.onnx            # 1D-ResNet ONNX FP32 模型
│   └── resnet1d_int8_static.onnx     # 1D-ResNet ONNX INT8 Static QDQ 模型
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

# 运行 PET 消融实验与 1D-ResNet Static QDQ INT8 量化对比
.venv\Scripts\python.exe src/ablation_and_ptq.py
```

### 4. 编译与运行 C++17 ONNX Runtime 端侧推理（Windows MSVC + CMake）
下载 `onnxruntime-win-x64-1.32.0.zip` 解压至 `cpp_infer/third_party/onnxruntime/` 后：
```powershell
# 在 VS Developer Command Prompt (x64) 中配置与编译 Release 版
cmake -S cpp_infer -B cpp_infer/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build cpp_infer/build

# 运行单样本推理 + 连续 I/Q 滑窗流式检测
.\cpp_infer\build\amr_infer.exe --model weights/pet_cgdnn_int8.onnx --sample data/sample_iq/QPSK_10dB.npy --stream_demo

# 同口径对比 Python ORT 与 C++17 ORT 的 Mean/P99 延迟与吞吐
.venv\Scripts\python.exe src/benchmark_cpp_vs_py.py
```
