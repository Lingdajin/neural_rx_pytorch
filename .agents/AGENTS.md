# AGENTS.md

本文件为面向 AI 编码助手（Coding Agents）与贡献者的仓库级开发指南，遵循 GitHub 开源仓库 `AGENTS.md` 规范，用于明确项目架构、开发与测试环境、核心约束及常用工作流。

---

## 1. 项目概览（Project Overview）

**`neural_rx_pytorch`** 是一个面向 **2x2 MIMO 5G NR PDSCH** 的自适应神经接收机（Adaptive Neural Receiver）PyTorch 实现，支持与现有 MATLAB PDSCH 链路协同工作。

### 核心定位与职责边界
- **神经网络负责**：直接从接收资源网格（`rx_grid`）、层专属解调参考信号（`dmrs_grid` / `dmrs_mask`）、噪声方差（`noise_var`）及调制编码参数（`qm`、`code_rate`、`num_rbs`）出发，联合完成**信道特征提取、MIMO 均衡与软比特 LLR 预测**。
- **MATLAB 链路保留**：速率恢复（Rate Recovery）、LDPC 译码、解扰与 CRC 校验等标准敏感模块保留在 MATLAB 侧，不通过神经网络复现。
- **默认主模型**：`rb_bilstm_v1`（`neural_rx_pytorch.lstm_receiver.RBLSTMReceiver`）
  - **时间轴 BiLSTM**：按子载波跨 OFDM 符号建模时变信道与多普勒特性。
  - **频率轴 RB 级 BiLSTM**：以 12 子载波（1 个 RB）为步长跨真实分配带宽建模频域相关性，支持动态 RB 分配与多种调制阶数（`Qm ∈ {2, 4, 6, 8, 10}`，最高支持 1024-QAM）。
- **向后兼容模型**：`joint_dmrs_cgnn_v1`（`neural_rx_pytorch.model.NeuralPDSCHReceiver`），支持在验证与推理阶段加载历史卷积接收机检查点。

---

## 2. 仓库结构（Repository Structure）

```text
neural_rx_pytorch/
├── config/
│   └── default_2x2.json          # 默认模型结构、训练超参、数据集划分与损失权重配置
├── matlab/
│   ├── writeNeuralRxH5.m         # MATLAB 数据导出脚本（生成带 axis_order="matlab" 的 HDF5）
│   └── exampleCallNeuralRx.m     # MATLAB 调用 infer.py 完成推理的端到端示例
├── neural_rx_pytorch/            # 核心 Python 包
│   ├── __init__.py
│   ├── checkpoint.py             # 检查点保存/加载与旧版模型校验
│   ├── config.py                 # JSON 配置读取与校验
│   ├── data.py                   # MatlabH5Dataset、分桶采样与变长 padding collate
│   ├── engine.py                 # 训练/验证 epoch 循环与前向封装
│   ├── losses.py                 # ReceiverLoss（比特 BCE + 符号 + 信道/导频辅助损失）
│   ├── lstm_receiver.py          # 默认双轴 BiLSTM 接收机 (rb_bilstm_v1)
│   ├── metrics.py                # 掩码 BER（含 95% 零误码上界）与 EVM 指标统计
│   ├── model.py                  # 卷积接收机 (joint_dmrs_cgnn_v1) 及诊断用 LMMSE 基线
│   ├── receivers.py              # 根据配置架构名构建接收机实例
│   └── splits.py                 # 按 (MCS, Qm, RB, SNR) 分层划分与数据集指纹校验
├── tests/
│   └── test_smoke.py             # 端到端冒烟测试（不依赖 MATLAB 或实测 RF 数据）
├── train.py                      # 训练入口（支持断点续训与 loss 绘图）
├── validate.py                   # 验证/测试集评估入口（输出 summary.json 与分组 CSV）
├── infer.py                      # 面向 MATLAB 的 HDF5 -> MAT v5 推理入口
├── inspect_dataset.py            # 训练前数据集完整性与物理一致性审计工具
├── export_constellation.py       # 导出参考/神经/传统均衡星座点（.mat / .npz）
├── make_report_figures.py        # 实验结果图表生成脚本
├── requirements.txt              # Python 依赖声明
├── README.md / README_zh.md      # 中英文使用说明
└── DATA_FORMAT.md                # MATLAB-Python HDF5 数据格式与张量约定规范
```

> **注意**：`runs/`、`results/`、`dataset_h5/`、`dataset_h5_new/`、`dataset_test/*.h5` 等目录/文件已在 `.gitignore` 中忽略，属于本地数据或运行产物，**切勿提交到版本库**。

---

## 3. 开发环境（Development Environment）

### 基础依赖（见 `requirements.txt`）
- `torch>=2.4`
- `numpy>=1.24`
- `h5py>=3.9`
- `scipy>=1.10`
- `matplotlib>=3.7`

### 本项目推荐 / 指定 Conda 环境
在本机及当前开发工作流中，请使用 **`pytorch_env`** Conda 环境（Python 3.13 + CUDA 13.0）：
- **Python 解释器路径**：`D:\Anaconda_envs\envs\pytorch_env\python.exe`
- **已验证核心库版本**：
  - `Python`: `3.13.9`
  - `PyTorch`: `2.9.1+cu130`（`torch.cuda.is_available() == True`）
  - `NumPy`: `2.4.4`
  - `h5py`: `3.13.0`
  - `SciPy`: `1.16.3`
  - `Matplotlib`: `3.10.7`

激活环境示例：
```powershell
conda activate pytorch_env
```

如需在全新机器上初始化虚拟环境，可参考：
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

---

## 4. 测试环境与验证命令（Testing & Verification）

### 测试框架说明
- 项目测试位于 `tests/test_smoke.py`，基于 Python 标准库 **`unittest`** 编写。
- `pytorch_env` 环境中**未安装 `pytest`**，请使用 `unittest` 运行测试。

### 运行冒烟测试
在项目根目录下执行：
```powershell
D:\Anaconda_envs\envs\pytorch_env\python.exe -m unittest discover -s tests -v
```
冒烟测试覆盖以下端到端流程（使用临时目录合成 HDF5 数据，无需 MATLAB）：
1. 变长 RB / 符号数 / 调制阶数（`Qm ∈ {2,4,6,8,10}`）的 padding 隔离与梯度反传验证；
2. 大比特量下 `masked_ber` 的 `float16` 防溢出验证；
3. 数据加载、`NeuralPDSCHReceiver` 前向/损失计算、无 `ideal_channel` 监督场景及分层划分指纹校验；
4. `axis_order="matlab"` 与 `"python"` 的 HDF5 轴序自动转换一致性；
5. `train.py`（含 `--resume`）、`validate.py`、`export_constellation.py` 与 `infer.py` 入口全链路跑通。

### 常用开发命令速查
- **数据集审计**：
  ```bash
  python inspect_dataset.py --data dataset_h5/*.h5 --output dataset_report.json
  ```
- **模型训练**（默认使用 `config/default_2x2.json` 中的 `rb_bilstm_v1`）：
  ```bash
  python train.py --data dataset_h5/*.h5 --output-dir runs/rb_lstm_2x2 --device cuda
  ```
- **恢复训练**：
  ```bash
  python train.py --data dataset_h5/*.h5 --output-dir runs/rb_lstm_2x2 --resume runs/rb_lstm_2x2/last.pt
  ```
- **验证 / 测试集评估**：
  ```bash
  python validate.py --data dataset_h5/*.h5 --checkpoint runs/rb_lstm_2x2/best.pt --splits runs/rb_lstm_2x2/splits.npz --split validation --output-dir results/validation
  ```

---

## 5. Agent 开发规范与关键约束（Guidelines for Agents）

在修改或扩展本仓库代码时，请严格遵守以下工程与物理层约定：

1. **严禁数据泄露（No CSI Leakage）**：
   - `channel_est`、`ideal_channel` 与 `traditional_eq` **绝不可**作为神经网络的前向输入，仅可用于辅助训练损失（teacher/diagnostic）或基线 EVM 对比。
2. **张量轴序与掩码规范**：
   - MATLAB 导出的 HDF5 带有 `axis_order="matlab"` 属性，`MatlabH5Dataset` 会自动反转存储轴以对齐 Python 逻辑维度 `[N, S, K, ...]`。修改数据读取逻辑时必须通过 `test_matlab_storage_axis_conversion` 测试。
   - 变长 RB 样本在 `MatlabH5Dataset` 中裁剪为 `12 * num_rbs`，再由 `padded_collate` 按批次最大尺寸补零；模型前向必须保证 padding 区域输出严格为零且不污染真实有效 RE（参见 `test_lstm_mixed_lengths_modulation_and_padding`）。
3. **LLR / 软比特符号约定**：
   - 模型输出 `bit_logits`（`infer.py` 导出字段名 `bit_llr_positive_one`）采用 **正值表示 bit 1** 的约定。切勿随意翻转符号；若下游 MATLAB LDPC 译码器期望正值表示 bit 0，应在 MATLAB 侧取负。
4. **数据集划分指纹一致性**：
   - `splits.npz` 绑定了数据集分片指纹与顺序。续训或评估时不要增删或重排数据分片，否则会触发指纹不匹配校验失败。
5. **代码质量与验证要求**：
   - 修改 `neural_rx_pytorch/` 或顶层脚本后，**必须**在 `pytorch_env` 下运行 `python -m unittest discover -s tests -v` 并确认全部用例通过。
   - 保持现有与本次修改无关的注释与文档完整；如需新增公共类或函数，应提供简洁清晰的 docstring。
6. **模型结构变更同步绘图工作流（Model Architecture Diagram Workflow）**：
   - 凡修改现有模型结构（如 `neural_rx_pytorch/lstm_receiver.py`、`neural_rx_pytorch/model.py`、`neural_rx_pytorch/receivers.py`）、调整影响网络拓扑或维度的配置（如 `config/default_2x2.json`），或新增模型架构后，**必须调用工作区 skill `magpie-architecture-diagram`**（位于 `.agents/skills/magpie-architecture-diagram/SKILL.md`）。
   - 严格依据最新源码与默认配置，调用 **`nasmagpie` MCP 服务器**的 **Magpie Artifacts** 绘制并发布（或按 `id` 与最新 `version` 更新）自包含 HTML+SVG 模型结构图，同时在项目根目录 `doc/` 下同步保存一份本地副本（`doc/<model_slug>_architecture.html`），校验与源码完全一致后向用户交付 Artifact 在线地址与本地文件路径。
7. **文档同步评估与更新规范（README Sync Check）**：
   - 每次对本项目作出修改时，**必须自动读取项目根目录下的 `README.md` 与 `README_zh.md`**，评估本次变更是否影响其中描述的功能特性、模型架构、配置参数、目录结构、数据格式、依赖环境或命令行用法。
   - 若评估认为需要更新文档，**必须在任务完成后同步更新 `README.md` 与 `README_zh.md`**，保持中英文文档内容一致。
