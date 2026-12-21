# PyTorch 版 2x2 MIMO PDSCH 神经接收机

[English README](README.md)

本仓库是面向 **2x2 MIMO 5G NR PDSCH** 的自适应神经接收机 PyTorch 实现，可与现有
MATLAB 链路级 PDSCH 接收流程无缝协同。单个检查点即可覆盖多种 MCS、调制阶数
（`Qm ∈ {2, 4, 6, 8, 10}`，最高支持 1024-QAM）以及动态 RB 带宽分配（`1..275` RB）。

神经网络仅以原始接收资源网格（`rx_grid`）、层专属已知导频（`dmrs_grid`、`dmrs_mask`）、
数据掩码（`data_mask`）、复噪声方差（`noise_var`）与调度参数（`qm`、`code_rate`、
`num_rbs`）作为前向输入，**严禁将传统信道估计 `channel_est` 或传统均衡输出
`traditional_eq` 传入网络前向**。模型联合输出：

- `equalized_symbols`：神经均衡后的复数星座符号（`[B, S, K, 2, 2]`，`rb_axial_bilstm_v1` 可通过 `model.use_symbol_head` 开关控制）；
- `bit_logits`：编码软比特 logits（`[B, S, K, 2, 10]`，**正值表示 bit 1**）；
- `log_symbol_var`：逐符号对数方差不确定度（`[B, S, K, 2]`，`rb_axial_bilstm_v1` 可通过 `model.use_symbol_head` 开关控制）；
- `refined_channel`：恢复 RMS 物理尺度后的内部有效信道估计（`[B, S, K, 2, 2, 2]`）。

速率恢复、LDPC 译码、解扰与 CRC 校验等标准敏感模块保留在 MATLAB 侧，不通过神经网络复现。

## 1. 支持的模型架构

仓库内置两套 2x2 MIMO PDSCH 接收机架构，共享统一的 8 项前向输入与 4 项输出契约，均采用
**按调制阶数 `Qm ∈ {2, 4, 6, 8, 10}` 稀疏路由**的 `state_inits` / `symbol_heads` / `bit_heads`
（训练时未命中分支梯度保持 `None`，推理时完全跳过未命中分支），并均支持**逐轮共享读出
深监督与推理阶段自由截断迭代深度**：

| 架构标识 (`architecture`) | CLI `--model` 可选值 | 内置预设配置 | 模型类与源码路径 | 默认配置参数量 | 核心骨干与特点 | 默认迭代轮次 | 交互式结构图 |
| :--- | :--- | :--- | :--- | ---: | :--- | :---: | :--- |
| `rb_axial_bilstm_v1`（默认主模型） | `bilstm`、`lstm`、`rb_axial_bilstm_v1` | `config/default_2x2.json` | `AxialRBLSTMReceiver` (`neural_rx_pytorch/lstm_receiver.py`) | 1,505,550 (1.506 M) | 32 对齐三轴 BiLSTM（`64/32/64/96/64`）+ V5 精修局部混合卷积（`use_local_conv=true`，NHWC 零拷贝）：数据隔离导频入口（逐点基线+2 层 `3×3` DSConv 残差）→ 65ch 增强证据 → 纯逐 RE MLP 路由初始化 → `TimeAxisBiLSTM`(`64`) + RB 级 `FrequencyRBBiLSTM`(`96`，并联全分辨率 `1×3` 局部卷积旁路) + 逐 RE `LayerAxisBiLSTM`(`64`，Bi-SIC) → `3×3` DSConv 信道头 + 逐 RE MLP 比特头 + `STHSymbolHead` 符号头（`use_symbol_sth=true`，训练期 STH+残差抗牢窗 / 推理期零开销剥离；设 `use_local_conv=false` 可退回零卷积纯 BiLSTM） | `num_blocks = 3`（可截断至 `1..3` 轮） | [doc/axial_rb_lstm_architecture.html](doc/axial_rb_lstm_architecture.html) |
| `joint_dmrs_cgnn_v1`（向后兼容模型） | `cgnn`、`cnn`、`joint_dmrs_cgnn_v1` | `config/joint_dmrs_cgnn_2x2.json` | `NeuralPDSCHReceiver` (`neural_rx_pytorch/model.py`) | 334,010 (0.334 M) | 深度可分离空洞 2D 卷积 CGNN：`PilotEncoder`（`d=1,2,4`）→ 63ch 增强证据 → `ReceiverIteration`（`d=1,2,4,1,2,4`）+ `STHSymbolHead` 符号头（`use_symbol_sth=true`，训练期 STH+残差抗牢窗 / 推理期零开销剥离） | `num_iterations = 6`（可截断至 `1..6` 轮） | [doc/joint_dmrs_cgnn_architecture.html](doc/joint_dmrs_cgnn_architecture.html) |

### 关键结构特性

- **32 对齐三轴解耦 BiLSTM 与 V5 精修局部混合卷积（`use_local_conv`）**：每个 `AxialRBLSTMBlock` 依次沿时间符号轴（`TimeAxisBiLSTM`，`64`）、频域 RB 轴（`FrequencyRBBiLSTM`，`96`）与 MIMO 空间发送层轴（`LayerAxisBiLSTM`，`64`，`L = 2`，正/逆序门控 Bi-SIC）执行双向 LSTM 扫描。默认预设 `config/default_2x2.json` 将全部 5 类 BiLSTM 隐维统一对齐为 32 的整数倍（`64/32/64/96/64`），从根源规避 cuDNN FP16 Tensor Core RNN 核在非 32 对齐隐维（如 `48`/`80`）下的静默数值损坏，并配合 `train.py` 启动期 `verify_amp_fp32_consistency` 自检与 `force_fp32_lstm` 自动保护回退。开启 `use_local_conv: true`（V5 精修版，原生 `channels_last` NHWC 零拷贝布局）时：导频入口先按 `dmrs_mask` 严格屏蔽非导频数据 RE 的 `rx_features`，再通过“逐 RE 线性基线 + 2 层严格掩码 `3×3` 深度可分离卷积残差”无损补全 Comb-2 局部导频；主干 `FrequencyRBBiLSTM` 并联全分辨率 `(1, 3)` 频域局部卷积残差旁路绕过 RB 打包压缩瓶颈；跨调制共享的 `channel_head` 采用 `3×3` DSConv 平滑信道估计；而 `state_inits`、`symbol_heads` 与 `bit_heads` 全部保持纯逐 RE MLP，杜绝邻域卷积混叠独立随机 QAM 符号。构造器默认 `use_local_conv=False`，保证既有纯 BiLSTM 检查点与零卷积消融实验完全兼容。
- **任意 RB 带宽自适应与零补零污染（`rb_axial_bilstm_v1`）**：采用固定尺度最近导频距离（`Δt/14`、`Δf/12`）、RB 内周期正余弦位置编码（`k mod 12`）、逐 RE `LayerNorm`、卷积前后严格掩码清零、默认关闭 `use_num_rbs_condition` 防止过拟合离散 RB 档位，并结合 `pack_padded_sequence`（同 RB/同符号桶走数学等价的连续 cuDNN 快路径），确保混合 RB 批次的补零区域在前向与反传中严格隔离。
- **均衡符号输出头消融开关（`model.use_symbol_head`，默认 `true`）**：在配置文件中设置 `"use_symbol_head": false`（或在 `train.py` 传入 `--no-use-symbol-head`）即可在无需修改损失权重的前提下关闭 `symbol_heads`（并自动关闭 STH）进行消融实验。关闭后不再构建 5 套调制路由符号头（参数量由 `1,505,550` 降至 `1,483,130`，减少 `22,420`；单独关闭 STH 为 `1,505,545`），前向输出省略 `equalized_symbols` 与 `log_symbol_var`，`ReceiverLoss` 自动跳过符号损失并置零，训练/验证日志与 `summary.json` 省略 `neural_evm` 并记录 `use_symbol_head: false`，`infer.py` 导出 `bit_llr_positive_one`、`refined_channel` 与 `use_symbol_head=0`，`export_constellation.py` 遇到该检查点会直接抛出清晰错误提示。
- **均衡符号头训练期 SNR 自适应限幅 STH + 残差抗牢窗机制（`model.use_symbol_sth`，两套预设均默认 `true`）**：参考 Sotomayor 等人 JLT 2024 论文（*MMSE-Driven Signal Constellation Scatterplot Using Neural Networks-Based Nonlinear Equalizers*），通过 `STHSymbolHead`（`neural_rx_pytorch/sth.py`）封装按 `Qm` 稀疏路由的均衡符号头，在宽动态范围多 SNR（如 `-5..35 dB`）训练下兼顾缓解牢窗畸变与防止高阶 QAM 星座外扩：
  - **训练阶段（`model.train()`）**：仅对符号头 I/Q 两通道（`ch 0..1`）在强制 FP32 精度（AMP 安全防溢出）下施加 3GPP TS 38.211 单位功率方形 $M$-QAM 精确可分离 1D PAM 软阈值与尺度保持凸残差 $r_3 = \alpha r_2 + (1-\alpha)\mathcal{S}_{\mathcal{X}}(r_2; \sigma_{\text{eff}}^2)$（`model.symbol_sth_residual_weight`，默认 `0.5`），`log_symbol_var`（`ch 2`）原样透传。默认预设开启 SNR 自适应与按调制几何上限约束（`model.symbol_sth_snr_adaptive: true`、`model.symbol_sth_max_sigma2_ratio: 1.0`、`model.symbol_sth_noise_scale: 2.0`），按逐样本接收归一化噪声方差 $\tilde{n}_0 = \text{noise\_var}/\text{rms}^2$（对任意接收增益尺度不变）动态计算 $\sigma_{\text{eff}}^2(b) = \operatorname{clamp}(s_{Q_m}\cdot\tilde{n}_0(b),\, 10^{-5},\, \text{ratio}\cdot(d_{\min}/2)^2)$，其中 $s_{Q_m}$ 为每调制可学习缩放因子（跨 `Qm ∈ {2, 4, 6, 8, 10}` 仅新增 **+5 个可学习参数**），上限 $(d_{\min}/2)^2 = \frac{3}{2(2^{Q_m}-1)}$ 既锁定外圈几何偏移上界又在低 SNR 饱和样本上截断梯度，彻底防止低 SNR 样本拉爆高阶 QAM 方差；设为 `symbol_sth_snr_adaptive: false` 可退回全局标量模式（仍可配合 `symbol_sth_max_sigma2_ratio` 封顶）。
  - **验证与推理阶段（`model.eval()`）**：在验证、`best.pt` 选优、`validate.py`、`export_constellation.py` 与 `infer.py` 中自动剥离 STH 层，**零额外计算开销**直接输出均衡前符号 $r_2$。两套模型构造器默认 `use_symbol_sth=False` 且 `symbol_sth_snr_adaptive=False`，完全向后兼容历史检查点。
- **逐轮共享读出深监督与推理深度自由截断（两种模型均支持）**：
  - **训练阶段**（默认 `model.deep_supervision = true`）：在每一轮迭代之后均接入**跨轮共享**的多任务读出头（`symbol_heads`、`bit_heads`、`channel_head`，**零新增参数**，保持检查点权重键兼容），返回顶层末轮输出及逐轮列表 `iteration_outputs`。
  - **全轮损失累加**：`ReceiverLoss` 对每一轮读出分别计算四项掩码损失（比特 BCE + 符号归一化 MSE + 理想信道监督 + 导频一致性）并默认等权累加（`loss.iteration_loss_reduction = "sum"`，亦支持 `"mean"` 与自定义 `loss.iteration_loss_weights`），同时在 `history.csv` 中记录每轮独立损失 `iter_1_loss..iter_T_loss`。
  - **推理/评估截断**：单次训练完成的大模型在 `eval()` 阶段可通过 Python 参数 `num_iterations=k`（`1 <= k <= max_iterations`）或命令行 `--num-iterations k` 自由截断迭代深度；截断后跳过所有后续迭代块，且仅在第 `k` 轮执行一次读出，按算力预算灵活权衡延迟与精度。

查看任一预设模型或自定义配置文件的精确参数量与子模块占比：

```bash
python count_model_params.py --model bilstm --breakdown
python count_model_params.py --model cgnn --breakdown
python count_model_params.py --config config/default_2x2.json --breakdown
```

## 2. 安装

建议使用 Python 3.10 及以上版本（本机已验证 Python 3.13 + PyTorch 2.9 + CUDA 13.0），
并安装与本机 CUDA 对应的 PyTorch：

```bash
cd neural_rx_pytorch
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## 3. MATLAB 数据准备

使用 `matlab/writeNeuralRxH5.m` 导出 HDF5 文件。大数据集可拆分为多个 `.h5` 分片，训练时
传入目录或通配符即可流式读取，无需一次载入全部数据。

| 字段 | MATLAB 逻辑形状 | 用途与约束 |
| :--- | :--- | :--- |
| `rx_grid` | `[N,S,K,2,2]` | 推理/训练必需：两根接收天线频域网格，末维实部/虚部 |
| `dmrs_grid` | `[N,S,K,2,2]` | 推理/训练必需：每层已知发送 DM-RS，非导频 RE 为零 |
| `dmrs_mask` | `[N,S,K,2]` | 推理/训练必需：每层 DM-RS 位置布尔掩码 |
| `data_mask` | `[N,S,K,2]` | 推理/训练必需：PDSCH 数据 RE 为 1，导频/PTRS/补零为 0 |
| `tx_symbols` | `[N,S,K,2,2]` | 训练/评估必需：层映射后的参考发送 QAM 符号 |
| `coded_bits` | `[N,S,K,2,Qmax]` | 训练/评估必需：速率匹配和加扰后的 QAM mapper 输入 bit |
| `ideal_channel` | `[N,S,K,2,2,2]` | 训练必需：理想信道监督真值（绝不作为网络输入） |
| `traditional_eq` | `[N,S,K,2,2]` | 可选：MATLAB 传统接收机均衡符号（仅用于 EVM 基线对比） |
| `channel_est` | `[N,S,K,2,2,2]` | 可选：外部信道估计（仅在缺少 `traditional_eq` 时算诊断 LMMSE） |

每个样本还需提供 `mcs_index`、`qm`、`code_rate`、`num_rbs` 和 `noise_var`；建议同时提供
`snr_db` 以支持按 SNR 分层划分和分场景指标统计。完整约定见 [DATA_FORMAT.md](DATA_FORMAT.md)，
数据采集规划见 [DATA_COLLECTION_GUIDE_zh.md](DATA_COLLECTION_GUIDE_zh.md)。

> **特别注意**：`coded_bits` 不是传输块原始信息比特，必须与对应 `tx_symbols` 的 QAM mapper
> 输入逐 RE 严格对齐。

## 4. 数据审计、训练与续训

训练前建议先审计全部数据，确认状态为 `PASS`（或明确 `WARN` 原因）：

```bash
python inspect_dataset.py --data dataset_h5/*.h5 --output dataset_report.json
```

通过 `--model`（或 `--architecture`）开关在两套模型之间直接切换训练，或通过 `--config` 指定内置预设/自定义配置文件（仓库内置零依赖 JSON5 解析器，预设及自定义配置文件均原生支持 JSON5 规范的 `//`、`/* ... */` 注释与尾随逗号）。未传 `--config` 时，按 `--model` 自动加载对应内置预设（`bilstm`/`lstm`/`rb_axial_bilstm_v1` → `config/default_2x2.json`，默认 `max_rbs_per_batch: 2730`；`cgnn`/`cnn`/`joint_dmrs_cgnn_v1` → `config/joint_dmrs_cgnn_2x2.json`，针对 CGNN 较高的每 RB 激活显存开销默认配置 `max_rbs_per_batch: 1200`；二者均默认开启 `deep_supervision: true`、多轮损失 `sum` 累加、`max_batch_size: 128` 以及 `auto_vram_budget: true`）；同时传入 `--config` 与 `--model` 时，会自动保留公共超参并适配目标架构专有字段。

在 CUDA 设备上开启 `amp: true` 训练时，`train.py` 会在首轮迭代前先执行一次无副作用的 `verify_amp_fp32_consistency` 自检（核验逐 `nn.LSTM` 及端到端 AMP FP16 与 FP32 数值一致性；若在自定义非 32 对齐维度或异常驱动下检测到偏差超限，会自动启用 `force_fp32_lstm=True` 并二次复检）。启用动态 RB 配批时，随后执行单步显存探测（`auto_vram_budget: true`、`vram_budget_fraction: 0.80`），按当前模型实测的 MB/RB 与可用显存自动钳位 `max_rbs_per_batch`（不修改模型权重与优化器状态）；若运行期仍触发 CUDA 显存溢出，`run_epoch` 会自动折半拆分为微批次并通过加权梯度累计完成当前步，同时在后续轮次自动下调采样器 RB 预算。

```bash
# 训练默认三轴 BiLSTM 模型（rb_axial_bilstm_v1）
python train.py --data dataset_h5/*.h5 --model bilstm --output-dir runs/rb_lstm_2x2 --device cuda

# 消融实验：关闭均衡符号输出头训练三轴 BiLSTM 模型
python train.py --data dataset_h5/*.h5 --model bilstm --no-use-symbol-head --output-dir runs/rb_lstm_no_sym --device cuda

# 消融实验：关闭符号头 STH+残差抗牢窗层，或自定义 SNR 自适应上限倍率、缩放初值与残差权重
python train.py --data dataset_h5/*.h5 --model bilstm --no-use-symbol-sth --output-dir runs/rb_lstm_no_sth --device cuda
python train.py --data dataset_h5/*.h5 --model bilstm --symbol-sth-snr-adaptive --symbol-sth-max-sigma2-ratio 1.0 --symbol-sth-noise-scale 2.0 --symbol-sth-residual-weight 0.5 --output-dir runs/rb_lstm_sth_custom --device cuda

# 训练空洞卷积 CGNN 模型（joint_dmrs_cgnn_v1）
python train.py --data dataset_h5/*.h5 --model cgnn --output-dir runs/cgnn_2x2 --device cuda
```

通过命令行灵活覆盖动态 RB 预算、显存自动探测或固定批大小（无需修改 JSON）：

```bash
# 纯自动显存探测模式（--max-rbs-per-batch 0，按当前 GPU 剩余显存自动确定最大安全 RB 预算）
python train.py --data dataset_h5 --model cgnn --output-dir runs/cgnn_2x2 \
  --epochs 50 --max-rbs-per-batch 0 --vram-budget-fraction 0.80 --device cuda

# 按总 RB 预算上限动态配批（默认仍会自动按显存向下钳位，可加 --no-auto-vram-budget 关闭探测）
python train.py --data dataset_h5 --output-dir runs/rb_lstm_2x2 \
  --epochs 50 --max-rbs-per-batch 2730 --max-batch-size 128 \
  --num-workers 12 --prefetch-factor 4 --device cuda

# 按固定 batch_size 运行（未同时传 --max-rbs-per-batch 时自动关闭动态 RB 预算）
python train.py --data dataset_h5 --output-dir runs/rb_lstm_2x2 \
  --epochs 80 --batch-size 16 --num-workers 8 --device cuda
```

训练脚本按 `(MCS, Qm, RB, SNR)` 分层生成固定的 80%/10%/10% 划分（若 `snr_db` 为连续随机
值则自动退回 `(MCS, Qm, RB)` 分层），并绑定数据集指纹。训练期验证阶段同步启用全轮读出，
使 `train_loss` 与 `validation_loss` 处于同一累加尺度，确保选出的 `best.pt` 兼顾各截断深度。
主要输出文件：

- `best.pt`：验证集累加损失最优检查点；
- `last.pt`：最近一轮完整训练状态；
- `loss.png` 与 `history.csv`：训练/验证曲线及逐轮损失（`train_iter_1_loss..`、`validation_iter_1_loss..`）、BER、EVM 以及启用 STH 时每轮各调制阶数学习到的缩放因子（`sth_noise_scale_qm2..qm10`，SNR 自适应模式）或全局方差（`sth_sigma2_qm2..qm10`，全局模式）记录；
- `splits.npz` 与 `split_report.json`：带数据集指纹的固定划分及各场景样本统计；
- `config.json`：本次训练配置副本。

断点续训命令（续训与评估时切勿增删或重排数据分片；省去 `--config` 时会自动读取检查点内保存的原训练配置，若显式指定与检查点冲突的 `--model` 会立即报错拦截）：

```bash
python train.py --data dataset_h5 --output-dir runs/rb_lstm_2x2 \
  --resume runs/rb_lstm_2x2/last.pt --device cuda
```

## 5. 验证与测试（支持模型选择与自由截断迭代深度）

全深度评估验证集 / 测试集。可通过 `--model`（`bilstm` 或 `cgnn`）显式指定并校验待评估的模型架构；未传 `--config` 时会自动读取 `--checkpoint` 中保存的完整训练配置：

```bash
# 评估三轴纯 BiLSTM 检查点
python validate.py --data dataset_h5 \
  --model bilstm \
  --checkpoint runs/rb_lstm_2x2/best.pt \
  --splits runs/rb_lstm_2x2/splits.npz \
  --split validation --output-dir results/validation_bilstm

# 评估空洞卷积 CGNN 检查点
python validate.py --data dataset_h5 \
  --model cgnn \
  --checkpoint runs/cgnn_2x2/best.pt \
  --splits runs/cgnn_2x2/splits.npz \
  --split test --output-dir results/test_cgnn

# 可选：通过命令行临时覆盖各调制方式绘制星座图的目标 SNR（单位：dB）
# （默认直接读取 validate.py 顶部的 CONSTELLATION_SNR_BY_QM 配置，各调制均固定为 20 dB）
python validate.py --data dataset_h5 \
  --checkpoint runs/rb_lstm_2x2/best.pt \
  --splits runs/rb_lstm_2x2/splits.npz \
  --split test --output-dir results/test_bilstm \
  --constellation-snr QPSK=15 16QAM=20 64QAM=20 256QAM=25 1024QAM=30
```

使用**同一个已训练检查点**自由截断迭代深度（例如对 3 块 `rb_axial_bilstm_v1` 截断至 1 轮
或 2 轮，或对 6 轮 `joint_dmrs_cgnn_v1` 截断至 `1..6` 任意轮次）：

```bash
python validate.py --data dataset_h5 \
  --checkpoint runs/rb_lstm_2x2/best.pt \
  --splits runs/rb_lstm_2x2/splits.npz \
  --config runs/rb_lstm_2x2/config.json \
  --split test --num-iterations 1 --output-dir results/test_iter1
```

输出 `summary.json`（含 `architecture`、`use_symbol_head`、`use_symbol_sth`、`symbol_sth_snr_adaptive`、`symbol_sth_max_sigma2_ratio`、`num_iterations`、`max_iterations`、全局损失、
coded BER、精确误码数/总比特数、零误码 95% 置信上界、神经/传统 EVM 及星座图摘要 `constellations`）和按
`(mcs_index, qm, num_rbs, snr_db)` 分组的 `metrics_by_scenario.csv`。同时，`validate.py` 会在 `--output-dir` 中自动输出按调制方式区分的固定 SNR 星座对比图（`constellation_qm02_QPSK_snr20dB.png` .. `constellation_qm10_1024QAM_snr20dB.png`，展示参考发送符号、神经接收机均衡输出与传统均衡器输出及全量 EVM）和多调制总览图（`constellation_overview.png`）。各调制方式的目标 SNR 默认固定为 `20 dB`，可直接修改 `validate.py` 顶部的 `CONSTELLATION_SNR_BY_QM` 字典进行配置，也可在命令行通过 `--constellation-snr` 临时覆盖、`--constellation-max-points` 调整绘图抽样上限或 `--no-constellation` 关闭绘图；当检查点关闭均衡符号头（`use_symbol_head=False`）或评估划分缺少目标 SNR 样本时会自动优雅跳过。

> 这里的 BER 是 LDPC 译码前的 coded BER；正式链路性能结论应将网络输出 LLR 接回 MATLAB
> PDSCH 解扰、速率恢复、LDPC 译码与 CRC 流程，统计各 MCS/RB/SNR 与各截断深度下的 BLER。

## 6. 导出 EVM 与星座点

`export_constellation.py` 同样支持 `--model`（`bilstm`/`cgnn`）开关，并在省去 `--config` 时自动加载检查点内嵌配置：

```bash
# 全深度导出（BiLSTM）
python export_constellation.py --data dataset_h5 \
  --model bilstm \
  --checkpoint runs/rb_lstm_2x2/best.pt \
  --splits runs/rb_lstm_2x2/splits.npz \
  --split test --output results/constellation.mat

# 截断迭代深度导出（示例：对 CGNN 仅运行前 2 轮）
python export_constellation.py --data dataset_h5 \
  --model cgnn \
  --checkpoint runs/cgnn_2x2/best.pt \
  --splits runs/cgnn_2x2/splits.npz \
  --split test --num-iterations 2 --output results/constellation_iter2.mat
```

输出 `.mat` 和 `.npz`，包含 `reference`、`neural`、`traditional` 三组复数星座点及两种 EVM。

## 7. 推理与 MATLAB 调用

命令行直接执行推理（支持 `--model` 指定/校验模型架构、省去 `--config` 时自动读取检查点内嵌配置，以及 `--num-iterations` 自由指定截断深度）：

```bash
python infer.py --input capture_infer.h5 \
  --model bilstm \
  --checkpoint runs/rb_lstm_2x2/best.pt \
  --output results/infer_out.mat --device cuda --num-iterations 2
```

在 Python 中直接按需截断推理深度：

```python
model.eval()
with torch.no_grad():
    # 自由截断至前 k 轮迭代（1 <= k <= model.max_iterations），跳过后续迭代块
    outputs = model(
        rx_grid, dmrs_grid, dmrs_mask, noise_var,
        data_mask, qm, code_rate, num_rbs,
        num_iterations=2,
    )
```

MATLAB 端可运行 [matlab/exampleCallNeuralRx.m](matlab/exampleCallNeuralRx.m)，将接收频域网格、
已知 DM-RS 和调度信息写入临时 HDF5 后调用 `infer.py`，并读回：

- `equalized_symbols`：神经接收机均衡星座；
- `refined_channel`：网络内部推断的有效信道；
- `bit_llr_positive_one`：软比特 LLR，**正值表示 bit 1**（若 MATLAB 下游 LDPC 译码器约定正值表示 bit 0，请在 MATLAB 侧取负）；
- `log_symbol_variance`：符号对数方差；
- `data_mask`、`dmrs_mask`、`mcs_index`、`qm`、`num_rbs` 与 `num_iterations`。

文件桥接适合接口联调与离线验证；完成数值对齐后，实时高吞吐链路建议改为常驻 Python 服务
或导出部署模型，避免逐 slot 重复启动 Python 进程。

## 8. 冒烟测试

在不依赖 MATLAB 或实测 RF 数据的情况下运行端到端单元测试（覆盖两套模型、变长 RB 补零
隔离、稀疏调制路由、逐轮深监督损失累加与推理截断）：

```bash
python -m unittest discover -s tests -v
```
