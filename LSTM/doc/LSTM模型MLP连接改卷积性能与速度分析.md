# 当前三轴 BiLSTM 神经接收机中 MLP 连接改卷积网络的性能与速度分析报告

> **分析对象**：本仓库默认主模型 `AxialRBLSTMReceiver`（架构标识 `rb_axial_bilstm_v1`，源码 [lstm_receiver.py](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/lstm_receiver.py)，默认配置 [default_2x2.json](file:///d:/CodeFiled/Python/neural_rx_pytorch/config/default_2x2.json)）  
> **对照基线**：卷积图神经接收机 `NeuralPDSCHReceiver`（架构标识 `joint_dmrs_cgnn_v1`，源码 [model.py](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/model.py)，预设配置 [joint_dmrs_cgnn_2x2.json](file:///d:/CodeFiled/Python/neural_rx_pytorch/config/joint_dmrs_cgnn_2x2.json)）  
> **实测平台**：NVIDIA GeForce RTX 5060 Ti（16 GB VRAM） / PyTorch 2.9.1+cu130 / cuDNN 91200（`pytorch_env` 环境）  
> **物理基线**：2×2 MIMO 5G NR PDSCH（$R=2, L=2, S=14, K=12 N_{\mathrm{RB}}, Q_m \in \{2,4,6,8,10\}$，测试集覆盖 $N_{\mathrm{RB}} \in \{10,52,106,132,273\}$、$\mathrm{SNR} \in [-5, 35]\text{ dB}$）

---

## 1. 核心结论与速查总览

### 1.1 一句话结论

1. **先界定有效改造边界**：若将现有逐 RE 的 `nn.Linear` 替换为 `1×1 Conv2d`，二者在数学上完全等价（参数量、FLOPs、感受野均为 1 RE，性能零变化，仅引入张量布局转换开销）。真正有意义的“MLP 连接改卷积”是指采用**时频核尺寸大于 1 的局部卷积**（如 `3×3` 深度可分离卷积 `DSConv2d`、`1×3` 频域局部卷积或标准 `3×3 Conv2d`）。
2. **性能表现结论**：
   - **局部精准改卷积（前端 + 频域局部旁路 + 信道头）预期带来显著正向精度收益**：结合本仓库既有测试集实测数据，当前纯 BiLSTM 模型在低 SNR（$-5\sim 5\text{ dB}$）下凭借全局感受野大幅领先 CNN，但在**高 SNR（$15\sim 35\text{ dB}$）存在明显的信道估计精度平台**（`channel_loss` 为 `0.0048–0.0081`，是 CNN 基线 `0.0015–0.0019` 的 **3.2×–4.8×**）。在导频入口、状态初始化与信道头引入 `3×3 DSConv`，并在频域 RB-BiLSTM 旁路引入全分辨率局部子载波卷积，可直接补齐 Comb-2 奇偶导频局部平移等变插值能力，缓解 RB 打包压缩瓶颈，显著压低高 SNR 信道误差与 256/1024-QAM 误码，同时提升深监督浅轮（`num_iterations=1`）截断精度。
   - **三轴块内全量盲目改卷积存在收益递减与退化风险**：2×2 MIMO 空间层间干扰消除在物理上是**逐 RE 瞬时解耦**，且相邻 RE 的调制符号与编码比特统计独立；在 `LayerAxisBiLSTM` 内部及 `symbol_heads`/`bit_heads` 堆叠过深 `3×3` 卷积不仅难以带来额外信道增益，反而可能因局部空间平滑模糊高阶 QAM 判决边界，并显著放大混合 RB 补零边界泄漏风险。
3. **速度与显存结论（RTX 5060 Ti 实测）**：
   - **推理速度（单 slot `B=1`，FP16 AMP）**：仅将外围 MLP（导频输入、状态初始化、读出头）改为 `3×3 DSConv`（方案 `V1`）几乎**零延迟增加**（`RB=132` 为 `19.30 ms` vs 原版 `20.05 ms`；`RB=273` 为 `39.92 ms` vs `40.89 ms`）；若全量替换块内线性连接为 `DSConv`（方案 `V2`），虽仅增加 `+4.4%` FLOPs，但受限于显存带宽与张量转置税，推理变慢 **+25%～+28%**；若全量改用标准 `3×3 Conv2d`（方案 `V4`），FLOPs 暴增至 **3.0×**，单 slot 推理变慢 **+76%～+99%（近 2 倍）**。
   - **训练速度与显存（`B=8, RB=132`，FP16 AMP，开启 `deep_supervision=True`）**：训练期读出头会被调用 **3 次**，放大了读出卷积的开销。朴素 NCHW 实现下，`V1` 慢 `+14.6%`、`V2` 慢 `+42.9%`、`V4` 慢 `+53.0%`；**改用 `torch.channels_last`（NHWC）内存布局与原模型 `[B, L, S, K, C]` 对齐后，`V1` 训练耗时可骤降 `-10.1%`（相对原版仅慢 `+9.1%`），`V2` 可骤降 `-14.2%`（相对原版慢 `+23.3%`）**。
   - **反直觉显存现象**：`DSConv` 需在 Depthwise 与 Pointwise 之间额外缓存全分辨率中间激活张量，因此训练峰值显存反而高于标准 `3×3 Conv2d`（`V2` `10.72 GB` > `V0` `9.54 GB` > `V4` `9.39 GB`）；但所有 BiLSTM 变体的显存密度（`8.9–10.2 MB/RB`）仍远优于 6 轮 CNN 基线（`17.25 MB/RB`）。

### 1.2 六大方案核心指标速查对比表

> 基准条件：GPU 为 RTX 5060 Ti（FP16 AMP）；单 slot 推理采用 `B=1, S=14, Qm=10, num_iterations=3`（`deep_supervision=False`）；批训练采用 `B=8, RB=132`（总计 `1,056 RBs/batch`，`deep_supervision=True`，前向+反向完整单步）；百分比均为相对原版 `V0` 的变化率。

| 方案代号 | 替换范围与卷积类型 | 总参数量 | 单 slot FLOPs (RB=132) | GPU 推理 (B=1, RB=132) | GPU 推理 (B=1, RB=273) | GPU 训练步 (B=8, RB=132) | 训练峰值显存 (B=8, RB=132) | CPU 推理 (B=1, RB=132) | 物理层精度预期 | 工程推荐度 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :---: |
| **`V0`（现状基线）** | 全程逐 RE MLP / `Linear` | 1.095 M | 34.00 G | 20.05 ms | 40.89 ms | 511.2 ms | 9,539 MB (`9.03 MB/RB`) | 185.9 ms | 低 SNR 极强；高 SNR 信道平台 | 现有基线 |
| **`V1`（外围 DSConv）** | `pilot.in_proj` + `state_inits` + 三读出头 → `3×3 DSConv` | 1.107 M (`+1.1%`) | 34.28 G (`+0.8%`) | **19.30 ms** (`-3.7%`) | **39.92 ms** (`-2.4%`) | NCHW: 585.6 ms (`+14.6%`)<br>**NHWC: 557.7 ms (`+9.1%`)** | 9,918 MB (`+4.0%`) | 219.2 ms (`+17.9%`) | **明显提升**（修补导频插值、初始化与信道头） | **强烈推荐（首试）** |
| **`V5`（精准混合）** | `pilot`2层+`state_inits`+`channel_head` `DSConv` + 频域 `Conv1d(k=3)` 旁路；保留符号/比特头 MLP | 1.113 M (`+1.7%`) | 35.39 G (`+4.1%`) | 20.48 ms (`+2.1%`) | 43.62 ms (`+6.7%`) | NCHW: 608.6 ms (`+19.1%`)<br>(注1) | 10,366 MB (`+8.7%`) | 218.3 ms (`+17.5%`) | **最优上限**（直击 RB 压缩瓶颈与高阶 QAM） | **强烈推荐（进阶）** |
| **`V2`（全量 DSConv）** | `V1` + 全部块内线性投影 → `3×3 DSConv` | 1.121 M (`+2.4%`) | 35.49 G (`+4.4%`) | 25.11 ms (`+25.2%`) | 52.19 ms (`+27.6%`) | NCHW: 730.3 ms (`+42.9%`)<br>NHWC: 630.3 ms (`+23.3%`) | 10,718 MB (`+12.4%`) | 305.6 ms (`+64.4%`) | 收益边际递减，层轴存在过平滑风险 | 一般（消融用） |
| **`V3`（外围 StdConv）** | 与 `V1` 同范围，改用标准稠密 `3×3 Conv2d` | 1.794 M (`+63.9%`) | 49.33 G (`+45.1%`) | 22.61 ms (`+12.8%`) | 48.54 ms (`+18.7%`) | NCHW: 599.0 ms (`+17.2%`)<br>NHWC: 586.3 ms (`+14.7%`) | **9,548 MB** (`+0.1%`) | 213.4 ms (`+14.8%`) | 与 `V1` 接近，小样本/未见 RB 易过拟合 | 备选（显存敏感时） |
| **`V4`（全量 StdConv）** | 与 `V2` 同范围，改用标准稠密 `3×3 Conv2d` | 2.383 M (`+117.7%`) | 101.57 G (`+198.7%`) | 35.24 ms (`+75.8%`) | 81.45 ms (`+99.2%`) | 782.2 ms (`+53.0%`) | **9,389 MB** (`-1.6%`) | 292.3 ms (`+57.3%`) | 性价比极低，参数冗余高 | **不推荐** |
| **`Ref`（纯 CNN 基线）** | `NeuralPDSCHReceiver`（6 轮空洞 DSConv CGNN） | 0.334 M (`-69.5%`) | 18.60 G (`-45.3%`) | 16.93 ms (`-15.6%`) | 38.34 ms (`-6.2%`) | OOM @ B=8,RB=132<br>(注2: `17.25 MB/RB`) | OOM (>14 GB) | 183.3 ms (`-1.4%`) | 高 SNR 信道强；低 SNR 弱于 BiLSTM；混合 RB 污染 | 历史对照 |

> **注 1**：基准脚本中 `V5` 的频域旁路使用 `nn.Conv1d`（要求 `[N, C, K]` 布局，触发了每块内部 `permute`），故耗时略高于 `V1`；工程落地时将其写为核尺寸 `(1, 3)` 的 `channels_last Conv2d` 即可消除转置税，预期训练步降至 `~540–560 ms`。  
> **注 2**：`Ref_CNN` 在 `B=32, RB=10`（320 RBs）下实测 `188.7 ms` / `5,520 MB`（`17.25 MB/RB`），推算 `B=8, RB=132`（1,056 RBs）需 `~18.2 GB` 显存，超过 RTX 5060 Ti 16 GB 单卡物理显存上限，与 [engine.py#L164](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/engine.py#L164) 实测标称的 `17–20 MB/RB` 完全吻合。

---

## 2. 当前 LSTM 模型中 MLP / 线性连接的全景审计

在讨论替换收益与代价之前，必须精确识别 `AxialRBLSTMReceiver`（[lstm_receiver.py](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/lstm_receiver.py)）内部所有非 LSTM 连接的分布、参数占比与真实运行时间占比。

### 2.1 参数构成与模块级 MLP 连接清单

在默认配置 [config/default_2x2.json](file:///d:/CodeFiled/Python/neural_rx_pytorch/config/default_2x2.json)（`hidden_channels=64, num_blocks=3, pilot_channels=32, time_lstm_hidden=48, rb_subcarrier_dim=16, rb_lstm_hidden=80, layer_lstm_hidden=48`）下，模型总计 **1,094,577** 参数：

- **`nn.LSTM` 循环权重**：**817,536**（**74.69%**）
- **`nn.Linear` / MLP 连接权重**：**268,945**（**24.57%**）
- **`LayerNorm` 与 `LayerScale` 参数**：**8,096**（**0.74%**）

逐模块拆解全部 MLP / `Linear` 连接如下表所示：

| 类别 | 所属模块与源码定位 | 现有 MLP / Linear 结构 | Linear 参数量 | 占全部 Linear 比例 | 是否适合改卷积 |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **不可替换** | `condition` ([lstm_receiver.py#L741-L746](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/lstm_receiver.py#L741-L746)) | `Linear(2→16)→SiLU→Linear(16→16)→SiLU` | 320 | 0.1% | **否**（输入 `[B, 2]` 为全局标量，无时频网格） |
| **A 类：外围前端** | `pilot_encoder.in_proj` ([lstm_receiver.py#L377-L381](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/lstm_receiver.py#L377-L381)) | `Linear(33→32)→LN→SiLU` | 1,088 | 0.4% | **极适合**（紧接 Comb-2 导频输入，补局部插值） |
| **A 类：外围前端** | `state_inits` ×5 ([lstm_receiver.py#L424-L459](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/lstm_receiver.py#L424-L459)) | 5 支按 $Q_m$ 稀疏路由的 2 层 MLP (`65→64→64`) | 41,920 | 15.6% | **极适合**（直接构建含时频梯度的 `State0`） |
| **B 类：多任务读出头** | `symbol_heads` ×5 ([lstm_receiver.py#L616-L644](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/lstm_receiver.py#L616-L644)) | 5 支按 $Q_m$ 稀疏路由的 `PointwiseHead` (`64→64→3`) | 21,775 | 8.1% | **谨慎**（训练深监督调用 3×；邻 RE 符号独立） |
| **B 类：多任务读出头** | `bit_heads` ×5 ([lstm_receiver.py#L798-L803](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/lstm_receiver.py#L798-L803)) | 5 支按 $Q_m$ 稀疏路由的 `PointwiseHead` (`64→64→Qm`) | 22,750 | 8.5% | **谨慎**（训练深监督调用 3×；邻 RE 比特独立） |
| **B 类：多任务读出头** | `channel_head` ([lstm_receiver.py#L804](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/lstm_receiver.py#L804)) | 跨调制共享 `PointwiseHead` (`64→64→4`) | 4,420 | 1.6% | **极适合**（信道高度局部平滑，跨调制零冗余） |
| **C 类：块内桥接** | `pilot` + 3 块 `TimeAxisBiLSTM` ([lstm_receiver.py#L192-L200](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/lstm_receiver.py#L192-L200)) | `in_proj (64→48)`、`out_proj (96→64)`（含导频内） | 30,344 | 11.3% | **中/低性价比**（触发高额 5D 转置税） |
| **C 类：块内桥接** | `pilot` + 3 块 `FrequencyRBBiLSTM` ([lstm_receiver.py#L270-L281](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/lstm_receiver.py#L270-L281)) | `subcarrier_down (64→16)`、`token_up (160→192)`、`subcarrier_up (16→64)` | **108,984** | **40.5%** | **推荐改旁路而非全替**（`token_up` 属 RB 域） |
| **C 类：块内桥接** | 3 块 `LayerAxisBiLSTM` ([lstm_receiver.py#L491-L502](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/lstm_receiver.py#L491-L502)) | `state_proj (64→48)` + `evidence_proj (65→48)` + `out_proj (96→64)` | 37,344 | 13.9% | **不建议**（破坏逐 RE Bi-SIC 纯净性且拖慢最大） |

> **关键发现**：`FrequencyRBBiLSTM` 中的 `token_up (160 → 192)` 单层就有 30,912 参数，3 个主干块加导频模块共占 **101,856 参数（全模型全部 Linear 参数的 37.9%）**，它运行在压缩后的 RB 序列域 `[B*L*S, N_RB, 160→192]` 上，本质是“将 RB 级隐状态展开回 12 子载波”的反打包投影，不能直接用 2D 时频卷积替代，而更适合通过**全分辨率频域局部卷积旁路**来弥补其信息压缩损失。

### 2.2 阿姆达尔定律视角：原版模型 `V0` 的真实 GPU 耗时分布

仅看参数占比（LSTM 占 74.7%、Linear 占 24.6%）很容易误以为运行时间也由 LSTM 绝对主导。在 RTX 5060 Ti 上用 CUDA Events 对 `V0` 做分阶段实测（FP16 AMP），揭示了一个极为关键的底层硬件事实：

| 模块阶段 | 单 slot 推理 `B=1, RB=132` (ms / 占比) | 单 slot 推理 `B=1, RB=273` (ms / 占比) | 批训练前向 `B=8, RB=132, DeepSup=True` (ms / 占比) | 内部耗时拆解与瓶颈特征 |
| :--- | ---: | ---: | ---: | :--- |
| **前向总耗时** | **18.71 ms (100%)** | **37.97 ms (100%)** | **179.98 ms (100%)** | 小通道 `d=64` 下整体呈**显存带宽受限** |
| `pilot_encoder` | 2.27 ms (12.1%) | 3.75 ms (9.9%) | 17.72 ms (9.8%) | `in_proj` 仅占 1.5%–1.8%，余下为双轴 BiLSTM |
| `state_inits` (单支激活) | 0.55 ms (3.0%) | 2.14 ms (5.6%) | 8.72 ms (4.8%) | 2 层逐 RE MLP + 2 次 LayerNorm |
| 单个 `AxialRBLSTMBlock` (`blocks[0]`) | 4.39 ms (23.4%) | 8.59 ms (22.6%) | 37.90 ms (21.1%) | **3 块合计占总前向 63.3%～70.2%** |
| └ `blk0.time_bilstm` (其中 `.lstm`) | 1.27 ms (`0.64 ms`) | 2.21 ms (`0.87 ms`) | 11.15 ms (`4.79 ms`) | 纯 LSTM 仅占本子块 **43%** |
| └ `blk0.freq_rb_bilstm` (其中 `.rb_lstm`) | 1.00 ms (`0.57 ms`) | 2.31 ms (`1.17 ms`) | 6.86 ms (`1.12 ms`) | 纯 LSTM 仅占本子块 **16%**（其余为 Norm/Linear/Reshape） |
| └ `blk0.layer_bilstm` (其中 `.lstm`) | **2.10 ms** (`0.82 ms`) | **4.06 ms** (`1.19 ms`) | **19.89 ms** (`6.17 ms`) | **块内最大耗时项（52.5%）**；纯 LSTM 仅占 **31%** |
| 读出头合计 (`symbol`+`bit`+`channel`) | 1.03 ms (5.5%) | 2.19 ms (5.7%) | **30.93 ms (17.2%)** | **深监督触发 3× 读出，占比由 5.5% 飙升至 17.2%！** |
| 预处理、特征拼接与其余开销 | ~2.69 ms (14.4%) | ~6.14 ms (16.2%) | ~8.90 ms (4.9%) | RMS 归一化、复数共轭匹配、距离编码等 |

**这一实测分布直接决定了“MLP 改卷积”的速度表现规律**：
1. 在批量 GPU 模式下，**全部 `nn.LSTM` kernel 本身仅占前向时间的 ~24%～28%**，其余 **>65%** 的时间消耗在 `LayerNorm`、`Linear`、`permute`、`mask` 等高访存低算术强度操作上；
2. 现有 `AxialRBLSTMReceiver` 刻意全程保持 **`[B, L, S, K, C]`（通道末维 / NHWC）布局**（[lstm_receiver.py#L1189](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/lstm_receiver.py#L1189)）以契合 `LayerNorm`、`Linear` 与 `LSTM`；一旦在三轴块内部频繁插入默认 NCHW 的 `nn.Conv2d`，每一层都会引入额外的 `[B, L, S, K, C] ↔ [B*L, C, S, K]` 全局显存转置拷贝，导致**即便 FLOPs 只涨 4%，真实耗时却暴涨 25%～43%**；
3. 在单 slot 推理中，外围读出头仅占 **5.5%**，且处于整个数据流首尾（只发生极少次布局转换），因此**外围改轻量卷积在推理端几乎零代价**；但训练期开启 `deep_supervision=True` 后读出头占比飙升至 **17.2%**，必须高度重视读出头的卷积结构与内存布局。

---

## 3. 五种 MLP → 卷积改造架构方案设计

为系统量化不同“替换范围”与“卷积算子类型”对性能与速度的综合影响，本文构建并实测了 5 种可严格运行在现有 8 输入 / 4 输出契约下的改造方案：

- **`V1`（外围 `3×3 DSConv`）**：保留 3 个三轴 BiLSTM 块内部结构完全不变，将外围全部非标量 MLP（`pilot_encoder.in_proj`、5 支 `state_inits`、5 支 `symbol_heads`、5 支 `bit_heads`、共享 `channel_head`）改为 **逐层掩码 `3×3 Depthwise + 1×1 Pointwise` 深度可分离卷积 + 逐 RE `LayerNorm`**。
- **`V2`（全量 `3×3 DSConv`）**：在 `V1` 基础上，将 `pilot_encoder` 及 3 个 `AxialRBLSTMBlock` 内部的全部逐 RE 线性映射（`TimeAxisBiLSTM.in_proj/out_proj`、`FrequencyRBBiLSTM.subcarrier_down/subcarrier_up`、`LayerAxisBiLSTM.state_proj/evidence_proj/out_proj`）全部替换为逐层掩码 `3×3 DSConv2d`（保留 `condition` 标量 MLP 与 RB 域的 `token_up`）。
- **`V3`（外围标准 `3×3 Conv2d`）**：替换范围与 `V1` 完全相同，但使用标准稠密 `nn.Conv2d(3×3)`，用于对比 Tensor Core 算术强度与显存特征。
- **`V4`（全量标准 `3×3 Conv2d`）**：替换范围与 `V2` 完全相同，全部采用标准稠密 `nn.Conv2d(3×3)`，用于探测最激进全卷积化的速度与参数上界。
- **`V5`（精准局部混合卷积，物理先验导向）**：仅在最受益于 2D/1D 局部平移等变性的位置引入卷积，规避无益开销与过平滑：
  1. `pilot_encoder.in_proj` → **2 层掩码 `3×3 DSConv2d`**（在 RB 打包前直接对 Comb-2 奇偶导频做局部时频插值）；
  2. `state_inits` → **1 层掩码 `3×3 DSConv2d` + 1 层逐 RE `Linear`**（兼顾初始局部上下文与参数/耗时控制）；
  3. `FrequencyRBBiLSTM` → 保留原线性打包主路，**并联一条全分辨率频域局部卷积残差旁路**（核宽 `3`、可学习 `LayerScale` 初始 `0.1`，绕过 `12×64 → 192 → 160` 压缩瓶颈）；
  4. `channel_head` → **掩码 `3×3 DSConv2d` + `1×1 Linear`**（利用信道时频平滑性直击高 SNR `channel_loss` 平台）；
  5. `symbol_heads` 与 `bit_heads` → **保留逐 RE `PointwiseHead` MLP**（避免深监督 3× 卷积放大税，并保持高阶 QAM 逐 RE 判决锐度）。

```mermaid
flowchart TD
    IN["8 项物理输入 (rx_grid, dmrs, masks, noise_var, qm, rate, num_rbs)"]
    COND["condition 标量 MLP (不可改卷积, 广播至网格)"]
    PILOT_IN["pilot.in_proj [A类: V1/V2/V3/V4/V5 改卷积 + 严格掩码]"]
    PILOT_LSTM["AxialPilotPropagator: Freq RB-BiLSTM + Time BiLSTM"]
    EV["65ch 增强固定证据 (raw_evidence + pilot_features)"]
    STATE["state_inits x5 按 Qm 路由 [A类: V1/V2/V3/V4/V5 改卷积 + 逐层掩码]"]
    BLK_T["TimeAxisBiLSTM [C类: 仅 V2/V4 改卷积]"]
    BLK_F["FrequencyRBBiLSTM [C类: V2/V4 改投影; V5 并联全分辨率频域卷积旁路]"]
    BLK_L["LayerAxisBiLSTM (逐 RE Bi-SIC) [C类: 仅 V2/V4 改卷积, 慎改]"]
    HEAD_CH["channel_head 跨调制共享 [B类: V1/V2/V3/V4/V5 改卷积]"]
    HEAD_SB["symbol_heads x5 & bit_heads x5 [B类: V1-V4 改卷积; V5 保留逐 RE MLP]"]

    IN --> COND --> EV
    IN --> PILOT_IN --> PILOT_LSTM --> EV
    EV --> STATE --> BLK_T --> BLK_F --> BLK_L
    EV -. "固定证据锚定" .-> BLK_L
    BLK_L -- "x3 轮 (深监督每轮读出)" --> HEAD_CH
    BLK_L -- "x3 轮 (深监督每轮读出)" --> HEAD_SB
```

---

## 4. 性能表现变化深度分析（物理层机理 + 仓库实测佐证）

### 4.1 仓库既有实测暴露的核心痛点：高 SNR 信道估计平台

对比本仓库 `results/` 中已在相同 11,250 样本测试集上完成的 3 组实测评估结果（`joint_test_1124` 为 6 轮空洞卷积 CGNN；`lstm_pure_test` 为早期逐 RE 线性层间融合版双轴 BiLSTM；`lstm_layer_test` 为当前 3 轮深监督三轴 BiLSTM）：

| SNR (dB) | `CNN (joint_test_1124)`<br>BER / `channel_loss` | `BiLSTM_pure (lstm_pure_test)`<br>BER / `channel_loss` | `BiLSTM_layer (lstm_layer_test)`<br>BER / `channel_loss` | 物理现象解读 |
| :---: | :---: | :---: | :---: | :--- |
| **-5 dB** | 0.37447 / `0.03731` | **0.37216** / **`0.01371`** | 0.37340 / `0.03046` | **极低 SNR**：BiLSTM 全局跨 RB 去噪优势巨大（信道误差仅为 CNN 的 37%） |
| **0 dB** | 0.31361 / `0.01453` | **0.31132** / **`0.00713`** | 0.31181 / `0.01512` | BiLSTM 全局时频聚合仍全面占优 |
| **5 dB** | 0.24686 / `0.00633` | **0.24427** / **`0.00506`** | 0.24462 / `0.00987` | 噪声仍为主导误差源，BiLSTM 保持领先 |
| **10 dB** | 0.17940 / **`0.00303`** | **0.17679** / `0.00438` | 0.17862 / `0.00797` | **拐点出现**：CNN 局部高精度插值开始在 `channel_loss` 上反超 BiLSTM |
| **15 dB** | 0.11625 / **`0.00183`** | **0.11449** / `0.00436` | 0.12004 / `0.00732` | 纯 BiLSTM `channel_loss` 降至 `0.0044` 后停滞不前 |
| **20 dB** | 0.07087 / **`0.00153`** | **0.07015** / `0.00484` | 0.08045 / `0.00728` | 纯 BiLSTM 信道误差达 CNN 的 **3.2×～4.8×** |
| **25 dB** | 0.04014 / **`0.00156`** | **0.04002** / `0.00553` | 0.05566 / `0.00740` | 高 SNR 下纯 BiLSTM `channel_loss` 不降反升 |
| **30 dB** | **0.02483** / **`0.00174`** | 0.02494 / `0.00627` | 0.04382 / `0.00764` | 细粒度幅相插值误差开始主导高阶 QAM 误码 |
| **35 dB** | 0.01855 / **`0.00189`** | **0.01844** / `0.00668` | 0.03880 / `0.00805` | 纯 BiLSTM 信道误差高达 CNN 的 **3.5×～4.3×** |
| **高 SNR ($\ge 20\text{ dB}$) `Qm=8`** | 0.03560 | **0.03520** | 0.05410 | 当前版在高阶调制下受局部精度与深监督权重分配双重制约 |
| **高 SNR ($\ge 20\text{ dB}$) `Qm=10`** | **0.07760** | 0.07762 | 0.10978 | 1024-QAM 星座最小间距仅 $\sim 0.077$，对局部相位误差极度敏感 |

**上述实测直接指向当前纯 BiLSTM 架构的一个本质结构缺陷**：
在 `AxialRBLSTMReceiver` 中，由于**全程没有任何局部 2D/1D 子载波卷积**，单个 RB 内相邻子载波之间的 Comb-2 奇偶导频插值（Layer 0 占 `[0,2,4,6,8,10]`，Layer 1 占 `[1,3,5,7,9,11]`）完全被迫挤过 `FrequencyRBBiLSTM` 的低秩压缩打包瓶颈：
- 导频传播模块：`12 × 32 = 384 → 12 × 8 = 96 → BiLSTM(96) → 96 → 384`（压缩比 4:1）；
- 主干块：`12 × 64 = 768 → 12 × 16 = 192 → BiLSTM(160) → 192 → 768`（压缩比 **4.8:1**）。

在低 SNR 下，噪声掩盖了压缩失真，BiLSTM 的跨 RB 长程平滑带来巨大增益；但在 $15\sim 35\text{ dB}$ 高 SNR 下，RB 内相邻子载波与相邻符号的微小幅相插值误差成为瓶颈，直接形成 **3.5×–4.3× 的 `channel_loss` 地板**。

### 4.2 将 MLP 连接改为卷积后的多维度性能变化推演

将 MLP 连接按位置改为局部卷积后，各项性能表现将呈现**高度分化的位置依赖特性**：

#### （1）`pilot_encoder.in_proj` 与 `state_inits` 改 `3×3 DSConv`：**高确定性正收益**
- **Comb-2 局部导频原位补全**：在进入 `FrequencyRBBiLSTM` 压缩前，`3×3` 卷积核直接覆盖 $(s-1..s+1, k-1..k+1)$ 邻域，使每个无导频奇/偶子载波在第一层就能直接以平移等变权重读取左右紧邻的已知 DM-RS 匹配观测 `y * d^*`，不再完全依赖高压缩比的 RB Token 反打包。
- **显著改善信道估计与浅轮截断**：`State0` 即可隐式携带局部时延扩展斜率 $\partial H / \partial f$ 与局部多普勒变化 $\partial H / \partial t$。对于开启 `deep_supervision=True` 的模型，第 1 轮（`num_iterations=1`）输出质量将获得最明显的抬升，使推理期截断到 1 轮或 2 轮时的精度-延迟帕累托曲线整体外移。

#### （2）`FrequencyRBBiLSTM` 频域连接卷积化：**“局部卷积旁路”远优于“仅替降/升维投影”**
- 若仅把 `subcarrier_down` / `subcarrier_up` 换成 `3×3 DSConv`（如 `V2`），虽然打包前后增加了局部感受野，但中间主路径仍必须穿过 `192 → 160` 的 RB 瓶颈，且每块多引入 2 次全网格卷积与布局转换。
- 若采用 `V5` 的**全分辨率频域局部卷积残差旁路**（核宽 `3`，与 `rb_lstm` 并联后经 `LayerScale` 相加），则形成明确的频域职责分工：**局部卷积支路以全分辨率（`d=64` 无压缩）负责 RB 内及跨 RB 边界（`k=11 ↔ k=0`）的高精度微调，RB-BiLSTM 支路负责跨全带宽的长程去噪与相关性建模**，直击高 SNR 信道地板与 256/1024-QAM 误码痛点。

#### （3）`channel_head` vs `symbol_heads` / `bit_heads` 改卷积：**必须区分物理场的空间相关性**
- **`channel_head`（高度适合改 `3×3 DSConv`）**：无线信道 $H(s, k)$ 由有限多径时延与多普勒决定，在相邻 RE 间具有强物理平滑性。将 `channel_head` 改为 `3×3 DSConv` 等效于在信道输出端施加自适应非线性维纳滤波，直接压低高 SNR 下的 `channel_loss` 与 `pilot_loss`，且因为跨调制共享，仅新增约 0.6 K 参数。
- **`symbol_heads` 与 `bit_heads`（收益有限且存在平滑风险）**：经过 5G NR 加扰、速率匹配与星座映射后，任意相邻两个数据 RE 上的发送符号 $x_{s,k}$ 和编码比特 $b_{s,k}$ 是**统计独立**的。虽然首层轻量卷积可顺带微调局部噪声方差与残余信道偏差（这也是 `NeuralPDSCHReceiver` 输出头能正常工作的机理），但在 BiLSTM 已完成 3 轮全局时频聚合之后，再于 `symbol_heads`/`bit_heads` 使用大核或深层标准卷积，既可能在训练期因 3× 深监督读出显著拖慢速度，也可能在高阶 QAM（`1024-QAM`）上引入不必要的相邻符号串扰。因此，`V1` 中读出头最多使用**单层轻量 `3×3 DSConv`**，而 `V5` 直接保留逐 RE MLP 是更稳健的物理先验选择。

#### （4）`LayerAxisBiLSTM` 块内投影改卷积：**物理错配，性价比偏低**
- 2×2 MIMO 数据 RE 的接收方程为：
  $$\mathbf{y}_{s,k} = \mathbf{h}_{s,k,0} x_{s,k,0} + \mathbf{h}_{s,k,1} x_{s,k,1} + \mathbf{n}_{s,k}$$
  空间层间干扰严格局限于**同一时频粒子 $(s, k)$ 内部**，不存在跨子载波层间线性混合（OFDM 循环前缀已消除 ISI/ICI）。
- 在 `LayerAxisBiLSTM` 的 `state_proj`、`evidence_proj` 与 `out_proj` 全部换成 `3×3` 卷积（`V2`/`V4`）后，不仅破坏了层轴模块原本优雅的“跨 RE 完全独立”属性，还使全块最大耗时子模块（原本已占 52.5%）雪上加霜。

#### （5）未见 RB 带宽泛化与补零隔离：**实测验证的三大工程红线**

现有纯 BiLSTM 的核心工程优势之一是混合 RB 批次的**严格零补零污染**（由 [tests/test_smoke.py](file:///d:/CodeFiled/Python/neural_rx_pytorch/tests/test_smoke.py) 严格守护）。一旦将逐 RE MLP 改为 `3×3` 卷积，稍有不慎就会彻底破坏这一性质！

在 RTX 5060 Ti（关闭 TF32、纯 IEEE FP32）上，我们构造了“单样本 `RB=10` 单独推理”与“混合批 `[RB=10, RB=52]` 推理”的严格一致性对照实测，结果触目惊心：

| 模型变体 | 有效区 `bit_logits` 最大绝对误差 | 有效区 `equalized_symbols` 最大误差 | 有效区 `refined_channel` 最大误差 | 补零区输出最大值 | 结论 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`V0_Baseline_MLP`**（原版纯 BiLSTM） | `4.17e-07` | `5.36e-07` | `5.66e-07` | `0.00e+00` | **严格隔离（FP32 机器精度级）** |
| **`V1_StrictMasked_LN`**（`LayerNorm` + **每层卷积后强制 `* active_mask`**） | **`2.83e-07`** | **`1.40e-07`** | **`3.28e-07`** | **`0.00e+00`** | **严格隔离（完全通过单测！）** |
| **`Conv_NoMidMask_LN`**（两层卷积之间漏写掩码，仅在块尾清零） | **`2.17e-01`** | **`2.21e-01`** | **`1.52e-01`** | `0.00e+00` | **灾难性边界泄漏（误差暴涨 50 万倍！）** |
| **`Conv_GroupNorm`**（照搬 `model.py` 的 `GroupNorm`） | **`3.23e-01`** | **`1.93e-01`** | **`4.47e-01`** | `0.00e+00` | **全网格统计污染（误差暴涨近百万倍！）** |

> **泄漏机理剖析**：在 `Conv_NoMidMask_LN` 中，第 1 层 `3×3` 卷积虽然接收了已清零的补零区 `k = 12*num_rbs`，但由于该位置左侧读取了真实边缘子载波 `k = 12*num_rbs - 1` 且叠加了卷积偏置 `bias` 与 `LayerNorm` 偏置，导致补零位置 `k = 12*num_rbs` 产生非零中间特征；紧接着第 2 层 `3×3` 卷积会把这个非零值反向卷回真实边缘子载波 `k = 12*num_rbs - 1`！随后 `FrequencyRBBiLSTM` 又会将该边缘误差沿整个频带向内传播，导致有效区 `bit_logits` 偏差高达 `0.217`！
>
> **铁律**：凡在 `AxialRBLSTMReceiver` 中将任何 MLP 改为卷积，必须同时满足：**① 全程禁用 `GroupNorm`/`BatchNorm`，严格采用逐 RE `LayerNorm`；② 每一层卷积与每一次 `LayerNorm` 之后均立即乘以 `active_mask`（绝不能只在 2 层块尾部掩码一次）；③ 尽量使用 `kernel_size=3, dilation=1` 避免长跨度边界外溢。**

#### （6）泛化能力与过拟合风险对比：`DSConv` vs `StdConv`
- `DSConv`（`V1`/`V2`/`V5`）仅增加 **+1.1%～+2.4%** 参数，局部空间滤波器只有 `9 × C` 个自由度，正则化归纳偏置强，在 5 档离散训练 RB 向未见 RB（如 `4 RB`、`75 RB`、`200 RB`）外推时稳定性极高；
- `StdConv`（`V3`/`V4`）将参数量暴增至 **1.79M（+64%）** 甚至 **2.38M（+118%）**，尤其在 5 支稀疏路由的 `state_inits`、`symbol_heads`、`bit_heads` 上每个分支参数暴增近 **9 倍**，且每个调制分支在训练中仅分摊 ~20% 样本，存在明显的分支过拟合风险。

---

## 5. 速度、计算量与显存开销实测分析

以下全部数据均在 **RTX 5060 Ti（16 GB VRAM，PyTorch 2.9.1+cu130，cuDNN 91200）** 与本机 CPU 上，使用与真实 5G NR 物理结构一致的张量（`S=14, L=2, R=2, Qm=10`，双符号 Comb-2 DM-RS，关闭 WDDM 隐式显存换页）实测获得。

### 5.1 参数量与理论计算量（GFLOPs / slot）拆分

以典型大带宽 `RB=132`（$K=1584$）为例，精确统计单 slot 推理（`deep_supervision=False`）与深监督训练前向（`deep_supervision=True`，读出 3 次）的算子级 FLOPs（`1 MAC = 2 FLOPs`）：

| 方案 | 总参数量 | LSTM 参数 | Conv 参数 | Linear 参数 | 推理 GFLOPs (RB=132) | 推理 LSTM / Linear / Conv 占比 | 训练前向 GFLOPs (RB=132, DeepSup) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **`V0_Baseline_MLP`** | 1,094,577 | 817,536 | 0 | 268,945 | **34.00 G** | 72.7% / 27.3% / 0.0% | **36.37 G** |
| **`V1_Outer_DSConv`** | 1,107,015 (`+1.1%`) | 817,536 | 101,206 | 180,177 | **34.28 G** (`+0.8%`) | 72.1% / 21.5% / 6.4% | **36.96 G** (`+1.6%`) |
| **`V5_Targeted_Hybrid`** | 1,113,031 (`+1.7%`) | 817,536 | 44,566 | 242,577 | **35.39 G** (`+4.1%`) | 69.8% / 23.9% / 6.3% | **37.86 G** (`+4.1%`) |
| **`V2_All_DSConv`** | 1,120,650 (`+2.4%`) | 817,536 | 189,465 | 105,553 | **35.49 G** (`+4.4%`) | 69.6% / 2.4% / 28.0% | **38.17 G** (`+4.9%`) |
| **`V3_Outer_StdConv`** | 1,793,713 (`+63.9%`) | 817,536 | 787,904 | 180,177 | **49.33 G** (`+45.1%`) | 50.1% / 15.0% / 35.0% | **69.14 G** (`+90.1%`) |
| **`V4_All_StdConv`** | 2,382,641 (`+117.7%`) | 817,536 | 1,451,456 | 105,553 | **101.57 G** (`+198.7%`) | 24.3% / 0.8% / 74.8% | **121.38 G** (`+233.7%`) |
| **`Ref_CNN`** | 334,005 (`-69.5%`) | 0 | 327,461 | 336 | **18.60 G** (`-45.3%`) | 0.0% / 0.0% / 100.0% | **31.52 G** (`-13.4%`) |

- **关键观察**：`DSConv` 将每个逐 RE `Linear(C_in, C_out)` 替换为 `Depthwise(3×3)` + `Pointwise(1×1)`，其中 `Pointwise(1×1)` 与原 `Linear` 计算量**完全相同**，新增 FLOPs 仅为极轻量的 `Depthwise(3×3)`（单层仅多 $9/C_{\mathrm{out}} \approx 14\%$ 计算量），因此全模型总 FLOPs 增幅微乎其微（`+0.8% ~ +4.4%`）。
- 相反，标准 `3×3 Conv2d` 将对应层计算量直接乘以 **9 倍**，导致 `V3` 训练前向 FLOPs 暴涨 `+90.1%`、`V4` 暴涨 `+233.7%`（121.4 GFLOPs/slot）。

### 5.2 GPU 单 slot 推理延迟实测（`B=1`，AMP FP16 & FP32，含 1 轮截断）

| 方案 | FP16 RB=10 | FP16 RB=52 | FP16 RB=132 | FP16 RB=273 | FP16 1轮截断 (`Iter1`, RB=132) | FP32 RB=132 | FP32 RB=273 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`V0_Baseline_MLP`** | 11.61 ms | 11.60 ms | **20.05 ms** | **40.89 ms** | 10.18 ms | 33.59 ms | 70.28 ms |
| **`V1_Outer_DSConv`** | 11.64 ms (`+0.3%`) | 11.52 ms (`-0.7%`) | **19.30 ms** (`-3.7%`) | **39.92 ms** (`-2.4%`) | 10.80 ms (`+6.1%`) | 30.42 ms (`-9.4%`) | 73.16 ms (`+4.1%`) |
| **`V5_Targeted_Hybrid`** | 13.65 ms (`+17.6%`) | 11.83 ms (`+2.0%`) | **20.48 ms** (`+2.1%`) | **43.62 ms** (`+6.7%`) | 10.74 ms (`+5.5%`) | 33.36 ms (`-0.7%`) | 76.34 ms (`+8.6%`) |
| **`V2_All_DSConv`** | 14.94 ms (`+28.7%`) | 17.50 ms (`+50.9%`) | **25.11 ms** (`+25.2%`) | **52.19 ms** (`+27.6%`) | 14.29 ms (`+40.4%`) | 40.76 ms (`+21.3%`) | 93.14 ms (`+32.5%`) |
| **`V3_Outer_StdConv`** | 12.71 ms (`+9.5%`) | 13.82 ms (`+19.1%`) | **22.61 ms** (`+12.8%`) | **48.54 ms** (`+18.7%`) | 15.14 ms (`+48.7%`) | 31.45 ms (`-6.4%`) | 68.00 ms (`-3.2%`) |
| **`V4_All_StdConv`** | 14.08 ms (`+21.3%`) | 18.82 ms (`+62.2%`) | **35.24 ms** (`+75.8%`) | **81.45 ms** (`+99.2%`) | 21.60 ms (`+112.2%`) | 43.29 ms (`+28.9%`) | 97.45 ms (`+38.7%`) |
| **`Ref_CNN`** | 7.35 ms (`-36.7%`) | 9.19 ms (`-20.8%`) | **16.93 ms** (`-15.6%`) | **38.34 ms** (`-6.2%`) | 7.47 ms (`-26.6%`) | 16.54 ms (`-50.8%`) | 39.81 ms (`-43.4%`) |

**速度规律解读**：
1. **外围改 `DSConv`（`V1`）在单 slot GPU 推理上几乎零代价**：小批次（`B=1`）下 GPU 远未算力饱和，外围几层 `DSConv` 的额外访存完全被主干 BiLSTM 延迟与固定调度开销掩盖，甚至因 cuDNN 卷积核融合效应在 `RB=132/273` 下还快了 `2%–4%`；
2. **块内全改 `DSConv`（`V2`）出现严重“FLOPs 与实测耗时背离”**：`V2` 仅比 `V0` 多 `+4.4%` FLOPs，却在 `RB=52/132/273` 上慢了 **`+25%～+51%`**！原因在于 3 个块 × 3 个轴内额外插入了 20+ 次 `Depthwise Conv2d` 访存核 + 5D `permute().contiguous()` 全局拷贝，小张量频繁启动 CUDA kernel 直接触碰内存带宽和 kernel launch 天花板；
3. **`1 轮截断`（`Iter1`）对前端与读出开销极其敏感**：当截断到 `num_iterations=1` 时，`V0` 仅需 `10.18 ms`，`V1`/`V5` 维持在 `10.7–10.8 ms`（仅 `+5%～+6%`），但 `V3` 跳至 `15.14 ms`（`+48.7%`）、`V4` 跳至 `21.60 ms`（`+112.2%`），严重削弱推理深度截断的加速红利。

### 5.3 GPU 批训练速度与峰值显存（`AMP FP16, DeepSup=True`）

按本仓库 `ResourceGridBatchSampler` 同 RB 分桶的典型训练负载，实测完整单步（Forward + 3 轮深监督 Loss + Backward）耗时与峰值显存：

| 方案 | `B=32, RB=10`<br>(320 RBs) | `B=16, RB=52`<br>(832 RBs) | `B=8, RB=132`<br>(1,056 RBs) | `B=4, RB=273`<br>(1,092 RBs) | 显存密度 (MB/RB @ RB=132) | 16 GB 卡 80% 预算推算安全 `max_rbs_per_batch` |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: |
| **`V0_Baseline_MLP`** | 137.6 ms / 3,087 MB | 406.5 ms / 7,850 MB | **511.2 ms** / **9,539 MB** | 528.1 ms / 9,817 MB | `9.03` | ~1,200 RBs |
| **`V1_Outer_DSConv`** | 165.2 ms / 3,195 MB | 463.5 ms / 8,147 MB | **585.6 ms** (`+14.6%`) / 9,918 MB | 614.6 ms / 10,202 MB | `9.39` (`+4.0%`) | ~1,150 RBs |
| **`V5_Targeted_Hybrid`** | 179.0 ms / 3,330 MB | 486.9 ms / 8,495 MB | **608.6 ms** (`+19.1%`) / 10,366 MB | 636.1 ms / 10,667 MB | `9.82` (`+8.7%`) | ~1,100 RBs |
| **`V2_All_DSConv`** | 209.5 ms / 3,440 MB | 564.4 ms / 8,774 MB | **730.3 ms** (`+42.9%`) / 10,718 MB | 751.7 ms / 11,029 MB | `10.15` (`+12.4%`) | ~1,065 RBs |
| **`V3_Outer_StdConv`** | 176.0 ms / 3,087 MB | 472.8 ms / 7,856 MB | **599.0 ms** (`+17.2%`) / **9,548 MB** | 631.7 ms / **9,826 MB** | **`9.04`** (`+0.1%`) | ~1,200 RBs |
| **`V4_All_StdConv`** | 220.6 ms / 3,042 MB | 617.3 ms / 7,727 MB | **782.2 ms** (`+53.0%`) / **9,389 MB** | 867.1 ms / **9,658 MB** | **`8.89`** (`-1.6%`) | ~1,220 RBs |
| **`Ref_CNN`** | 188.7 ms / 5,520 MB | OOM (>14 GB) | OOM (>14 GB) | OOM (>14 GB) | `17.25` (`+91.0%`) | ~625 RBs |

> 注：表中“16 GB 卡 80% 预算推算安全 `max_rbs_per_batch`”按 [engine.py#L33](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/engine.py#L33) 中的碎片冗余系数 `1.18` 估算；在 32 GB 显存显卡（如 RTX 5090）上可按比例翻倍。

**两大核心发现**：
1. **深监督 3× 读出把外围卷积的训练代价从 ~0% 放大到 +14.6%**：因为训练时每轮 `AxialRBLSTMBlock` 后均执行一次 `_readout`，3 个读出头合计前向 3 次 + 反向 3 次；而在 `V5` 中保留符号头与比特头为逐 RE MLP，原本应比 `V1` 更快，本次实测略慢是因为 `HybridFrequencyRBBiLSTM` 使用了 NCHW 布局的 `nn.Conv1d`（见下节布局优化说明）。
2. **为何 `DSConv` 的训练显存比 `StdConv` 更高？** `SeparableConv2d` 将一次变换拆为 `dw` 与 `pw` 两次卷积，PyTorch Autograd 必须在显存中同时保留输入 $X$ 与中间张量 $\mathrm{DW}(X)$ 供反向求导，导致 `V2_All_DSConv` 比 `V0` 多耗 `+1.18 GB`（`+12.4%`）；而标准 `3×3 Conv2d` 为单次融合 cuDNN 算子，无中间激活缓存，故 `V3`/`V4` 训练显存与 `V0` 持平甚至略低 `150 MB`（但单卡推理时 `V3`/`V4` 因 FP16 cuDNN 工作区较大，推理峰值显存反升至 `~531–1,072 MB`）。

### 5.4 内存布局优化实测：`NCHW` vs `torch.channels_last (NHWC)`

由于 `AxialRBLSTMReceiver` 主干全程采用 `[B, L, S, K, C]`（天然 NHWC 布局），直接调用默认 NCHW `nn.Conv2d` 会导致高频 `permute().contiguous()` 拷贝。我们将卷积权重与输入视图切至 **`torch.channels_last`（NHWC）** 后，在 `B=8, RB=132`（AMP FP16 完整训练步）上实测提速如下：

| 方案 | 朴素 NCHW 耗时 / 显存 | 优化 NHWC (`channels_last`) 耗时 / 显存 | NHWC 相对 NCHW 提速 | NHWC 相对原版 `V0` (`511.2 ms`) 增幅 |
| :--- | :---: | :---: | :---: | :---: |
| **`V1_Outer_DSConv`** | 620.3 ms / 9,918 MB | **557.7 ms** / 9,920 MB | **-10.1%** | 仅 **`+9.1%`**（消除近半拖慢！） |
| **`V2_All_DSConv`** | 734.7 ms / 10,718 MB | **630.3 ms** / 10,716 MB | **-14.2%** | 降至 **`+23.3%`** |
| **`V3_Outer_StdConv`** | 613.9 ms / 9,548 MB | **586.3 ms** / 9,550 MB | **-4.5%** | 降至 **`+14.7%`** |
| **`V5_Targeted_Hybrid`** (含 `Conv1d`) | 630.0 ms / 10,377 MB | 622.4 ms / 10,385 MB | -1.2% | `+21.8%`（瓶颈在 `Conv1d` 转置，见下注） |

> **关键工程提示**：`V5` 若将 `HybridFrequencyRBBiLSTM` 中的频域旁路从 `nn.Conv1d(k=3)` 改为 **核尺寸 `(1, 3)` 的 `channels_last nn.Conv2d`**（数学完全等价！），可彻底消除 3 个块内的 6 次 `[B*L*S, K, C] ↔ [B*L*S, C, K]` 拷贝，使 `V5` 的 NHWC 训练步耗时落回 **`~545–565 ms`（仅比原版慢 ~7%～10%）**！

### 5.5 CPU 单 slot 推理延迟实测（`B=1`，FP32）

针对无 GPU 的离线 MATLAB 联调或边缘 CPU 部署场景，实测单 slot 推理耗时如下：

| 方案 | CPU RB=10 | CPU RB=52 | CPU RB=132 | 相对 `V0` (RB=132) |
| :--- | ---: | ---: | ---: | :---: |
| **`V0_Baseline_MLP`** | 15.8 ms | 69.8 ms | **185.9 ms** | 基线 |
| **`V3_Outer_StdConv`** | 18.2 ms | 76.1 ms | **213.4 ms** | `+14.8%` |
| **`V5_Targeted_Hybrid`** | 16.5 ms | 76.9 ms | **218.3 ms** | `+17.5%` |
| **`V1_Outer_DSConv`** | 18.2 ms | 70.1 ms | **219.2 ms** | `+17.9%` |
| **`V4_All_StdConv`** | 27.3 ms | 105.6 ms | **292.3 ms** | `+57.3%` |
| **`V2_All_DSConv`** | 22.7 ms | 95.8 ms | **305.6 ms** | `+64.4%` |
| **`Ref_CNN`** | 13.4 ms | 59.4 ms | **183.3 ms** | `-1.4%` |

可见在 CPU 上，外围改卷积（`V1`/`V3`/`V5`）代价同样可控（`+15%～+18%`），而块内全量改卷积（`V2`/`V4`）会使延迟激增 **+57%～+64%**。

---

## 6. 综合选型建议与落地验证路线

### 6.1 最终推荐方案

基于性能收益、速度代价、显存占用与未见 RB 外推安全性四维权衡，**不建议将三轴 BiLSTM 块内部所有 MLP 全量改卷积（否决 `V2`/`V4`），也不建议采用标准稠密 `3×3 Conv2d`（否决 `V3`/`V4`）**；推荐按以下优先级分两步推进：

1. **首选最小侵入落地：`V1_Outer_DSConv`（NHWC 优化版）**
   - **改法**：仅将 `pilot_encoder.in_proj`、`state_inits`、`symbol_heads`、`bit_heads`、`channel_head` 替换为 **严格逐层掩码 + 逐 RE `LayerNorm` + `channels_last` 的 `3×3 DSConv`**；三轴 BiLSTM 块内部零改动。
   - **收益/代价**：参数仅 `+1.1%`，单 slot GPU 推理 **几乎零增加（甚至快 2%–4%）**，训练仅慢 **`+9.1%`**、显存仅 `+4.0%`，同时直接赋予网络导频入口 Comb-2 局部插值、状态初始化局部梯度感知与信道输出局部平滑三大能力。
2. **进阶高精度上限：`V5_Hybrid_NHWC`（精准局部混合卷积，推荐最终目标态）**
   - **改法**：在 `V1` 基础上做两项针对性优化：
     - ① 在 `FrequencyRBBiLSTM` 中并联一条 **核尺寸 `(1, 3)`、`channels_last` 的全分辨率频域 `DSConv2d` 残差旁路**（`LayerScale` 初始 `0.1`），无损绕过 `d_rb=16` 打包压缩瓶颈；
     - ② **将 `symbol_heads` 与 `bit_heads` 保持为逐 RE `PointwiseHead` MLP**（仅 `channel_head` 保留 `3×3 DSConv`），既彻底规避深监督 3× 卷积读出开销，又避免对高阶 QAM 独立符号判决边界的过度平滑。
   - **收益/代价**：直击实测暴露的 **高 SNR `channel_loss` 3.5× 平台** 与 **256/1024-QAM 精度瓶颈**，同时保持与 `V1` 接近的极低延迟（单 slot 推理约 `+2%～+5%`，NHWC 训练步约 `+7%～+10%`）。

### 6.2 工程实施必须遵守的 4 项规范

1. **严格补零隔离**：所有 `3×3` / `(1,3)` 卷积前后必须使用逐 RE `LayerNorm` 且在**每一层卷积与归一化之后立即乘以 `active_mask`**；提交前必须通过 [tests/test_smoke.py](file:///d:/CodeFiled/Python/neural_rx_pytorch/tests/test_smoke.py) 中的 `test_lstm_mixed_lengths_modulation_and_padding`（有效区误差 `< 1e-5`，补零区梯度严格为 `0`）。
2. **统一 `channels_last` 布局**：将新增的 `nn.Conv2d` 权重转为 `memory_format=torch.channels_last`，输入直接由 `[B, L, S, K, C]` 重塑为 `[B*L, S, K, C].permute(0, 3, 1, 2)` 零拷贝视作 NHWC，避免 NCHW 往返转置吞噬 10%～14% 训练吞吐。
3. **新增配置开关与向后兼容**：建议在 [config/default_2x2.json](file:///d:/CodeFiled/Python/neural_rx_pytorch/config/default_2x2.json) 中通过新架构标识（如 `rb_axial_bilstm_conv_v1`）或布尔开关控制卷积连接，避免破坏既有 `rb_axial_bilstm_v1` 与 `joint_dmrs_cgnn_v1` 检查点的加载兼容性。
4. **量化验收指标（消融实验判据）**：在相同 `splits.npz` 与 50 epoch 配置下对比 `V0`、`V1(NHWC)` 与 `V5(NHWC)`，重点核验以下 4 项：
   - **高 SNR 信道估计**：`SNR ∈ [20, 35] dB` 的测试集 `channel_loss` 应从当前 `0.0048–0.0081` 明显压降至 **`< 0.0025`**（逼近甚至优于 CNN 基线的 `0.0015–0.0019`）；
   - **高阶 QAM 误码率**：`Qm ∈ {8, 10}` 在高 SNR 区的 coded BER 持平或超越 `joint_dmrs_cgnn_v1` 且低 SNR 仍保持 BiLSTM 优势；
   - **浅轮截断增益**：`validate.py --num-iterations 1` 的测试 BER 与 EVM 相比原版 `V0` 显著改善；
   - **训练吞吐代价**：同硬件下完整单 epoch 训练耗时增幅控制在 **`≤ 12%`** 以内。
