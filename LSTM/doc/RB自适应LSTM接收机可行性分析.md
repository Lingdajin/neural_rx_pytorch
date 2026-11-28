# 将 2×2 MIMO 5G NR PDSCH 神经接收机改造为 RB 拆分 LSTM 架构的可行性分析报告

> **分析对象**：本仓库当前默认卷积图神经网络接收机 `NeuralPDSCHReceiver`（[model.py](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/model.py)）  
> **核心问题**：将网络整体修改为 LSTM，并将多 RB（Resource Block）拆分后送入 LSTM 以实现 RB 自适应，该方案是否可行？  
> **物理基线**：2×2 MIMO 5G NR PDSCH（$R=2, L=2, S=14, K=12 N_{\mathrm{RB}}, Q_m \in \{2,4,6,8,10\}$，实测数据集覆盖 $N_{\mathrm{RB}} \in \{10,24,52,106,132\}$）

---

## 1. 核心结论与可行性总评

### 1.1 一句话结论

**技术上可行，但“将整个网络完全替换为纯按 RB 拆分的 LSTM”存在明显的精度退化风险（尤其是 64/256/1024-QAM 与 2×2 MIMO 空间解耦场景）；更稳妥、高性能的落地路线是“RB 内局域特征提取 + 双轴/跨 RB BiLSTM 建模 + 逐 RE 残差与跨层交互”的混合架构。**

### 1.2 关键判断拆解

1. **为什么“多 RB 拆分 + BiLSTM”在机理上成立？**
   - 5G NR 带宽分配天然以 RB（12 个连续子载波）为最小调度单元，$K = 12 N_{\mathrm{RB}}$。
   - 核查本仓库实际 HDF5 数据可知，DM-RS 位于 OFDM 符号 $s \in \{2, 11\}$，且在**每一个 RB 内部**，Layer 0 占用偶数子载波 `[0, 2, 4, 6, 8, 10]`、Layer 1 占用奇数子载波 `[1, 3, 5, 7, 9, 11]`。这意味着**单个 RB 在导频观测上是物理自完备的**。
   - 将多 RB 拆分为长度为 $N_{\mathrm{RB}}$ 的序列送入**双向 LSTM（BiLSTM）**，权重在所有 RB 间共享，维度上天然支持任意 $N_{\mathrm{RB}} \in [1, 275]$，并可借助 `pack_padded_sequence` 实现严格的零 padding 隔离。

2. **为什么“整体纯替换（尤其朴素整 RB 展平）”大概率会大幅掉点？**
   - **严重信息瓶颈**：1 个 RB 包含 $14 \times 12 = 168$ 个 RE；1024-QAM 下单 RB 两层需预测 $168 \times 2 \times 10 = 3360$ 个软比特 logits，且星座最小欧氏距离仅约 $0.062$。若将整 RB 压缩进固定维度隐藏态再解压，细粒度幅相与局部导频相位差会丢失，高阶 QAM 会出现明显误码平底（Error Floor）。
   - **二维物理结构与 MIMO 解耦缺失**：无线信道同时在时间轴（多普勒，14 符号）与频率轴（时延扩展，$12 N_{\mathrm{RB}}$ 子载波）相关；数据 RE 上的 2×2 MIMO 空间干扰消除（$\mathbf{y}_{s,k} = \mathbf{H}_{s,k}\mathbf{x}_{s,k} + \mathbf{n}_{s,k}$）本质上是**逐 RE 的非线性解耦合**。若用粗粒度 RB 序列替代逐 RE 的跨层迭代消息传递，空间分离能力会显著弱化。
   - **单向 LSTM 不可行**：频率轴没有因果顺序，必须采用 **BiLSTM**，否则低频带边 RB 缺乏高频侧导频平滑支撑。

3. **综合可行性评分表**

| 评估维度 | 当前 CNN 基线 (`NeuralPDSCHReceiver`) | 路线 A：整 RB 展平纯 BiLSTM | 路线 B：双轴解耦纯 BiLSTM | 路线 C：RB-BiLSTM + 局部/跨层混合（推荐） |
| --- | --- | --- | --- | --- |
| 任意 RB 维度适配 | 支持（全卷积） | 支持（但绑死 $S=14$） | 原生支持（$S, N_{\mathrm{RB}}$ 均可变） | 原生支持（$S, N_{\mathrm{RB}}$ 均可变） |
| 变长 Batch Padding 隔离 | **弱**（GroupNorm 与距离特征受 padding 污染） | 强（`pack_padded_sequence`） | 强（`pack_padded_sequence`） | 强（`LayerNorm` + 严格掩码） |
| 宽带跨 RB 频域感受野 | 有限（有效约 1.5–2.5 RB） | 全局（全带宽） | 全局（全带宽） | 全局（全带宽） |
| 逐 RE 精度 / 1024-QAM 能力 | **高**（全分辨率残差） | **极低**（严重压缩瓶颈） | 中偏低（12 子载波压缩瓶颈） | **高**（全分辨率 Skip + 跨 RB 上下文） |
| 2×2 MIMO 层间干扰消除 | **强**（6 轮逐 RE 消息传递） | 弱 | 中/弱（取决于层间融合设计） | **强**（保留逐 RE 跨层迭代块） |
| 未见 RB 数量外推泛化 | 中（受 `num_rbs/275` 与距离缩放制约） | 差（状态漂移 + 参数过拟合） | 中（需移除绝对带宽特征） | **高**（局部等变 + 门控残差） |
| 参数量估算 | ~255.7 K（实测） | ~5M – 10M+ | ~350 K – 900 K | ~350 K – 650 K |
| GPU 训练/推理并行度 | **高**（全 2D 卷积高度并行） | 中（步长 $N_{\mathrm{RB}}$ 串行） | 较低（时/频双串行） | 中（局部并行 + 轻量 BiLSTM） |
| 工程落地建议 | 现有稳定基线 | **不建议采用** | 可作纯 LSTM 消融对照 | **推荐主研发方向** |

---

## 2. 现有网络基线剖析与 RB 自适应痛点诊断

在讨论“是否需要改成 LSTM”之前，必须先厘清当前 `NeuralPDSCHReceiver`（[model.py](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/model.py)）的能力边界与真实短板。

### 2.1 当前代码基线与数据物理特征

通过检查 [config/default_2x2.json](file:///d:/CodeFiled/Python/neural_rx_pytorch/config/default_2x2.json)、[model.py](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/model.py)、[count_model_params.py](file:///d:/CodeFiled/Python/neural_rx_pytorch/count_model_params.py) 及数据集审计结果，当前基线核心指标如下：

- **参数量分布（实测总计 255,693 参数）**：
  - `iterations`（6 轮跨层卷积消息传递）：163,914（64.1%）
  - `bit_heads`（5 个调制阶数独立解码头）：50,590（19.8%）
  - `pilot_encoder`（空洞卷积导频扩散）：11,287（4.4%）
  - `channel_head` / `symbol_head` / `state_init`：各约 9.6K–10.0K（共 11.6%）
  - `condition`（调度条件 MLP）：336（0.1%）
- **输入特征契约**：8 项输入（`rx_grid`、`dmrs_grid`、`dmrs_mask`、`noise_var`、`data_mask`、`qm`、`code_rate`、`num_rbs`），**严禁使用 `channel_est` 或 `ideal_channel` 作为网络输入**。每层构造 31 通道原始证据，经 `PilotEncoder` 输出 32 通道后拼接为 63 通道固定证据。
- **数据集实测物理结构**：
  - 样本规模：112,500 样本（450 个 HDF5 分片），覆盖 `MCS ∈ {6, 13, 24}`、`Qm ∈ {2, 4, 6, 8, 10}`、`SNR ∈ [-5, 35] dB`。
  - 带宽分布：`num_rbs ∈ {10, 24, 52, 106, 132}`，对应子载波数 $K \in \{120, 288, 624, 1272, 1584\}$。
  - **时频导频格局**：每个 slot 共 $S=14$ 个 OFDM 符号，DM-RS 固定位于 $s \in \{2, 11\}$（占 2/14），其余 12 个符号为数据 RE（有效比例 85.71%）。在每个 RB 的 12 个子载波中，Layer 0 DM-RS 占偶数子载波 `[0,2,4,6,8,10]`，Layer 1 DM-RS 占奇数子载波 `[1,3,5,7,9,11]`，两层在导频 RE 上正交频分复用（Comb-2 FDM）。

### 2.2 重要纠偏：当前网络已支持变 RB，但存在 4 个隐藏缺陷

需要明确的是，**当前全卷积网络本身在张量维度上已经支持任意 RB 输入**（[data.py](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/data.py) 按 `12 * num_rbs` 裁剪，再由 `padded_collate` 补零到 batch 最大尺寸）。然而，通过源码审计，当前设计在“真正的 RB 自适应与外推”上存在 **4 个确凿的代码级缺陷**：

1. **`GroupNorm` 的跨 Padding 统计污染（[model.py#L77-L91](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/model.py#L77-L91)）**：
   - `ConvBlock` 使用 `nn.GroupNorm(8, out_channels)`，其均值和方差是对整个 $(C/G, S, K_{\mathrm{pad}})$ 空间区域联合统计的。
   - 当一个 batch 中混入不同 `num_rbs` 样本（例如 10 RB 与 132 RB 同批推理）时，大量零填充区域会拉低 `GroupNorm` 统计量，导致**同一个样本在不同 batch 组合下的输出不一致**。虽然训练期通过 `ResourceGridBatchSampler` 按同 RB 分桶规避了该现象，但多 RB 混合推理仍存在隐患。
2. **频域导频距离按整网带宽归一化导致的尺度漂移（[model.py#L149-L180](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/model.py#L149-L180)）**：
   - `_nearest_distance` 中计算 `distance.to(torch.float32) / max(1, length - 1)`。
   - 对于完全相同的“相距 1 个子载波的最近导频”，在 10 RB（$K=120$）下该特征值为 $1/119 \approx 8.4 \times 10^{-3}$，而在 132 RB（$K=1584$）下骤降为 $1/1583 \approx 6.3 \times 10^{-4}$，相差 **13.2 倍**！这破坏了跨带宽的物理尺度不变性。
3. **空洞卷积感受野受限**：
   - `PilotEncoder`（dilation 1, 2, 4）与 6 轮 `ReceiverIteration`（dilation 循环 1, 2, 4）叠加，理论最大频域感受野约 93 个子载波（半径约 3.8 RB），而实际有效感受野（ERF）呈高斯衰减，集中在中心 1.5–2.5 RB。当低 SNR 需要更宽频域统计去噪或跨 RB 信道相关性建模时，局部卷积存在上限。
4. **条件 MLP 强依赖绝对 `num_rbs / 275`（[model.py#L320-L327](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/model.py#L320-L327)）**：
   - 训练集仅包含 5 个离散 RB 档位，直接将归一化后的绝对 RB 数送入条件分支，容易让网络记忆特定 RB 档位的特征分布，削弱向未见 RB 数量（如 4 RB、75 RB、275 RB）的零样本外推能力。

> **结论**：引入按 RB 组织的序列模型（如 BiLSTM）的真正价值，不在于“从不支持变 RB 变成支持变 RB”，而在于**以 RB 为自然语义单元扩展跨带宽频域感受野、彻底消除 padding 统计污染、并实现更强的跨带宽外推能力**。

---

## 3. “多 RB 拆分 + LSTM”方案的物理层与深度学习机理分析

### 3.1 为什么 RB 是合理的频率拆分粒度？

将 $K = 12 N_{\mathrm{RB}}$ 拆分为 $N_{\mathrm{RB}}$ 个 RB 块送入序列模型，相比逐子载波（步长 $K$）送入 LSTM 有三重显著优势：

1. **序列长度缩短 12 倍**：在 $N_{\mathrm{RB}} \in [10, 132]$（最大 275）下，RB 级序列长度仅为 $10 \sim 132$（上限 275），位于 BiLSTM 可稳定建模和反传梯度的有效区间内；而逐子载波序列长度达 $120 \sim 1584$（上限 3300），RNN 串行递推不仅极慢，且梯度早已耗散。
2. **单步导频观测自完备**：本系统每个 RB 在 $s \in \{2, 11\}$ 上均完整包含 Layer 0 的 6 个导频和 Layer 1 的 6 个导频，任何单个 RB 都不会出现“全无导频”的病态步。
3. **跨 RB 边界平滑需求**：由于 Layer 0 导频终止于子载波 `10`（距 RB 右边界 `11` 需向右借邻近 RB 的子载波 `0` 插值），Layer 1 导频起始于子载波 `1`（距 RB 左边界 `0` 需向左借前一个 RB 的子载波 `11` 插值），相邻 RB 的隐藏状态传递天然能够解决 **RB 边界外推误差**。

### 3.2 整体改为 LSTM 必须直面的五大核心挑战

如果直接将整个网络改为纯 RB 拆分 LSTM，必须解决以下 5 个物理与架构层面的核心挑战，否则性能将显著劣于现有卷积模型：

#### 挑战 1：严重的信息瓶颈（RB-Level Bottleneck）
- 单个 RB 内包含 $S \times 12 = 168$ 个 RE。
- **输入信息量**：单层原始证据 $14 \times 12 \times 31 = 5208$ 实数维（两层共 10,416 维）。
- **输出信息量**：
  - 均衡符号：$14 \times 12 \times 2 \times 2 = 672$ 维；
  - 软比特 logits（$Q_{\max}=10$）：$14 \times 12 \times 2 \times 10 = 3360$ 维；
  - 精细信道估计：$14 \times 12 \times 2 \times 2 \times 2 = 1344$ 维。
- **定量分析**：如果把整 RB 展平并压缩到隐状态维度 $H = 256$（双向拼接 512 维）的 LSTM 中，压缩比高达 $5208 / 256 \approx 20.3\text{ 倍}$。在低阶调制（QPSK）下网络尚可容忍粗略重构，但在 **256-QAM / 1024-QAM** 下，1024-QAM 相邻星座点间距仅 $\Delta = 2 / \sqrt{682} \approx 0.0766$（单维实/虚部间距仅 $0.0383$，归一化功率下），任何微小的重构压缩失真都会直接导致 LLR 置信度崩塌和 BER 飙升。

#### 挑战 2：单向 vs. 双向的物理对称性约束
- 无线频域信道响应 $H(f)$ 的相关性取决于多径时延扩展 $\tau_{\mathrm{rms}}$，其频域自相关函数 $R_H(\Delta f)$ 关于 $\Delta f = 0$ **完全对称**，不存在“低频决定高频”的单向因果律。
- 若使用单向 LSTM 从 RB $0 \to N_{\mathrm{RB}}-1$ 扫描：
  - 第 0 个 RB 完全看不到右侧 RB 的信道走势；
  - 前几个 RB 处于冷启动状态（hidden state 从零起步），导致低频 RB 的信道估计与均衡性能系统性差于高频 RB。
- **硬性结论**：频域跨 RB 建模**必须使用双向 BiLSTM**（或堆叠多层 BiLSTM）。

#### 挑战 3：时间轴（OFDM 符号）与频率轴（子载波）的二维耦合
- DM-RS 仅存在于 $s \in \{2, 11\}$，意味着第 $0,1,3..10,12,13$ 个符号没有任何导频观测，完全依赖时间轴插值（$s=2 \leftrightarrow 11$）和边缘外推（$s=0,1$ 及 $s=12,13$）来追踪多普勒引起的相位旋转。
- 若仅沿 RB（频率轴）做 1D LSTM，而把 $S=14$ 折叠进特征通道：
  1. 丢失了时间轴的平移结构与显式多普勒序列建模能力；
  2. 强行固定了 $S=14$，一旦遇到非 14 符号配置（如 Mini-slot 或 TDD 特殊时隙）即彻底失效。
- 更合理的方式是**轴向解耦（Axial Factorization）**：时间轴保持独立维度 $S$（仅 14 步，极适合做时间轴 BiLSTM 或 1D 卷积），频率轴按 RB 或子载波处理。

#### 挑战 4：2×2 MIMO 逐 RE 空间层间干扰消除
- 在任意数据 RE $(s, k)$ 上，两根接收天线观测满足：
  $$\mathbf{y}_{s,k} = \mathbf{h}_{s,k,0} x_{s,k,0} + \mathbf{h}_{s,k,1} x_{s,k,1} + \mathbf{n}_{s,k}$$
- 现有 `NeuralPDSCHReceiver` 之所以能达到远优于传统接收机的 EVM（测试集 36.3% vs. 传统 71.5%），核心原因之一是它把两个空间层显式建为节点，执行 **6 轮逐 RE 层间消息传递**（`message = sum - self` + 门控残差更新），在潜空间中近似完成了迭代干扰消除（Iterative SIC / MAP-like Equalization）。
- 如果改用 LSTM 后：
  - 方案一：两层共享参数独立跑 LSTM，只在输入端共享 `rx_grid` —— 缺少显式层间状态交互，高 SNR 下会出现空间流串扰平底；
  - 方案二：两层直接沿通道拼接一起送入 RB-LSTM —— 进一步加倍 RB 维度并加剧压缩瓶颈，同时破坏两层对称置换不变性（Layer 0 与 Layer 1 的物理地位应对称）。
- **硬性结论**：无论主干是否使用 LSTM，都必须在**逐 RE 分辨率下保留跨层信息交互机制**。

#### 挑战 5：未见 RB 长度外推与 GPU 串行效率
- **状态长度外推**：LSTM 通过遗忘门 $f_t$ 与输入门 $i_t$ 维护长期记忆。如果训练集中 $N_{\mathrm{RB}} \in \{10, 24, 52, 106, 132\}$，当推理扩展到 $N_{\mathrm{RB}} = 275$ 时，门控累积统计可能出现分布漂移；反之，若推理只有 $N_{\mathrm{RB}} = 1 \sim 4$，过短的序列可能使网络过度依赖跨 RB 上下文而欠拟合。因此必须通过**强残差主干 + 局部自包含编码**兜底，并移除 `num_rbs / 275` 绝对位置依赖。
- **GPU 训练/推理吞吐**：2D 卷积在 $(S, K)$ 上可完全并行发射 CUDA kernel；而 BiLSTM 必须沿 $N_{\mathrm{RB}}$ 步串行展开（每步依赖前一步隐状态 $h_{t-1}, c_{t-1}$）。当 $N_{\mathrm{RB}} = 132$、批大小展开为 $B \cdot L \cdot S = 16 \times 2 \times 14 = 448$ 时，每轮迭代耗时通常比同等参数量的 2D 深度可分离卷积慢 **2～4 倍**。

---

## 4. 四种改造架构路线对比与定量估算

围绕“将多 RB 拆分后送入 LSTM 实现 RB 自适应”这一目标，工程上存在 4 条典型架构路线。下面逐一给出张量形式、参数量估算与优劣评判。

### 4.1 路线 A：朴素整 RB 展平纯 BiLSTM（不推荐）

- **核心思路**：把整个网格 `[B, L, C, S=14, N_RB*12]` 直接 reshape 为 `[B*L, N_RB, 14*12*C]`，经线性降维后送入多层 BiLSTM，最后线性升维还原为 `[B*L, N_RB, 14*12*C_out]`。
- **定量估算**（以 $C_{\mathrm{in}}=31, H=256$、2 层 BiLSTM 为例）：
  - 输入投影层：$5208 \times 256 \approx 1.33\text{M}$ 参数；
  - 2 层 BiLSTM（输入 256，单向隐维 256，双向输出 512）：约 $2.63\text{M}$ 参数；
  - 输出投影与 5 个调制 `bit_heads`：单输出投影 $512 \times 168 \times 10$ 就高达 $0.86\text{M}$ 以上，总计 **5M–10M+ 参数**（现有 CNN 的 20–40 倍）。
- **结论**：**不可行/不推荐**。参数量爆炸、20:1 信息瓶颈摧毁高阶 QAM、丧失时频平移等变性、绑死 $S=14$。

### 4.2 路线 B：双轴解耦纯 BiLSTM（时间轴 BiLSTM + 频域 RB 级 BiLSTM）

- **核心思路**：不引入任何 2D 卷积，完全用 LSTM 取代卷积主干，但**保留时间维 $S$ 不被展平**：
  1. **逐 RE 点映射（Linear / MLP）**：将每 RE 的原始证据映射至 $d$ 维（如 $d=64$），形状 `[B, L, S, K, d]`。
  2. **时间轴 BiLSTM（沿 $S$，步长 14）**：对每个子载波独立沿 OFDM 符号方向双向扫描，将 $s \in \{2,11\}$ 的导频信息传播至全部 14 个符号。
  3. **频域 RB 级 BiLSTM（沿 $N_{\mathrm{RB}}$，步长 $N_{\mathrm{RB}}$）**：在每个 OFDM 符号内，把每个 RB 的 12 个子载波拼为 1 个 RB Token（形状 `[B*L*S, N_RB, 12*d_rb]`，先降维 $d \to d_{\mathrm{rb}}=16$，则 token 维为 192），过 BiLSTM 后再映射回 12 个子载波，并与时间轴特征残差相加。
  4. **跨层融合（逐 RE 线性消息交换）**：在双轴块之间加入逐 RE 的两层消息交互，最后接逐 RE MLP 输出头。
- **定量估算**（$d=64, d_{\mathrm{rb}}=16, H_t=64, H_f=128$，堆叠 3 个双轴块）：
  - 参数量约 **450 K – 850 K**（约现有 CNN 的 2–3 倍）。
- **优缺点评估**：
  - **优点**：完全满足“整体改用 LSTM + RB 拆分”；原生支持任意 $S$ 和任意 $N_{\mathrm{RB}}$；配合 `pack_padded_sequence` 可做到 **100% 严格的变长 padding 零污染**。
  - **缺点与风险**：
    1. 频域 RB Token 仍存在局部降维/升维（$12 \times 64 \to 192 \to 256 \to 12 \times 64$），对 RB 内部相邻子载波（特别是 Comb-2 奇偶导频之间）的细粒度插值不如局部 1D/2D 卷积精准；
    2. RB 内 12 个子载波靠全连接拼接而非权重共享卷积，子载波位置平移等变性弱，容易在低样本或高阶 QAM（256/1024-QAM）上落后于 CNN 基线；
    3. 缺乏多尺度局部导频扩散前端，高 SNR 区间易出现 BER 平台。
- **结论**：**技术可行，但性能存在明显天花板**；适合作为“纯 LSTM 替代方案”的对照实验，不建议直接无保护地替代现有 CNN 成为唯一主线。

### 4.3 路线 C：混合型 RB-BiLSTM 接收机（强烈推荐）

- **核心思路**：**取 CNN 的“局域精细分辨率 + 平移等变性”之长，补以 BiLSTM 的“全带宽跨 RB 序列建模 + 严格变长掩码”之优**，具体分为四级：
  1. **RB 内局部导频/特征编码器（Intra-RB Local Encoder）**：
     - 保持全分辨率 `[B, L, S, N_RB, 12, C]`，使用轻量 2D 深度可分离卷积（或 RB 内子载波 1D Conv + 时间 1D Conv）并把 `GroupNorm` 替换为 **`LayerNorm`**（严格逐 RE 归一化，杜绝跨 padding 污染）。
     - 职责：在 RB 内部完成 Comb-2 奇偶子载波精确导频插值，且不压缩 RE 分辨率。
  2. **时间轴轻量 BiLSTM（沿 $S=14$）**：
     - 步长仅 14，计算开销小，一步实现全局时域导频插值与多普勒相位追踪（覆盖 $s=2 \leftrightarrow 11$ 及边缘 $s=0,1,12,13$），弥补 3×3 卷积在时间轴需要多层堆叠才能跨过 9 个符号间隔的不足。
  3. **跨 RB 频域 BiLSTM（Inter-RB Context BiLSTM + 残差/FiLM 回注）**：
     - 对每个 RB 在 12 个子载波维度提取紧凑摘要向量（如 Attention Pooling / 均值+最大值+边界子载波 `k=0, 11` 拼接，得到 `[B*L*S, N_RB, C_rb]`）；
     - 使用 `pack_padded_sequence(lengths=num_rbs)` 送入 1–2 层 **BiLSTM**，沿 $N_{\mathrm{RB}}$ 建立任意带宽的全局频域上下文与跨 RB 边界平滑状态；
     - 通过 **FiLM 调制（$\gamma \odot z + \beta$）+ 残差跳跃连接**回注到全分辨率 `[B, L, S, N_RB, 12, C]` 特征中——既让每个 RB 获得全带宽上下文和邻近 RB 边界信息，又**完全避免 168 RE 信息瓶颈**！
  4. **逐 RE 2×2 MIMO 跨层消息迭代与解码头（Inter-Layer Iterative Detection）**：
     - 保留 3–4 轮逐 RE 空间层间消息传递（与双轴/跨 RB 模块交替或级联），专门负责 2×2 空间流非线性干扰消除；
     - 复用现有的 `symbol_head`、`channel_head` 及调制专属 `bit_heads`（按 `qm` 路由，输出正值=bit 1 的 LLR）。
- **定量估算**：参数量约 **350 K – 600 K**，单步显存与现有模型同量级。
- **结论**：**综合性能最优、风险最低的落地路线**。既兑现了“多 RB 拆分送入 LSTM 实现 RB 自适应”的核心设计意图，又规避了纯 LSTM 的信息瓶颈与高阶 QAM 精度崩塌。

### 4.4 路线 D：分块滑窗 / Overlap-Tile RB-Chunk LSTM（大带宽与硬件部署扩展）

- 当面向 5G NR 满带宽（如 100 MHz / $N_{\mathrm{RB}}=273\sim 275$）或 FPGA/DSP 流式部署，希望显存严格恒定时，可在路线 C 基础上进一步按 $M$ 个 RB 为一个 Chunk（如 $M=16$ 或 $32$，左右各带 1–2 个 RB 重叠保护带），通过传递 LSTM 隐状态 $(h, c)$ 进行流式分块推理。
- 需注意双向模式下仍需在块内或整帧做前向/反向两遍扫描，会引入半帧级缓冲延迟，适合离线或基于 slot 缓冲的基带接收机。

---

## 5. 推荐架构详细设计（路线 C）与关键改造点

### 5.1 端到端架构数据流

```mermaid
flowchart TD
    IN["8 项输入 (rx_grid, dmrs_grid/mask, data_mask, noise_var, qm, code_rate, num_rbs)"]
    NORM["按有效占用 RE 计算 RMS 归一化 + 复数导频共轭匹配"]
    FEAT["RB 自适应证据构造 (修正绝对频域距离 + RB 内子载波位置编码 k mod 12)"]
    LOCAL["RB 内局域编码器 (全分辨率 S x N_RB x 12, LayerNorm + 轻量深度可分离卷积)"]
    TLSTM["时间轴 BiLSTM (沿 OFDM 符号 S=14, 跨 s=2 与 s=11 多普勒插值)"]
    RBPOOL["RB 摘要与边界特征聚合 (均值 + 边界 k=0/11 特征 -> 序列长度 N_RB)"]
    RBLSTM["跨 RB 频域 BiLSTM (pack_padded_sequence 按真实 num_rbs 严格掩码)"]
    FUSE["FiLM 调制 + 全分辨率残差融合 (零信息瓶颈回注至 S x N_RB x 12)"]
    MIMO["逐 RE 2x2 MIMO 跨层消息传递 (3~4 轮空间干扰消除, LayerNorm)"]
    HEADS["多任务输出头 (symbol_head, channel_head, 调制路由 bit_heads)"]
    OUT["掩码输出 (equalized_symbols, bit_logits, log_symbol_var, refined_channel)"]

    IN --> NORM --> FEAT --> LOCAL --> TLSTM
    TLSTM --> RBPOOL --> RBLSTM --> FUSE
    TLSTM --> FUSE
    FUSE --> MIMO --> HEADS --> OUT
```

### 5.2 核心张量形状演化（以默认隐藏维 $C=64$ 为例）

| 阶段 | 张量逻辑形状 | 关键说明 |
| --- | --- | --- |
| 输入 `rx_grid` / `dmrs_grid` | `[B, S, K, 2, 2]` | $K = 12 N_{\mathrm{RB,max}}$（批内最大对齐长度，整除 12） |
| 原始证据 `raw_evidence` | `[B, L=2, S, K, C_in]` | 约 25–33 通道（含 `k % 12` 相对位置，不含绝对 `num_rbs/275`） |
| RB 拆分视图 | `[B, L, S, N_RB, 12, C]` | 将 $K$ 无损重排为 `(N_RB, 12)`，保留全部 RE 分辨率 |
| 时间轴 BiLSTM 输入/输出 | `[B*L*K, S, C]` | 步长 $S=14$，隐维 $C/2=32$（双向拼接回 64），残差连接 |
| 频域 RB 摘要序列 | `[B*L*S, N_RB, C_rb]` | 聚合 RB 内均值 + 边缘子载波特征，$C_{\mathrm{rb}}=64\sim 96$ |
| 跨 RB BiLSTM（Packed） | `PackedSequence(lengths=num_rbs)` | 隐维 $H_f=64$（双向拼接 128），padding RB 严格不参与递推 |
| FiLM / 残差回注 | `[B, L, S, N_RB, 12, C]` | 生成 $(\gamma, \beta) \in \mathbb{R}^{B \times L \times S \times N_{\mathrm{RB}} \times 1 \times C}$ 调制每 RB 内 12 RE |
| 逐 RE 跨层迭代块 | `[B, L, S, K, C]` | 显式聚合另一层状态，完成 2×2 空间解耦，每步乘 `valid_re_mask` |
| 输出 `bit_logits` | `[B, S, K, 2, 10]` | 按 `qm` 路由，正值表示 bit 1，padding 区域严格清零 |

### 5.3 针对本仓库代码的 5 项必做底层修正

无论选择路线 B 还是路线 C，以下 5 项底层改造都是实现**真正 RB 自适应**的前提：

1. **修正 `_nearest_distance` 的跨带宽尺度漂移（[model.py#L149-L180](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/model.py#L149-L180)）**：
   - 将频域距离的分母从 `max(1, K - 1)` 改为**固定物理常数**（如 `12.0`，代表 1 个 RB 宽度），并截断到合理上限（如 `[0, 1]`）。
   - 同时引入 **RB 内子载波相对坐标**（`k % 12` 的正余弦编码或归一化值），显式告诉网络当前 RE 在 RB 内的奇偶位与边界位置（与 Comb-2 DM-RS 格局直接对齐）。
   - 计算距离前需屏蔽无效 padding 区域，防止 padding 长度改变有效区距离。
2. **用 `LayerNorm` 全面替代 `GroupNorm`**：
   - `LayerNorm` 仅在单个 RE 的通道维 $C$ 上归一化，与 $S$ 和 $K_{\mathrm{pad}}$ 完全解耦，彻底消除混合 RB batch 下的统计干扰。
3. **跨 RB BiLSTM 强制使用 `pack_padded_sequence` + `enforce_sorted=False`**：
   - 根据每个样本真实的 `num_rbs` 打包序列送入 `nn.LSTM(..., bidirectional=True, batch_first=True)`；
   - 解包后使用 `rb_mask = arange(max_rbs) < num_rbs[:, None]` 对输出严格清零，确保不同 padding 长度下前向输出和反向梯度达到数值级完全一致（误差 $< 10^{-5}$）。
4. **审慎处理条件向量中的 `num_rbs`**：
   - 建议条件向量仅保留 `[qm / max_bits, code_rate]`（或通过配置项开关控制是否加入 `num_rbs`），避免模型依赖绝对带宽值而在未见 RB 数（如 4 RB、75 RB、275 RB）上过拟合。
5. **AMP 混合精度与数值稳定性保障**：
   - 保持 `rx_complex * dmrs_complex.conj()` 复数匹配与 `RMS` 归一化在 `float32` 下执行（与当前代码一致）；
   - PyTorch cuDNN BiLSTM 在 `float16` AMP 下对较长序列可能出现梯度幅值抖动，继续沿用 `gradient_clip_norm = 1.0` 并在必要时对 BiLSTM 局部关闭 autocast（`torch.amp.autocast(enabled=False)`）以确保高 SNR 稳定收敛。

---

## 6. 性能、复杂度风险与科学验证方案

### 6.1 潜在风险与缓解对策

| 风险项 | 触发场景 | 缓解措施 |
| --- | --- | --- |
| 高阶 QAM（256/1024-QAM）BER 劣于 CNN | RB 摘要过度压缩、缺乏逐 RE 残差或层间迭代不足 | 采用路线 C 保留全分辨率残差主干与 3–4 轮逐 RE 跨层消息传递；监控分 $Q_m$ 的 BER/EVM 曲线 |
| 训练速度显著变慢 | $N_{\mathrm{RB}}=132$ 时 BiLSTM 步数长且层数过深 | 保持 `ResourceGridBatchSampler` 同 RB 分桶减少无效步数；频域 BiLSTM 控制在 1–2 层；避免逐子载波 LSTM |
| 未见 RB 数量外推退化 | 训练集仅 5 档 RB，推理出现 4 RB 或 275 RB | 移除绝对 `num_rbs/275` 特征；采用固定尺度导频距离；在频域 BiLSTM 残差分支引入可学习零初始化缩放因子（LayerScale） |
| 已有检查点不兼容 | 修改架构后加载旧 `joint_dmrs_cgnn_v1` 权重 | 在 `checkpoint.py` 中引入新架构标识（如 `rb_bilstm_hybrid_v1`）与工厂构建器，保持对旧版 CNN 检查点的向后兼容 |

### 6.2 验证“RB 自适应有效”的 4 项必测实验

建议在代码落地后，按以下 4 项指标严格对比新架构与当前 `NeuralPDSCHReceiver` 基线：

1. **全量同分布精度对比（In-Distribution）**：
   - 在现有 112,500 样本数据集的相同 `splits.npz` 测试集上，按 `(MCS/Qm, num_rbs, SNR)` 分组对比：
     - Coded BER（重点观察 $Q_m=8, 10$ 在高 SNR $20\sim 35\text{ dB}$ 是否存在误码平底）；
     - Neural EVM（vs. 传统均衡 EVM）；
     - `channel_loss` 与 `pilot_loss`（验证联合信道估计是否同步受益于跨 RB 平滑）。
2. **未见 RB 泛化测试（Zero-Shot RB Extrapolation & Interpolation）**：
   - **内插实验**：仅用 `num_rbs ∈ {10, 24, 106, 132}` 训练，在未见 `num_rbs = 52` 上零样本评测；
   - **外推实验**：仅用 `num_rbs ∈ {10, 24, 52, 106}` 训练，在未见 `num_rbs = 132`（及 MATLAB 新采集的 `4 RB`、`200 RB`、`275 RB`）上零样本评测。
   - **验收标准**：相比 CNN 基线，新架构在未见大/小 RB 档位上的 BER 退化更小且无明显带边性能塌陷。
3. **混合 RB Batch Padding 严格一致性单元测试**：
   - 构造单元测试：取同一样本（如 `num_rbs=10`），分别单独前向（$K=120$）与混入大样本（`num_rbs=132`, $K=1584$）同批前向，断言两者的有效 RE 输出最大绝对误差 $< 10^{-5}$，且 padding 区域输出严格为 `0.0`、padding 位置对有效区梯度影响严格为 `0.0`。
4. **时延与显存 Benchmark**：
   - 分别测量 `num_rbs ∈ {10, 52, 132, 275}` 在 CUDA（FP16 AMP / FP32）和 CPU 上的单 slot 推理耗时（ms）与峰值显存（MB），评估部署性价比。

---

## 7. 面向本仓库的最小侵入实施清单

如果确定推进该方案，建议严格遵循仓库既有工程边界（无 CSI 泄露、LLR 正值=bit 1、HDF5 轴序自动转换、保持 `unittest` 全绿），按如下步骤分阶段实施：

1. **配置与工厂解耦**：
   - 在 [config/default_2x2.json](file:///d:/CodeFiled/Python/neural_rx_pytorch/config/default_2x2.json) 中新增 `model.architecture` 字段（支持 `"joint_dmrs_cgnn_v1"` 与新建 LSTM 架构并行共存）；
   - 新增 `neural_rx_pytorch/receivers.py` 按架构名统一构建模型，同步更新 [checkpoint.py](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/checkpoint.py)、[train.py](file:///d:/CodeFiled/Python/neural_rx_pytorch/train.py)、[validate.py](file:///d:/CodeFiled/Python/neural_rx_pytorch/validate.py)、[infer.py](file:///d:/CodeFiled/Python/neural_rx_pytorch/infer.py) 与 [count_model_params.py](file:///d:/CodeFiled/Python/neural_rx_pytorch/count_model_params.py)。
2. **优先落地“路线 C 混合 RB-BiLSTM”作为主方案**（同时可通过配置开关消融对比路线 B 纯 BiLSTM）：
   - 新增 `neural_rx_pytorch/lstm_receiver.py`，保持与 `NeuralPDSCHReceiver.forward` 完全一致的 8 项输入和 4 项输出字典契约，从而零改动复用 [engine.py](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/engine.py)、[losses.py](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/losses.py) 与 [metrics.py](file:///d:/CodeFiled/Python/neural_rx_pytorch/neural_rx_pytorch/metrics.py)。
3. **补齐自动化测试（[tests/test_smoke.py](file:///d:/CodeFiled/Python/neural_rx_pytorch/tests/test_smoke.py)）**：
   - 新增变长 RB 混合批次 padding 隔离与梯度反传测试、多调制 $Q_m \in \{2,4,6,8,10\}$ 端到端测试，在 `pytorch_env` 环境下通过 `python -m unittest discover -s tests -v`。
4. **小规模消融先行，再全量训练**：
   - 先在 10% 子集或 10–15 epoch 上快速验证“路线 B 纯 BiLSTM”与“路线 C 混合 RB-BiLSTM”在 256/1024-QAM 下的收敛曲线与单 epoch 耗时，确认无误码平底后再启动 50 epoch 全量训练与未见 RB 外推验证。
