# 双轴 BiLSTM 神经接收机模型结构与公式

本文按 `RBLSTMReceiver` 的实际前向顺序说明输入裁剪、导频特征、两级双向 LSTM、逐 RE 解码和输出。张量形状及参数量采用默认 2×2 配置。 [模型源码](../../neural_rx_pytorch/lstm_receiver.py) · [默认配置](../../config/default_2x2.json)

## 1. 接收任务、记号与默认配置

一个时频资源元素（RE）上的双天线观测可写为下面的复数模型。

$Y_{b,s,k,r}=\sum_{\ell=0}^{L-1}H_{b,s,k,r,\ell}X_{b,s,k,\ell}+N_{b,s,k,r}$

$Y$ 是接收网格，$X$ 是发送符号，$H$ 是从发送空间层 $\ell$ 到接收天线 $r$ 的有效信道，$N$ 是噪声。用 $P_{b,s,k,\ell}$ 表示已知的发送 DM-RS。复数张量通常表示为实部和虚部两个槽，匹配运算转换为复数，线性层和 LSTM 接收实数特征。

模型在逐 RE 投影阶段融合双天线观测及双层导频，在共享的时间和频率状态上读出两个空间层的预测。它沿 OFDM 符号轴传播逐子载波特征，随后沿频率轴以整个 RB 为步长递推，最后回到逐 RE 分辨率。符号、bit、信道三个任务读取同一份最终特征。

| 记号或配置项 | 含义或默认值 |
| --- | --- |
| $B_0,S_0,K_0$ | 前向入口的公共 batch 大小、符号数和子载波数 |
| $B,S,K$ | 裁剪后同尺寸子批的样本数、真实符号数和真实子载波数 |
| $b,s,k,r,\ell$ | 样本、符号、子载波、接收天线、发送空间层索引，从零开始 |
| $M^{\mathrm{p}},M^{\mathrm{d}}$ | 逐层导频掩码和数据掩码 |
| $R,L$ | 2 根接收天线、2 个发送空间层 |
| `rb_width` | 每 RB 固定 12 个子载波 |
| `max_bits_per_symbol` | $Q_{\max}=10$，每层输出的固定 bit 宽度 |
| `supported_qm` | $\mathcal{Q}=\{2,4,6,8,10\}$，每个调制符号的 bit 数 |
| `condition_channels` | $C_{\mathrm{cond}}=16$ |
| `re_channels` | $C_{\mathrm{re}}=32$ |
| `time_hidden` | $H_{\mathrm{t}}=16$，时间 LSTM 每方向隐藏宽度 |
| `rb_hidden` | $H_{\mathrm{rb}}=32$，频率 LSTM 每方向隐藏宽度 |
| `decoder_channels` | $C_{\mathrm{dec}}=64$ |

构造函数只接受双 RX、双空间层。支持的调制集合须非空，每个值须属于候选集合且不超过配置的最大 bit 数。当前架构标识为 `rb_bilstm_v1`，模型工厂按配置选择该类。 [模型工厂](../../neural_rx_pytorch/receivers.py)

## 2. 前向输入、校验与变长分组

| 参数 | 公共形状 | 语义 |
| --- | --- | --- |
| `rx_grid` | `[B0,S0,K0,2,2]` | 末两轴为接收天线、I/Q |
| `dmrs_grid` | `[B0,S0,K0,2,2]` | 末两轴为空间层、已知 DM-RS 的 I/Q |
| `dmrs_mask` | `[B0,S0,K0,2]` | 各层的导频 RE |
| `noise_var` | `[B0]` | 每样本噪声方差 $n_{0,b}$ |
| `data_mask` | `[B0,S0,K0,2]` | 各层的有效数据 RE |
| `qm` | `[B0]` | 每样本的调制 bit 数 $q_b$，整数 |
| `code_rate` | `[B0]` | 每样本的目标码率 $\rho_b$ |
| `num_rbs` | `[B0]` | 每样本的真实 RB 数 $N_{\mathrm{RB},b}$，整数 |
| `num_symbols` | `[B0]` 或 `None` | 每样本的真实 OFDM 符号数 $S_b$，省略时按公共长度处理 |

`forward` 检查 RX 的维数和末两轴，要求两类网格具有相同形状、两类掩码与网格兼容、各元信息都有一个值对应一个样本。传入 `_decode_grid` 前将掩码转成布尔类型。`qm` 是否具有对应的 bit head，在读出阶段检查。

每样本的真实宽度和有效范围为：

$K_b=12N_{\mathrm{RB},b}$

$1\leq S_b\leq S_0,\qquad 1\leq K_b\leq K_0$

代码按 $(S_b,K_b)$ 分组。若只有一个组且覆盖整个公共网格，直接调用 `_decode_grid`。其他情况下按组索引和 `:s,:k` 切片处理。分组裁剪发生在 RMS、导频距离和两级 LSTM 之前，补齐区不会进入这些计算。组内使用普通等长序列，真实矩形内部的非数据位置、导频位置和局部无导频的 RB 仍占据对应序列步。结果按原样本索引写回公共尺寸的零张量，因此四项输出在有效矩形之外均为零。

例如，两个样本分别有 14 个符号、10 RB 和 12 个符号、52 RB，公共网格为 `[2,14,624,...]`。两组实际分别处理 `14×120` 和 `12×624`，频率递推分别走 10 步和 52 步。若直接调用时省略 `num_symbols`，模型会把公共时间长度当成每个样本的真实时间长度。

数据加载器按 RB 数裁剪频率轴，`padded_collate` 在补齐前保留每样本的 `num_symbols`，`forward_batch` 将该字段传给 LSTM。训练用的 RB 分桶减少混合尺寸子批的数量。 [数据加载](../../neural_rx_pytorch/data.py) · [前向入口](../../neural_rx_pytorch/engine.py) · [训练入口](../../train.py)

## 3. RMS、噪声与导频证据

### 3.1 掩码和每样本 RMS

`_decode_grid` 要求同一层的数据与导频 RE 不重合，且每样本每层至少有一个导频。

$M^{\mathrm{d}}_{b,s,k,\ell}M^{\mathrm{p}}_{b,s,k,\ell}=0$

$\sum_{s,k}M^{\mathrm{p}}_{b,s,k,\ell}\geq1$

`occupied` 对两类掩码取并集，并在层轴取逻辑任意。同一 RE 即使占用多个层也只计一次。该检查允许一个层的导频与另一个层的数据位于同一 RE。

$O_{b,s,k}=\mathbf{1}\left\{\sum_{\ell}(M^{\mathrm{d}}_{b,s,k,\ell}+M^{\mathrm{p}}_{b,s,k,\ell})>0\right\}$

`rx.square().sum(-1).mean(-1)` 先加总 I/Q 功率，再对两根接收天线平均。随后只用占用 RE 估计该样本的 RMS。

$p_{b,s,k}=\frac{1}{R}\sum_{r=0}^{R-1}|Y_{b,s,k,r}|^2$

$a_b=\sqrt{\max\left(10^{-8},\frac{\sum_{s,k}O_{b,s,k}p_{b,s,k}}{\sum_{s,k}O_{b,s,k}}\right)}$

导频存在性检查保证分母大于零，代码未另设分母下界。平均功率截断后再开方，因此 RMS 的下界是 $10^{-4}$。同一样本的双天线和整个有效矩形共享一个尺度，RX 在该矩形内全部被归一化。

$\widetilde{Y}_{b,s,k,r}=\frac{Y_{b,s,k,r}}{a_b}$

$\widetilde{n}_{0,b}=\frac{n_{0,b}}{a_b^2}$

噪声方差是功率量，除以 RMS 平方。代码先截断归一化噪声、取自然对数，再裁剪并广播出每 RE 的一个噪声通道。

$\nu_b=\operatorname{clip}\left(\ln\left(\max(\widetilde{n}_{0,b},10^{-8})\right),-20,10\right)$

实数运算下 $\ln(10^{-8})\approx-18.42$，先前的噪声下界已使后续的 $-20$ 下界不生效。最终信道头会恢复接收 RMS，符号头直接输出发送星座尺度的估计。

### 3.2 已知导频清零和复数共轭匹配

模型用逐层导频掩码清除 `dmrs_grid` 中的非导频位置。匹配时对归一化 RX 和已屏蔽导频调用 `.float()`，再由 `_as_complex` 将连续的 I/Q 数据解释成复数。

$P^{\mathrm{mask}}_{b,s,k,\ell}=M^{\mathrm{p}}_{b,s,k,\ell}P_{b,s,k,\ell}$

$A_{b,s,k,r,\ell}=\widetilde{Y}_{b,s,k,r}\left(P^{\mathrm{mask}}_{b,s,k,\ell}\right)^*$

当本层在该 RE 发送已知导频时，匹配积可展开成以下三部分。

$A_{b,s,k,r,\ell}=\frac{H_{b,s,k,r,\ell}}{a_b}|P_{b,s,k,\ell}|^2+\sum_{m\ne\ell}\frac{H_{b,s,k,r,m}}{a_b}X_{b,s,k,m}P^*_{b,s,k,\ell}+\frac{N_{b,s,k,r}}{a_b}P^*_{b,s,k,\ell}$

第一项与本层信道相关，其余项来自其他层及噪声。代码保留这个局部匹配证据，没有导频能量相除、跨 RE 解扩或显式干扰消除。复数 `matched` 形状为 `[B,S,K,R,L]`，拆成 I/Q 后按 RX、层、I/Q 顺序展平为 `[B,S,K,8]`。

### 3.3 导频时间距离和频率距离

`_nearest_distance` 对每个空间层分别计算哪些符号、哪些子载波出现过导频。时间与频率集合是二维导频掩码在相应轴上的投影。

$\mathcal{P}^{\mathrm{t}}_{b,\ell}=\left\{s'\mid\sum_k M^{\mathrm{p}}_{b,s',k,\ell}>0\right\}$

$\mathcal{P}^{\mathrm{f}}_{b,\ell}=\left\{k'\mid\sum_s M^{\mathrm{p}}_{b,s,k',\ell}>0\right\}$

$d^{\mathrm{t}}_{b,s,\ell}=\frac{\min_{s'\in\mathcal{P}^{\mathrm{t}}_{b,\ell}}|s-s'|}{\max(1,S-1)}$

$d^{\mathrm{f}}_{b,k,\ell}=\frac{\min_{k'\in\mathcal{P}^{\mathrm{f}}_{b,\ell}}|k-k'|}{\max(1,K-1)}$

对长度为 $D$ 的一维轴，实现用前缀 `cummax` 得到最近的左侧索引 $i_{\mathrm{L}}$，再用反向 `cummin` 得到最近的右侧索引 $i_{\mathrm{R}}$，均包含当前位置。无左侧或右侧导频分别以 $-D$ 或 $D$ 表示。

$d_i=\frac{\operatorname{clip}\left(\min(i-i_{\mathrm{L}},i_{\mathrm{R}}-i),0,D\right)}{\max(1,D-1)}$

时间距离沿频率广播，频率距离沿时间广播，各为 `[B,S,K,2]`。两个方向可以选到不同导频 RE。例如某位置所在的行和列各有导频，该位置即使不是导频，两种距离仍可同时为零。两项分母使用裁剪后的真实轴长。 [距离函数](../../neural_rx_pytorch/model.py)

## 4. 调度条件与逐 RE 联合投影

### 4.1 条件编码 `condition`

条件支路是一个带偏置的 `Linear(2,16)`，随后执行 SiLU。调制 bit 数除以最大位宽，目标码率直接使用。

$\mathbf{c}_b=\left[\frac{q_b}{Q_{\max}},\rho_b\right]^{\mathsf{T}}$

$\sigma(x)=\frac{1}{1+\exp(-x)}$

$\operatorname{SiLU}(x)=x\sigma(x)$

$\mathbf{h}^{\mathrm{cond}}_b=\operatorname{SiLU}\left(W_{\mathrm{cond}}\mathbf{c}_b+\mathbf{b}_{\mathrm{cond}}\right)$

条件输出 `[B,16]` 在整个样本的时频网格广播。`num_rbs` 决定频率裁剪和 LSTM 步数，`qm` 同时决定 bit head，码率只参与条件投影。

### 4.2 逐 RE 拼接

在最后一轴按以下顺序拼接。每个向量包含双 RX 与双层证据，表中的通道索引从零开始。

| 证据 | 代码表达式 | 通道索引 | 通道数 |
| --- | --- | --- | ---: |
| 双 RX 归一化 I/Q | `rx.flatten(3)` | 0–3 | 4 |
| 两层导频 I/Q | `dmrs.flatten(3)` | 4–7 | 4 |
| 双 RX 与双层的匹配积 I/Q | `torch.view_as_real(matched).flatten(3)` | 8–15 | 8 |
| 逐层导频掩码 | `pilots` | 16–17 | 2 |
| 逐层数据掩码 | `data` | 18–19 | 2 |
| 逐层时间距离 | `time_dist` | 20–21 | 2 |
| 逐层频率距离 | `freq_dist` | 22–23 | 2 |
| 样本共享噪声 | 广播后的 `log_noise` | 24 | 1 |
| 样本共享条件 | 广播后的 `condition` | 25–40 | 16 |

$C_{\mathrm{obs}}=4+4+8+2+2+2+2+1=25$

$C_{\mathrm{ev}}=25+C_{\mathrm{cond}}=41$

用 $\operatorname{IQ}$ 表示按表中顺序展开的实部和虚部，省略右侧特征的位置下标时，证据向量写作：

$\mathbf{e}_{b,s,k}=\operatorname{Concat}\left(\operatorname{IQ}(\widetilde{\mathbf{Y}}),\operatorname{IQ}(\mathbf{P}^{\mathrm{mask}}),\operatorname{IQ}(\mathbf{A}),\mathbf{M}^{\mathrm{p}},\mathbf{M}^{\mathrm{d}},\mathbf{d}^{\mathrm{t}},\mathbf{d}^{\mathrm{f}},\nu_b,\mathbf{h}^{\mathrm{cond}}_b\right)$

### 4.3 `re_projection`

带偏置的 `Linear(41,32)` 与 SiLU 对每个 RE 独立运行，在当前位置融合两个空间层、两根接收天线和条件信息。掩码在拼接后作为数值特征。输出没有单独的空间层轴，并同时送往时间编码器与逐 RE 解码器。

$\mathbf{z}_{b,s,k}=\operatorname{SiLU}\left(W_{\mathrm{re}}\mathbf{e}_{b,s,k}+\mathbf{b}_{\mathrm{re}}\right)$


`evidence` 为 `[B,S,K,41]`，`local` 为 `[B,S,K,32]`。

## 5. 两个 BiLSTM 共用的门控方程

`time_lstm` 和 `rb_lstm` 都是 `nn.LSTM(..., batch_first=True, bidirectional=True)`。默认各用一层，启用偏置，无内部投影和 dropout。两个方向具有各自独立的输入权重、递归权重与偏置。调用时未传入初始状态，PyTorch 为每条序列、每个方向使用零隐状态和零细胞状态。

### 5.1 单方向的门控与状态

定义 $t$ 为当前序列索引，$\pi(t)$ 为该方向上一位置，$\mathbf{x}_t$ 为当前输入。对每个门和候选状态，预激活为：

$\mathbf{a}_{t,g}=W_{\mathrm{ih},g}\mathbf{x}_t+\mathbf{b}_{\mathrm{ih},g}+W_{\mathrm{hh},g}\mathbf{h}_{\pi(t)}+\mathbf{b}_{\mathrm{hh},g},\qquad g\in\{\mathrm{i},\mathrm{f},\mathrm{g},\mathrm{o}\}$

$\mathbf{i}_t=\sigma(\mathbf{a}_{t,\mathrm{i}})$

$\mathbf{f}_t=\sigma(\mathbf{a}_{t,\mathrm{f}})$

$\widetilde{\mathbf{c}}_t=\tanh(\mathbf{a}_{t,\mathrm{g}})$

$\mathbf{o}_t=\sigma(\mathbf{a}_{t,\mathrm{o}})$

$\mathbf{c}_t=\mathbf{f}_t\odot\mathbf{c}_{\pi(t)}+\mathbf{i}_t\odot\widetilde{\mathbf{c}}_t$

$\mathbf{h}_t=\mathbf{o}_t\odot\tanh(\mathbf{c}_t)$

$\odot$ 为逐元素乘法。遗忘门 $\mathbf{f}_t$ 控制保留多少旧细胞状态，输入门 $\mathbf{i}_t$ 控制写入多少候选内容，输出门 $\mathbf{o}_t$ 控制从细胞状态读出的隐表示。若输入宽度为 $A$、每方向隐藏宽度为 $H$，PyTorch 按输入门、遗忘门、候选状态、输出门堆叠每方向的参数。输入矩阵形状为 `[4H,A]`，隐状态矩阵为 `[4H,H]`，输入、隐状态各有一条 `[4H]` 的偏置。

### 5.2 双方向与逐步输出

长度为 $T$ 时，正向按 0 到 $T-1$ 计算，反向按 $T-1$ 到 0 计算。两方向对齐回原序列索引后沿特征轴拼接。

$\pi_{\rightarrow}(t)=t-1$

$\pi_{\leftarrow}(t)=t+1$

$\mathbf{h}^{\mathrm{bi}}_t=\operatorname{Concat}\left(\mathbf{h}^{\rightarrow}_t,\mathbf{h}^{\leftarrow}_t\right)$

模型使用全部位置的 `output`，代码解包为 `time_state, _` 和 `rb_state, _`，最终隐藏状态和细胞状态被丢弃。频率 LSTM 使用时间 LSTM 各位置的输出构造自己的输入序列，并从自身的初始状态开始。

## 6. 时间 BiLSTM `time_lstm`

### 6.1 固定子载波的符号序列

`local.transpose(1, 2)` 将 `[B,S,K,32]` 变为 `[B,K,S,32]`，再合并样本轴和子载波轴得到 `[B×K,S,32]`。第 $bK+k$ 条序列在第 $s$ 步的输入为：

$\mathbf{x}^{\mathrm{t}}_{bK+k,s}=\mathbf{z}_{b,s,k}$

每个样本有 $K$ 条时间序列，每条长度为 $S$。所有序列共用一套时间 LSTM 参数，各自计算隐状态和细胞状态。递归边只连接同一子载波上的不同符号。

### 6.2 双向状态恢复到时频网格

时间 LSTM 输入宽度为 32，每方向隐藏宽度 16。输出先恢复为 `[B,K,S,32]`，再交换时频轴得到 `temporal`，形状为 `[B,S,K,32]`。

$\mathbf{T}_{b,s,k}=\operatorname{Concat}\left(\mathbf{h}^{\mathrm{t},\rightarrow}_{b,k,s},\mathbf{h}^{\mathrm{t},\leftarrow}_{b,k,s}\right)$

两个方向可以利用该子载波上较早和较晚的符号，包括本频点的导频和数据观测。原始局部证据中的 RMS、导频距离等量仍可依赖整个有效矩形。

## 7. RB 打包、投影与频率 BiLSTM

### 7.1 每 12 个子载波组成一步

对同尺寸子批，设 $U$ 为真实 RB 数，$u$ 为 RB 索引，$j$ 为块内偏移。

$U=\frac{K}{12}$

$k=12u+j,\qquad 0\leq j<12$

固定一个样本和一个符号，将同一 RB 内 12 个子载波的时间表示依索引顺序拼接：

$\mathbf{v}_{b,s,u}=\operatorname{Concat}\left(\mathbf{T}_{b,s,12u},\mathbf{T}_{b,s,12u+1},\ldots,\mathbf{T}_{b,s,12u+11}\right)$

对应 `temporal.reshape(batch * symbols, rbs, -1)`，形状为 `[B×S,U,384]`。每个 tone 占一个独立的子向量位置，打包不会执行平均或池化。

### 7.2 频率输入投影 `rb_projection`

$D_{\mathrm{rb,in}}=12(2H_{\mathrm{t}})=384$

$\mathbf{x}^{\mathrm{rb}}_{bS+s,u}=W_{\mathrm{rb}}\mathbf{v}_{b,s,u}+\mathbf{b}_{\mathrm{rb}}$

`Linear(384,64)` 在每个 RB 上使用相同参数，将块内各频点信息投影成一个频率递推输入。该线性层之后直接进入 LSTM，形状为 `[B×S,U,64]`。

### 7.3 频率递推 `rb_lstm`

每个样本的每个符号对应一条频率序列。正向沿 RB 索引递增，反向沿 RB 索引递减。每方向隐藏宽度为 32，拼接后的 RB 表示为：

$\mathbf{R}_{b,s,u}=\operatorname{Concat}\left(\mathbf{h}^{\mathrm{rb},\rightarrow}_{b,s,u},\mathbf{h}^{\mathrm{rb},\leftarrow}_{b,s,u}\right)$

LSTM 输出为 `[B×S,U,64]`，恢复为 `[B,S,U,64]`。一个 RB 可沿同一符号的递推序列访问左右 RB，而每个输入步已包含各频点的时间上下文。每条频率序列执行 $U$ 个步。递推步数只是计算结构的一部分，无法直接推导整体延迟。

频率块由输入网格每连续 12 个位置确定。代码没有显式的绝对 PRB 索引或频率间隔输入。如果调用方把物理上非连续的 RB 紧邻打包，模型会按打包后的相邻关系递推。

## 8. 上下文回填、块内位置与解码

### 8.1 RB 表示回到 RE

`repeat_interleave(12, dim=2)` 把每个 RB 的上下文重复给该符号下的 12 个频点，得到 `[B,S,K,64]`：

$\mathbf{F}^{\mathrm{rb}}_{b,s,k}=\mathbf{R}_{b,s,\lfloor k/12\rfloor}$

同一 RB 内这部分上下文相同。逐 RE 的局部和时间表示仍独立保留。

### 8.2 `offset_embedding`

`arange(carriers) % 12` 生成块内索引，`Embedding(12,4)` 对应一张可训练的位置表。

$j(k)=k\bmod 12$

$\mathbf{p}_k=E_{\mathrm{off}}\bigl[j(k),:\bigr]$

相同的块内位置跨 RB、符号和样本复用同一组参数。查表的 `[K,4]` 结果广播成 `[B,S,K,4]`。

### 8.3 `decoder`

每个 RE 接收按顺序拼接的四部分：本点投影、逐子载波时间状态、所属 RB 上下文、块内位置。

$\mathbf{u}_{b,s,k}=\operatorname{Concat}\left(\mathbf{z}_{b,s,k},\mathbf{T}_{b,s,k},\mathbf{F}^{\mathrm{rb}}_{b,s,k},\mathbf{p}_k\right)$

$D_{\mathrm{dec,in}}=C_{\mathrm{re}}+2H_{\mathrm{t}}+2H_{\mathrm{rb}}+4=32+32+64+4=132$

$\mathbf{d}_{b,s,k}=\operatorname{SiLU}\left(W_{\mathrm{dec}}\mathbf{u}_{b,s,k}+\mathbf{b}_{\mathrm{dec}}\right)$

`decoder` 是逐 RE 的 `Linear(132,64)` 加 SiLU，输出 `decoded` 为 `[B,S,K,64]`。局部和时间支路可为同一 RB 内不同频点保留差异。双向递推、全分配的 RMS 及导频距离共同决定当前模型按完整网格处理。

## 9. 三类输出头与四个返回字段

三个任务从同一份 `decoded` 并行读出。两个空间层由输出通道顺序区分。当前前向直接预测符号、bit 和信道，信道不反馈到两级 LSTM，也未在输出头之间执行显式 LMMSE 或解析软解调。

### 9.1 `symbol_head`

`Linear(64,6)` 输出后重排为 `[B,S,K,2,3]`，每层最后三个槽依次是预测符号实部、虚部、未裁剪的对数方差。

$\mathbf{o}^{\mathrm{sym}}_{b,s,k}=W_{\mathrm{sym}}\mathbf{d}_{b,s,k}+\mathbf{b}_{\mathrm{sym}}$

$\widehat{X}_{b,s,k,\ell}=M^{\mathrm{d}}_{b,s,k,\ell}\left(o^{\mathrm{sym}}_{b,s,k,\ell,0}+\mathrm{j}o^{\mathrm{sym}}_{b,s,k,\ell,1}\right)$

$v_{b,s,k,\ell}=\operatorname{clip}(o^{\mathrm{sym}}_{b,s,k,\ell,2},-10,6)$

`equalized_symbols` 返回连续的实数 I/Q 估计，乘数据掩码后非数据位置为零。它没有硬投影到星座点。`log_symbol_var` 截断后直接返回，在有效矩形内不乘数据掩码。按字段名解释其方差量可写为：

$\widehat{\sigma}^{2}_{b,s,k,\ell}=\exp(v_{b,s,k,\ell})$

实际前向未计算指数，当前损失没有使用 `log_symbol_var`。符号头的方差槽专属权重和偏置没有来自任务损失的直接梯度，因此其数值没有经过方差监督或校准。

### 9.2 `bit_heads`

每种调制有独立的 `Linear(64,2*q)`，默认五套权重分别输出 4、8、12、16、20 个数。`qm.unique().tolist()` 找出子批实际出现的调制阶数。每个 head 仅对自己的样本子集执行，随后把最后一维展开为 `(2,q)`，先空间层、后 bit。

$\mathbf{o}^{(q)}_{b,s,k}=W_q\mathbf{d}_{b,s,k}+\mathbf{b}_q,\qquad q=q_b$

代码先创建固定 $Q_{\max}$ 位宽的零张量，只把预测写到前 $q_b$ 个槽，再乘数据掩码。设 $i$ 是从零开始的 bit 索引：

$\Lambda_{b,s,k,\ell,i}=\begin{cases}M^{\mathrm{d}}_{b,s,k,\ell}\,o^{(q_b)}_{b,s,k,\ell,i},&0\leq i<q_b,\\0,&q_b\leq i<Q_{\max}.\end{cases}$

训练用 BCE，概率读法为 $p(c=1)=\sigma(\Lambda)$，硬判决为 $\widehat{c}=\mathbf{1}\{\Lambda\geq0\}$。正值支持 bit 1，导出字段为 `bit_llr_positive_one`。无效位宽和非数据位置的零填槽不参与判决统计。Bit head 从共享表示直接预测对应 QAM mapper 的 coded bits 软信息，符号、方差和信道输出都未作为该头的输入。

### 9.3 `channel_head`

`Linear(64,8)` 逐 RE 预测 4 个复数有效信道。重排后的末三轴依次为 RX、空间层、I/Q。随后乘回样本的接收 RMS：

$\mathbf{o}^{\mathrm{ch}}_{b,s,k}=W_{\mathrm{ch}}\mathbf{d}_{b,s,k}+\mathbf{b}_{\mathrm{ch}}$

$\widehat{H}_{b,s,k,r,\ell}=a_b\left(o^{\mathrm{ch}}_{b,s,k,r,\ell,0}+\mathrm{j}o^{\mathrm{ch}}_{b,s,k,r,\ell,1}\right)$

`refined_channel` 在有效矩形内部没有乘数据或导频掩码，训练通过对应损失决定哪些位置纳入监督。

### 9.4 返回值

| 键 | 公共 batch 形状 | 有效矩形内的约束 |
| --- | --- | --- |
| `equalized_symbols` | `[B0,S0,K0,2,2]` | 逐层乘数据掩码，最后一轴为 I/Q |
| `bit_logits` | `[B0,S0,K0,2,Qmax]` | 非数据位置和调制位宽之外的 bit 槽为零 |
| `log_symbol_var` | `[B0,S0,K0,2]` | 截断至 $[-10,6]$ |
| `refined_channel` | `[B0,S0,K0,2,2,2]` | 乘回 RMS，末三轴为 RX、空间层、I/Q |

写回混尺寸 batch 时，真实矩形外的四类输出均为零。推理导出将符号和信道的 I/Q 合成复数，同时保存掩码与调度元信息。 [推理入口](../../infer.py)

## 10. 默认张量形状速查

| 代码变量或阶段 | 同尺寸子批的形状 | 说明 |
| --- | --- | --- |
| `occupied`、`rms` | `[B,S,K]`、`[B]` | 占用 RE 与接收尺度 |
| `matched` | `[B,S,K,2,2]`，复数 | 末两轴为 RX 和空间层 |
| `time_dist`、`freq_dist` | 均为 `[B,S,K,2]` | 两层的轴向导频距离 |
| `evidence`、`local` | `[B,S,K,41]`、`[B,S,K,32]` | 25 个观测通道与 16 个条件通道，经投影得 32 维 |
| `time_input`、`time_state` | 均为 `[B×K,S,32]` | 一条时间序列固定一个子载波 |
| `temporal` | `[B,S,K,32]` | 恢复到时频网格 |
| RB 投影前 | `[B×S,U,384]` | 同一符号每 12 个频点有序拼接 |
| `rb_input`、`rb_state` | 均为 `[B×S,U,64]` | 一条频率序列固定一个符号，每步处理一个 RB |
| `rb_context` | `[B,S,K,64]` | 同一 RB 表示复制给块内 12 个频点 |
| `position` | `[B,S,K,4]` | RB 内相对位置嵌入 |
| 解码输入、`decoded` | `[B,S,K,132]`、`[B,S,K,64]` | 四类解码输入拼接后投影 |
| `symbol` | `[B,S,K,2,3]` | 每层有 I/Q 和方差槽 |
| `channel` | `[B,S,K,2,2,2]` | 乘 RMS 前的实数有效信道 |

## 11. 与输出对应的训练损失

`ReceiverLoss` 在前向之外计算，读取符号、bit 和信道结果。以下求和范围为整个 batch 的有效样本和 RE。 [损失源码](../../neural_rx_pytorch/losses.py) · [评估指标](../../neural_rx_pytorch/metrics.py)

### 11.1 有效 bit 的二元交叉熵

用 $c$ 代表目标 coded bit。有效掩码同时检查该空间层是数据位置、该 bit 槽属于当前调制：

$V_{b,s,k,\ell,i}=M^{\mathrm{d}}_{b,s,k,\ell}\mathbf{1}\{i<q_b\}$

$\ell_{\mathrm{BCE}}(\Lambda,c)=\max(\Lambda,0)-c\Lambda+\ln\left(1+\exp(-|\Lambda|)\right)$

$\mathcal{L}_{\mathrm{bit}}=\frac{\sum_{b,s,k,\ell,i}V_{b,s,k,\ell,i}\ell_{\mathrm{BCE}}(\Lambda_{b,s,k,\ell,i},c_{b,s,k,\ell,i})}{\max\left(1,\sum_{b,s,k,\ell,i}V_{b,s,k,\ell,i}\right)}$

代码调用 `binary_cross_entropy_with_logits` 计算逐 bit 损失，再对有效位取均值。译码前 BER 采用同样的有效位条件，但统计的是硬判决错误数。

### 11.2 符号归一化平方误差

$\mathcal{L}_{\mathrm{symbol}}=\frac{\sum_{b,s,k,\ell}M^{\mathrm{d}}_{b,s,k,\ell}\left|\widehat{X}_{b,s,k,\ell}-X_{b,s,k,\ell}\right|^2}{\max\left(10^{-8},\sum_{b,s,k,\ell}M^{\mathrm{d}}_{b,s,k,\ell}\left|X_{b,s,k,\ell}\right|^2\right)}$

代码对 I/Q 分量的平方求和得到复数误差能量，标签为 `tx_symbols`。分子、分母各自在整个 batch 汇总。该损失没有使用预测方差，也没有对能量比例开平方。

### 11.3 可选理想信道监督

若 batch 有 `ideal_channel` 且 `channel_weight` 大于零，数据 RE 上的信道误差为：

$\mathcal{L}_{\mathrm{channel}}=\frac{\sum_{b,s,k,r,\ell}M^{\mathrm{d}}_{b,s,k,\ell}\left|\widehat{H}_{b,s,k,r,\ell}-H^{\mathrm{ideal}}_{b,s,k,r,\ell}\right|^2}{\max\left(10^{-8},\sum_{b,s,k,r,\ell}M^{\mathrm{d}}_{b,s,k,\ell}\left|H^{\mathrm{ideal}}_{b,s,k,r,\ell}\right|^2\right)}$

否则该项为零。传统信道字段 `channel_est` 在评估循环中可用于生成独立的 LMMSE 对照，理想信道损失只读取 `ideal_channel`。 [训练与评估循环](../../neural_rx_pytorch/engine.py)

### 11.4 导频接收信号重构

训练损失用恢复接收尺度的信道预测重构已知导频的 RX 观测。`einsum("bskrl,bskl->bskr", channel, dmrs)` 对层轴求和。设 $U^{\mathrm{p}}$ 为任意层有导频的 RE 掩码：

$\widehat{Y}^{\mathrm{pilot}}_{b,s,k,r}=\sum_{\ell=0}^{L-1}\widehat{H}_{b,s,k,r,\ell}P_{b,s,k,\ell}$

$U^{\mathrm{p}}_{b,s,k}=\mathbf{1}\left\{\sum_\ell M^{\mathrm{p}}_{b,s,k,\ell}>0\right\}$

$\mathcal{L}_{\mathrm{pilot}}=\frac{\sum_{b,s,k,r}U^{\mathrm{p}}_{b,s,k}\left|Y_{b,s,k,r}-\widehat{Y}^{\mathrm{pilot}}_{b,s,k,r}\right|^2}{\max\left(10^{-8},\sum_{b,s,k,r}U^{\mathrm{p}}_{b,s,k}\left|Y_{b,s,k,r}\right|^2\right)}$

损失直接读取 batch 中原始 `dmrs_grid`，依赖数据对非导频分量填零的约定。前向证据构造另外执行了逐层导频屏蔽。若同一 RE 上另一层还发送未知数据，重构只覆盖已知导频分量，原始接收值中可能含有额外贡献。即使缺少理想信道标签，导频重构仍给信道头提供训练信号。

### 11.5 默认损失权重

$\mathcal{L}=\mathcal{L}_{\mathrm{bit}}+0.2\mathcal{L}_{\mathrm{symbol}}+0.05\mathcal{L}_{\mathrm{channel}}+0.05\mathcal{L}_{\mathrm{pilot}}$

## 12. 参数共享与默认参数量

条件映射在样本之间共享，逐 RE 线性层在时频位置间共享。不同子载波共用时间 LSTM，不同符号共用频率 LSTM。两级 LSTM 和各自的两个方向均独立建参，bit head 按调制分别建参。改变输入符号数或 RB 数会改变递推步数，权重形状由配置决定。

输入宽度 $A$、输出宽度 $D$ 的带偏置线性层参数量为：

$P_{\mathrm{linear}}(A,D)=(A+1)D$

输入宽度 $A$、每方向隐藏宽度 $H$ 的单层双向 LSTM 包含两个方向，每方向有四组输入权重、递归权重和两份偏置：

$P_{\mathrm{BiLSTM}}(A,H)=2(4HA+4H^2+4H+4H)=8H(A+H+2)$

| 模块 | 默认尺寸 | 参数量 |
| --- | --- | ---: |
| `condition` | `Linear(2,16)` | 48 |
| `re_projection` | `Linear(41,32)` | 1,344 |
| `time_lstm` | 输入 32，每方向隐藏 16 | 6,400 |
| `rb_projection` | `Linear(384,64)` | 24,640 |
| `rb_lstm` | 输入 64，每方向隐藏 32 | 25,088 |
| `offset_embedding` | 12 行，每行 4 维 | 48 |
| `decoder` | `Linear(132,64)` | 8,512 |
| `symbol_head` | `Linear(64,6)` | 390 |
| `channel_head` | `Linear(64,8)` | 520 |
| `bit_heads` | 输出 4、8、12、16、20，共五套线性层 | 3,900 |
| **总计** | **全部已注册的可训练参数** | **70,890** |

总计包括所有调制 head 以及方差槽参数。剪裁、掩码、归一化统计、张量重排和上下文复制不引入训练参数。
