# 神经接收机模型结构与数学原理（当前代码详解）

本文依据当前 `neural_rx_pytorch/model.py` 的实际实现，按前向计算顺序解释 `NeuralPDSCHReceiver` 的模块、张量形状与数学公式，并结合 `losses.py` 说明各输出如何参与训练。数值维度采用 `config/default_2x2.json` 的默认配置；若使用其他训练配置，应以对应检查点旁的配置为准。

本文中的“空间层”是 MIMO 发送层，“迭代”是网络的状态更新轮次，“通道”通常指实数特征通道。三者不能混用。公式中的复数表示用于解释信号含义，网络卷积本身以实数 I/Q 特征执行。

> 对前一张对话结构图的校正：每个空间层的 `dmrs_features` 只有实部、虚部两个通道，应标为 **2 ch**，不是 4 ch。逐项求和后，原始证据实际为 **31 ch**，增强证据为 **63 ch**，迭代更新输入为 **191 ch**；前图的 33/65/193 均应修正。另需补全的实际数据依赖是：原始证据同时进入 PilotEncoder 和增强证据拼接，增强证据同时进入状态初始化和每轮迭代；状态初始化结果进入第 1 轮迭代。以下说明均以代码为准。

## 1. 代码范围与模型定位

### 1.1 对应文件

| 文件 | 本文涉及的作用 |
| --- | --- |
| `neural_rx_pytorch/model.py` | 复数转换、LMMSE 对照、卷积基础块、导频编码器、消息迭代、完整前向与输出头 |
| `config/default_2x2.json` | 默认模型维度、调制集合、迭代次数、损失权重 |
| `neural_rx_pytorch/data.py` | 数据读取、按 RB 裁剪、I/Q 与掩码类型、变长网格补零 |
| `neural_rx_pytorch/losses.py` | bit、符号、可选教师信道、导频重构四项损失 |
| `neural_rx_pytorch/engine.py` | 实际模型输入清单、训练调用、传统均衡对照 |
| `neural_rx_pytorch/metrics.py` | BER 与 EVM 的定义及有效位置筛选 |
| `infer.py` | 推理时的复数还原、输出命名与导出 |
| `neural_rx_pytorch/checkpoint.py` | 架构标识与检查点兼容性检查 |

### 1.2 解决的问题

网络输入接收时频网格、已知 DM-RS、掩码、噪声方差和调度条件，联合输出：均衡符号、bit logits、一个对数符号方差分支以及有效信道估计。

用通信模型解释一个 RE 上的观测，可写为：

$\mathbf{y}_{b,s,k}=\mathbf{H}_{b,s,k}\mathbf{x}_{b,s,k}+\mathbf{n}_{b,s,k}$

其中，接收向量包含两根接收天线，发送向量包含两个空间层，有效信道为两根接收天线到两个空间层的复数映射。该式是物理解释；模型前向不会显式构建数据 RE 上的上述方程并求逆。

当前结构属于基于导频证据、时频卷积和跨层消息传递的联合接收机。它通过训练学习检测与信道表征，而不是先运行传统信道估计器，再把传统均衡结果送入网络修正。

### 1.3 默认超参数

| 配置项 | 符号 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `num_rx_antennas` | $R$ | 2 | 接收天线数 |
| `num_layers` | $L$ | 2 | 空间发送层数 |
| `max_bits_per_symbol` | $Q_{\max}$ | 10 | 输出 bit 槽位上限 |
| `hidden_channels` | $C$ | 64 | 每层隐状态通道数 |
| `condition_channels` | $C_{\mathrm{cond}}$ | 16 | 调度条件嵌入维度 |
| `pilot_channels` | $C_{\mathrm{pilot}}$ | 32 | 导频编码器输出通道数 |
| `num_iterations` | $T$ | 6 | 跨层状态更新轮次 |
| `max_num_rbs` | $N_{\mathrm{RB,max}}$ | 275 | RB 条件归一化分母 |
| `supported_qm` | $\mathcal{Q}$ | `[2,4,6,8,10]` | 支持的每符号 bit 数 |

构造函数明确限制接收天线数和空间层数均为 2。虽然迭代类内部保留单层退化分支，完整 `NeuralPDSCHReceiver` 当前不能通过改一个配置直接切换成其他 MIMO 规模。

## 2. 符号、输入与前向契约

### 2.1 统一符号

| 符号 | 含义 |
| --- | --- |
| $b$ | batch 内样本索引 |
| $s$ | OFDM 符号索引，即时间轴 |
| $k$ | 子载波索引，即频率轴 |
| $r$ | 接收天线索引 |
| $\ell$ | 空间层索引 |
| $B,S,K$ | batch 大小、时间轴长度、频率轴长度 |
| $Y_{b,s,k,r}$ | 原始复数接收网格 |
| $P_{b,s,k,\ell}$ | 已知复数 DM-RS 网格 |
| $M^{\mathrm{p}}_{b,s,k,\ell}$ | 逐层 DM-RS 布尔掩码 |
| $M^{\mathrm{d}}_{b,s,k,\ell}$ | 逐层有效数据布尔掩码 |
| $n_{0,b}$ | 每样本输入噪声方差 |
| $a_b$ | 从占用 RE 估计的接收 RMS 尺度 |
| $\mathbf{E}^{\mathrm{raw}}$ | 原始证据特征 |
| $\mathbf{E}$ | 原始证据与导频特征拼接后的固定证据 |
| $\mathbf{Z}^{(t)}$ | 第 t 轮更新后的逐层隐状态 |

索引默认从零开始。所有时间、频率和层的求和均遍历对应张量范围。掩码在乘法中按零、一数值理解。

### 2.2 八项实际模型输入

`engine.py` 的 `MODEL_INPUTS` 与 `forward` 参数顺序一致：

| 输入 | 默认实数张量形状 | 含义与处理 |
| --- | --- | --- |
| `rx_grid` | `[B,S,K,2,2]` | 倒数第二维为接收天线，末维为 I/Q |
| `dmrs_grid` | `[B,S,K,2,2]` | 倒数第二维为空间层，末维为 I/Q；非导频位置按数据约定为零 |
| `dmrs_mask` | `[B,S,K,2]` | 各层导频所在 RE |
| `noise_var` | `[B]` | 每样本共享于时频网格的噪声方差 |
| `data_mask` | `[B,S,K,2]` | 有效数据位置；导频、补零及其他非数据位置为零 |
| `qm` | `[B]` | 当前调制每符号 bit 数，记作 $q_b$ |
| `code_rate` | `[B]` | 目标编码率，记作 $\rho_b$ |
| `num_rbs` | `[B]` | 分配的 RB 数，记作 $N_{\mathrm{RB},b}$ |

`rx_grid` 与 `dmrs_grid` 虽然数值形状相同，倒数第二维含义不同：前者是接收天线，后者是发送空间层。这也解释了为何 RX 特征必须广播到每层，而 DM-RS 特征已经具有逐层身份。

`mcs_index` 和可选 `snr_db` 属于数据元信息，并未直接送进该模型。`channel_est` 是可选训练教师或诊断信息，不属于上述八项输入。

### 2.3 输入检查

`forward` 显式检查 RX 张量维数及末两维、数据掩码层数、DM-RS 网格与掩码尺寸、数据掩码与导频掩码尺寸、同层数据与导频不重叠、每个样本的每个空间层至少有一个导频，以及调制值属于支持集合。

同层不重叠约束为：

$M^{\mathrm{d}}_{b,s,k,\ell}M^{\mathrm{p}}_{b,s,k,\ell}=0$

每个样本的每层存在导频：

$\sum_{s,k}M^{\mathrm{p}}_{b,s,k,\ell}\geq 1$

这并不要求每一行、每一列都存在导频，也不禁止一个层的数据位置与另一个层的导频位置重合。

这些检查不是所有数据语义的完整证明。例如，`forward` 没有重新把非导频位置的 `dmrs_grid` 清零，也没有把所有元信息范围逐个校验；输入仍需遵守数据格式约定。

## 3. 复数与实数 I/Q 表示

对应函数：`_as_complex`、`_as_real`。

末维长度为 2 的张量表示一个复数：

$z=z_{\mathrm{I}}+\mathrm{j}z_{\mathrm{Q}}$

`_as_complex` 先检查末维，再调用 `contiguous()` 和 `torch.view_as_complex`。它把相邻实部、虚部解释成复数视图，不引入可训练参数。`_as_real` 执行逆向表示转换。

前向中的导频匹配乘积采用显式 `.float()` 后的复数计算，以保留稳定的复数数值路径；绝大多数可学习运算则通过实数 `Conv2d`、`Linear`、`GroupNorm` 完成。

这里不存在专门的复数卷积层。I/Q 通道间的耦合由实数卷积权重学习。

## 4. 占用 RE 与 RMS 归一化

对应代码：`occupied`、`power`、`denominator`、`rms`、`normalized_rx`、`normalized_n0`。

### 4.1 合并两层的数据与导频位置

先在空间层维度做逻辑“任意”，再合并数据和导频：

$O_{b,s,k}=\mathbf{1}\left\{\sum_{\ell}M^{\mathrm{d}}_{b,s,k,\ell}+\sum_{\ell}M^{\mathrm{p}}_{b,s,k,\ell}>0\right\}$

`occupied` 形状为 `[B,S,K]`。同一个 RE 即使在多层上被占用，也只在统计分母中计一次。该处理使补零位置不直接进入平均功率统计。

### 4.2 每个 RE 的接收功率

代码先对 I/Q 平方求和，再对接收天线取平均：

$p_{b,s,k}=\frac{1}{R}\sum_{r=0}^{R-1}\left[\left(Y^{\mathrm{I}}_{b,s,k,r}\right)^2+\left(Y^{\mathrm{Q}}_{b,s,k,r}\right)^2\right]$

因此这里是“每根接收天线平均复数功率”，并非对所有 I/Q 实数分量直接平均，也不是先把天线幅度相加再平方。

### 4.3 每样本一个 RMS

$N_b=\max\left(1,\sum_{s,k}O_{b,s,k}\right)$

$a_b=\sqrt{\max\left(10^{-8},\frac{\sum_{s,k}O_{b,s,k}p_{b,s,k}}{N_b}\right)}$

先对平均功率截断，再开方，所以 RMS 下界为 $10^{-4}$。该尺度对同一样本的两个 RX、两个层及整张网格共享，不是按子载波、按层或按天线分别估计。

### 4.4 同步归一化观测和噪声

$\widetilde{Y}_{b,s,k,r}=\frac{Y_{b,s,k,r}}{a_b}$

$\widetilde{n}_{0,b}=\frac{n_{0,b}}{a_b^2}$

幅度除以 RMS，功率型噪声方差除以 RMS 平方。这样可降低接收增益变化对网络输入尺度的影响。

如果使用第一节的物理模型解释，归一化后的有效信道也随之缩放：

$\widetilde{\mathbf{y}}_{b,s,k}=\frac{\mathbf{H}_{b,s,k}}{a_b}\mathbf{x}_{b,s,k}+\frac{\mathbf{n}_{b,s,k}}{a_b}$

已知发送 DM-RS 本身不除以接收 RMS。最后只有信道输出乘回 RMS；均衡符号属于发送符号域，无需按接收幅度恢复。

## 5. 条件编码 MLP

对应模块：`self.condition`；对应前向变量：`conditions`。

### 5.1 条件向量

$\mathbf{c}_b=\left[\frac{q_b}{Q_{\max}},\rho_b,\frac{N_{\mathrm{RB},b}}{N_{\mathrm{RB,max}}}\right]^{\mathsf{T}}$

默认分别除以 10 和 275，码率保持原值。`num_rbs` 在这里用于提供带宽条件；网格大小由数据张量本身决定，不是由 MLP 生成。

### 5.2 两层全连接映射

SiLU 定义为：

$\operatorname{SiLU}(x)=x\sigma(x)$

$\sigma(x)=\frac{1}{1+\exp(-x)}$

条件嵌入为：

$\mathbf{h}^{\mathrm{cond}}_b=\operatorname{SiLU}\left(\mathbf{W}_2\operatorname{SiLU}(\mathbf{W}_1\mathbf{c}_b+\mathbf{b}_1)+\mathbf{b}_2\right)$

第一层从 3 维变成 16 维，第二层从 16 维变成 16 维，两层都有偏置和后接 SiLU。输出形状先是 `[B,16]`，随后广播为 `[B,2,16,S,K]`。

同一样本的条件向量在所有层、所有 RE 上相同。它通过证据拼接参与后续计算，没有额外的注意力、超网络或独立 FiLM 乘加模块。调制阶数还会在 bit 输出端参与 head 选择。

## 6. 八类原始证据的构造

对应前向：从 `rx_features` 到 `raw_evidence`。

### 6.1 RX 观测：每层 4 ch

`normalized_rx` 从 `[B,S,K,R,2]` 转置为 `[B,R,2,S,K]`，把 RX 和 I/Q 合并为特征通道，再新增空间层维度并广播。

$\mathbf{f}^{\mathrm{rx}}_{b,\ell,s,k}=\left[\operatorname{Re}\widetilde{Y}_{b,s,k,0},\operatorname{Im}\widetilde{Y}_{b,s,k,0},\operatorname{Re}\widetilde{Y}_{b,s,k,1},\operatorname{Im}\widetilde{Y}_{b,s,k,1}\right]^{\mathsf{T}}$

结果为 `[B,2,4,S,K]`。两个层接收到相同的 RX 观测，保留完整双天线信息供每层推断使用。

### 6.2 已知 DM-RS：每层 2 ch

`dmrs_grid.permute(0,3,4,1,2)` 产生 `[B,2,2,S,K]`。

$\mathbf{f}^{\mathrm{dmrs}}_{b,\ell,s,k}=\left[\operatorname{Re}P_{b,s,k,\ell},\operatorname{Im}P_{b,s,k,\ell}\right]^{\mathsf{T}}$

每个空间层只保留本层导频的实部、虚部，所以每层为 2 ch。完整输入中的两层不能在逐层证据里重复计入通道数。

### 6.3 导频掩码：每层 1 ch

$f^{\mathrm{pmask}}_{b,\ell,s,k}=M^{\mathrm{p}}_{b,s,k,\ell}$

通过转置、插入通道轴得到 `[B,2,1,S,K]`。掩码显式告知网络哪些位置是导频证据，避免把“数值为零”和“此处没有导频”完全混为一谈。

### 6.4 RX 与本层导频的共轭匹配：每层 4 ch

对每根 RX 和每个发送层构造乘积，再用该层导频掩码筛选：

$A_{b,s,k,r,\ell}=M^{\mathrm{p}}_{b,s,k,\ell}\widetilde{Y}_{b,s,k,r}P^{*}_{b,s,k,\ell}$

把两根 RX 的复数结果拆成实部、虚部，共得到 4 ch。形状变化为：复数 `[B,S,K,R,L]`，I/Q 实数 `[B,S,K,R,L,2]`，最后 `[B,L,2R,S,K]`。

该乘积把接收观测与已知导频相位关联起来，提供与信道有关的局部证据。将接收信号模型代入，可看出其中还包含其他层及噪声项：

$A_{b,s,k,r,\ell}=M^{\mathrm{p}}_{b,s,k,\ell}\left[\frac{H_{b,s,k,r,\ell}}{a_b}X_{b,s,k,\ell}P^{*}_{b,s,k,\ell}+\sum_{j\neq\ell}\frac{H_{b,s,k,r,j}}{a_b}X_{b,s,k,j}P^{*}_{b,s,k,\ell}+\frac{n_{b,s,k,r}}{a_b}P^{*}_{b,s,k,\ell}\right]$

在本层导频位置，发送符号与本层已知导频对应；但其他层干扰是否抵消取决于实际导频与资源映射。代码没有在这里进行跨 RE 解扩、其他层消除，也没有除以导频能量。因此它是匹配特征，不能普遍等同于完整 LS 信道估计。

### 6.5 最近导频的时间/频率距离：每层 2 ch

对应函数：`_nearest_distance`。它先把二维导频掩码投影到两条轴：

$u^{\mathrm{t}}_{b,s,\ell}=\mathbf{1}\left\{\sum_kM^{\mathrm{p}}_{b,s,k,\ell}>0\right\}$

$u^{\mathrm{f}}_{b,k,\ell}=\mathbf{1}\left\{\sum_sM^{\mathrm{p}}_{b,s,k,\ell}>0\right\}$

时间距离寻找“任意子载波上有本层导频的最近 OFDM 符号”，频率距离寻找“任意 OFDM 符号上有本层导频的最近子载波”。它们分别为：

$d^{\mathrm{t}}_{b,s,\ell}=\frac{\min_{s':u^{\mathrm{t}}_{b,s',\ell}=1}\lvert s-s'\rvert}{\max(1,S-1)}$

$d^{\mathrm{f}}_{b,k,\ell}=\frac{\min_{k':u^{\mathrm{f}}_{b,k',\ell}=1}\lvert k-k'\rvert}{\max(1,K-1)}$

时间距离沿频率广播，频率距离沿时间广播，形成 `[B,L,2,S,K]`：

$\mathbf{f}^{\mathrm{pos}}_{b,\ell,s,k}=\left[d^{\mathrm{t}}_{b,s,\ell},d^{\mathrm{f}}_{b,k,\ell}\right]^{\mathsf{T}}$

这两个通道描述轴向导频覆盖程度，不是到同一个二维导频点的欧氏距离或曼哈顿距离。比如某 RE 所在行有导频、所在列也有导频，则两种距离都可能为零，即使该 RE 自身不是导频。

实现没有构造所有点对距离矩阵，而是使用累计最大值寻找左侧导频位置，反向累计最小值寻找右侧导频位置。对长度为 N 的一维轴，令左、右位置分别为：

$i^{\mathrm{left}}=\max\left(\{j\leq i:u_j=1\}\cup\{-N\}\right)$

$i^{\mathrm{right}}=\min\left(\{j\geq i:u_j=1\}\cup\{N\}\right)$

$d_i=\frac{\operatorname{clip}\left(\min(i-i^{\mathrm{left}},i^{\mathrm{right}}-i),0,N\right)}{\max(1,N-1)}$

前向已保证每样本每层存在导频，因此正常输入下，每条投影轴至少有一个有效导频索引，以上计算等价于最近轴向距离。哨兵值处理一侧没有导频的情况，`max(1,N-1)` 处理轴长为 1 的情况。

### 6.6 数据掩码：每层 1 ch

$f^{\mathrm{dmask}}_{b,\ell,s,k}=M^{\mathrm{d}}_{b,s,k,\ell}$

形状为 `[B,L,1,S,K]`，提供待检测位置与非数据位置的区分。该掩码作为输入特征参与学习，并不会在每个隐层后强制把非数据状态置零。

### 6.7 对数噪声：每层 1 ch

$\nu_b=\operatorname{clip}\left(\ln\left(\max(\widetilde{n}_{0,b},10^{-8})\right),-20,10\right)$

`log()` 为自然对数，随后广播为 `[B,L,1,S,K]`。噪声采用功率归一化后的数值，不是原始噪声方差，也不是 SNR dB。

取对数可压缩数量级。按实数精确运算理解，因为先截断到至少 $10^{-8}$，自然对数下界约为 $-18.42$，所以代码中的 $-20$ 下界通常不会实际触发；上界 10 仍可截断较大值。

### 6.8 调度条件：每层 16 ch

将第五节 MLP 的输出广播到所有空间层和时频位置：

$\mathbf{f}^{\mathrm{cond}}_{b,\ell,s,k}=\mathbf{h}^{\mathrm{cond}}_b$

该嵌入让相同卷积网络可根据调制阶数、目标码率和 RB 数调整特征解释。

### 6.9 按实际顺序拼接与通道核算

代码在 `dim=2`，即特征通道维拼接：

$\mathbf{E}^{\mathrm{raw}}=\operatorname{Concat}_{\mathrm{ch}}\left(\mathbf{f}^{\mathrm{rx}},\mathbf{f}^{\mathrm{dmrs}},f^{\mathrm{pmask}},\mathbf{f}^{\mathrm{match}},\mathbf{f}^{\mathrm{pos}},f^{\mathrm{dmask}},\nu,\mathbf{f}^{\mathrm{cond}}\right)$

| 特征 | 每层通道数 | 默认通道索引，含两端 |
| --- | --- | --- |
| RX I/Q | 4 | 0–3 |
| 本层 DM-RS I/Q | 2 | 4–5 |
| 本层 DM-RS 掩码 | 1 | 6 |
| 本层匹配特征，双 RX I/Q | 4 | 7–10 |
| 时间、频率距离 | 2 | 11–12 |
| 数据掩码 | 1 | 13 |
| 对数噪声 | 1 | 14 |
| 条件嵌入 | 16 | 15–30 |

按照源码表达式逐项求和：

$C_{\mathrm{raw}}=2R+2+1+2R+2+1+1+C_{\mathrm{cond}}$

$C_{\mathrm{raw}}=4+2+1+4+2+1+1+16=31$

**当前源码的精确原始证据通道数是 31，增强证据为 63，迭代输入为 191。**

原始证据形状为 `[B,2,31,S,K]`。每层所需的差异来自本层 DM-RS、导频掩码、匹配特征、距离和数据掩码；共享 RX 与条件嵌入提供共同背景。

## 7. 可分离卷积 SeparableConv2d

对应类：`SeparableConv2d`。它由逐通道的深度卷积和通道混合的逐点卷积组成。

### 7.1 深度卷积：提取时频邻域

设输入形状为 `[N,C_in,S,K]`，这里 N 是合并样本和空间层后的数量。对输入通道 c，采用空洞率 d：

$V_{n,c,s,k}=\sum_{i=-1}^{1}\sum_{j=-1}^{1}D_{c,i,j}U_{n,c,s+di,k+dj}$

对应 `kernel_size=3`、`groups=in_channels`、`padding=dilation`、`bias=False`。每个通道独立执行时频卷积，尚未混合通道。越界位置按默认零填充处理。

步长为 1。对每一维，输出长度保持不变：

$S_{\mathrm{out}}=S+2d-d(3-1)=S$

频率维同理。单层空洞深度卷积的包络大小为：

$r_{\mathrm{single}}=2d+1$

空洞率为 1、2、4 时，其邻域包络分别为 3、5、9。包络扩大不代表单个卷积核内所有位置均被采样，单层仍只有九个空间采样点。

### 7.2 逐点卷积：混合 I/Q 与各种证据通道

$O_{n,o,s,k}=\sum_{c=0}^{C_{\mathrm{in}}-1}W_{o,c}V_{n,c,s,k}+b_o$

对应一个带偏置的 `1×1 Conv2d`。它把输入通道数变为输出通道数，并学习不同 RX、I/Q、导频、噪声和条件之间的组合。

二者顺序严格为深度卷积后逐点卷积，中间没有额外归一化或激活。

### 7.3 参数量

包含偏置的当前可分离卷积参数量为：

$P_{\mathrm{sep}}(A,B)=9A+AB+B$

其中 A 为输入通道数，B 为输出通道数。相应普通带偏置 `3×3` 卷积为：

$P_{\mathrm{dense}}(A,B)=9AB+B$

空洞率改变采样间距，不改变权重数量。可分离结构把大部分跨通道计算放在 `1×1` 卷积中。

## 8. GroupNorm、SiLU 与基础 ConvBlock

对应函数：`_group_count`；对应类：`ConvBlock`。

### 8.1 组数选择

从通道数与 8 的较小者开始递减，找到能整除输出通道数的组数。可写为：

$G(C)=\max\left\{g:1\leq g\leq\min(8,C),\ C\bmod g=0\right\}$

默认 32 通道和 64 通道都采用 8 组，分别为每组 4 个和 8 个通道。

### 8.2 GroupNorm 统计范围

对合并样本轴中的一个元素 n 和一个通道组 g，统计组内所有通道及全部时频位置：

$\mu_{n,g}=\frac{1}{m}\sum_{(c,s,k)\in\Omega_g}U_{n,c,s,k}$

$v_{n,g}=\frac{1}{m}\sum_{(c,s,k)\in\Omega_g}(U_{n,c,s,k}-\mu_{n,g})^2$

$\operatorname{GN}(U)_{n,c,s,k}=\gamma_c\frac{U_{n,c,s,k}-\mu_{n,g(c)}}{\sqrt{v_{n,g(c)}+\epsilon}}+\beta_c$

其中组内元素个数为：

$m=\frac{C}{G}SK$

`nn.GroupNorm` 使用默认的仿射参数与数值稳定项，稳定项为 $\epsilon=10^{-5}$，方差使用总体式，即分母为 m。每个通道有独立缩放、偏置参数。

GroupNorm 不跨 batch 样本计算统计量，也不依赖 BatchNorm 那样的运行均值。由于空间层合并进样本轴，每个空间层单独计算其组归一化统计量，但共享可训练参数。

需要注意，统计范围覆盖整张时频网格，包括被补零或被掩码标记为非数据的区域；它不是掩码归一化。

### 8.3 两次卷积—归一化—激活

设可分离卷积为 SepConv，基础块为：

$\mathbf{U}_1=\operatorname{SiLU}\left(\operatorname{GN}_1\left(\operatorname{SepConv}_{A\rightarrow B,d}(\mathbf{U})\right)\right)$

$\operatorname{CB}_{A\rightarrow B,d}(\mathbf{U})=\operatorname{SiLU}\left(\operatorname{GN}_2\left(\operatorname{SepConv}_{B\rightarrow B,d}(\mathbf{U}_1)\right)\right)$

同一个块内两次深度卷积采用相同空洞率。`ConvBlock` 自身没有残差连接；残差由 PilotEncoder 和 ReceiverIteration 等调用方显式添加。

如果暂不考虑 GroupNorm 的全网格统计依赖，仅看卷积局部路径，两次空洞卷积的包络边长为：

$r_{\mathrm{CB}}=1+4d$

严格从计算依赖看，GroupNorm 已引入同组全网格统计关联，因此该尺寸只能称为“卷积路径的局部感受野包络”，不能作为整个块的严格有限依赖范围。

基础块的可训练参数总数为：

$P_{\mathrm{CB}}(A,B)=P_{\mathrm{sep}}(A,B)+P_{\mathrm{sep}}(B,B)+4B$

末项来自两次 GroupNorm，每次含 B 个缩放及 B 个偏置。

## 9. PilotEncoder：传播稀疏导频证据

对应类：`PilotEncoder`；对应实例：`self.pilot_encoder`。

### 9.1 合并 batch 与空间层

原始证据从 `[B,L,31,S,K]` 重排成 `[B×L,31,S,K]`。这样一套二维卷积权重可以对每个空间层重复使用，不需要为两层分别创建编码器。

PilotEncoder 只沿时频网格运算，不直接跨空间层卷积；显式的跨层交换发生在后续 ReceiverIteration。

### 9.2 初始投影

$\mathbf{P}^{(0)}_{b,\ell}=\operatorname{CB}_{31\rightarrow32,1}(\mathbf{E}^{\mathrm{raw}}_{b,\ell})$

先把 31 个证据通道压缩、融合成 32 个导频感知特征。输入不只是导频，还包含 RX、掩码、噪声和条件，因此编码结果是综合导频上下文特征，而不是一个独立传统信道插值器。

### 9.3 三个残差空洞块

$\mathbf{P}^{(1)}=\mathbf{P}^{(0)}+\operatorname{CB}_{32\rightarrow32,1}(\mathbf{P}^{(0)})$

$\mathbf{P}^{(2)}=\mathbf{P}^{(1)}+\operatorname{CB}_{32\rightarrow32,2}(\mathbf{P}^{(1)})$

$\mathbf{P}^{(3)}=\mathbf{P}^{(2)}+\operatorname{CB}_{32\rightarrow32,4}(\mathbf{P}^{(2)})$

三个块串行执行，具有不同参数；并非并行多尺度分支。逐步扩大空洞率，使稀疏导频附近的信息可沿更大的时频跨度传播，残差路径保留已有表示。

### 9.4 输出归一化与激活

$\mathbf{F}^{\mathrm{pilot}}=\operatorname{SiLU}\left(\operatorname{GN}_{\mathrm{out}}(\mathbf{P}^{(3)})\right)$

输出恢复为 `[B,L,32,S,K]`。

只累计卷积路径，从原始证据到编码输出的最大局部包络边长为：

$r_{\mathrm{pilot}}=1+4(1+1+2+4)=33$

其中第一个 1 是输入 ConvBlock 的空洞率，后三项是三个残差块的空洞率。33 是卷积路径的包络尺寸，仍受实际网格边界和 GroupNorm 全网格统计的前述说明约束。

## 10. 增强证据与状态初始化

### 10.1 保留原始证据的拼接旁路

$\mathbf{E}=\operatorname{Concat}_{\mathrm{ch}}\left(\mathbf{E}^{\mathrm{raw}},\mathbf{F}^{\mathrm{pilot}}\right)$

$C_{\mathrm{evidence}}=31+32=63$

最终证据形状为 `[B,2,63,S,K]`。保留原始证据可让后续更新同时访问直接观测和经过导频传播的高级特征，不必仅依赖压缩后的 PilotEncoder 输出。

### 10.2 初始化每层状态

$\mathbf{Z}^{(0)}_{b,\ell}=\operatorname{CB}_{63\rightarrow64,1}(\mathbf{E}_{b,\ell})$

实现先把证据变成 `[B×L,63,S,K]`，卷积后恢复 `[B,L,64,S,K]`。

状态初始化为一次可学习映射，不是全零状态，也不是传统 LMMSE 符号或信道矩阵的直接复制。

### 10.3 固定证据与动态状态

`evidence` 在循环前只计算一次，六轮中保持相同；每轮变化的是 `state`。因此每次更新都可以重新读取原始 RX、导频相关特征和条件，不用把所有信息都压进上一轮状态。

## 11. ReceiverIteration：跨层消息传递与门控残差

对应类：`ReceiverIteration`。它把每个空间层看作一个节点，每个节点的状态本身是一张 64 通道时频特征图。

消息在同一 RE 对齐的层之间聚合，随后 update 卷积在时频邻域内传播。这里没有注意力分数、信道矩阵作为显式边权，也没有网络内部的矩阵求逆。

### 11.1 每层生成消息

对第 t 轮输入状态：

$\mathbf{m}^{(t)}_{b,\ell,s,k}=\operatorname{SiLU}\left(\mathbf{W}^{(t)}_{\mathrm{m}}\mathbf{Z}^{(t)}_{b,\ell,s,k}+\mathbf{b}^{(t)}_{\mathrm{m}}\right)$

对应 `1×1 Conv 64→64` 后接 SiLU。该变换在每个 RE 上执行通道混合，不直接扩大时频卷积感受野。

同一轮内，所有空间层共享 `message` 的权重。不同轮由不同 `ReceiverIteration` 实例实现，参数不共享。

### 11.2 聚合其他层消息

当层数大于 1 时，代码先对层求和、减掉本层消息，再除以其他层数：

$\overline{\mathbf{m}}^{(t)}_{b,\ell,s,k}=\frac{1}{L-1}\sum_{j\neq\ell}\mathbf{m}^{(t)}_{b,j,s,k}$

默认两层时：

$\overline{\mathbf{m}}^{(t)}_{b,0,s,k}=\mathbf{m}^{(t)}_{b,1,s,k}$

$\overline{\mathbf{m}}^{(t)}_{b,1,s,k}=\mathbf{m}^{(t)}_{b,0,s,k}$

因此每层能够访问另一层的推断状态，学习处理空间复用干扰。平均聚合对其他层的排列不敏感；每层身份由对应的导频证据和掩码提供。

若直接单独使用 `ReceiverIteration` 且只有一层，代码令聚合消息为零；但完整模型构造器仍限制两层。

### 11.3 拼接状态、其他层消息和固定证据

$\mathbf{U}^{(t)}=\operatorname{Concat}_{\mathrm{ch}}\left(\mathbf{Z}^{(t)},\overline{\mathbf{m}}^{(t)},\mathbf{E}\right)$

$C_{\mathrm{update}}=64+64+63=191$

拼接后为 `[B,L,191,S,K]`，随后变为 `[B×L,191,S,K]` 以应用同一更新卷积块。

### 11.4 生成候选增量

$\boldsymbol{\Delta}^{(t)}=\operatorname{CB}^{(t)}_{191\rightarrow64,d_t}(\mathbf{U}^{(t)})$

候选增量综合本层状态、其他层消息及观测证据。它不是直接输出判决符号，而是更新高维隐状态。

### 11.5 候选增量决定门值

$\mathbf{g}^{(t)}=\sigma\left(\operatorname{Conv}^{(t)}_{1\times1,64\rightarrow64}(\boldsymbol{\Delta}^{(t)})\right)$

关键实现细节：`self.gate(delta)` 的输入是候选增量本身，不是旧状态，也不是全部拼接输入。门对每个样本、空间层、通道与 RE 分别给出数值，实数数学意义下位于 0 到 1 之间。

### 11.6 门控残差更新

$\mathbf{Z}^{(t+1)}=\mathbf{Z}^{(t)}+\mathbf{g}^{(t)}\odot\boldsymbol{\Delta}^{(t)}$

符号表示逐元素乘法。候选增量可以为正或负，门只控制增量的作用强度。残差连接保留上一轮状态，并为反向传播提供直接路径。

它具有门控更新的思想，但不是标准 GRU：没有单独 reset gate，也没有按某个门对“旧状态”和“新状态”做互补凸组合。代码执行的就是旧状态加上门控增量。

### 11.7 六轮更新的参数和空洞率

从零开始计数，空洞率为：

$d_t=2^{t\bmod3}$

默认六轮的顺序是 `[1,2,4,1,2,4]`，六个实例具有各自的 message、update 和 gate 权重。

所有层在一轮中先从旧状态统一生成消息，再统一更新。因此这是同步跨层更新，不是先更新第 0 层、再用新第 0 层更新第 1 层。

仅从 update 卷积路径计算，六轮增加的局部包络边长为：

$\Delta r_{\mathrm{iter}}=4(1+2+4+1+2+4)=56$

该数值用于理解局部卷积如何逐轮扩大跨度，不代表可忽略 GroupNorm 的全网格统计关联。

## 12. Symbol head：直接符号回归与对数方差分支

对应模块：`self.symbol_head`。

### 12.1 三通道读出

最终状态变为 `[B×L,64,S,K]`，经过一个默认空洞率为 1 的 ConvBlock 和一个输出 3 通道的 `1×1 Conv`：

$\mathbf{O}^{\mathrm{sym}}=\operatorname{Conv}_{1\times1,64\rightarrow3}\left(\operatorname{CB}_{64\rightarrow64,1}(\mathbf{Z}^{(T)})\right)$

恢复为 `[B,L,3,S,K]`。最后一个卷积后没有 SiLU、Sigmoid 或 Softmax，因此可输出任意实数。

### 12.2 均衡符号

前两个通道直接作为预测符号的实部、虚部：

$\widehat{X}_{b,s,k,\ell}=M^{\mathrm{d}}_{b,s,k,\ell}\left(O^{\mathrm{sym}}_{b,\ell,0,s,k}+\mathrm{j}O^{\mathrm{sym}}_{b,\ell,1,s,k}\right)$

返回的 I/Q 张量 `equalized_symbols` 为 `[B,S,K,2,2]`。数据掩码为零的位置输出零。

这里直接回归发送符号，不执行“LMMSE 结果加网络修正”的残差读出，也没有把符号硬投影到 QAM 星座点。`refined_channel` 并未用于计算该输出。

### 12.3 对数符号方差

第三通道单独取出并裁剪：

$v_{b,s,k,\ell}=\operatorname{clip}(O^{\mathrm{sym}}_{b,\ell,2,s,k},-10,6)$

`log_symbol_var` 形状为 `[B,S,K,2]`，该张量没有再乘 `data_mask`。因此导频和补零位置也可能有数值，使用时应自行按需要筛选。

如果仅按输出名字解释成方差参数，其对应正数为：

$\widehat{\sigma}^{2}_{b,s,k,\ell}=\exp(v_{b,s,k,\ell})$

但是，当前 `ReceiverLoss` 完全没有读取 `log_symbol_var`，没有异方差负对数似然或其他方差监督。上式只是语义解释，不是当前损失实际执行的运算。

具体而言，最后一层符号头卷积第 3 个输出通道的专属权重、偏置没有来自当前任务损失的有效梯度；共享的前级特征仍会被其他损失训练，优化器的权重衰减也可能影响这些参数。因此不能把该输出当作已经训练、校准好的不确定度，不能据此声称当前模型已学习概率方差估计。

## 13. Bit heads：按调制阶数区分的 bit logit 读出

对应模块：`self.bit_heads`，使用 `nn.ModuleDict` 保存五套 head。

### 13.1 每种调制拥有独立 head

对每个支持的 bit 数 q：

$\mathbf{O}^{(q)}=\operatorname{Conv}^{(q)}_{1\times1,64\rightarrow q}\left(\operatorname{CB}^{(q)}_{64\rightarrow64,1}(\mathbf{Z}^{(T)})\right)$

默认 q 为 2、4、6、8、10，对应星座点数：

$M_q=2^q$

它们分别覆盖 QPSK、16QAM、64QAM、256QAM、1024QAM 的 bit 宽度。实际 bit 次序、映射与标签必须和 MATLAB QAM mapper 输入一致。

每套 head 都有自己的 ConvBlock 和最终卷积参数。它不是一个固定 10 通道 head 再简单截取，也不是对所有 QAM 星座点进行 Softmax 分类。

### 13.2 补零到固定 bit 宽度

第 q 个 head 原始输出转置后为 `[B,S,K,L,q]`，`F.pad` 在末轴右侧补零到 10。用带波浪号的输出表示补零结果：

$\widetilde{\mathbf{O}}^{(q)}=\operatorname{PadRight}_{Q_{\max}-q}(\mathbf{O}^{(q)})$

### 13.3 按样本调制选择

$\Lambda_{b,s,k,\ell,j}=M^{\mathrm{d}}_{b,s,k,\ell}\sum_{q\in\mathcal{Q}}\mathbf{1}\{q_b=q\}\widetilde{O}^{(q)}_{b,s,k,\ell,j}$

最终 `bit_logits` 形状固定为 `[B,S,K,2,10]`。同一个 batch 中允许样本具有不同调制阶数。

实际循环会对整个 batch 计算每一种支持的 head，然后用样本级选择掩码相乘求和，并非先把样本分组后只运行各自的 head。因此完整前向的计算成本包含五套 head。

对于某个样本，超过当前 q 的补零 bit 槽位不是真实 bit 输出；非数据 RE 的所有 bit 也不应参与 BER 或监督。

### 13.4 logit 的概率解释与正负号

由于训练采用 `binary_cross_entropy_with_logits`，可以将 logit 解释为：

$p_{b,s,k,\ell,j}=\sigma(\Lambda_{b,s,k,\ell,j})$

在概率估计充分校准的理想情况下：

$\Lambda\approx\ln\frac{P(c=1\mid\text{模型输入})}{P(c=0\mid\text{模型输入})}$

当前判决规则为：

$\widehat{c}=\mathbf{1}\{\Lambda\geq0\}$

正值倾向 bit 1，`infer.py` 因而使用名称 `bit_llr_positive_one`。这是与某些解码器“正值支持 bit 0”的约定相反的符号方向，接入外部解码器时需匹配其定义。

输出由神经网络直接给出，代码没有调用解析 QAM 解调器，也没有用 Symbol head 的符号或方差去计算这些 logits。当前网络输出的是 mapper 输入 coded bits 的软信息，尚未执行完整信道译码。

## 14. Channel head：有效信道读出与尺度恢复

对应模块：`self.channel_head`。

### 14.1 每空间层输出双 RX 的复数信道

$\mathbf{O}^{\mathrm{ch}}=\operatorname{Conv}_{1\times1,64\rightarrow2R}\left(\operatorname{CB}_{64\rightarrow64,1}(\mathbf{Z}^{(T)})\right)$

默认输出 4 通道，对一个空间层分别表示两根接收天线的实部、虚部。其重排顺序为：先 `[B,L,R,2,S,K]`，再转成 `[B,S,K,R,L,2]`。

虽然每层只读出 4 个实数通道，两个空间层合起来仍形成每 RE 的完整 2×2 复数有效信道矩阵。

### 14.2 恢复接收尺度

将读出的归一化信道分量组合为复数，并乘回归一化时使用的 RMS：

$\widehat{H}_{b,s,k,r,\ell}=a_b\left(O^{\mathrm{ch}}_{b,\ell,r,\mathrm{I},s,k}+\mathrm{j}O^{\mathrm{ch}}_{b,\ell,r,\mathrm{Q},s,k}\right)$

返回 `refined_channel` 的 I/Q 形状为 `[B,S,K,2,2,2]`。其天线维在空间层维之前，最后一维仍为 I/Q。

该输出没有数据掩码或导频掩码相乘，因此可在全网格提供数值。训练监督的覆盖位置取决于教师损失和导频损失的掩码。

### 14.3 三类 head 的关系

Symbol、Bit、Channel 三类 head 都直接读取最终隐状态，参数彼此独立，没有“先由 Channel head 输出信道，再做一次 LMMSE，最后解调”的串行计算关系。

联合性来自共享导频编码器、状态与消息迭代，以及多任务损失对共享表示的共同约束。Channel head 输出在训练损失里参与导频重构，但不反馈到本次模型前向的六轮迭代中。

## 15. 完整前向与张量形状核对

### 15.1 计算主线

1. 校验输入形状、掩码关系和支持的调制阶数。
2. 按数据与导频占用 RE 计算每样本 RMS，归一化 RX 和噪声。
3. 构造 RX、DM-RS、掩码、匹配、距离、噪声和条件八类特征。
4. 拼接成每层 31 通道原始证据。
5. PilotEncoder 生成每层 32 通道导频感知特征。
6. 保留原始证据并拼接编码特征，得到 63 通道固定证据。
7. `state_init` 生成每层 64 通道初始状态。
8. 六个独立参数的 ReceiverIteration 依次更新状态，空洞率为 1、2、4、1、2、4。
9. 最终状态并行进入 Symbol、五套 Bit 和 Channel head。
10. 对输出进行数据掩码、bit head 选择、位宽补零、方差裁剪和信道尺度恢复。

### 15.2 默认形状总表

| 阶段 | 张量或模块 | 形状 |
| --- | --- | --- |
| 输入 | `rx_grid` | `[B,S,K,2,2]` |
| 输入 | `dmrs_grid` | `[B,S,K,2,2]` |
| 输入 | `dmrs_mask` / `data_mask` | `[B,S,K,2]` |
| 尺度 | `occupied` / `power` | `[B,S,K]` |
| 尺度 | `rms` / `normalized_n0` | `[B]` |
| 证据 | `rx_features` | `[B,2,4,S,K]` |
| 证据 | `dmrs_features` | `[B,2,2,S,K]` |
| 证据 | `dmrs_mask_features` | `[B,2,1,S,K]` |
| 证据 | `matched_features` | `[B,2,4,S,K]` |
| 证据 | `position_features` | `[B,2,2,S,K]` |
| 证据 | `data_features` | `[B,2,1,S,K]` |
| 证据 | 展开的 `log_n0` | `[B,2,1,S,K]` |
| 证据 | 展开的 `conditions` | `[B,2,16,S,K]` |
| 原始证据 | `raw_evidence` | `[B,2,31,S,K]` |
| 导频编码输入 | `flat_raw` | `[2B,31,S,K]` |
| 导频编码输出 | `pilot_features` | `[B,2,32,S,K]` |
| 增强证据 | `evidence` | `[B,2,63,S,K]` |
| 状态 | `state` | `[B,2,64,S,K]` |
| 每轮拼接 | 未展平 `update_input` | `[B,2,191,S,K]` |
| 每轮卷积输入 | 展平 `update_input` | `[2B,191,S,K]` |
| 候选增量 | `delta`，恢复层维之前 | `[2B,64,S,K]` |
| 最终状态 | `flat_state` | `[2B,64,S,K]` |
| 符号头中间值 | `symbol_output` | `[B,2,3,S,K]` |
| 均衡符号 | `equalized_symbols` | `[B,S,K,2,2]` |
| 对数方差 | `log_symbol_var` | `[B,S,K,2]` |
| bit 输出 | `bit_logits` | `[B,S,K,2,10]` |
| 信道输出 | `refined_channel` | `[B,S,K,2,2,2]` |

## 16. 四项实际训练损失

对应类：`neural_rx_pytorch/losses.py` 中的 `ReceiverLoss`。说明训练目标可以明确：哪些输出受到监督、哪些物理约束确实进入优化。

### 16.1 有效 bit 掩码

bit 索引从零开始，仅当前调制真实存在的 bit 参与损失：

$V_{b,s,k,\ell,j}=M^{\mathrm{d}}_{b,s,k,\ell}\mathbf{1}\{j<q_b\}$

它同时排除非数据 RE 和补齐出来的无效 bit 槽位。

### 16.2 bit 二元交叉熵

设真实 coded bit 为 c，logit 为 Lambda。单个 bit 的损失为：

$\ell_{\mathrm{BCE}}(\Lambda,c)=-c\ln\sigma(\Lambda)-(1-c)\ln(1-\sigma(\Lambda))$

PyTorch 的 `binary_cross_entropy_with_logits` 使用数值稳定实现，可以等价写为：

$\ell_{\mathrm{BCE}}(\Lambda,c)=\max(\Lambda,0)-c\Lambda+\ln(1+\exp(-\lvert\Lambda\rvert))$

整体损失为有效 bit 上的平均：

$\mathcal{L}_{\mathrm{bit}}=\frac{\sum_{b,s,k,\ell,j}V_{b,s,k,\ell,j}\ell_{\mathrm{BCE}}(\Lambda_{b,s,k,\ell,j},c_{b,s,k,\ell,j})}{\max\left(1,\sum_{b,s,k,\ell,j}V_{b,s,k,\ell,j}\right)}$

标签为速率匹配、加扰后与 mapper 输入对齐的 coded bits，不是传输块原始信息 bit。

### 16.3 符号归一化平方误差

设真实发送符号为 X，预测为 Xhat。I/Q 平方和就是复数误差模平方：

$\mathcal{L}_{\mathrm{symbol}}=\frac{\sum_{b,s,k,\ell}M^{\mathrm{d}}_{b,s,k,\ell}\lvert\widehat{X}_{b,s,k,\ell}-X_{b,s,k,\ell}\rvert^2}{\max\left(10^{-8},\sum_{b,s,k,\ell}M^{\mathrm{d}}_{b,s,k,\ell}\lvert X_{b,s,k,\ell}\rvert^2\right)}$

它是整个 batch 的误差能量与参考能量之比，未对每个 RE 单独归一化，也没有开平方。它对应 EVM 的平方形式，不包含 `log_symbol_var`。

### 16.4 可选教师信道损失

若 batch 提供 `channel_est` 且 `channel_weight` 大于零，则计算：

$\mathcal{L}_{\mathrm{channel}}=\frac{\sum_{b,s,k,r,\ell}M^{\mathrm{d}}_{b,s,k,\ell}\lvert\widehat{H}_{b,s,k,r,\ell}-H^{\mathrm{teacher}}_{b,s,k,r,\ell}\rvert^2}{\max\left(10^{-8},\sum_{b,s,k,r,\ell}M^{\mathrm{d}}_{b,s,k,\ell}\lvert H^{\mathrm{teacher}}_{b,s,k,r,\ell}\rvert^2\right)}$

代码使用实部、虚部分别平方再求和，与上述复数模平方一致。数据掩码在 RX 和 I/Q 维广播，所以该项只在有效数据位置监督各 RX 到对应层的信道。

缺少教师信道或该项权重不大于零时，这项损失取零。`channel_est` 的作用是监督标签，而非模型前向先验。

### 16.5 导频物理重构损失

使用恢复尺度后的信道预测和原始已知 DM-RS，跨层相乘求和：

$\widehat{Y}^{\mathrm{pilot}}_{b,s,k,r}=\sum_{\ell=0}^{L-1}\widehat{H}_{b,s,k,r,\ell}P_{b,s,k,\ell}$

对应代码 `einsum("bskrl,bskl->bskr", channel, dmrs)`。合并导频位置掩码为：

$U^{\mathrm{p}}_{b,s,k}=\mathbf{1}\left\{\sum_{\ell}M^{\mathrm{p}}_{b,s,k,\ell}>0\right\}$

再计算接收域归一化误差：

$\mathcal{L}_{\mathrm{pilot}}=\frac{\sum_{b,s,k,r}U^{\mathrm{p}}_{b,s,k}\lvert Y_{b,s,k,r}-\widehat{Y}^{\mathrm{pilot}}_{b,s,k,r}\rvert^2}{\max\left(10^{-8},\sum_{b,s,k,r}U^{\mathrm{p}}_{b,s,k}\lvert Y_{b,s,k,r}\rvert^2\right)}$

这一项提供无需教师信道的物理约束，但不是完整接收似然：没有按噪声方差加权，也不显式消除导频位置可能存在的其他未知信号。

特别是，当一个层的导频 RE 上另一个层仍发送未知数据时，重构式只使用 `dmrs_grid` 中的已知分量，目标接收样本中则可能包含该未知数据干扰。此时不能把重构误差全部归因于信道预测误差；导频设计和数据组织会影响该物理约束的适用程度。

### 16.6 总损失与默认权重

$\mathcal{L}=\lambda_{\mathrm{bit}}\mathcal{L}_{\mathrm{bit}}+\lambda_{\mathrm{symbol}}\mathcal{L}_{\mathrm{symbol}}+\lambda_{\mathrm{channel}}\mathcal{L}_{\mathrm{channel}}+\lambda_{\mathrm{pilot}}\mathcal{L}_{\mathrm{pilot}}$

默认具体为：

$\mathcal{L}=\mathcal{L}_{\mathrm{bit}}+0.2\mathcal{L}_{\mathrm{symbol}}+0.05\mathcal{L}_{\mathrm{channel}}+0.05\mathcal{L}_{\mathrm{pilot}}$

前三类输出经不同任务共同训练共享骨干。当前没有单独的方差损失、解析星座似然损失或 LDPC 译码损失。

## 17. 多 RB、多调制适配与掩码的实际范围

### 17.1 频率长度可变

`data.py` 依据样本 RB 数裁剪子载波轴：

$K_b=12N_{\mathrm{RB},b}$

网络主干使用保持网格尺寸的二维卷积，没有依赖固定 K 的全连接展开层，因此参数可以用于不同长度的子载波轴。这里说明的是结构兼容性；是否在某个带宽上达到足够性能仍取决于训练分布与验证结果。

### 17.2 batch 补零

`padded_collate` 取本 batch 的最大时间和频率长度：

$S_{\mathrm{batch}}=\max_bS_b$

$K_{\mathrm{batch}}=\max_bK_b$

把各样本拷贝到统一大小的零张量中，数据与导频掩码的补齐区域也为零。训练的 `ResourceGridBatchSampler` 按 RB 数分桶，减少不同带宽混合造成的过量补零。

### 17.3 掩码不等于整个网络跳过无效区

| 位置 | 实际掩码作用 |
| --- | --- |
| RMS 统计 | 只统计数据或导频占用 RE |
| 匹配特征 | 逐层导频掩码把非导频乘积清零 |
| 输入证据 | 数据、导频掩码以通道形式交给网络 |
| 隐状态与卷积 | 没有每层显式清零，没有按掩码跳过卷积 |
| GroupNorm | 包含整个补齐后的时频网格，没有掩码统计 |
| 均衡符号输出 | 乘数据掩码 |
| bit 输出 | 乘数据掩码；低阶调制的多余位补零 |
| 对数方差与信道输出 | 未乘数据掩码 |
| bit/符号/教师信道损失 | 仅相应有效数据位置参与 |
| 导频损失 | 仅合并导频掩码位置参与 |

即使某区域 RX 补零，条件嵌入和 log 噪声仍会广播到那里，距离特征也可能非零；卷积偏置、归一化和时频卷积还会继续产生特征。

因此，最终输出和损失屏蔽不保证“改变同批样本导致的补齐尺寸，已有样本预测完全不变”。GroupNorm 统计范围、归一化距离分母和卷积边界上下文都可能受到网格尺寸影响。

### 17.4 多调制适配的两条路径

一条路径是把 q、码率和 RB 数经条件 MLP 注入共享证据；另一条路径是 bit 输出按 q 选择独立 head。码率只作为条件特征，没有在网络里触发真实编码、速率恢复或译码运算。

## 18. 参数共享与可训练参数量

### 18.1 哪些维度共享参数

| 关系 | 是否共享 | 说明 |
| --- | --- | --- |
| 同一卷积的不同时间、频率位置 | 是 | 常规二维卷积权重共享 |
| 同一轮的两个空间层 | 是 | 把空间层合并进 batch 后应用同一模块 |
| 不同样本 | 是 | 使用同一套网络参数 |
| PilotEncoder 的三个残差块 | 否 | 三个独立 ConvBlock |
| 六轮 ReceiverIteration | 否 | 六个独立模块，不是反复调用同一参数模块 |
| 不同调制 bit head | 否 | 每个 q 均有独立 ConvBlock 和最终卷积 |
| Symbol / Bit / Channel head | 否 | 各自读出模块独立，共享前面的最终状态 |

### 18.2 通用参数量表达式

线性层参数量为输入乘输出加输出偏置，条件 MLP 为：

$P_{\mathrm{cond}}=3C_{\mathrm{cond}}+C_{\mathrm{cond}}+C_{\mathrm{cond}}^2+C_{\mathrm{cond}}$

导频编码器为：

$P_{\mathrm{pilot}}=P_{\mathrm{CB}}(C_{\mathrm{raw}},C_{\mathrm{pilot}})+3P_{\mathrm{CB}}(C_{\mathrm{pilot}},C_{\mathrm{pilot}})+2C_{\mathrm{pilot}}$

一轮 ReceiverIteration 为两套带偏置的状态 `1×1` 卷积，再加更新 ConvBlock：

$P_{\mathrm{iter}}=2(C^2+C)+P_{\mathrm{CB}}(2C+C_{\mathrm{evidence}},C)$

最终输出 o 通道的读出头为：

$P_{\mathrm{head}}(o)=P_{\mathrm{CB}}(C,C)+Co+o$

上述计数包含卷积、线性层偏置和 GroupNorm 仿射参数；激活、reshape、广播、掩码、距离和 RMS 计算均无可训练参数。

### 18.3 默认精确计数

以下按源码实际 31/63/191 通道计算：

| 模块 | 可训练参数数目 |
| --- | ---: |
| 条件 MLP | 336 |
| PilotEncoder | 11,287 |
| 状态初始化 | 9,655 |
| 单轮 ReceiverIteration | 27,319 |
| 六轮 ReceiverIteration 合计 | 163,914 |
| Symbol head | 9,923 |
| bit head，q=2 | 9,858 |
| bit head，q=4 | 9,988 |
| bit head，q=6 | 10,118 |
| bit head，q=8 | 10,248 |
| bit head，q=10 | 10,378 |
| Channel head | 9,988 |
| **总计** | **255,693** |

这些数值是依据层定义进行的结构参数计数，不是某个已加载检查点的性能结果。总参数量不随网格长度、batch 大小和空洞率改变，但会随隐藏通道数、迭代次数、条件维度和支持的 bit head 集合改变。

## 19. 评估量与推理导出

### 19.1 coded-bit BER

使用与 bit 损失相同的有效位掩码：

$\operatorname{BER}=\frac{\sum_{b,s,k,\ell,j}V_{b,s,k,\ell,j}\mathbf{1}\{\widehat{c}_{b,s,k,\ell,j}\neq c_{b,s,k,\ell,j}\}}{\max\left(1,\sum_{b,s,k,\ell,j}V_{b,s,k,\ell,j}\right)}$

`metrics.py` 使用 float64 计数，避免 AMP float16 下有效 bit 数过大造成溢出。跨 batch 累积错误数和总 bit 数后再相除，而不是简单平均各 batch 的 BER。

这是译码前 coded-bit BER，不是信道译码后传输块 BER 或 BLER。

### 19.2 EVM

$\operatorname{EVM}=\sqrt{\frac{\sum_{b,s,k,\ell}M^{\mathrm{d}}_{b,s,k,\ell}\lvert\widehat{X}_{b,s,k,\ell}-X_{b,s,k,\ell}\rvert^2}{\max\left(10^{-12},\sum_{b,s,k,\ell}M^{\mathrm{d}}_{b,s,k,\ell}\lvert X_{b,s,k,\ell}\rvert^2\right)}}$

代码按全评估集累计误差能量和参考能量后开方；训练脚本显示百分比时再乘 100。EVM 不会在统计前把预测值吸附到理想 QAM 星座。

### 19.3 推理输出对应

| 模型字典键 | `infer.py` 导出键 | 处理 |
| --- | --- | --- |
| `equalized_symbols` | `equalized_symbols` | 把末轴 I/Q 合成复数，形状 `[B,S,K,L]` |
| `refined_channel` | `refined_channel` | 把末轴 I/Q 合成复数，形状 `[B,S,K,R,L]` |
| `bit_logits` | `bit_llr_positive_one` | 保留实数与固定 bit 宽度 |
| `log_symbol_var` | `log_symbol_variance` | 保留裁剪后的实数输出 |

推理同时导出掩码及调制、RB 等元信息，供调用方筛选有效 RE 和 bit。`model.eval()` 与 `torch.no_grad()` 用于推理，网络没有 Dropout 或 BatchNorm 运行统计路径。

## 20. 传统 LMMSE 对照与当前网络的边界

### 20.1 辅助函数的计算

`model.py` 保留 `lmmse_equalize`，它使用外部 `channel_est` 与原始接收网格求传统线性均衡结果：

$\widehat{\mathbf{x}}^{\mathrm{LMMSE}}=\left(\mathbf{H}^{\mathsf{H}}\mathbf{H}+n_0\mathbf{I}\right)^{-1}\mathbf{H}^{\mathsf{H}}\mathbf{y}$

该表达式使用白噪声、单位符号协方差形式；代码没有传入一般非单位发送符号协方差。实际执行为 `torch.linalg.solve`，求解线性方程而不是显式构造逆矩阵；噪声先截断到至少 $10^{-8}$。

如果提供有效 RE 掩码，再对输出进行屏蔽。`engine.py` 在 batch 未提供 `traditional_eq`、但含有 `channel_est` 时，用这个函数生成传统 EVM 对照。

### 20.2 与模型前向的关系

该函数不在 `NeuralPDSCHReceiver.forward` 中调用，不提供初始符号、原始证据或网络输出残差基线。没有教师信道时，模型仍可以基于 RX 和 DM-RS 运行。

`checkpoint.py` 将当前架构标记为 `joint_dmrs_cgnn_v1`，并检查加载权重是否属于此结构。旧 LMMSE 辅助结构的检查点不能因为同为 64 隐通道就直接加载。

## 21. 阅读和复现时应保留的实现结论

1. **精确证据维度是 31 → 63 → 191。** 分别对应逐层原始证据、加入 32 通道 PilotEncoder 后的固定证据、拼接两份 64 通道动态信息后的更新输入。
2. **每个 RE 的 RX 特征是双天线共享观测，每层 DM-RS 特征只有本层 I/Q。** 两个形状相同的输入不代表相同的轴语义。
3. **导频匹配只是共轭乘积与掩码。** 不能把它称为已经完成的 LS、LMMSE 或完整多端口导频解扩。
4. **PilotEncoder 只传播逐层时频证据，跨层显式交换发生在 ReceiverIteration。** 六轮参数独立，同轮跨空间层共享。
5. **门控输入是候选增量。** 当前更新为旧状态加门控增量，和标准 GRU 方程不同。
6. **三个任务 head 并行读取最终状态。** 信道输出不进入显式均衡，符号输出及方差也不进入 bit head。
7. **符号直接回归，bit logits 直接预测。** 网络内部没有星座硬判决、解析软解调或信道译码。
8. **对数符号方差分支存在，但没有对应训练目标。** 不应把导出的数值当作已校准置信度。
9. **掩码明确限制统计、输出和损失的特定位置，但未隔离所有隐层计算。** 特别是 GroupNorm 及广播条件仍覆盖整张网格。
10. **上述是代码结构与计算原理，不是实际性能保证。** 不同 MCS、RB、SNR、信道或导频设计上的表现，需结合对应配置、权重和独立验证结果判断。
