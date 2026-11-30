---
name: model-architecture-diagram
description: >-
  为 PyTorch 神经网络模型绘制统一视觉风格的架构结构图（高清 PNG + 可编辑 SVG）并输出到项目 doc/ 目录。
  当用户要求绘制或更新模型结构图，或在修改、新增模型网络结构及相关配置后需要同步生成最新模型结构图存入 doc/ 目录时使用此 skill。
---

# 模型结构图生成 Skill（`model-architecture-diagram`）

本 skill 用于将仓库中的神经网络源码与默认配置准确转化为排版统一、零重叠、无缺字的出版级结构图（`.png` + `.svg`），并统一存入项目根目录下的 `doc/` 目录。

---

## 执行步骤

### 1. 核对源码与配置（严禁臆测）
1. 阅读目标模型源码（如 `neural_rx_pytorch/lstm_receiver.py`、`neural_rx_pytorch/model.py`、`neural_rx_pytorch/receivers.py`）与当前默认配置文件（如 `config/default_2x2.json`）。
2. 逐项列出并交叉核对以下事实：
   - 架构类名与架构标识（如 `AxialRBLSTMReceiver` / `rb_axial_bilstm_v1`）；
   - 全部前向输入名称与张量形状；
   - 预处理 / 归一化 / 掩码逻辑与条件编码 MLP 维度；
   - 特征/证据构造各分项及精确通道总和（校验各分项相加等于总通道数）；
   - 核心骨干的张量轴序（如 `[B, 2, S, K, C]` 或 `[B, 2, C, S, K]`）、堆叠次数、每个子模块的精确输入输出维度、归一化方式、激活函数、残差缩放与掩码位置；
   - 全部输出头的结构、路由规则及输出张量名称与形状。

### 2. 规划布局与配色
- 遵循 [排版与路由规范](./references/layout_guidelines.md) 规划各行高度与模块坐标：
  - 顶层输入、证据分项、底层输出使用浅青色圆角框；
  - 计算模块使用鼠尾草绿圆角框；
  - 证据构造与核心重复堆叠模块使用浅蓝虚线容器，内部子阶段使用浅冰蓝虚线容器；
  - 采用正交折线 + 汇合圆点走线，并利用左侧双轨（外轨 `State0`/循环回流，内轨子阶段间折返）确保**任何连线均不穿过标题或模块正文**。

### 3. 编写脚本并渲染到 `doc/`
1. 在临时目录（例如会话 `scratch/` 目录）编写绘图脚本，导入本 skill 提供的复用绘图库 [diagram_primitives.py](./scripts/diagram_primitives.py)，避免在仓库中遗留一次性脚本。
2. 全部含 LaTeX 下标/符号的字符串必须使用 `r"..."` 原始字符串和直立 `mathtext`（如 `r"log $n_0$"`、`r"$N_{RB}$"`、`r"$\Delta_t$"`），禁止使用易缺字形的 Unicode 下标字符（如 `₀`）。
3. 使用项目指定的 Python 环境（如 `D:\Anaconda_envs\envs\pytorch_env\python.exe`）运行脚本，通过 `save_diagram()` 将结果同时导出到项目根目录 `doc/` 下：
   - 位图：`doc/<model_slug>_architecture.png`（DPI 240）
   - 矢量图：`doc/<model_slug>_architecture.svg`
   - 若对应架构已有旧图，则覆盖更新为最新版本；若为新增架构，则以清晰的新架构名（如 `axial_rb_lstm_architecture`）命名存放。

### 4. 强制验证与视觉审查
1. **零告警检查**：确认脚本退出码为 `0`，且标准输出/错误中**无任何 `UserWarning`（如缺字形）或 `SyntaxWarning`**。
2. **目视审查**：必须调用 `read_file` 打开生成的 `doc/<model_slug>_architecture.png` 进行逐区检查：
   - 核对无方块缺字（`□`）、无文本截断或溢出边框；
   - 核对无连线穿过标题或模块正文，分叉/汇合清晰；
   - 核对所有通道数、张量形状、堆叠次数与最新源码和配置完全一致。
3. 若发现任何排版或标注问题，必须修正脚本并重新渲染、再次用 `read_file` 审查，直至完全无误。
