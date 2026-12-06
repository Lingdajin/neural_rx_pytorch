---
name: magpie-architecture-diagram
description: >-
  调用 nasmagpie MCP 服务器的 Magpie Artifacts 为 PyTorch 神经网络模型绘制交互式/矢量架构结构图（自包含 HTML+SVG），
  并将完整本地副本同步保存至项目根目录 doc/。当用户要求绘制或更新模型结构图，或在修改、新增模型网络结构及相关配置后
  需要同步发布/更新架构图时使用此 skill。
---

# Magpie Artifact 模型结构图生成 Skill（`magpie-architecture-diagram`）

本 skill 用于将仓库中的神经网络源码与默认配置准确转化为结构清晰、零重叠、适应明暗主题的自包含 HTML+SVG 架构图，通过 **`nasmagpie` MCP 服务器**发布为 Magpie Artifact（服务器端持久化），并在项目根目录 **`doc/`** 下同步保存一份完整的 `.html` 副本。

---

## 执行步骤

### 1. 核对源码与配置（严禁臆测）
1. 阅读目标模型源码（如 `neural_rx_pytorch/lstm_receiver.py`、`neural_rx_pytorch/model.py`、`neural_rx_pytorch/receivers.py`）与当前默认配置文件（如 `config/default_2x2.json`）。
2. 逐项列出并交叉核对以下事实：
   - 架构类名与架构标识（如 `RBLSTMReceiver` / `rb_bilstm_v1`、`NeuralPDSCHReceiver` / `joint_dmrs_cgnn_v1`）；
   - 全部前向输入名称、物理含义与张量形状（严禁将 `channel_est` / `ideal_channel` / `traditional_eq` 绘为推理输入）；
   - 预处理 / 归一化 / 掩码逻辑与条件编码 MLP 维度；
   - 特征/证据构造各分项及精确通道总和（校验各分项相加等于总通道数）；
   - 核心骨干的张量轴序（如 `[B, S, K, C]` / `[B, RB, S, ...]` 等）、堆叠次数、每个子模块的精确输入输出维度、归一化方式、激活函数、残差连接与掩码位置；
   - 全部输出头的结构、路由规则及输出张量名称与形状（如 `bit_logits` 正值表示 bit 1）。

### 2. 检查 `nasmagpie` 已有 Artifact（避免覆盖或重复）
1. 调用 `nasmagpie` MCP 服务器的 `magpie-artifacts__list_artifacts` 工具，检查服务器上是否已存在对应模型架构的 Artifact。
2. 若已存在对应 Artifact 并需要更新：
   - **必须先调用 `magpie-artifacts__read_artifact`** 读取其当前内容与最新 `version`；
   - 后续发布更新时传入该 `id` 与读取到的 `version`，防止覆盖更新版本。
3. 若为全新模型架构图，则不传 `id`，发布为新 Artifact。

### 3. 编写自包含 HTML+SVG 结构图并保存本地副本至 `doc/`
1. 遵循 [Artifact 结构图设计规范](./references/artifact_design_guidelines.md) 编写单文件自包含 HTML（`<!doctype html>`），使用内联 CSS、内联 `<svg>` 与轻量 Vanilla JS：
   - **明暗双模与现代视觉层次**：支持 `prefers-color-scheme: light / dark` 自动适配与顶栏手动切换，采用 6 类低饱和语义配色（输入输出 `Sky`、预处理/条件 `Teal`、核心计算 `Indigo`、门控残差 `Amber`、稀疏路由 `Violet`、容器/胶囊 `Slate/Cyan`），配合 SVG 点阵底纹、柔和卡片投影、左侧强调条与等宽张量芯片；
   - **信息骨架与交互体验**：顶部摘要卡含关键指标徽章与操作栏（主题切换、缩放、独立可用 SVG 导出），画布上方附带节点/线型图例栏，底部元信息网格展示子模块参数量占比条与物理层约束；
   - **零穿越圆角正交走线**：使用圆角正交折线（`Q` 圆角拐角）区分主数据流、跨级注入与循环回流，结合双左侧专用轨道、带描边晕环的分叉汇合圆点与跨级提示胶囊，确保**任何连线不穿过标题或模块正文**、无文本截断或重叠；
   - **规范数学排版**：使用标准 HTML 下标/上标（`<sub>`、`<sup>`）或 SVG `<tspan baseline-shift="sub" ...>` 清晰表达数学符号（如 `N_RB`、`log n_0`、`Q_m`），避免缺字形的生僻 Unicode 字符。
2. 将完整自包含 HTML 写入项目根目录 `doc/`（若目录不存在则先创建）：
   - 文件路径：`doc/<model_slug>_architecture.html`（例如 `doc/axial_rb_lstm_architecture.html`、`doc/joint_dmrs_cgnn_architecture.html`）。
   - 确保该本地 HTML 文件零外部 CDN 依赖，可在任意本地浏览器中离线直接打开。

### 4. 调用 `nasmagpie` MCP 发布 Artifact
1. 调用 `nasmagpie` MCP 服务器的 `magpie-artifacts__publish_artifact` 工具：
   - **重要**：由于 `nasmagpie` 运行在远程 NAS 服务器上，无法直接读取本机 Windows 路径，**必须通过 `html` 参数直接传入完整自包含 HTML 字符串**（不要仅传本地 `file_path`）；
   - `title`：简洁标题（2–4 个词或简明模型名称，与页面 `<title>` 一致）；
   - `description`：一句话说明模型名称、版本及核心数据流/拓扑结构；
   - `label`：可选版本标签（不超过 60 字符，如 `v1 · rb_bilstm_v1`）；
   - 更新已有 Artifact 时传入 `id` 和 `version`；新建时省略 `id` 和 `version`。
2. 若内置 MCP 工具发现或握手超时，按全局规范检查 `C:\Users\Admin\.codex\config.toml` 中 `[mcp_servers.nasmagpie]` 的 HTTP MCP 端点直连调用（**严禁**在回复、日志或文件中输出 `Authorization` Bearer 凭据）。

### 5. 校验与交付
1. **源码一致性与静态检查**：
   - 核对本地 `doc/<model_slug>_architecture.html` 与通过 `html` 参数发布的源码完全一致；
   - 检查页面 `<svg>` 视口、`viewBox`、坐标边界、模块维度标注、堆叠层数与通道总数，确认与最新模型源码和默认配置 100% 匹配，无越界或文字遮挡。
2. **确认发布成功**：
   - 检查 `magpie-artifacts__publish_artifact` 返回的 Artifact `id`、`version` 与访问地址（URL）。
3. **向用户交付**：
   - 在回复中同时提供：
     1. `nasmagpie` 返回的 **Artifact 在线地址**；
     2. 本地保存的 **项目 `doc/` 副本可点击文件链接**（`doc/<model_slug>_architecture.html`）。
