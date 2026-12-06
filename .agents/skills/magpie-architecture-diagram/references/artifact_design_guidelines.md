# Magpie Artifact 模型结构图视觉设计与实现规范

本文档作为 `magpie-architecture-diagram` skill 的视觉美学、HTML/SVG 工程实现与 `nasmagpie` MCP 调用参考，旨在让每次发布的模型结构图在视觉质感、信息层次、明暗主题适配、交互可用性与离线一致性上达到**出版级工程图解**水准。

---

## 1. 自包含 HTML、页面骨架与交互基线

1. **严格零外部依赖**：
   - 所有样式（`<style>`）、矢量结构图（内联 `<svg>`）与交互脚本（`<script>`）必须全部内联在同一份 `<!doctype html>` 文件中。
   - **严禁**引用外部字体 CDN、Tailwind CDN、图标库 CDN 或外部图片路径，确保远程 `nasmagpie` Artifact 与本地 `doc/<model_slug>_architecture.html` 在离线环境下表现完全一致。
2. **双模自适应主题（系统跟随 + 手动切换）**：
   - 在 `:root` 声明 `color-scheme: light dark;`，默认通过 `@media (prefers-color-scheme: dark)` 自动适配系统暗色模式；
   - 建议同时支持 `html[data-theme="light"]` / `html[data-theme="dark"]` 覆盖规则，并在顶栏提供 `自动 / 浅色 / 深色` 切换按钮，方便用户在不同环境下随时预览与截图。
3. **现代排版与字号体系**：
   - 正文字体栈：`"Microsoft YaHei", "PingFang SC", "Noto Sans SC", system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`
   - 等宽字体栈（张量形状、算子、通道数、参数量）：`ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", Menlo, monospace`
   - 所有数字指标与表格数据启用 `font-variant-numeric: tabular-nums;`，保证纵向对齐。
4. **推荐页面信息结构**：
   - **顶部摘要卡片（Hero Header）**：模型名称与架构标识徽章（`.mono`）+ 一句话核心机理副标题 + 关键特性标签胶囊（总参数量、核心算子特点、自适应范围、无 CSI 泄露等）+ 紧凑操作栏（`主题切换`、`缩小 / 100% / 放大 / 适应屏宽`、`导出 SVG`）。
   - **交互式结构图画布卡片（Diagram Card）**：顶部集成简洁的**图例栏（Legend Bar）**（说明各类节点颜色与主数据流/证据注入/循环回流线型），下方为带细微点阵背景与清晰缩放舞台的 `<svg id="arch-svg">`；支持可选的节点悬停微高亮（hover 时高亮当前模块并弱化无关连线或展示模块摘要）。
   - **底部结构化元信息网格（Meta Grid）**：
     - **子模块参数量明细表**：为每个子模块附加**等比例可视进度条（Mini Bar）**，直观呈现参数分布权重；
     - **物理层与路由约束表**：列出关键张量约定、路由机制与无泄露保障。

---

## 2. 现代语义配色与层次系统（Light / Dark）

采用**低饱和微染色底面 + 清晰高饱和语义边框/左侧强调条 + 分层投影**，替代早期高饱和纯色平面色块，确保大面积复杂拓扑图依然清爽、通透、主次分明：

### 2.1 页面与画布基础色（Surface Tokens）

| 语义角色 | 浅色模式 (Light) | 暗色模式 (Dark) | 用途说明 |
| :--- | :--- | :--- | :--- |
| `--bg` | `#F4F7FB` | `#090E1A` | 页面底层背景 |
| `--surface` | `#FFFFFF` | `#111827` | 头部卡片、图画布外框、元信息卡片 |
| `--surface-subtle` | `#F8FAFC` | `#162032` | 图例栏、表头、按钮底色 |
| `--canvas-bg` | `#FAFBFD` | `#0D1526` | SVG 内部画布底色（配合 `20×20` 浅色点阵） |
| `--canvas-dot` | `rgba(148, 163, 184, 0.28)` | `rgba(148, 163, 184, 0.18)` | SVG 背景点阵点颜色 |
| `--border` | `#E2E8F0` | `#263349` | 卡片外框与表格分割线 |
| `--fg` / `--fg-sub` / `--fg-muted` | `#0F172A` / `#334155` / `#64748B` | `#F1F5F9` / `#CBD5E1` / `#94A3B8` | 主标题 / 正文与维度 / 辅助注释 |

### 2.2 六类模型元素语义色板

> **视觉层次原则**：前景计算与输入输出节点使用**柔和微阴影 + 左侧（或顶部）`3.5px` 高饱和强调条 + 浅底芯片**；外层分组容器保持**扁平半透明 + 虚线框 + 左上角胶囊标签**，以建立明确的 Z 轴景深对比。

| 元素类别 | 浅色（填充 / 边框 / 强调色） | 暗色（填充 / 边框 / 强调色） | 边框线型 | 适用范围 |
| :--- | :--- | :--- | :--- | :--- |
| **输入 / 输出张量 (`io`)** | `#F0F9FF` / `#7DD3FC` / `#0284C7` | `rgba(14, 165, 233, 0.14)` / `#38BDF8` / `#38BDF8` | 实线 | 顶层输入张量、证据分项胶囊、底层模型输出 |
| **预处理 / 归一化 / 条件 (`prep`)** | `#F0FDFA` / `#5EEAD4` / `#0D9488` | `rgba(20, 184, 166, 0.14)` / `#2DD4BF` / `#2DD4BF` | 实线 | RMS 归一化、有效掩码构建、条件编码 MLP |
| **核心神经计算模块 (`compute`)** | `#EEF2FF` / `#A5B4FC` / `#4F46E5` | `rgba(99, 102, 241, 0.16)` / `#818CF8` / `#818CF8` | 实线 | 特征投影、BiLSTM、空洞卷积、编码器、线性头主体 |
| **门控 / 残差 / 注意力融合 (`gate`)** | `#FFFBEB` / `#FCD34D` / `#D97706` | `rgba(245, 158, 11, 0.14)` / `#FBBF24` / `#FBBF24` | 实线 | 门控机制、缩放残差相加、逐 RE 掩码融合 |
| **稀疏路由 / 多分支切换 (`route`)** | `#F5F3FF` / `#C4B5FD` / `#7C3AED` | `rgba(139, 92, 246, 0.16)` / `#A78BFA` / `#A78BFA` | 实线 | 按 `Q_m` 稀疏路由分支、条件分支选择器 |
| **一级分组容器 (`container`)** | `#F1F5F9` (`0.78`) / `#94A3B8` / `#334155` | `#111C2E` (`0.82`) / `#475569` / `#94A3B8` | 虚线 `6 4` | 证据构造总框、核心重复堆叠 Block（`×3` / `×4` / `×6`） |
| **二级子阶段容器 (`subcontainer`)** | `#FFFFFF` (`0.90`) / `#CBD5E1` / `#475569` | `#162238` (`0.90`) / `#334155` / `#94A3B8` | 虚线 `4 3` | 堆叠 Block 内部串联子阶段（时间轴 / 频域 RB / 跨层交互） |
| **跨级固定证据胶囊 (`pill`)** | `#E0F2FE` / `#38BDF8` / `#0369A1` | `#0F2D42` / `#38BDF8` / `#7DD3FC` | 实线胶囊 | 跨多个模块直连的固定张量标注，替代纵贯全图的长飞线 |

### 2.3 三类连线语义（Wire Semantics）

| 连线类别 | 浅色线色 | 暗色线色 | 线宽与线型 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **主数据流 (`wire-main`)** | `#64748B` | `#94A3B8` | `1.6px` 实线 | 标准前向张量传递与总线分发 |
| **跨级证据 / 条件注入 (`wire-evi`)** | `#0284C7` | `#38BDF8` | `1.5px` 虚线 (`5 3`) 或细实线 | `raw_evidence`、导频特征、`cond` 条件向量的跨层注入 |
| **循环回流 / 残差旁路 (`wire-loop`)** | `#4F46E5` | `#818CF8` | `1.8px` 实线（回流处加方向箭头与胶囊标签） | `×N` 堆叠外轨循环、Block 内相邻子阶段内轨折返 |

---

## 3. SVG 精致工艺与零穿越正交走线准则

### 3.1 节点卡片与容器结构细节

1. **卡片内部三层排版（避免文本堆砌）**：
   - **标题行**：节点名称（加粗 `12–12.5px`，`--fg`），可选在右上角放一个精巧的小型类型角标（如 `BiLSTM`、`MLP`、`Norm`、`Gate`、`Routed`）。
   - **算子/公式行**：简洁算式或操作描述（`10.5–11px`，`--fg-sub`）。
   - **张量维度芯片**：使用等宽字体（`10.2–10.8px`）置于底部居中，建议配一个浅色圆角底槽（`rx="5"`，填充与卡片边框同色系 `12%` 透明度），让 `[B, 2, S, K, 64]` 一眼可读。
   - **留白硬性约束**：卡片左右内边距不少于 `14–16 px`，上下行距充裕，严禁文字贴边或溢出圆角矩形。
2. **容器标题胶囊化**：
   - 一级容器与二级子阶段容器的标题放在左上角，建议采用**序号圆点/小徽章 + 粗体标题 + 等宽维度芯片**的组合（例如圆形底色徽章 `3` + `原始证据构造` + `raw_evidence [B, 2, S, K, 33]`）。
3. **柔和阴影与左侧强调条**：
   - 在 `<defs>` 中定义轻量阴影 `<filter id="card-shadow">`（如 `feDropShadow dx="0" dy="2" stdDeviation="3" flood-opacity="0.08"`），仅应用于前景节点卡片与提示胶囊，**不要**加在虚线容器上。
   - 前景计算卡片可在左侧或顶部绘制一条 `3.5–4 px` 的圆角强调条（使用与卡片对齐的 `<clipPath>` 或细窄 `<rect>`），大幅提升模块边界辨识度。

### 3.2 零穿越正交走线与圆角拐角

1. **圆角正交折线（Rounded Orthogonal Elbows）**：
   - 尽量使用 `r = 6–8 px` 的二次贝塞尔圆角拐角（`L x1 y1 Q x2 y1 x2 y2`）替代生硬尖角，使多分支总线呈现现代电路/论文插图般的流畅美感。
2. **独立导出兼容性（关键工程细节）**：
   - 若页面提供“导出 SVG”功能，**务必将 SVG 所需的样式规则和颜色变量（至少包含默认浅色/当前主题内联变量回退）直接写入 `<svg><defs><style>...</style></defs>...</svg>` 内部**，而非仅写在外部 HTML `<style>` 中。这样用户点击“导出 SVG”后，单独在浏览器、Illustrator 或 Figma 中打开 `.svg` 文件时依然拥有完整的配色、字体与箭头。
3. **证据构造区标题避让**：
   - 容器标题置于左上角；上方所有垂直入线统一落在标题右侧区域，在标题下方预留水平分流轨道后再左右分发至各证据分项。
4. **堆叠 Block 的双左侧专用轨道**：
   - 在外层堆叠容器左边界与内层子阶段容器左边界之间预留 `48–64 px` 走廊：
     - **外轨道**：用于 `State0` 初始状态进入与底部 `×N` 循环回流至首个子阶段；回流线中点放置向上箭头与带背景底框的循环胶囊标签（如 `×3 循环`）；
     - **内轨道**：用于相邻子阶段之间（如时间轴 BiLSTM → 频域 RB BiLSTM → 跨层 MLP）从前阶段末端折返至左侧再水平接入下一阶段，**彻底杜绝连线穿过子阶段标题或模块正文**。
5. **跨级证据用提示胶囊替代长飞线**：
   - 早期特征/条件向量若在多个深层 Block 中重复使用，在目标子块上方放置圆角提示胶囊并用短箭头接入，减少纵贯全图的交叉长线。
6. **分叉汇合圆点与带晕环交叉点**：
   - 分叉/汇合位置绘制圆点（`r = 3.2px`），建议为圆点加 `1.5px` 的画布背景色外描边（`stroke: var(--canvas-bg)`），使交汇点清晰利落。
7. **数学下标与张量形状**：
   - HTML 区域使用 `<sub>` / `<sup>`；SVG `<text>` 中使用 `<tspan baseline-shift="sub" font-size="75%">...</tspan>`（或 `dy="3"` + 复位 `<tspan dy="-3">`），严禁使用易缺字形的 Unicode 下标字符（如 `₀`、`₁`）。

---

## 4. 轻量 HTML+SVG 参考骨架

编写自包含结构图时，可参照以下 CSS Token 与 `<svg>` `<defs>` 骨架组织页面（根据具体模型微调坐标与模块）：

```html
<style>
  :root {
    color-scheme: light dark;
    --bg: #f4f7fb;
    --surface: #ffffff;
    --surface-subtle: #f8fafc;
    --canvas-bg: #fafbfd;
    --canvas-dot: rgba(148, 163, 184, 0.28);
    --border: #e2e8f0;
    --fg: #0f172a;
    --fg-sub: #334155;
    --fg-muted: #64748b;

    /* 6-Role Semantic Palette */
    --io-fill: #f0f9ff;       --io-edge: #7dd3fc;       --io-accent: #0284c7;
    --prep-fill: #f0fdfa;     --prep-edge: #5eead4;     --prep-accent: #0d9488;
    --comp-fill: #eef2ff;     --comp-edge: #a5b4fc;     --comp-accent: #4f46e5;
    --gate-fill: #fffbeb;     --gate-edge: #fcd34d;     --gate-accent: #d97706;
    --route-fill: #f5f3ff;    --route-edge: #c4b5fd;    --route-accent: #7c3aed;
    --cont-fill: rgba(241, 245, 249, 0.78); --cont-edge: #94a3b8;
    --sub-fill: rgba(255, 255, 255, 0.90);  --sub-edge: #cbd5e1;
    --pill-fill: #e0f2fe;     --pill-edge: #38bdf8;     --pill-fg: #0369a1;

    --wire-main: #64748b;
    --wire-evi: #0284c7;
    --wire-loop: #4f46e5;
  }

  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      --bg: #090e1a;
      --surface: #111827;
      --surface-subtle: #162032;
      --canvas-bg: #0d1526;
      --canvas-dot: rgba(148, 163, 184, 0.18);
      --border: #263349;
      --fg: #f1f5f9;
      --fg-sub: #cbd5e1;
      --fg-muted: #94a3b8;

      --io-fill: #0f2537;       --io-edge: #38bdf8;       --io-accent: #38bdf8;
      --prep-fill: #0f2928;     --prep-edge: #2dd4bf;     --prep-accent: #2dd4bf;
      --comp-fill: #1b2042;     --comp-edge: #818cf8;     --comp-accent: #818cf8;
      --gate-fill: #2b210f;     --gate-edge: #fbbf24;     --gate-accent: #fbbf24;
      --route-fill: #241b3d;    --route-edge: #a78bfa;    --route-accent: #a78bfa;
      --cont-fill: rgba(17, 28, 46, 0.82);   --cont-edge: #475569;
      --sub-fill: rgba(22, 34, 56, 0.90);    --sub-edge: #334155;
      --pill-fill: #0f2d42;     --pill-edge: #38bdf8;     --pill-fg: #7dd3fc;

      --wire-main: #94a3b8;
      --wire-evi: #38bdf8;
      --wire-loop: #818cf8;
    }
  }

  :root[data-theme="dark"] {
    /* 同上暗色变量，用于手动切换按钮 */
  }
</style>
```

SVG 内部 `<defs>`（点阵底纹 + 柔和卡片阴影 + 3 类语义箭头）：

```xml
<svg id="arch-svg" viewBox="0 0 1440 1640" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <pattern id="dot-grid" width="20" height="20" patternUnits="userSpaceOnUse">
      <circle cx="10" cy="10" r="1" fill="var(--canvas-dot)" />
    </pattern>
    <filter id="card-shadow" x="-4%" y="-6%" width="108%" height="116%">
      <feDropShadow dx="0" dy="2" stdDeviation="2.5" flood-color="#0f172a" flood-opacity="0.07" />
    </filter>
    <marker id="arrow-main" viewBox="0 0 10 10" refX="8.8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="var(--wire-main)" />
    </marker>
    <marker id="arrow-evi" viewBox="0 0 10 10" refX="8.8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="var(--wire-evi)" />
    </marker>
    <marker id="arrow-loop" viewBox="0 0 10 10" refX="8.8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="var(--wire-loop)" />
    </marker>
  </defs>
  <rect width="1440" height="1640" rx="12" fill="var(--canvas-bg)" />
  <rect width="1440" height="1640" rx="12" fill="url(#dot-grid)" />
  <!-- 图元内容 -->
</svg>
```

---

## 5. `nasmagpie` MCP 调用要点

1. **发布新 Artifact**：
   ```json
   {
     "title": "<简明标题，2-4词>",
     "description": "<一句话说明该模型结构图的架构标识与核心数据流>",
     "label": "<可选版本标签，<=60字符>",
     "html": "<!doctype html>...",
     "toolSummary": "Publish model architecture artifact"
   }
   ```
2. **更新既有 Artifact**（必须先调用 `magpie-artifacts__read_artifact` 获取最新 `version`）：
   ```json
   {
     "id": "<artifact_id>",
     "version": 1,
     "title": "<简明标题>",
     "description": "<更新说明>",
     "label": "<版本标签>",
     "html": "<!doctype html>...",
     "toolSummary": "Update model architecture artifact"
   }
   ```
3. **关键注意事项**：
   - 始终通过 `html` 参数传递完整页面源码（因为 `nasmagpie` 服务位于远程 NAS，无法读取本机 `d:\...` 路径）。
   - 同时将同一份 HTML 写入 `doc/<model_slug>_architecture.html` 作为仓库本地副本。
   - 导出 SVG 按钮应使用纯前端 `Blob` + `<a download="<model_slug>_architecture.svg">` 实现，并在序列化前确保 `<svg>` 内联了所需 `<style>` 与当前颜色变量，确保导出的 `.svg` 可脱离 HTML 独立打开。
