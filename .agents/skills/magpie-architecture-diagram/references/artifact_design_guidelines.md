# Magpie Artifact 模型结构图设计规范参考

本文档作为 `magpie-architecture-diagram` skill 的视觉排版、HTML/SVG 实现与 `nasmagpie` MCP 调用参考，确保每次通过 Magpie Artifacts 绘制并同步至 `doc/` 的模型结构图在可读性、一致性和离线可用性上保持高质量。

---

## 1. 自包含 HTML 与明暗主题规范

1. **零外部依赖**：
   - 所有样式（`<style>`）、矢量图（内联 `<svg>`）与轻量交互脚本（可选 `<script>`，如缩放/复制/导出 SVG）均必须内联在同一份 HTML 中。
   - 不引用外部字体 CDN、外部 JS/CSS 库或外部图片路径，确保服务器上的 Artifact 与本地 `doc/<model_slug>_architecture.html` 表现完全一致。
2. **明暗主题自适应**：
   - 在 `:root` 中声明 `color-scheme: light dark;`，并通过 `@media (prefers-color-scheme: dark)` 适配暗色主题。
   - 推荐字体栈：
     - 正文：`"Microsoft YaHei", "PingFang SC", "Noto Sans SC", system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`
     - 张量形状/维度/标识：`ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", Menlo, monospace`

---

## 2. 视觉语义配色参考

可在明暗主题下通过 CSS 变量映射以下语义色板，保持与仓库既有架构图一致的视觉层次：

| 元素类别 | 浅色填充 / 边框 | 暗色建议 | 线型 | 适用范围 |
| :--- | :--- | :--- | :--- | :--- |
| **输入 / 输出 / 证据分项** | `#CEF4FC` / `#8BD0E0` | 深青蓝半透明填充 / `#38BDF8` 边框 | 实线 | 顶层输入张量、证据分项胶囊、底层模型输出 |
| **核心计算模块** | `#9EC980` / `#7AA85D` | 深苔绿填充 / `#4ADE80` 边框 | 实线 | 归一化、条件 MLP、编码器、BiLSTM/Conv 子块、输出头 |
| **一级分组容器** | `#DFECF8` / `#84A3C0` | 深石板蓝填充 / `#60A5FA` 边框 | 虚线 (`stroke-dasharray`) | 证据构造总框、核心重复堆叠 Block（如 `×3` / `×4` / `×6`） |
| **二级子阶段容器** | `#EEF5FC` / `#A3BDD6` | 深灰蓝填充 / `#93C5FD` 边框 | 虚线 (`stroke-dasharray`) | 堆叠 Block 内部串联子阶段（时间轴 / RB 频域 / 跨层交互） |
| **跨级固定证据提示胶囊** | `#E5F6FD` / `#78B7CC` | 深青灰填充 / `#38BDF8` 边框 | 实线 | 跨多个模块直连的固定张量标注，替代纵贯全图的长飞线 |
| **连接线与汇合点** | 线框 `#5A7A99` | `#94A3B8` | 实线 | 正交折线、总线箭头与分叉汇合圆点 |

---

## 3. 零穿越正交走线与排版准则

绘制神经网络数据流与内部拓扑 `<svg>` 时，应遵守以下布局硬性约束：

1. **精确 `viewBox` 与留白**：
   - 使用固定的逻辑坐标系（例如 `viewBox="0 0 1440 1200"`），设置 `width: 100%; height: auto; display: block;`，保证在桌面与窄屏下均可完整等比缩放。
   - 节点内文字左右留白至少 `14–18 px`，上下行距充裕，严禁文字贴边或溢出圆角矩形。
2. **证据构造区标题避让**：
   - 容器标题置于左上角；
   - 上方垂直入线统一落在标题右侧区域，在标题下方预留水平分流轨道后再左右分发至各证据分项。
3. **堆叠 Block 的双左侧专用轨道**：
   - 在外层堆叠容器左边界与内层子阶段容器左边界之间预留 `45–60 px` 走廊：
     - **外轨道**：用于初始状态进入与底部 `×N` 循环回流至首个子阶段；
     - **内轨道**：用于相邻子阶段之间（如时间轴 BiLSTM → 频域 RB BiLSTM）从前阶段末端折返至左侧再水平接入下一阶段，**避免连线穿过子阶段标题或模块正文**。
4. **跨级证据用提示胶囊替代长飞线**：
   - 早期特征/条件向量若在多个深层 Block 中重复使用，在目标子块上方放置提示胶囊并用短箭头接入，减少交叉长线。
5. **数学下标与张量形状**：
   - 在 HTML 区域使用 `<sub>` / `<sup>`；在 SVG `<text>` 中使用 `<tspan baseline-shift="sub" font-size="75%">...</tspan>`（或 `dy="3"` + 复位 `<tspan dy="-3">`），避免使用缺字形的 Unicode 下标字符（如 `₀`、`₁`）。
   - 所有张量维度使用等宽字体（`ui-monospace, Consolas, monospace`）展示，如 `[B, S, K, 2, 2]`。

---

## 4. `nasmagpie` MCP 调用要点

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
   - 如需在页面中增加“导出 SVG”按钮，可使用纯前端 `Blob` + `<a download="<model_slug>_architecture.svg">` 实现，无需额外声明受限能力，从而同时兼容本地 `doc/*.html` 与服务器端 Artifact 浏览。
