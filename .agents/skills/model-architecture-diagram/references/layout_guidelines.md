# 模型结构图排版与路由规范参考

本文档作为 `model-architecture-diagram` skill 的详细视觉与工程参考，确保历次模型迭代生成的代码结构图在配色、排版、走线与可读性上保持高度一致。

---

## 1. 视觉语义配色表

所有颜色常量均已定义于 [diagram_primitives.py](../scripts/diagram_primitives.py)：

| 元素类别 | 填充色 | 边框色 | 线型 | 适用范围 |
| :--- | :--- | :--- | :--- | :--- |
| **输入 / 输出 / 证据分项** | `#CEF4FC` | `#8BD0E0` | 实线 | 顶层输入张量、证据分项胶囊、底层模型输出 |
| **核心计算模块** | `#9EC980` | `#7AA85D` | 实线 | 归一化、条件 MLP、编码器、BiLSTM/Conv/MLP 子块、输出头 |
| **一级分组容器** | `#DFECF8` | `#84A3C0` | 虚线 | 证据构造总框、核心重复堆叠 Block（如 `×3` / `×4` / `×6`） |
| **二级子阶段容器** | `#EEF5FC` | `#A3BDD6` | 虚线 | 堆叠 Block 内部串联的子阶段（如时间轴 / 频域 / 跨层） |
| **跨级固定证据提示胶囊** | `#E5F6FD` | `#78B7CC` | 实线 | 跨多个模块直连的固定张量标注（如 `来自 (3) 原始证据 raw_evidence`），避免长距离跨层飞线 |
| **连接线与箭头** | — | `#5A7A99` | 实线 | 正交折线、总线与汇合圆点 |

---

## 2. 零穿越正交走线准则

绘图时最常见的视觉缺陷是连线穿过标题或模块文本，请遵循以下 4 条硬性布局规则：

1. **证据构造区标题避让**：
   - 将证据构造容器的标题放在左上角（如 `x ≈ 0.82`）；
   - 将上方所有进入该容器的垂直连线安排在标题右侧（如 `x ≥ 5.65`），在标题下方与特征分项上方之间预留水平分流轨道（约 `0.40 in` 高度），再水平分发至左侧特征框。
2. **堆叠 Block 的双左侧专用轨道**：
   - 在外层堆叠容器左边界与内层子阶段容器左边界之间，预留约 `0.55–0.60 in` 宽度的空白走廊，布置两条平行垂直轨道：
     - **外轨道**（如 `x = 0.75`）：供初始状态 `State0` 进入与底部 `×N 循环` 回路共同接入第一个子阶段左侧，并在回流段中点加一个向上箭头标识方向；
     - **内轨道**（如 `x = 0.96`）：供相邻子阶段之间（如 `5a → 5b`、`5b → 5c`）从上一阶段末端折返至左侧再水平接入下一阶段，**彻底杜绝垂直连线穿过子阶段标题**。
3. **跨级固定证据用胶囊替代长飞线**：
   - 当早期张量（如 `raw_evidence` 或 `evidence`）在深层循环块中被反复拼接使用时，在目标模块正上方放置一个淡蓝提示胶囊（如 `来自 (3) 原始证据 raw_evidence [B, 2, S, K, 33]`）并用短垂直箭头指向目标模块，避免纵贯整图的大跨度交叉线。
4. **分叉汇合处加圆点**：
   - 凡是一条总线拆分为多条支路或两条支路汇合的位置，调用 `draw_junction_dot()` 绘制圆点，使拓扑连接关系一目了然。

---

## 3. 中英文排版与数学下标防踩坑

1. **严禁直接使用 Unicode 下标字符（如 `₀`、`₁`）**：Windows 下的 `Microsoft YaHei` 缺少部分 Unicode 下标字形，会触发 `Glyph missing` 警告并在图中渲染为方块 `□`。
2. **统一使用原始字符串 + Matplotlib `mathtext`**：
   - 正确示例：`r"log $n_0$"`、`r"$\Delta_t$"`、`r"$\gamma_t$"`、`r"$N_{RB}$"`、`r"$Q_{max}$"`、`r"$s_f$"`。
   - 务必使用 `r"..."` 原始字符串，防止 Python 3.12+ 报 `SyntaxWarning: invalid escape sequence`。
3. **物理尺寸与字号配比**（以 `18.0 × 15.0 in` 画布为基准）：
   - 图表总标题：`14.5–15.0 pt` 粗体；
   - 一级容器 / 模块标题：`10.0–10.6 pt` 粗体；
   - 子阶段标题与子块标题：`9.2–9.4 pt` 粗体；
   - 内部公式与形状说明：`8.0–9.0 pt`，每行文字左右留白不少于 `0.15 in`；
   - 底部注释：`8.5–8.6 pt` 浅灰（`#475569`）。

---

## 4. 最小调用示例

```python
import sys
from pathlib import Path

SKILL_SCRIPTS = Path(r"d:\CodeFiled\Python\neural_rx_pytorch\.agents\skills\model-architecture-diagram\scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))

from diagram_primitives import (
    COLOR_CYAN_FILL,
    COLOR_CYAN_EDGE,
    COLOR_TEXT_DARK,
    create_canvas,
    draw_box,
    draw_polyline_arrow,
    save_diagram,
)

fig, ax = create_canvas(width=18.0, height=15.0, dpi=240)
draw_box(
    ax, 0.55, 13.7, 2.55, 14.35,
    lines=[("rx_grid", 10.2, "bold", COLOR_TEXT_DARK), ("[B, S, K, 2, 2]", 9.6, "bold", COLOR_TEXT_DARK)],
    fill=COLOR_CYAN_FILL, edge=COLOR_CYAN_EDGE, radius=0.14,
)
# ... 绘制其余模块与连线 ...
png_path, svg_path = save_diagram(fig, output_dir=r"d:\CodeFiled\Python\neural_rx_pytorch\doc", stem="my_model_architecture")
```
