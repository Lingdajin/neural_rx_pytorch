"""神经网络架构图 Matplotlib 绘图基础原语库。

本模块为 ``model-architecture-diagram`` skill 提供统一的视觉主题常量与矢量绘图
原语，支持绘制圆角模块框、虚线分组容器、正交折线箭头与汇合圆点，并导出高分辨率
PNG 位图及可编辑 SVG 矢量图。

设计约定：
1. 画布数据坐标系与物理英寸保持 1:1 映射（``xlim=(0, width)``、``ylim=(0, height)``），
   便于按精确物理尺寸排布模块与多行文本；
2. 启用无衬线直立 ``mathtext`` 渲染数学下标（如 ``$n_0$``、``$N_{RB}$``），避免
   中文字体缺失 Unicode 上下标字形引发告警或方块乱码。
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# 统一视觉配色（与工程全卷积/BiLSTM 结构图基线保持一致）
COLOR_CYAN_FILL = "#CEF4FC"
COLOR_CYAN_EDGE = "#8BD0E0"
COLOR_GREEN_FILL = "#9EC980"
COLOR_GREEN_EDGE = "#7AA85D"
COLOR_CONTAINER_FILL = "#DFECF8"
COLOR_CONTAINER_EDGE = "#84A3C0"
COLOR_SUBCONTAINER_FILL = "#EEF5FC"
COLOR_SUBCONTAINER_EDGE = "#A3BDD6"
COLOR_PILL_FILL = "#E5F6FD"
COLOR_PILL_EDGE = "#78B7CC"
COLOR_ARROW = "#5A7A99"
COLOR_ACCENT_BLUE = "#2B4C7E"
COLOR_EVIDENCE_ARROW = "#2B6CB0"
COLOR_TEXT_DARK = "#111827"
COLOR_TEXT_SUB = "#1F2937"
COLOR_TEXT_MUTED = "#475569"

TextLine = tuple[str, float, str, str]


def configure_style() -> None:
    """配置中英文无衬线字体栈与直立无衬线数学公式样式。

    调用本函数后，Matplotlib 将优先使用 Microsoft YaHei / Noto Sans SC 渲染中文，
    并使用 ``dejavusans`` 直立模式渲染 ``$...$`` 下标，避免缺字形警告。
    """
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "Noto Sans SC",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["mathtext.default"] = "regular"


def create_canvas(
    width: float = 18.0,
    height: float = 15.0,
    dpi: int = 240,
) -> tuple[plt.Figure, plt.Axes]:
    """创建与数据坐标 1:1 对齐的纯白无边框画布。

    Args:
        width: 画布宽度（英寸），同时作为 X 轴坐标上限。
        height: 画布高度（英寸），同时作为 Y 轴坐标上限。
        dpi: 画布基础分辨率（每英寸像素数）。

    Returns:
        二元组 ``(fig, ax)``，其中 ``ax`` 已关闭坐标轴刻度并占满整张画布。
    """
    configure_style()
    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0.0, width)
    ax.set_ylim(0.0, height)
    ax.axis("off")
    plt.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    return fig, ax


def draw_box(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    lines: Sequence[TextLine] | None = None,
    fill: str = COLOR_GREEN_FILL,
    edge: str = COLOR_GREEN_EDGE,
    lw: float = 1.25,
    radius: float = 0.12,
    linestyle: str = "-",
    zorder: int = 3,
    line_spacing: float = 1.32,
) -> None:
    """绘制圆角矩形模块框并在框内垂直居中排布多行样式文本。

    Args:
        ax: 目标 Matplotlib 坐标系。
        x0: 左边界 X 坐标（英寸）。
        y0: 下边界 Y 坐标（英寸）。
        x1: 右边界 X 坐标（英寸），须大于 ``x0``。
        y1: 上边界 Y 坐标（英寸），须大于 ``y0``。
        lines: 多行文本定义序列，每项为 ``(文本, 字号pt, 字重, 颜色)``；为 ``None`` 时仅绘制容器。
        fill: 填充色十六进制字符串。
        edge: 边框色十六进制字符串。
        lw: 边框线宽（pt）。
        radius: 圆角半径（英寸）。
        linestyle: 边框线型（如 ``"-"`` 或 ``"--"``）。
        zorder: 图层绘制顺序，数值越大越靠上。
        line_spacing: 多行文本的行距倍率，默认 ``1.32``。

    Raises:
        ValueError: 当 ``x1 <= x0`` 或 ``y1 <= y0`` 时抛出。
    """
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"矩形坐标非法: x=({x0}, {x1}), y=({y0}, {y1})")

    patch = FancyBboxPatch(
        (x0, y0),
        x1 - x0,
        y1 - y0,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)

    if not lines:
        return

    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    # 画布数据坐标与物理英寸为 1:1，因此 1 pt 字高对应 1/72 数据单位，可精确计算多行居中位置。
    heights = [font_size / 72.0 for _, font_size, _, _ in lines]
    total_height = sum(heights) + sum(
        0.5 * (heights[idx] + heights[idx + 1]) * (line_spacing - 1.0)
        for idx in range(len(heights) - 1)
    )
    current_y = cy + 0.5 * total_height
    for idx, (text, font_size, weight, color) in enumerate(lines):
        line_height = heights[idx]
        ax.text(
            cx,
            current_y - 0.5 * line_height,
            text,
            ha="center",
            va="center",
            fontsize=font_size,
            fontweight=weight,
            color=color,
            zorder=zorder + 1,
        )
        if idx + 1 < len(lines):
            gap = 0.5 * (line_height + heights[idx + 1]) * (line_spacing - 1.0)
            current_y -= line_height + gap


def draw_polyline_arrow(
    ax: plt.Axes,
    points: Sequence[tuple[float, float]],
    color: str = COLOR_ARROW,
    lw: float = 1.35,
    arrow: bool = True,
    linestyle: str = "-",
    mutation_scale: float = 11.5,
    zorder: int = 4,
) -> None:
    """绘制正交折线并在末端可选添加实心三角箭头。

    Args:
        ax: 目标 Matplotlib 坐标系。
        points: 折线拐点坐标序列，至少包含 2 个 ``(x, y)`` 点。
        color: 线条与箭头颜色。
        lw: 线宽（pt）。
        arrow: 为 ``True`` 时在最后一段末端绘制 ``-|>`` 实心箭头。
        linestyle: 线型（如 ``"-"`` 或 ``"--"``）。
        mutation_scale: 箭头尺寸缩放因子。
        zorder: 图层绘制顺序。
    """
    if len(points) < 2:
        return

    if len(points) > 2:
        xs = [point[0] for point in points[:-1]]
        ys = [point[1] for point in points[:-1]]
        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=lw,
            linestyle=linestyle,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=zorder,
        )

    start, end = points[-2], points[-1]
    if arrow:
        # 关闭默认缩进（shrinkA/shrinkB=0），确保箭头精确贴合目标模块边框。
        patch = FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            color=color,
            linewidth=lw,
            linestyle=linestyle,
            shrinkA=0.0,
            shrinkB=0.0,
            zorder=zorder,
        )
        ax.add_patch(patch)
    else:
        ax.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            color=color,
            linewidth=lw,
            linestyle=linestyle,
            solid_capstyle="round",
            zorder=zorder,
        )


def draw_junction_dot(
    ax: plt.Axes,
    x: float,
    y: float,
    color: str = COLOR_ARROW,
    size: float = 3.8,
    zorder: int = 5,
) -> None:
    """在总线分叉或汇合处绘制小圆点以消除走线歧义。

    Args:
        ax: 目标 Matplotlib 坐标系。
        x: 圆点 X 坐标。
        y: 圆点 Y 坐标。
        color: 圆点填充颜色。
        size: 标记直径（pt）。
        zorder: 图层绘制顺序。
    """
    ax.plot(x, y, marker="o", markersize=size, color=color, zorder=zorder)


def save_diagram(
    fig: plt.Figure,
    output_dir: str,
    stem: str,
    dpi: int = 240,
) -> tuple[str, str]:
    """将结构图同时导出为高清 PNG 与可编辑 SVG，并关闭图形对象。

    Args:
        fig: 已完成绘制的 Matplotlib 图形对象。
        output_dir: 目标输出目录（通常为项目根目录下的 ``doc``），不存在时自动创建。
        stem: 输出文件主名（不含扩展名，如 ``axial_rb_lstm_architecture``）。
        dpi: PNG 位图导出分辨率，默认 ``240``。

    Returns:
        二元组 ``(png_path, svg_path)``，分别为导出的 PNG 与 SVG 绝对/规范路径。
    """
    os.makedirs(output_dir, exist_ok=True)
    png_path = os.path.join(output_dir, f"{stem}.png")
    svg_path = os.path.join(output_dir, f"{stem}.svg")
    fig.savefig(png_path, dpi=dpi, facecolor="white")
    fig.savefig(svg_path, facecolor="white")
    plt.close(fig)
    return png_path, svg_path
