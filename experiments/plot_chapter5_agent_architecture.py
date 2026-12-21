#!/usr/bin/env python
"""绘制第五章当前人机协同飞行 Agent 总体架构图（精简蓝白学术论文风格）。

严格对应仓库当前已落地的架构：
- 指令理解层：agent_system/flight_plan.py（规则–LLM 协同解析、输出校验、异常拒识）
- 调度与约束层：agent_system/flight_control.py + nl_sim_engine.py + tactical_safety.py
  （任务调度、无指令时模型自主决策与后台持续运作、安全覆盖）
- 仿真执行层：第三章底层飞控模型 + JSBSim 飞行动力学仿真环境 + 实时仿真与日志记录

同步导出 600 DPI PNG、矢量 PDF 与文字可编辑矢量 SVG（svg.fonttype = "none"）。
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "experiments" / "outputs" / "paper_figures" / "chapter5_agent_architecture"

# 延续原图经典深蓝–白学术框图配色，辅以淡红虚线区分异常拒识支路
C_BLUE = "#0E4FC4"        # 左侧层级色块与外框深蓝
C_BLUE_LINE = "#1A5BD1"   # 主框边框与主干箭头蓝
C_BLUE_SOFT = "#EFF5FE"   # 浅蓝底色（右侧模型自主决策框）
C_WARN_LINE = "#C44E52"   # 异常拒识虚线砖红
C_WARN_FILL = "#FDF3F3"   # 异常拒识淡红底色
C_FEEDBACK = "#526580"    # 查询与状态观测回传灰蓝
C_TEXT = "#111827"        # 主标题深炭黑
C_SUB = "#374151"         # 副标题次深灰
C_WHITE = "#FFFFFF"


def draw_rounded_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str = C_WHITE,
    edgecolor: str = C_BLUE_LINE,
    linewidth: float = 1.65,
    linestyle: str = "-",
    radius: float = 0.15,
    zorder: int = 3,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)


def draw_text_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    *,
    facecolor: str = C_WHITE,
    edgecolor: str = C_BLUE_LINE,
    linewidth: float = 1.6,
    linestyle: str = "-",
    title_color: str = C_TEXT,
    sub_color: str = C_SUB,
    title_size: float = 12.0,
    sub_size: float = 9.2,
    radius: float = 0.15,
) -> None:
    draw_rounded_box(
        ax, x, y, w, h,
        facecolor=facecolor, edgecolor=edgecolor, linewidth=linewidth, linestyle=linestyle, radius=radius, zorder=3
    )
    cx = x + w * 0.5
    if subtitle:
        lines = subtitle.count("\n") + 1
        title_y = y + h * (0.71 if lines >= 2 else 0.67)
        sub_y = y + h * (0.30 if lines >= 2 else 0.28)
        ax.text(
            cx, title_y, title,
            ha="center", va="center", fontsize=title_size, fontweight="bold",
            color=title_color, zorder=4,
        )
        ax.text(
            cx, sub_y, subtitle,
            ha="center", va="center", fontsize=sub_size, linespacing=1.35,
            color=sub_color, zorder=4,
        )
    else:
        ax.text(
            cx, y + h * 0.5, title,
            ha="center", va="center", fontsize=title_size, fontweight="bold",
            color=title_color, zorder=4,
        )


def draw_arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = C_BLUE_LINE,
    linewidth: float = 1.65,
    linestyle: str = "-",
    mutation_scale: float = 14.0,
) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=0.55,head_width=0.36",
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
        mutation_scale=mutation_scale,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=5,
    )
    ax.add_patch(arrow)


def draw_polyline_arrow(
    ax,
    points: list[tuple[float, float]],
    *,
    color: str = C_BLUE_LINE,
    linewidth: float = 1.55,
    linestyle: str = "-",
) -> None:
    if len(points) < 2:
        return
    if len(points) > 2:
        xs = [p[0] for p in points[:-1]]
        ys = [p[1] for p in points[:-1]]
        ax.plot(xs, ys, color=color, linewidth=linewidth, linestyle=linestyle, solid_joinstyle="miter", zorder=4)
    draw_arrow(ax, points[-2], points[-1], color=color, linewidth=linewidth, linestyle=linestyle)


def render_diagram(output_dir: Path, copy_png_to: Path | None = None) -> Path:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    # 保留真实 <text> 文本节点，确保 SVG 可在 PowerPoint / Visio / Inkscape / AI 中直接双击改字
    plt.rcParams["svg.fonttype"] = "none"

    W, H = 11.4, 8.78
    fig, ax = plt.subplots(figsize=(W, H), dpi=300)
    ax.set_xlim(0.0, W)
    ax.set_ylim(0.0, H)
    ax.axis("off")

    # 最外层圆角蓝框
    draw_rounded_box(
        ax, 0.15, 0.15, W - 0.30, H - 0.30,
        facecolor=C_WHITE, edgecolor=C_BLUE, linewidth=2.0, radius=0.22, zorder=1,
    )

    # 紧凑对称三列坐标（左右留白均为 0.38）
    lx, lw = 0.38, 1.78      # 左侧层级标签列：0.38 .. 2.16
    mx, mw = 2.52, 4.68      # 中央主链路列：2.52 .. 7.20
    rx, rw = 8.28, 2.74      # 右侧协同支路列：8.28 .. 11.02

    h = 0.72
    gap_in = 0.25            # 普通同层框间距
    gap_sec = 0.42           # 跨层框及带总线标注框间距

    # 自顶向下对称排布 8 个主链路框（顶底留白均为 0.38）
    y7 = 0.38
    y6 = y7 + h + gap_in     # 1.35
    y5 = y6 + h + gap_in     # 2.32
    y4 = y5 + h + gap_sec    # 3.46（安全修正误差 [Δh*, Δψ*, Δv*]）
    y3 = y4 + h + gap_sec    # 4.60（三维误差 [Δh, Δψ, Δv]）
    y2 = y3 + h + gap_sec    # 5.74
    y1 = y2 + h + gap_in     # 6.71
    y0 = y1 + h + gap_in     # 7.68

    # =========================================================================
    # 左侧三个深蓝层级标签块（上下边缘严格对齐本层主框）
    # =========================================================================
    layers = [
        (y2, (y0 + h) - y2, "指令理解层"),
        (y4, (y3 + h) - y4, "调度与约束层"),
        (y7, (y5 + h) - y7, "仿真执行层"),
    ]
    for ly, lh, label in layers:
        draw_rounded_box(ax, lx, ly, lw, lh, facecolor=C_BLUE, edgecolor=C_BLUE, linewidth=1.2, radius=0.16, zorder=2)
        ax.text(
            lx + lw * 0.5, ly + lh * 0.5, label,
            ha="center", va="center", fontsize=14.2, fontweight="bold", color=C_WHITE, zorder=4,
        )

    # =========================================================================
    # 中央主链路 8 个精简核心模块
    # =========================================================================
    main_boxes = [
        (y0, "自然语言指令", "（如：爬升6500米，再跟随A）"),
        (y1, "规则–LLM 协同解析", "（先由本地规则处理，无法解析转交 LLM）"),
        (y2, "输出校验", "（格式、数值与一致性校验）"),
        (y3, "任务调度", "（多步队列、条件触发与自主交还）"),
        (y4, "安全覆盖", "（低空 / 高空 / 失速 / 近距防过冲）"),
        (y5, "底层飞控模型", "（三维误差与本机状态 → 舵面油门）"),
        (y6, "飞行动力学仿真环境", "（JSBSim 双机闭环仿真）"),
        (y7, "实时仿真、日志记录", "（3D 交互 / ACMI 轨迹 / 闭环评测）"),
    ]

    for y, title, sub in main_boxes:
        draw_text_box(ax, mx, y, mw, h, title, sub)

    # 主链路垂直箭头
    ys = [b[0] for b in main_boxes]
    mid_x = mx + mw * 0.5
    for idx in range(len(ys) - 1):
        draw_arrow(ax, (mid_x, ys[idx]), (mid_x, ys[idx + 1] + h))

    # 关键控制总线符号标注（两处间距均为 0.42，垂直居中对齐）
    ax.text(
        mid_x + 0.14, (y3 + y4 + h) * 0.5, "三维误差 [Δh, Δψ, Δv]",
        ha="left", va="center", fontsize=8.6, color=C_BLUE, fontweight="bold", zorder=5,
    )
    ax.text(
        mid_x + 0.14, (y4 + y5 + h) * 0.5, "安全修正误差 [Δh*, Δψ*, Δv*]",
        ha="left", va="center", fontsize=8.6, color=C_BLUE, fontweight="bold", zorder=5,
    )

    # =========================================================================
    # 右侧两个精简支路框（与对应主框等高齐平）+ 底部态势观测闭环回传虚线
    # =========================================================================
    # 1. 层 1 右侧：异常拒识（与输出校验等高齐平）
    ry1 = y2
    rh1 = h
    draw_text_box(
        ax, rx, ry1, rw, rh1,
        "异常拒识",
        "拦截非法指令",
        facecolor=C_WARN_FILL, edgecolor=C_WARN_LINE, linestyle="--",
        title_color="#8F1D21", sub_color="#5C2B2D",
        title_size=11.4, sub_size=9.0,
    )
    y_rej = ry1 + rh1 * 0.5
    draw_arrow(ax, (mx + mw, y_rej), (rx, y_rej), color=C_WARN_LINE, linestyle="--", linewidth=1.5)
    ax.text(
        (mx + mw + rx) * 0.5, y_rej + 0.08, "非法拒识",
        ha="center", va="bottom", fontsize=8.4, color=C_WARN_LINE, fontweight="bold",
    )

    # 2. 层 2 右侧：无指令时模型自主决策（与任务调度等高齐平）
    ry2 = y3
    rh2 = h
    draw_text_box(
        ax, rx, ry2, rw, rh2,
        "无指令时模型自主决策",
        "人工接管期间后台持续运作",
        facecolor=C_BLUE_SOFT, edgecolor=C_BLUE_LINE,
        title_size=11.0, sub_size=8.8,
    )
    y_auto = ry2 + rh2 * 0.5
    draw_arrow(ax, (rx, y_auto), (mx + mw, y_auto), color=C_BLUE_LINE, linewidth=1.65)
    ax.text(
        (mx + mw + rx) * 0.5, y_auto - 0.09, "自主子目标",
        ha="center", va="top", fontsize=8.4, color=C_BLUE, fontweight="bold",
    )

    # 3. 态势观测闭环回传虚线（从仿真环境右侧直连右侧自主模型底边中央）
    fb_x = rx + rw * 0.5
    y_fb = y6 + h * 0.50
    draw_polyline_arrow(
        ax,
        [(mx + mw, y_fb), (fb_x, y_fb), (fb_x, ry2)],
        color=C_FEEDBACK, linestyle="--", linewidth=1.45,
    )
    ax.text(
        fb_x, (y_fb + ry2) * 0.5, "状态观测回传",
        ha="center", va="center", fontsize=8.6, color=C_FEEDBACK, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": C_WHITE, "edgecolor": "none", "alpha": 0.98},
        zorder=6,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "chapter5_agent_architecture.png"
    pdf_path = output_dir / "chapter5_agent_architecture.pdf"
    svg_path = output_dir / "chapter5_agent_architecture.svg"

    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.06, facecolor=C_WHITE)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06, facecolor=C_WHITE)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.06, facecolor=C_WHITE)
    plt.close(fig)

    if copy_png_to is not None:
        copy_png_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_path, copy_png_to)

    print(f"已导出架构图：\n  PNG: {png_path}\n  PDF: {pdf_path}\n  SVG: {svg_path}")
    return png_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--copy-png-to", type=Path)
    args = parser.parse_args()
    render_diagram(args.output_dir.resolve(), args.copy_png_to)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
