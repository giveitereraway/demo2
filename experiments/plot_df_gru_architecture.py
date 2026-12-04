"""绘制论文第 3.3 节差分融合门控循环单元（DF-GRU / 代码标识 IGRU）总体结构框图。

本脚本与第 3 章已有论文绘图脚本保持统一的学术配色、微软雅黑中文字体及 STIX 数学体规范，
严格对应 `algorithms/utils/gru.py` 中 `InnovationGatedResidualGRU` 的三段式前向与紧凑状态机制，
同步导出矢量 PDF、矢量 SVG 以及 600 DPI 高清 PNG，可直接用于 Word 或 LaTeX 论文排版。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
except Exception as exc:  # pragma: no cover - 仅绘图库缺失时触发
    raise SystemExit(
        "未能导入 matplotlib，无法绘制结构图。请确认当前 Python 环境已安装 matplotlib。"
    ) from exc


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "experiments" / "outputs" / "paper_figures" / "df_gru_architecture"

# 严格锁定的第 3 章锚点配色（深蓝主干、松绿前端、冷灰状态缓存及中性文字边框）
BASE_PALETTE: Dict[str, str] = {
    "main": "#4C72B0",       # 学术深蓝：GRU 递归低通主干
    "main_fill": "#EBF1F8",
    "main_zone": "#F5F8FC",
    "front": "#4D9A60",      # 学术松绿：前端观测差分感知调制
    "front_fill": "#EBF6EE",
    "front_zone": "#F5FAF6",
    "state": "#5A6778",      # 冷灰蓝：紧凑状态缓存与跨回合掩码
    "state_fill": "#F1F3F6",
    "text": "#1E232A",
    "muted": "#4E5865",
    "border": "#CBD3DC",
    "white": "#FFFFFF",
}


def _make_palette(
    *,
    back: str,
    back_fill: str,
    back_zone: str,
    inst: str,
    inst_fill: str,
) -> Dict[str, str]:
    """基于锁定锚点色生成完整配色字典，仅替换分区 (c) 与瞬时直通色。"""
    palette = dict(BASE_PALETTE)
    palette.update(
        {
            "back": back,
            "back_fill": back_fill,
            "back_zone": back_zone,
            "inst": inst,
            "inst_fill": inst_fill,
        }
    )
    return palette


# 可选配色方案注册表（classic 为原砖红+暖橙版，v1/v2/v3 为三版候选配色）
THEMES: Dict[str, Dict[str, object]] = {
    "classic": {
        "label": "原版：砖红 + 暖橙",
        "desc": "分区(c) 砖红 #C44E52 ｜ 瞬时直通 暖橙 #C98200",
        "palette": _make_palette(
            back="#C44E52",
            back_fill="#FBEFEF",
            back_zone="#FDF6F6",
            inst="#C98200",
            inst_fill="#FDF6E7",
        ),
    },
    "v1_purple_teal": {
        "label": "方案 V1（纯冷学术）：典雅紫 + 湖青",
        "desc": "分区(c) 典雅紫 #7B5EA7 ｜ 瞬时直通 湖青 #1D8A99",
        "palette": _make_palette(
            back="#7B5EA7",
            back_fill="#F3EFF9",
            back_zone="#F9F7FC",
            inst="#1D8A99",
            inst_fill="#EAF6F8",
        ),
    },
    "v2_plum_taupe": {
        "label": "方案 V2（中性顶刊）：烟熏梅紫 + 莫兰迪灰褐",
        "desc": "分区(c) 烟熏梅紫 #8A5689 ｜ 瞬时直通 莫兰迪灰褐 #8B6D52",
        "palette": _make_palette(
            back="#8A5689",
            back_fill="#F6EFF6",
            back_zone="#FAF6FA",
            inst="#8B6D52",
            inst_fill="#F6F2EE",
        ),
    },
    "v3_teal_indigo": {
        "label": "方案 V3（青蓝主区 + 紫线高亮）：深海青 + 暮光靛紫",
        "desc": "分区(c) 深海青 #26838E ｜ 瞬时直通 暮光靛紫 #78569C",
        "palette": _make_palette(
            back="#26838E",
            back_fill="#EBF5F6",
            back_zone="#F4FAFB",
            inst="#78569C",
            inst_fill="#F3EFF9",
        ),
    },
    "v1a_taupe_teal": {
        "label": "方案 V1-A（中性沉稳）：莫兰迪灰褐 + 湖青",
        "desc": "分区(c) 莫兰迪灰褐 #856851 ｜ 瞬时直通 湖青 #1D8A99",
        "palette": _make_palette(
            back="#856851",
            back_fill="#F6F2EE",
            back_zone="#FAF8F5",
            inst="#1D8A99",
            inst_fill="#EAF6F8",
        ),
    },
    "v1b_rose_teal": {
        "label": "方案 V1-B（柔和低饱和）：烟熏豆沙玫瑰 + 湖青",
        "desc": "分区(c) 烟熏豆沙玫瑰 #9E5E6D ｜ 瞬时直通 湖青 #1D8A99",
        "palette": _make_palette(
            back="#9E5E6D",
            back_fill="#F7F0F2",
            back_zone="#FBF7F8",
            inst="#1D8A99",
            inst_fill="#EAF6F8",
        ),
    },
    "v1c_olive_teal": {
        "label": "方案 V1-C（沉雅复古）：橄榄古铜 + 湖青",
        "desc": "分区(c) 橄榄古铜 #7D7C3C ｜ 瞬时直通 湖青 #1D8A99",
        "palette": _make_palette(
            back="#7D7C3C",
            back_fill="#F5F5EB",
            back_zone="#FAFBF5",
            inst="#1D8A99",
            inst_fill="#EAF6F8",
        ),
    },
}

VARIANT_GROUPS: Dict[str, Tuple[str, ...]] = {
    "round1": ("v1_purple_teal", "v2_plum_taupe", "v3_teal_indigo"),
    "v1_refine": ("v1a_taupe_teal", "v1b_rose_teal", "v1c_olive_teal"),
}
VARIANT_THEMES: Tuple[str, ...] = VARIANT_GROUPS["round1"]
# 定稿默认配色：V1-A（锚定深蓝 #4C72B0 / 松绿 #4D9A60 / 冷灰 #5A6778，分区 c 莫兰迪灰褐 #856851，瞬时直通湖青 #1D8A99）
DEFAULT_THEME = "v1a_taupe_teal"
PALETTE: Dict[str, str] = THEMES[DEFAULT_THEME]["palette"]  # type: ignore[assignment]


def configure_thesis_style() -> None:
    """配置中文硕士论文插图字体与导出规范（微软雅黑 + STIX 类 Times 数学体）。"""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Noto Sans CJK SC",
                "DejaVu Sans",
            ],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def draw_zone(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    edge_color: str,
    fill_color: str,
) -> None:
    """绘制模块功能分区虚线背景框与顶部分区标题。"""
    rect = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.18",
        facecolor=fill_color,
        edgecolor=edge_color,
        linewidth=1.05,
        linestyle=(0, (4.5, 3.0)),
        alpha=0.95,
        zorder=1,
    )
    ax.add_patch(rect)
    ax.text(
        x + 0.16,
        y + h - 0.14,
        title,
        fontsize=9.2,
        fontweight="bold",
        color=edge_color,
        ha="left",
        va="top",
        zorder=3,
    )


def draw_box(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    title: str,
    subtitle: str | None = None,
    *,
    edge_color: str,
    fill_color: str,
    title_size: float = 8.6,
    sub_size: float = 7.6,
    linewidth: float = 1.25,
    title_bold: bool = True,
    sub_color: str | None = None,
    rounding: float = 0.13,
    zorder: int = 4,
) -> None:
    """绘制圆角矩形模块框，支持单行、双行及三行居中排版。"""
    rect = FancyBboxPatch(
        (cx - w / 2.0, cy - h / 2.0),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=fill_color,
        edgecolor=edge_color,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(rect)

    if subtitle:
        multiline = "\n" in subtitle
        title_y = cy + h * (0.25 if multiline else 0.17)
        sub_y = cy - h * (0.16 if multiline else 0.19)
        ax.text(
            cx,
            title_y,
            title,
            fontsize=title_size,
            fontweight="bold" if title_bold else "normal",
            color=PALETTE["text"],
            ha="center",
            va="center",
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            sub_y,
            subtitle,
            fontsize=sub_size,
            color=sub_color or PALETTE["muted"],
            ha="center",
            va="center",
            linespacing=1.30,
            zorder=zorder + 1,
        )
    else:
        ax.text(
            cx,
            cy,
            title,
            fontsize=title_size,
            fontweight="bold" if title_bold else "normal",
            color=PALETTE["text"],
            ha="center",
            va="center",
            zorder=zorder + 1,
        )


def draw_op(
    ax: plt.Axes,
    cx: float,
    cy: float,
    symbol: str,
    edge_color: str,
    *,
    radius: float = 0.22,
    fontsize: float = 11.2,
    zorder: int = 5,
) -> None:
    """绘制单圈圆形逐元素算子节点（×、+、− 或 ×m_t）。"""
    circ = Circle(
        (cx, cy),
        radius=radius,
        facecolor=PALETTE["white"],
        edgecolor=edge_color,
        linewidth=1.35,
        zorder=zorder,
    )
    ax.add_patch(circ)
    ax.text(
        cx,
        cy,
        symbol,
        fontsize=fontsize,
        fontweight="bold",
        color=edge_color,
        ha="center",
        va="center",
        zorder=zorder + 1,
    )


def draw_dot(ax: plt.Axes, x: float, y: float, color: str, radius: float = 0.052, zorder: int = 6) -> None:
    """绘制信号分叉实心节点。"""
    ax.add_patch(Circle((x, y), radius=radius, facecolor=color, edgecolor="none", zorder=zorder))


def draw_polyline(
    ax: plt.Axes,
    points: Sequence[Tuple[float, float]],
    color: str,
    *,
    arrow: bool = True,
    linewidth: float = 1.25,
    linestyle: str | Tuple[int, Tuple[float, ...]] = "-",
    mutation_scale: float = 10.5,
    zorder: int = 3,
) -> None:
    """绘制直角折线连线，末段带比例协调的学术实心三角箭头。"""
    pts = list(points)
    if len(pts) < 2:
        return
    if len(pts) > 2:
        xs, ys = zip(*pts[:-1])
        ax.plot(xs, ys, color=color, linewidth=linewidth, linestyle=linestyle, solid_capstyle="round", zorder=zorder)

    p0, p1 = pts[-2], pts[-1]
    if arrow:
        patch = FancyArrowPatch(
            p0,
            p1,
            arrowstyle="-|>,head_length=0.45,head_width=0.23",
            mutation_scale=mutation_scale,
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            shrinkA=0.0,
            shrinkB=0.0,
            zorder=zorder,
        )
        ax.add_patch(patch)
    else:
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, linewidth=linewidth, linestyle=linestyle, zorder=zorder)


def draw_vertical_with_hop(
    ax: plt.Axes,
    x: float,
    y_start: float,
    y_end: float,
    y_cross: float,
    color: str,
    *,
    hop_radius: float = 0.105,
    hop_side: str = "right",
    arrow: bool = True,
    linewidth: float = 1.2,
    linestyle: str | Tuple[int, Tuple[float, ...]] = "-",
    zorder: int = 3,
) -> None:
    """绘制带跨线桥弧的竖直连线，避免正交连线产生连接歧义。"""
    going_down = y_end < y_start
    y_a = y_cross + hop_radius if going_down else y_cross - hop_radius
    y_b = y_cross - hop_radius if going_down else y_cross + hop_radius

    ax.plot([x, x], [y_start, y_a], color=color, linewidth=linewidth, linestyle=linestyle, zorder=zorder)
    theta1, theta2 = (-90, 90) if hop_side == "right" else (90, 270)
    arc = Arc(
        (x, y_cross),
        width=2.0 * hop_radius,
        height=2.0 * hop_radius,
        angle=0.0,
        theta1=theta1,
        theta2=theta2,
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(arc)
    draw_polyline(ax, [(x, y_b), (x, y_end)], color, arrow=arrow, linewidth=linewidth, linestyle=linestyle, zorder=zorder)


def draw_tag(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    color: str,
    *,
    fontsize: float = 8.0,
    ha: str = "center",
    va: str = "center",
    bbox: bool = False,
    mask_bg: bool = False,
    zorder: int = 6,
) -> None:
    """绘制连线旁的数学符号或结构注记；mask_bg=True 时仅用纯白底遮挡底层虚线。"""
    kwargs = {}
    if bbox:
        kwargs["bbox"] = dict(
            boxstyle="round,pad=0.20,rounding_size=0.10",
            facecolor=PALETTE["white"],
            edgecolor=PALETTE["border"],
            linewidth=0.75,
        )
    elif mask_bg:
        kwargs["bbox"] = dict(
            boxstyle="round,pad=0.06,rounding_size=0.04",
            facecolor=PALETTE["white"],
            edgecolor="none",
        )
    ax.text(x, y, text, fontsize=fontsize, color=color, ha=ha, va=va, zorder=zorder, **kwargs)


def get_palette(theme: str = DEFAULT_THEME) -> Dict[str, str]:
    """根据主题名称返回对应配色字典。"""
    if theme not in THEMES:
        available = ", ".join(THEMES.keys())
        raise ValueError(f"未知配色主题 '{theme}'，可选值：{available}")
    return dict(THEMES[theme]["palette"])  # type: ignore[arg-type]


def build_df_gru_figure(
    theme: str = DEFAULT_THEME,
    palette: Mapping[str, str] | None = None,
) -> plt.Figure:
    """构建 DF-GRU 总体结构框图（A4 单栏通栏标准比例，无图内总标题）。"""
    configure_thesis_style()
    pal: Mapping[str, str] = palette if palette is not None else get_palette(theme)

    # 逻辑坐标系：x ∈ [0, 20.6], y ∈ [0, 7.72]；宽高比 ≈ 2.67，适配中文硕士论文单栏通栏
    fig, ax = plt.subplots(figsize=(12.4, 4.68), dpi=300)
    ax.set_xlim(0.0, 20.6)
    ax.set_ylim(0.0, 7.72)
    ax.set_aspect("equal")
    ax.axis("off")

    # =========================================================================
    # 1. 三大核心功能分区背景（对应论文 3.3.1–3.3.3 节）
    # =========================================================================
    y_zone_bot, h_zone = 1.40, 6.20
    draw_zone(ax, 2.24, y_zone_bot, 6.08, h_zone, "(a) 观测差分感知输入调制", pal["front"], pal["front_zone"])
    draw_zone(ax, 8.54, y_zone_bot, 3.16, h_zone, "(b) GRU 递归滤波主干", pal["main"], pal["main_zone"])
    draw_zone(ax, 11.92, y_zone_bot, 6.66, h_zone, "(c) 先验新息门控残差融合", pal["back"], pal["back_zone"])

    # =========================================================================
    # 2. 关键基准纵坐标
    # =========================================================================
    y_top_bypass = 6.78   # z_t 顶部直通绕行轨
    y_spine = 5.86        # 主干特征流（MLP -> ⊕_in -> GRU -> ⊕_out -> LN -> y_t）
    y_mid = 4.48          # 中层门控与投影流（in_gate / ⊗_in / inst_proj / ⊗_res）
    y_low = 3.12          # 底层差分编码与新息残差流（差分截断 / diff_enc / ⊖ / res_gate）
    y_state_rail = 1.92   # 先验隐态与掩码总线（h_{t-1}, m_t）
    y_loop = 0.92         # 底部紧凑状态循环轨（h_t -> S_t，经 z^{-1} 回环至 S_{t-1}）

    # =========================================================================
    # 3. 左侧输入节点 & 右侧输出节点
    # =========================================================================
    x_left = 1.04
    w_left = 1.90
    draw_box(
        ax, x_left, y_spine, w_left, 0.88,
        "当前观测", r"$o_t \in \mathbb{R}^{D}$",
        edge_color=pal["inst"], fill_color=pal["inst_fill"],
    )
    draw_box(
        ax, x_left, y_low, w_left, 0.88,
        "上帧缓存", r"$(o_{t-1},\, v_{t-1})$",
        edge_color=pal["state"], fill_color=pal["state_fill"],
    )
    draw_box(
        ax, x_left, y_state_rail, w_left, 0.80,
        "先验隐态与掩码", r"$(h_{t-1},\, m_t)$",
        edge_color=pal["state"], fill_color=pal["state_fill"],
        title_size=8.3,
    )

    x_right = 19.66
    w_right = 1.66
    draw_box(
        ax, x_right, y_spine, w_right, 0.92,
        "融合表征", r"$y_t \in \mathbb{R}^{H}$",
        edge_color=pal["main"], fill_color=pal["main_fill"],
        linewidth=1.55,
    )
    draw_box(
        ax, x_right, y_state_rail, w_right, 0.84,
        "更新状态", r"$S_t=[h_t,\,o_t,\,1]$",
        edge_color=pal["state"], fill_color=pal["state_fill"],
        sub_size=7.4,
    )

    # =========================================================================
    # 4. 分区 (a) 观测差分感知输入调制模块节点
    # =========================================================================
    x_a1 = 3.72
    draw_box(
        ax, x_a1, y_spine, 1.92, 0.88,
        "瞬时特征编码", r"MLP 映射 $\to z_t$",
        edge_color=pal["inst"], fill_color=pal["inst_fill"],
    )
    draw_box(
        ax, x_a1, y_low, 2.28, 1.08,
        "帧间差分与截断",
        r"$\Delta o_t=\mathrm{clip}(\cdot,\pm 2)$" + "\n" + r"$[\mathrm{LN}(o_t),\,\Delta o_t,\,|\Delta o_t|,\,v_t]$",
        edge_color=pal["front"], fill_color=pal["front_fill"],
        sub_size=7.1,
    )

    x_a2 = 6.12
    draw_box(
        ax, x_a2, y_low, 1.84, 0.88,
        "差分特征编码", r"线性 + LN $\to d_t$",
        edge_color=pal["front"], fill_color=pal["front_fill"],
    )
    draw_box(
        ax, x_a2, y_mid, 1.84, 0.88,
        "输入调制门控", r"$\sigma(\cdot),\; b_0=-2$",
        edge_color=pal["front"], fill_color=pal["front_fill"],
        linewidth=1.45,
    )

    x_op_in = 7.82
    draw_op(ax, x_op_in, y_mid, r"$\times$", pal["front"], radius=0.22, fontsize=11.5)
    draw_op(ax, x_op_in, y_spine, r"$+$", pal["main"], radius=0.22, fontsize=11.5)

    # =========================================================================
    # 5. 分区 (b) 原生 GRU 递归滤波主干节点
    # =========================================================================
    x_gru = 10.12
    draw_box(
        ax, x_gru, y_spine, 2.48, 1.18,
        "GRU 递归层",
        "门控递归滤波 + LN\n" + r"输出 $h_t^{\mathrm{gru}}$ 与 $h_t$",
        edge_color=pal["main"], fill_color=pal["main_fill"],
        linewidth=1.6, title_size=9.2, sub_size=7.6,
    )
    x_reset_m = 9.58
    draw_op(ax, x_reset_m, y_low, r"$\times m_t$", pal["state"], radius=0.30, fontsize=8.0)

    # =========================================================================
    # 6. 分区 (c) 先验新息门控残差融合模块节点
    # =========================================================================
    x_c1 = 13.22
    draw_box(
        ax, x_c1, y_mid, 1.78, 0.88,
        "瞬时特征投影", r"线性投影 $\to f_t^{\mathrm{inst}}$",
        edge_color=pal["inst"], fill_color=pal["inst_fill"],
    )
    draw_box(
        ax, x_c1, y_state_rail, 1.82, 0.80,
        "先验特征预测", r"$\mathrm{LN}(h_{t-1})\to \hat{f}_t$",
        edge_color=pal["back"], fill_color=pal["back_fill"],
        title_size=8.4,
    )

    x_sub = 14.56
    draw_op(ax, x_sub, y_low, r"$-$", pal["back"], radius=0.21, fontsize=12.5)

    x_res_gate = 16.02
    draw_box(
        ax, x_res_gate, y_low, 1.82, 0.90,
        "新息残差门控", r"$\sigma(\cdot),\; b_0=-2$",
        edge_color=pal["back"], fill_color=pal["back_fill"],
        linewidth=1.45,
    )

    x_op_out = 17.42
    draw_op(ax, x_op_out, y_mid, r"$\times$", pal["back"], radius=0.22, fontsize=11.5)
    draw_op(ax, x_op_out, y_spine, r"$+$", pal["main"], radius=0.22, fontsize=11.5)

    x_ln = 18.12
    draw_box(
        ax, x_ln, y_spine, 0.60, 0.88,
        "LN", None,
        edge_color=pal["main"], fill_color=pal["white"],
        title_size=8.6, rounding=0.10,
    )

    # =========================================================================
    # 7. 连线绘制（严格对齐盒边与圆周，跨线使用桥弧）
    # =========================================================================

    # 7.1 当前观测 o_t -> 瞬时特征编码 & 帧间差分与截断
    draw_polyline(ax, [(x_left + w_left / 2, y_spine), (x_a1 - 0.96, y_spine)], pal["inst"], arrow=True)
    x_ot_split = 2.38
    draw_dot(ax, x_ot_split, y_spine, pal["inst"])
    draw_polyline(ax, [(x_ot_split, y_spine), (x_ot_split, y_low + 0.22), (x_a1 - 1.14, y_low + 0.22)], pal["inst"], arrow=True)

    # 7.2 上帧缓存 (o_{t-1}, v_{t-1}) -> 帧间差分与截断
    draw_polyline(ax, [(x_left + w_left / 2, y_low - 0.14), (x_a1 - 1.14, y_low - 0.14)], pal["state"], arrow=True)

    # 7.3 先验隐态与掩码总线 (h_{t-1}, m_t) -> 帧间差分(m_t)、GRU掩码重置、先验特征预测
    draw_polyline(ax, [(x_left + w_left / 2, y_state_rail), (x_c1 - 0.91, y_state_rail)], pal["state"], arrow=True)
    draw_dot(ax, x_a1, y_state_rail, pal["state"])
    draw_polyline(ax, [(x_a1, y_state_rail), (x_a1, y_low - 0.54)], pal["state"], arrow=True)
    draw_tag(ax, x_a1 + 0.24, 2.24, r"$m_t$", pal["state"], fontsize=8.0)

    draw_dot(ax, x_reset_m, y_state_rail, pal["state"])
    draw_polyline(ax, [(x_reset_m, y_state_rail), (x_reset_m, y_low - 0.30)], pal["state"], arrow=True)
    draw_polyline(ax, [(x_reset_m, y_low + 0.30), (x_reset_m, y_spine - 0.59)], pal["main"], arrow=True)
    draw_tag(ax, x_reset_m - 0.46, 4.32, r"$h_{t-1}\!\cdot\!m_t$", pal["main"], fontsize=7.8)
    draw_tag(ax, 11.34, y_state_rail + 0.20, r"$h_{t-1}$", pal["state"], fontsize=8.0)

    # 7.4 分区 (a) 内部连线：z_t -> ⊕_in & in_gate；差分 -> diff_enc -> in_gate & ⊗_in -> ⊕_in
    draw_polyline(ax, [(x_a1 + 0.96, y_spine), (x_op_in - 0.22, y_spine)], pal["inst"], arrow=True, linewidth=1.35)
    draw_dot(ax, x_a2, y_spine, pal["inst"])
    draw_polyline(ax, [(x_a2, y_spine), (x_a2, y_mid + 0.44)], pal["inst"], arrow=True)
    draw_tag(ax, 6.86, y_spine + 0.22, r"$z_t$", pal["inst"], fontsize=8.6)

    draw_polyline(ax, [(x_a1 + 1.14, y_low), (x_a2 - 0.92, y_low)], pal["front"], arrow=True)
    draw_polyline(ax, [(x_a2, y_low + 0.44), (x_a2, y_mid - 0.44)], pal["front"], arrow=True)
    draw_polyline(ax, [(x_a2 + 0.92, y_low), (x_op_in, y_low), (x_op_in, y_mid - 0.22)], pal["front"], arrow=True)
    draw_tag(ax, 7.42, y_low + 0.22, r"$d_t$", pal["front"], fontsize=8.4)
    draw_polyline(ax, [(x_a2 + 0.92, y_mid), (x_op_in - 0.22, y_mid)], pal["front"], arrow=True, linewidth=1.35)
    draw_tag(ax, 7.32, y_mid + 0.24, r"$g_t^{\mathrm{in}}$", pal["front"], fontsize=8.4)
    draw_polyline(ax, [(x_op_in, y_mid + 0.22), (x_op_in, y_spine - 0.22)], pal["front"], arrow=True, linewidth=1.35)

    # 7.5 调制输入 z̃_t -> GRU 递归层（白色小底衬避免压在分区虚线上）
    draw_polyline(ax, [(x_op_in + 0.22, y_spine), (x_gru - 1.24, y_spine)], pal["main"], arrow=True, linewidth=1.55)
    draw_tag(ax, 8.43, y_spine + 0.28, r"$\tilde{z}_t$", pal["main"], fontsize=9.0, mask_bg=True)

    # 7.6 z_t 顶部虚线直通支路 -> 分区 (c) 瞬时特征投影（绕行 GRU 上方）
    x_zt_bypass = 4.96
    x_zt_drop = 12.12
    draw_dot(ax, x_zt_bypass, y_spine, pal["inst"])
    draw_polyline(
        ax,
        [(x_zt_bypass, y_spine), (x_zt_bypass, y_top_bypass), (x_zt_drop, y_top_bypass)],
        pal["inst"],
        arrow=False,
        linewidth=1.18,
        linestyle=(0, (4.2, 2.5)),
    )
    draw_vertical_with_hop(
        ax,
        x_zt_drop,
        y_top_bypass,
        y_mid,
        y_spine,
        pal["inst"],
        hop_radius=0.105,
        hop_side="right",
        arrow=False,
        linewidth=1.18,
        linestyle=(0, (4.2, 2.5)),
    )
    draw_polyline(
        ax,
        [(x_zt_drop, y_mid), (x_c1 - 0.89, y_mid)],
        pal["inst"],
        arrow=True,
        linewidth=1.18,
        linestyle=(0, (4.2, 2.5)),
    )
    draw_tag(ax, 10.12, y_top_bypass + 0.20, r"瞬时特征直通 $z_t$", pal["inst"], fontsize=7.8)

    # 7.7 GRU 递归滤波主干输出 h_t^{gru} -> ⊕_out -> LN -> y_t
    draw_polyline(ax, [(x_gru + 1.24, y_spine), (x_op_out - 0.22, y_spine)], pal["main"], arrow=True, linewidth=1.6)
    draw_tag(ax, 13.56, y_spine + 0.25, r"递归滤波主干 $h_t^{\mathrm{gru}}$", pal["main"], fontsize=8.4)
    draw_polyline(ax, [(x_op_out + 0.22, y_spine), (x_ln - 0.30, y_spine)], pal["main"], arrow=False, linewidth=1.55)
    draw_polyline(ax, [(x_ln + 0.30, y_spine), (x_right - w_right / 2, y_spine)], pal["main"], arrow=True, linewidth=1.6)

    # 7.8 分区 (c) 内部连线：f_t^{inst} -> ⊗_res、⊖ 与 res_gate；h_t^{gru} -> res_gate
    draw_polyline(ax, [(x_c1 + 0.89, y_mid), (x_op_out - 0.22, y_mid)], pal["inst"], arrow=True, linewidth=1.25)
    draw_tag(ax, 15.26, y_mid + 0.24, r"$f_t^{\mathrm{inst}}$", pal["inst"], fontsize=8.4)

    # f_t^{inst} -> ⊖
    draw_dot(ax, x_sub, y_mid, pal["inst"])
    draw_polyline(ax, [(x_sub, y_mid), (x_sub, y_low + 0.21)], pal["inst"], arrow=True)

    # f_t^{inst} -> res_gate
    x_f_gate = 15.76
    draw_dot(ax, x_f_gate, y_mid, pal["inst"])
    draw_polyline(ax, [(x_f_gate, y_mid), (x_f_gate, y_low + 0.45)], pal["inst"], arrow=True, linewidth=1.08)

    # h_t^{gru} -> res_gate（跨 y_mid 处使用桥弧）
    x_h_gate = 16.28
    draw_dot(ax, x_h_gate, y_spine, pal["main"])
    draw_vertical_with_hop(
        ax,
        x_h_gate,
        y_spine,
        y_low + 0.45,
        y_mid,
        pal["main"],
        hop_radius=0.105,
        hop_side="right",
        arrow=True,
        linewidth=1.08,
    )

    # 先验预测 f̂_t -> ⊖ -> 新息 e_t, |e_t| -> res_gate -> ⊗_res -> ⊕_out
    draw_polyline(ax, [(x_c1 + 0.91, y_state_rail), (x_sub, y_state_rail), (x_sub, y_low - 0.21)], pal["back"], arrow=True)
    draw_tag(ax, x_sub - 0.24, 2.38, r"$\hat{f}_t$", pal["back"], fontsize=8.4)

    draw_polyline(ax, [(x_sub + 0.21, y_low), (x_res_gate - 0.91, y_low)], pal["back"], arrow=True, linewidth=1.3)
    draw_tag(ax, (x_sub + 0.21 + x_res_gate - 0.91) / 2.0, y_low + 0.21, r"$e_t$", pal["back"], fontsize=8.2)
    draw_tag(
        ax,
        16.46,
        y_state_rail,
        r"新息 $e_t = v_t(f_t^{\mathrm{inst}}-\hat{f}_t)$（输入含 $|e_t|$）",
        pal["back"],
        fontsize=7.6,
        bbox=True,
    )

    draw_polyline(ax, [(x_res_gate + 0.91, y_low), (x_op_out, y_low), (x_op_out, y_mid - 0.22)], pal["back"], arrow=True, linewidth=1.35)
    draw_tag(ax, x_op_out + 0.34, 3.74, r"$g_t^{\mathrm{res}}$", pal["back"], fontsize=8.4)
    draw_polyline(ax, [(x_op_out, y_mid + 0.22), (x_op_out, y_spine - 0.22)], pal["back"], arrow=True, linewidth=1.4)

    # 7.9 底部紧凑状态更新与时间步单步延时回环（z^{-1}）
    x_ht_drop = 10.66
    draw_vertical_with_hop(
        ax,
        x_ht_drop,
        y_spine - 0.59,
        y_loop,
        y_state_rail,
        pal["state"],
        hop_radius=0.105,
        hop_side="right",
        arrow=False,
        linewidth=1.18,
        linestyle=(0, (4.5, 2.6)),
    )
    draw_tag(ax, x_ht_drop + 0.24, 4.32, r"$h_t$", pal["state"], fontsize=8.4)

    # 向右更新 S_t
    draw_polyline(
        ax,
        [(x_ht_drop, y_loop), (x_right, y_loop), (x_right, y_state_rail - 0.42)],
        pal["state"],
        arrow=True,
        linewidth=1.18,
        linestyle=(0, (4.5, 2.6)),
    )
    # 经单位延时 z^{-1} 向左回环至下一时刻的 S_{t-1}
    x_delay = 5.45
    draw_polyline(
        ax,
        [(x_ht_drop, y_loop), (x_delay + 0.42, y_loop)],
        pal["state"],
        arrow=False,
        linewidth=1.05,
        linestyle=(0, (2.4, 2.4)),
    )
    draw_box(
        ax, x_delay, y_loop, 0.84, 0.36,
        r"$z^{-1}$", None,
        edge_color=pal["state"], fill_color=pal["white"],
        title_size=8.4, linewidth=1.1, rounding=0.09, zorder=5,
    )
    draw_polyline(
        ax,
        [(x_delay - 0.42, y_loop), (x_left, y_loop), (x_left, y_state_rail - 0.40)],
        pal["state"],
        arrow=True,
        linewidth=1.05,
        linestyle=(0, (2.4, 2.4)),
    )
    draw_dot(ax, x_ht_drop, y_loop, pal["state"], radius=0.048)

    draw_tag(
        ax,
        3.05,
        y_loop + 0.21,
        r"跨步缓存 $S_{t-1}\leftarrow S_t$",
        pal["muted"],
        fontsize=7.5,
    )
    draw_tag(
        ax,
        8.28,
        y_loop + 0.21,
        r"仅缓存上一帧 $(o_{t-1},\,v_{t-1})$",
        pal["muted"],
        fontsize=7.5,
    )
    draw_tag(
        ax,
        15.16,
        y_loop + 0.21,
        r"紧凑状态更新 $S_t \in \mathbb{R}^{1 \times (L\cdot H + D + 1)}$（$m_t=0$ 同步清零隐态、差分与新息）",
        pal["muted"],
        fontsize=7.5,
    )

    # =========================================================================
    # 8. 底部极简算子与线型图例条（与整体左右边缘对称对齐）
    # =========================================================================
    y_leg = 0.26
    ax.plot([0.12, 20.48], [0.58, 0.58], color=pal["border"], linewidth=0.75, zorder=1)

    legend_ops = [
        (0.55, r"$\times$", pal["front"], "逐元素相乘"),
        (2.85, r"$+$", pal["main"], "逐元素相加"),
        (5.15, r"$-$", pal["back"], "先验新息做差"),
    ]
    for lx, sym, col, desc in legend_ops:
        draw_op(ax, lx, y_leg, sym, col, radius=0.16, fontsize=9.8)
        ax.text(lx + 0.28, y_leg, desc, fontsize=7.9, color=pal["muted"], ha="left", va="center")

    ax.plot([7.95, 8.62], [y_leg, y_leg], color=pal["main"], linewidth=1.6)
    ax.text(8.76, y_leg, "主前向特征流", fontsize=7.9, color=pal["muted"], ha="left", va="center")

    ax.plot([11.05, 11.72], [y_leg, y_leg], color=pal["inst"], linewidth=1.22, linestyle=(0, (4.2, 2.5)))
    ax.text(11.86, y_leg, "瞬时特征直通", fontsize=7.9, color=pal["muted"], ha="left", va="center")

    ax.plot([14.15, 14.82], [y_leg, y_leg], color=pal["state"], linewidth=1.22, linestyle=(0, (4.5, 2.6)))
    ax.text(
        14.96,
        y_leg,
        "紧凑状态循环 / 保守门控初值 " + r"$b_0=-2$（$\approx 0.12$）",
        fontsize=7.9,
        color=pal["muted"],
        ha="left",
        va="center",
    )

    return fig


def save_df_gru_outputs(
    output_dir: Path,
    prefix: str,
    *,
    theme: str = DEFAULT_THEME,
    formats: Sequence[str] = ("pdf", "svg", "png"),
    dpi: int = 600,
) -> Dict[str, Path]:
    """按指定配色主题和导出格式保存结构图文件。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig = build_df_gru_figure(theme=theme)
    saved: Dict[str, Path] = {}
    try:
        for fmt in formats:
            out_path = output_dir / f"{prefix}.{fmt}"
            if fmt == "png":
                fig.savefig(out_path, format="png", dpi=dpi)
            else:
                fig.savefig(out_path, format=fmt)
            saved[fmt] = out_path
    finally:
        plt.close(fig)
    return saved


def build_variant_comparison_figure(
    variant_items: Sequence[Tuple[str, Path]],
    output_path: Path,
    *,
    dpi: int = 260,
) -> Path:
    """将多版候选配色单图纵向拼接为对比预览总图，附色块色号标注。"""
    configure_thesis_style()
    n = len(variant_items)
    fig, axes = plt.subplots(
        n,
        1,
        figsize=(12.8, 5.15 * n),
        dpi=200,
        gridspec_kw={"hspace": 0.16},
    )
    if n == 1:
        axes = [axes]

    for ax, (theme_key, png_path) in zip(axes, variant_items):
        meta = THEMES[theme_key]
        pal: Mapping[str, str] = meta["palette"]  # type: ignore[assignment]
        img = mpimg.imread(png_path)
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(BASE_PALETTE["border"])
            spine.set_linewidth(1.0)

        # 面板顶部标题与替换色色块
        ax.text(
            0.0,
            1.028,
            str(meta["label"]),
            transform=ax.transAxes,
            fontsize=11.0,
            fontweight="bold",
            color=BASE_PALETTE["text"],
            ha="left",
            va="bottom",
        )
        # 右侧色卡条：展示本次替换的 分区(c) 与 瞬时直通 色块及 HEX
        swatch_y = 1.032
        swatch_h = 0.036
        swatch_w = 0.017
        ax.add_patch(
            Rectangle(
                (0.555, swatch_y),
                swatch_w,
                swatch_h,
                transform=ax.transAxes,
                facecolor=pal["back"],
                edgecolor=BASE_PALETTE["text"],
                linewidth=0.5,
                clip_on=False,
            )
        )
        ax.text(
            0.577,
            1.028,
            f"分区(c) {pal['back']}",
            transform=ax.transAxes,
            fontsize=9.3,
            color=pal["back"],
            fontweight="bold",
            ha="left",
            va="bottom",
        )
        ax.add_patch(
            Rectangle(
                (0.775, swatch_y),
                swatch_w,
                swatch_h,
                transform=ax.transAxes,
                facecolor=pal["inst"],
                edgecolor=BASE_PALETTE["text"],
                linewidth=0.5,
                clip_on=False,
            )
        )
        ax.text(
            0.797,
            1.028,
            f"瞬时直通 {pal['inst']}",
            transform=ax.transAxes,
            fontsize=9.3,
            color=pal["inst"],
            fontweight="bold",
            ha="left",
            va="bottom",
        )

    fig.subplots_adjust(left=0.015, right=0.985, top=0.972, bottom=0.012)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="png", dpi=dpi)
    plt.close(fig)
    return output_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="输出目录（默认 %(default)s）",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="df_gru_architecture",
        help="输出文件名前缀（默认 %(default)s）",
    )
    parser.add_argument(
        "--theme",
        type=str,
        choices=tuple(THEMES.keys()),
        default=DEFAULT_THEME,
        help="配色主题（默认 %(default)s）",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=("pdf", "svg", "png"),
        default=("pdf", "svg", "png"),
        help="导出的文件格式（默认全部导出 pdf svg png）",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
        help="PNG 导出分辨率（默认 %(default)s）",
    )
    parser.add_argument(
        "--render-variants",
        action="store_true",
        help="批量导出三版候选配色单图 PNG 及三合一纵排对比总图至子目录（不覆盖原图）",
    )
    parser.add_argument(
        "--variant-group",
        type=str,
        choices=tuple(VARIANT_GROUPS.keys()),
        default="v1_refine",
        help="与 --render-variants 配合使用的候选配色分组（默认 %(default)s）",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)

    if args.render_variants:
        subdir_name = "variants" if args.variant_group == "round1" else f"variants_{args.variant_group}"
        variants_dir = args.output_dir / subdir_name
        variants_dir.mkdir(parents=True, exist_ok=True)
        theme_keys = VARIANT_GROUPS[args.variant_group]
        variant_items: list[Tuple[str, Path]] = []
        for theme_key in theme_keys:
            saved = save_df_gru_outputs(
                variants_dir,
                f"{args.prefix}_{theme_key}",
                theme=theme_key,
                formats=("png",),
                dpi=args.dpi,
            )
            png_path = saved["png"]
            variant_items.append((theme_key, png_path))
            print(f"已生成候选图 [{theme_key}]: {png_path}")

        comp_name = (
            f"{args.prefix}_variants_comparison.png"
            if args.variant_group == "round1"
            else f"{args.prefix}_{args.variant_group}_comparison.png"
        )
        comp_path = variants_dir / comp_name
        build_variant_comparison_figure(variant_items, comp_path)
        print(f"已生成三版纵排对比总图: {comp_path}")
        return

    saved = save_df_gru_outputs(
        args.output_dir,
        args.prefix,
        theme=args.theme,
        formats=args.formats,
        dpi=args.dpi,
    )
    for fmt, out_path in saved.items():
        if fmt == "png":
            print(f"已生成 PNG ({args.dpi} DPI, theme={args.theme}): {out_path}")
        else:
            print(f"已生成 {fmt.upper()} (theme={args.theme}): {out_path}")


if __name__ == "__main__":
    main()
