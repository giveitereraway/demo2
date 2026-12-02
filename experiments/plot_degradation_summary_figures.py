"""读取观测退化评估结果（E0~E5）的 summary.csv，按第 3 章统一论文风格重绘平均奖励对比图与 2×2 核心指标对比图。

本脚本仅做后处理出图，不覆盖原始评估目录中已有的图片；
配色方案、字体、图例顺序与坐标轴排版与 `plot_temporal_rewards.py`（图 1）
及 `plot_degradation_smoothed_rewards.py`（图 3）保持完全一致。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception as exc:  # pragma: no cover - 仅绘图库缺失时触发
    raise SystemExit(
        "未能导入 matplotlib，无法绘制图片。请确认当前 Python 环境已安装 matplotlib。"
    ) from exc


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULT_DIR = (
    REPO_ROOT
    / "experiments"
    / "results"
    / "chapter_3"
    / "heading_observation_degradation"
    / "heading_observation_degradation"
    / "时序算法对比"
)
ABLATION2X2_RESULT_DIR = (
    REPO_ROOT
    / "experiments"
    / "results"
    / "chapter_3"
    / "heading_observation_degradation"
    / "heading_observation_degradation"
    / "2×2组合算法对比"
)
DEFAULT_CONDITIONS = ("E0", "E1", "E2", "E3", "E4", "E5")

# 与 plot_temporal_rewards.py（图 1）和 plot_degradation_smoothed_rewards.py（图 3）
# 保持完全一致的第 3 章统一配色、图例名称与层级规范
MODEL_SPECS = [
    {
        "model_key": "ppo-igru",
        "label": "iGRU",
        "color": "#C44E52",  # 学术砖红（主方案）
        "linewidth": 2.1,
        "marker": "o",
        "markersize": 6.4,
        "zorder": 5,
    },
    {
        "model_key": "ppo-gru",
        "label": "GRU",
        "color": "#E69F00",  # 暖橙黄
        "linewidth": 1.7,
        "marker": "s",
        "markersize": 5.6,
        "zorder": 4,
    },
    {
        "model_key": "ppo-attention",
        "label": "Temporal Attention",
        "color": "#4C72B0",  # 学术深蓝
        "linewidth": 1.7,
        "marker": "D",
        "markersize": 5.4,
        "zorder": 3,
    },
    {
        "model_key": "ppo-lstm",
        "label": "LSTM",
        "color": "#55A868",  # 学术松绿
        "linewidth": 1.7,
        "marker": "^",
        "markersize": 6.0,
        "zorder": 2,
    },
]

# 与 plot_temporal_rewards.py / plot_degradation_smoothed_rewards.py --preset ablation2x2
# 完全一致的 2×2 组合配色、图例顺序与折线标记规范
ABLATION2X2_MODEL_SPECS = [
    {
        "model_key": "spo-igru",
        "label": "SPO+iGRU",
        "color": "#C44E52",  # 学术砖红（最终主方案）
        "linewidth": 2.1,
        "marker": "o",
        "markersize": 6.4,
        "zorder": 5,
    },
    {
        "model_key": "ppo-igru",
        "label": "PPO+iGRU",
        "color": "#E69F00",  # 暖橙黄
        "linewidth": 1.7,
        "marker": "s",
        "markersize": 5.6,
        "zorder": 4,
    },
    {
        "model_key": "spo-gru",
        "label": "SPO+GRU",
        "color": "#55A868",  # 学术松绿
        "linewidth": 1.7,
        "marker": "^",
        "markersize": 6.0,
        "zorder": 3,
    },
    {
        "model_key": "ppo-gru",
        "label": "PPO+GRU",
        "color": "#4C72B0",  # 学术深蓝
        "linewidth": 1.7,
        "marker": "D",
        "markersize": 5.4,
        "zorder": 2,
    },
]

PRESETS: Dict[str, Dict[str, object]] = {
    "temporal": {
        "result_dir": DEFAULT_RESULT_DIR,
        "models": MODEL_SPECS,
        "success_ylim": (0.0, 45.0),
        "success_yticks": [0, 10, 20, 30, 40],
    },
    "ablation2x2": {
        "result_dir": ABLATION2X2_RESULT_DIR,
        "models": ABLATION2X2_MODEL_SPECS,
        "success_ylim": (0.0, 50.0),
        "success_yticks": [0, 10, 20, 30, 40, 50],
    },
}

METRIC_PANELS: Tuple[Dict[str, object], ...] = (
    {
        "column": "success_rate",
        "scale": 100.0,
        "title": "(a) 整局成功率",
        "ylabel": "整局成功率 (%)",
        "ylim": (0.0, 45.0),
        "yticks": [0, 10, 20, 30, 40],
    },
    {
        "column": "heading_mae_deg_mean",
        "scale": 1.0,
        "title": "(b) 航向 MAE",
        "ylabel": "航向 MAE (°)",
        "ylim": None,
        "yticks": None,
    },
    {
        "column": "altitude_mae_m_mean",
        "scale": 1.0,
        "title": "(c) 高度 MAE",
        "ylabel": "高度 MAE (m)",
        "ylim": None,
        "yticks": None,
    },
    {
        "column": "speed_mae_mps_mean",
        "scale": 1.0,
        "title": "(d) 速度 MAE",
        "ylabel": "速度 MAE (m/s)",
        "ylim": None,
        "yticks": None,
    },
)


def configure_thesis_style() -> None:
    """配置中文硕士论文插图风格（与图 1、图 3 完全一致）。"""
    plt.rcParams.update(
        {
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Noto Sans CJK SC",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 10.5,
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_summary_csv(
    summary_path: Path,
    conditions: Sequence[str],
    model_specs: Sequence[Dict[str, object]] = MODEL_SPECS,
) -> Dict[Tuple[str, str], Dict[str, float]]:
    """读取 summary.csv，返回 (model_key, condition) -> 数值指标字典。"""
    if not summary_path.exists():
        raise FileNotFoundError(f"缺少汇总结果文件: {summary_path}")

    table: Dict[Tuple[str, str], Dict[str, float]] = {}
    with summary_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            model_key = row["model"].strip()
            cond = row["condition"].strip()
            metrics: Dict[str, float] = {}
            for col in (
                "episode_reward_mean",
                "success_rate",
                "heading_mae_deg_mean",
                "altitude_mae_m_mean",
                "speed_mae_mps_mean",
            ):
                metrics[col] = float(row[col])
            table[(model_key, cond)] = metrics

    for spec in model_specs:
        mk = str(spec["model_key"])
        for cond in conditions:
            if (mk, cond) not in table:
                raise KeyError(f"summary.csv 缺少记录: model={mk}, condition={cond}")
    return table


def _plot_series_on_ax(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    spec: Dict[str, object],
) -> None:
    """按统一视觉规范绘制单条离散档位实线折线。"""
    ax.plot(
        x,
        y,
        color=str(spec["color"]),
        linestyle="-",
        linewidth=float(spec["linewidth"]),
        marker=str(spec["marker"]),
        markersize=float(spec["markersize"]),
        markerfacecolor=str(spec["color"]),
        markeredgecolor="white",
        markeredgewidth=0.7,
        label=str(spec["label"]),
        zorder=int(spec["zorder"]),
    )


def plot_mean_reward_figure(
    table: Dict[Tuple[str, str], Dict[str, float]],
    conditions: Sequence[str],
    output_dir: Path,
    formats: Sequence[str],
    dpi: int,
    model_specs: Sequence[Dict[str, object]] = MODEL_SPECS,
) -> List[Path]:
    """重绘图 2：E0~E5 各退化档位的平均单局累计奖励对比图。"""
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    x = np.arange(len(conditions), dtype=np.float64)

    all_vals: List[float] = []
    for spec in model_specs:
        mk = str(spec["model_key"])
        y = np.array([table[(mk, cond)]["episode_reward_mean"] for cond in conditions], dtype=np.float64)
        all_vals.extend(y.tolist())
        _plot_series_on_ax(ax, x, y, spec)

    ax.set_xticks(x)
    ax.set_xticklabels(conditions)
    ax.set_xlim(-0.28, len(conditions) - 1 + 0.28)

    y_min = min(all_vals)
    y_max = max(all_vals)
    pad = (y_max - y_min) * 0.08
    ax.set_ylim(max(0.0, y_min - pad), y_max + pad)

    ax.set_xlabel("观测退化档位")
    ax.set_ylabel("平均单局累计奖励")
    ax.grid(True, linestyle="--", linewidth=0.65, color="#CCCCCC", alpha=0.65)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=len(model_specs),
        frameon=False,
        handlelength=2.3,
        columnspacing=1.5,
    )

    stem = "mean_reward_e0_e5"
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for fmt in formats:
        out_path = output_dir / f"{stem}.{fmt}"
        fig.savefig(out_path, dpi=dpi)
        saved.append(out_path)
    plt.close(fig)
    return saved


def plot_metrics_2x2_figure(
    table: Dict[Tuple[str, str], Dict[str, float]],
    conditions: Sequence[str],
    output_dir: Path,
    formats: Sequence[str],
    dpi: int,
    model_specs: Sequence[Dict[str, object]] = MODEL_SPECS,
    success_ylim: Tuple[float, float] = (0.0, 45.0),
    success_yticks: Sequence[float] = (0, 10, 20, 30, 40),
) -> List[Path]:
    """重绘图 4：2×2 整局成功率与航向/高度/速度 MAE 对比图。"""
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10.2, 6.8),
        sharex=True,
    )
    x = np.arange(len(conditions), dtype=np.float64)

    for ax, panel in zip(axes.flat, METRIC_PANELS):
        col = str(panel["column"])
        scale = float(panel["scale"])
        panel_vals: List[float] = []

        for spec in model_specs:
            mk = str(spec["model_key"])
            y = np.array([table[(mk, cond)][col] * scale for cond in conditions], dtype=np.float64)
            panel_vals.extend(y.tolist())
            _plot_series_on_ax(ax, x, y, spec)

        ax.set_title(str(panel["title"]), pad=6)
        ax.set_ylabel(str(panel["ylabel"]))
        ax.set_xticks(x)
        ax.set_xticklabels(conditions)
        ax.set_xlim(-0.28, len(conditions) - 1 + 0.28)
        ax.grid(True, linestyle="--", linewidth=0.6, color="#CCCCCC", alpha=0.65)

        if col == "success_rate":
            ax.set_ylim(*success_ylim)
            ax.set_yticks(list(success_yticks))
        elif panel["ylim"] is not None:
            ax.set_ylim(*panel["ylim"])  # type: ignore[misc]
            if panel["yticks"] is not None:
                ax.set_yticks(panel["yticks"])  # type: ignore[arg-type]
        else:
            y_min = min(panel_vals)
            y_max = max(panel_vals)
            pad = max((y_max - y_min) * 0.10, 0.3)
            ax.set_ylim(y_min - pad, y_max + pad)

    fig.supxlabel("观测退化档位", fontsize=11.5, y=0.015)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=len(model_specs),
        frameon=False,
        handlelength=2.3,
        columnspacing=1.8,
    )

    fig.subplots_adjust(
        left=0.085,
        right=0.985,
        top=0.895,
        bottom=0.095,
        wspace=0.22,
        hspace=0.22,
    )

    stem = "degradation_metrics_2x2"
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for fmt in formats:
        out_path = output_dir / f"{stem}.{fmt}"
        fig.savefig(out_path, dpi=dpi)
        saved.append(out_path)
    plt.close(fig)
    return saved


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="按第 3 章统一论文风格重绘 E0~E5 平均奖励图（图 2）与 2×2 核心指标图（图 4）。"
    )
    parser.add_argument(
        "--preset",
        choices=tuple(PRESETS.keys()),
        default="temporal",
        help="实验组预设：temporal（4 种时序结构对比）或 ablation2x2（PPO/SPO × GRU/iGRU 对比）。",
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=None,
        help="包含 summary.csv 的观测退化评估结果目录；未指定时按 --preset 使用默认目录。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录；默认写入 <result-dir>/paper_figures。",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=list(DEFAULT_CONDITIONS),
        help="绘制的观测退化档位顺序。",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["png", "pdf"],
        help="导出图片格式列表。",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="位图导出 DPI。",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    configure_thesis_style()

    preset_cfg = PRESETS[args.preset]
    model_specs = preset_cfg["models"]
    result_dir = (args.result_dir or preset_cfg["result_dir"]).resolve()  # type: ignore[union-attr]
    output_dir = (args.output_dir or (result_dir / "paper_figures")).resolve()
    conditions = tuple(args.conditions)

    table = load_summary_csv(result_dir / "summary.csv", conditions, model_specs=model_specs)  # type: ignore[arg-type]

    fig2_paths = plot_mean_reward_figure(
        table=table,
        conditions=conditions,
        output_dir=output_dir,
        formats=args.formats,
        dpi=args.dpi,
        model_specs=model_specs,  # type: ignore[arg-type]
    )
    fig4_paths = plot_metrics_2x2_figure(
        table=table,
        conditions=conditions,
        output_dir=output_dir,
        formats=args.formats,
        dpi=args.dpi,
        model_specs=model_specs,  # type: ignore[arg-type]
        success_ylim=preset_cfg["success_ylim"],  # type: ignore[arg-type]
        success_yticks=preset_cfg["success_yticks"],  # type: ignore[arg-type]
    )

    manifest = {
        "preset": args.preset,
        "result_dir": str(result_dir),
        "output_dir": str(output_dir),
        "conditions": list(conditions),
        "style_reference": [
            "experiments/plot_temporal_rewards.py",
            "experiments/plot_degradation_smoothed_rewards.py",
        ],
        "figures": {
            "mean_reward_e0_e5": [str(p) for p in fig2_paths],
            "degradation_metrics_2x2": [str(p) for p in fig4_paths],
        },
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
