"""读取观测退化评估结果（E0~E5）的 episodes.csv 并生成论文级满窗口滑动平均奖励图。

本脚本只做后处理，不重新运行仿真，也不覆盖原始结果目录中已有的图片；
采用满窗口居中滑动平均彻底消除前向累积窗口在左侧产生的冷启动毛刺，
并保持与第 3 章训练奖励曲线完全一致的配色、字体与图例风格。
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

# 与 plot_temporal_rewards.py 保持完全一致的第 3 章统一配色与线宽规范
MODEL_SPECS = [
    {
        "dir_name": "ppo-igru",
        "label": "iGRU",
        "color": "#C44E52",  # 学术砖红（主方案）
        "linewidth": 2.0,
        "zorder": 5,
    },
    {
        "dir_name": "ppo-gru",
        "label": "GRU",
        "color": "#E69F00",  # 暖橙黄
        "linewidth": 1.6,
        "zorder": 4,
    },
    {
        "dir_name": "ppo-attention",
        "label": "Temporal Attention",
        "color": "#4C72B0",  # 学术深蓝
        "linewidth": 1.6,
        "zorder": 3,
    },
    {
        "dir_name": "ppo-lstm",
        "label": "LSTM",
        "color": "#55A868",  # 学术松绿
        "linewidth": 1.6,
        "zorder": 2,
    },
]

# 与 plot_temporal_rewards.py --preset ablation2x2 完全一致的 2×2 组合配色与图例顺序
ABLATION2X2_MODEL_SPECS = [
    {
        "dir_name": "spo-igru",
        "label": "SPO+iGRU",
        "color": "#C44E52",  # 学术砖红（最终主方案）
        "linewidth": 2.0,
        "zorder": 5,
    },
    {
        "dir_name": "ppo-igru",
        "label": "PPO+iGRU",
        "color": "#E69F00",  # 暖橙黄
        "linewidth": 1.6,
        "zorder": 4,
    },
    {
        "dir_name": "spo-gru",
        "label": "SPO+GRU",
        "color": "#55A868",  # 学术松绿
        "linewidth": 1.6,
        "zorder": 3,
    },
    {
        "dir_name": "ppo-gru",
        "label": "PPO+GRU",
        "color": "#4C72B0",  # 学术深蓝
        "linewidth": 1.6,
        "zorder": 2,
    },
]

PRESETS: Dict[str, Dict[str, object]] = {
    "temporal": {
        "result_dir": DEFAULT_RESULT_DIR,
        "models": MODEL_SPECS,
    },
    "ablation2x2": {
        "result_dir": ABLATION2X2_RESULT_DIR,
        "models": ABLATION2X2_MODEL_SPECS,
    },
}


def configure_thesis_style() -> None:
    """配置中文硕士论文插图风格。"""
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


def load_episodes_csv(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """读取单个工况下的 episodes.csv，返回按 trial_id 排序的局号与累计奖励。"""
    if not path.exists():
        raise FileNotFoundError(f"缺少评估结果文件: {path}")

    rows: List[Tuple[int, float]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            trial_id = int(float(row["trial_id"]))
            reward = float(row["episode_reward"])
            rows.append((trial_id, reward))

    if not rows:
        raise ValueError(f"episodes.csv 为空: {path}")

    rows.sort(key=lambda item: item[0])
    trials = np.asarray([item[0] for item in rows], dtype=np.float64)
    rewards = np.asarray([item[1] for item in rows], dtype=np.float64)
    return trials, rewards


def valid_centered_moving_stats(
    trials: np.ndarray,
    values: np.ndarray,
    window: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算满窗口居中滑动均值与窗口均值标准误（SEM = std / sqrt(W)）。

    只保留包含完整 `window` 个样本的区间，彻底消除左端冷启动毛刺。
    """
    n = values.size
    window = max(1, int(window))
    if window > n:
        raise ValueError(f"滑动窗口 {window} 大于总评估局数 {n}")

    out_len = n - window + 1
    x_centers = np.empty(out_len, dtype=np.float64)
    means = np.empty(out_len, dtype=np.float64)
    sems = np.empty(out_len, dtype=np.float64)

    sqrt_w = float(np.sqrt(window))
    for i in range(out_len):
        chunk = values[i : i + window]
        x_centers[i] = 0.5 * (trials[i] + trials[i + window - 1])
        means[i] = float(np.mean(chunk))
        sems[i] = float(np.std(chunk, ddof=1) / sqrt_w) if window > 1 else 0.0

    return x_centers, means, sems


def load_all_conditions(
    result_dir: Path,
    conditions: Sequence[str],
    model_specs: Sequence[Dict[str, object]] = MODEL_SPECS,
) -> Dict[str, List[Dict[str, object]]]:
    """按工况读取所有模型的逐局奖励序列。"""
    data_by_condition: Dict[str, List[Dict[str, object]]] = {}
    for cond in conditions:
        entries: List[Dict[str, object]] = []
        for spec in model_specs:
            csv_path = result_dir / str(spec["dir_name"]) / cond / "episodes.csv"
            trials, rewards = load_episodes_csv(csv_path)
            entries.append(
                {
                    **spec,
                    "trials": trials,
                    "rewards": rewards,
                    "mean": float(np.mean(rewards)),
                    "std": float(np.std(rewards, ddof=1)),
                    "num_episodes": int(rewards.size),
                }
            )
        data_by_condition[cond] = entries
    return data_by_condition


def plot_condition_grid(
    data_by_condition: Dict[str, List[Dict[str, object]]],
    conditions: Sequence[str],
    window: int,
    band_mode: str,
    output_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> List[Path]:
    """绘制 2×3 六宫格（E0~E5）满窗口居中滑动平均对比图。

    Args:
        band_mode: 'clean' 表示纯平滑实线，'sem' 表示平滑实线 + 窗口均值标准误(±1 SEM)阴影带。
    """
    ncols = 3
    nrows = int(np.ceil(len(conditions) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(12.2, 6.4),
        sharex=True,
        squeeze=False,
    )

    x_min_global: Optional[float] = None
    x_max_global: Optional[float] = None

    for ax, cond in zip(axes.flat, conditions):
        entries = data_by_condition[cond]
        y_lows: List[float] = []
        y_highs: List[float] = []

        for item in entries:
            x_c, means, sems = valid_centered_moving_stats(
                item["trials"],  # type: ignore[arg-type]
                item["rewards"],  # type: ignore[arg-type]
                window=window,
            )
            if x_min_global is None:
                x_min_global = float(x_c[0])
                x_max_global = float(x_c[-1])

            color = str(item["color"])
            lw = float(item["linewidth"])
            zorder = int(item["zorder"])

            if band_mode == "sem":
                lower = means - sems
                upper = means + sems
                ax.fill_between(
                    x_c,
                    lower,
                    upper,
                    color=color,
                    alpha=0.13,
                    linewidth=0.0,
                    zorder=zorder - 0.5,
                )
                y_lows.append(float(np.min(lower)))
                y_highs.append(float(np.max(upper)))
            elif band_mode == "clean":
                y_lows.append(float(np.min(means)))
                y_highs.append(float(np.max(means)))
            else:
                raise ValueError(f"不支持的波动层模式: {band_mode}")

            ax.plot(
                x_c,
                means,
                color=color,
                linewidth=lw,
                label=str(item["label"]),
                zorder=zorder,
            )

        # 各工况独立适配纵轴，留出 8% 上下呼吸空间
        y_min = min(y_lows)
        y_max = max(y_highs)
        span = max(y_max - y_min, 10.0)
        pad = span * 0.08
        ax.set_ylim(y_min - pad, y_max + pad)
        ax.set_title(cond, pad=6)
        ax.grid(True, linestyle="--", linewidth=0.6, color="#CCCCCC", alpha=0.65)

    for ax in axes.flat[len(conditions) :]:
        ax.set_visible(False)

    if x_min_global is not None and x_max_global is not None:
        margin = max(2.0, (x_max_global - x_min_global) * 0.015)
        axes[0, 0].set_xlim(x_min_global - margin, x_max_global + margin)

    # 底部居中统一横轴，左侧统一纵轴
    fig.supxlabel("评估局号（滑动窗口中心位置）", fontsize=11.5, y=0.01)
    fig.supylabel("平滑单局累计奖励", fontsize=11.5, x=0.008)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=len(handles),
        frameon=False,
        handlelength=2.3,
        columnspacing=1.8,
    )

    fig.subplots_adjust(
        left=0.068,
        right=0.988,
        top=0.895,
        bottom=0.095,
        wspace=0.18,
        hspace=0.22,
    )

    stem = f"e0_e5_reward_valid_cma_w{window}_{band_mode}"
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for fmt in formats:
        out_path = output_dir / f"{stem}.{fmt}"
        fig.savefig(out_path, dpi=dpi)
        saved.append(out_path)
    plt.close(fig)
    return saved


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="对 E0~E5 观测退化评估奖励做满窗口居中滑动平均并出图。")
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
        help="包含各模型 E0~E5 结果的目录；未指定时按 --preset 使用默认目录。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录；默认写入 <result-dir>/smoothed_paper_figures。",
    )
    parser.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS), help="需要绘制的工况顺序。")
    parser.add_argument("--windows", type=int, nargs="+", default=[30, 50, 80], help="满窗口滑动平均局数列表。")
    parser.add_argument("--modes", choices=["clean", "sem"], nargs="+", default=["clean", "sem"], help="波动层模式。")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"], help="导出格式。")
    parser.add_argument("--dpi", type=int, default=300, help="位图导出 DPI。")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    configure_thesis_style()

    preset_cfg = PRESETS[args.preset]
    model_specs = preset_cfg["models"]
    result_dir = (args.result_dir or preset_cfg["result_dir"]).resolve()  # type: ignore[union-attr]
    output_dir = (args.output_dir or (result_dir / "smoothed_paper_figures")).resolve()
    conditions = tuple(args.conditions)

    data_by_condition = load_all_conditions(result_dir, conditions, model_specs=model_specs)  # type: ignore[arg-type]

    summary_table: Dict[str, Dict[str, Dict[str, float]]] = {}
    for cond in conditions:
        summary_table[cond] = {
            str(item["label"]): {
                "mean": round(float(item["mean"]), 2),
                "std": round(float(item["std"]), 2),
            }
            for item in data_by_condition[cond]
        }

    manifest: Dict[str, object] = {
        "preset": args.preset,
        "result_dir": str(result_dir),
        "output_dir": str(output_dir),
        "smoothing": "valid_centered_moving_average",
        "conditions": list(conditions),
        "condition_means_and_stds": summary_table,
        "figures": [],
    }

    sample_trials = data_by_condition[conditions[0]][0]["trials"]
    trial_first = float(sample_trials[0])  # type: ignore[index]
    trial_last = float(sample_trials[-1])  # type: ignore[index]

    for window in args.windows:
        for mode in args.modes:
            paths = plot_condition_grid(
                data_by_condition=data_by_condition,
                conditions=conditions,
                window=window,
                band_mode=mode,
                output_dir=output_dir,
                formats=args.formats,
                dpi=args.dpi,
            )
            valid_start = trial_first + 0.5 * (window - 1)
            valid_end = trial_last - 0.5 * (window - 1)
            manifest["figures"].append(  # type: ignore[union-attr]
                {
                    "window_episodes": window,
                    "valid_center_range": [valid_start, valid_end],
                    "band_mode": mode,
                    "files": [str(p) for p in paths],
                }
            )

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
