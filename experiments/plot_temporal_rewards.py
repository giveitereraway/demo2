"""读取不同时序模型的本地 SwanLab 训练日志并生成论文级平均奖励对比图。

本脚本按 SwanLab 的 32KB LevelDB WAL 块格式完整重组 `.swanlab` 二进制记录，
提取 `average_episode_rewards` 序列，无需依赖在线服务或单独导出 CSV，
支持按居中滑动平均生成多组候选插图（淡色原始曲线底纹版 / 窗口内滑动标准差阴影带版，
以及多档窗口对比）。
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
except Exception as exc:  # pragma: no cover - 仅绘图库缺失时触发
    raise SystemExit(
        "未能导入 matplotlib，无法绘制图片。请确认当前 Python 环境已安装 matplotlib。"
    ) from exc


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG_ROOT = (
    REPO_ROOT
    / "scripts"
    / "results"
    / "SingleControl"
    / "1"
    / "heading"
    / "ppo"
    / "mixed带噪观察训练"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "experiments" / "outputs" / "paper_figures" / "temporal_rewards"

# 四个时序模型的显示配置：突出 iGRU 主方案，兼顾论文黑白/彩色打印区分度
MODEL_SPECS = [
    {
        "dir_name": "heading_clip_igru_mixed",
        "label": "iGRU",
        "color": "#C44E52",  # 学术砖红（主方案）
        "linewidth": 2.1,
        "zorder": 5,
    },
    {
        "dir_name": "heading_clip_gru_mixed",
        "label": "GRU",
        "color": "#E69F00",  # 暖橙黄
        "linewidth": 1.75,
        "zorder": 4,
    },
    {
        "dir_name": "heading_clip_temporal_attention_mixed",
        "label": "Temporal Attention",
        "color": "#4C72B0",  # 学术深蓝
        "linewidth": 1.75,
        "zorder": 3,
    },
    {
        "dir_name": "heading_clip_lstm_mixed",
        "label": "LSTM",
        "color": "#55A868",  # 学术松绿
        "linewidth": 1.75,
        "zorder": 2,
    },
]

# 2×2 算法组合对比（PPO/SPO × GRU/iGRU）：四色高对比纯实线，突出最终主方案 SPO+iGRU
ABLATION2X2_MODEL_SPECS = [
    {
        "dir_name": "heading_spo_igru_mixed",
        "label": "SPO+iGRU",
        "color": "#C44E52",  # 学术砖红（最终主方案）
        "linewidth": 2.1,
        "zorder": 5,
    },
    {
        "dir_name": "heading_clip_igru_mixed",
        "label": "PPO+iGRU",
        "color": "#E69F00",  # 暖橙黄
        "linewidth": 1.75,
        "zorder": 4,
    },
    {
        "dir_name": "heading_spo_gru_mixed",
        "label": "SPO+GRU",
        "color": "#55A868",  # 学术松绿
        "linewidth": 1.75,
        "zorder": 3,
    },
    {
        "dir_name": "heading_clip_gru_mixed",
        "label": "PPO+GRU",
        "color": "#4C72B0",  # 学术深蓝
        "linewidth": 1.75,
        "zorder": 2,
    },
]

# 按实验组组织的第 3 章训练奖励曲线预设配置
PRESETS: Dict[str, Dict[str, object]] = {
    "temporal": {
        "models": MODEL_SPECS,
        "output_dir": DEFAULT_OUTPUT_DIR,
        "file_prefix": "temporal_reward",
        "ylim": (-25.0, 425.0),
        "inset_xlim": (6.0, 10.0),
        "inset_ylim": (305.0, 408.0),
        "inset_xticks": [6, 7, 8, 9, 10],
        "inset_yticks": [320, 350, 380, 400],
    },
    "ablation2x2": {
        "models": ABLATION2X2_MODEL_SPECS,
        "output_dir": REPO_ROOT / "experiments" / "outputs" / "paper_figures" / "ablation2x2_rewards",
        "file_prefix": "ablation2x2_reward",
        "ylim": (-25.0, 445.0),
        "inset_xlim": (6.0, 10.0),
        "inset_ylim": (305.0, 432.0),
        "inset_xticks": [6, 7, 8, 9, 10],
        "inset_yticks": [310, 350, 390, 430],
    },
}


def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    """解析 protobuf varint 整数。"""
    result = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7


def _iter_swanlab_records(path: Path) -> Iterator[bytes]:
    """按 SwanLab 32KB LevelDB WAL 块格式完整重组每一条 protobuf 记录。"""
    data = path.read_bytes()
    if data[:4] != b":SWL":
        raise ValueError(f"非预期的 .swanlab 文件头: {path}")

    block_size = 32768
    pos = 7  # 跳过 7 字节文件头（':SWL' + 3 字节版本/校验信息）
    buf = bytearray()
    total_len = len(data)

    while pos + 7 <= total_len:
        rem = block_size - (pos % block_size)
        if rem < 7:
            pos += rem
            continue
        _crc, length, rtype = struct.unpack_from("<IHB", data, pos)
        if rtype == 0:
            pos += rem
            continue
        pos += 7
        chunk = data[pos : pos + length]
        pos += length
        if rtype == 1:  # FULL
            yield bytes(chunk)
        elif rtype == 2:  # FIRST
            buf = bytearray(chunk)
        elif rtype == 3:  # MIDDLE
            buf.extend(chunk)
        elif rtype == 4:  # LAST
            buf.extend(chunk)
            yield bytes(buf)
            buf = bytearray()


def _parse_pb_fields(buf: bytes) -> List[Tuple[int, int, object]]:
    """轻量解析单层 protobuf 字段列表（field_num, wire_type, value）。"""
    pos = 0
    total_len = len(buf)
    fields: List[Tuple[int, int, object]] = []
    while pos < total_len:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
        elif wire_type == 1:
            val = struct.unpack_from("<d", buf, pos)[0]
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            val = buf[pos : pos + length]
            pos += length
        elif wire_type == 5:
            val = struct.unpack_from("<f", buf, pos)[0]
            pos += 4
        else:
            break
        fields.append((field_num, wire_type, val))
    return fields


def parse_swanlab_scalar(path: Path, metric_key: str = "average_episode_rewards") -> Tuple[np.ndarray, np.ndarray]:
    """从 `.swanlab` 日志文件中解析指定标量指标的 (step, value) 序列。"""
    key_bytes = metric_key.encode("utf-8")
    records: List[Tuple[int, float]] = []

    for rec in _iter_swanlab_records(path):
        # 快速过滤不含目标指标名的记录，显著加速大日志解析
        if key_bytes not in rec:
            continue
        for field_num, wire_type, payload in _parse_pb_fields(rec):
            if field_num != 13 or wire_type != 2:
                continue
            key: Optional[str] = None
            step: Optional[int] = None
            value: Optional[float] = None
            for sub_field, sub_wire, sub_val in _parse_pb_fields(payload):  # type: ignore[arg-type]
                if sub_field == 1 and sub_wire == 2:
                    key = sub_val.decode("utf-8", errors="ignore")  # type: ignore[union-attr]
                elif sub_field == 2 and sub_wire == 0:
                    step = int(sub_val)  # type: ignore[arg-type]
                elif sub_field == 5 and sub_wire == 2:
                    for val_field, val_wire, inner_val in _parse_pb_fields(sub_val):  # type: ignore[arg-type]
                        if val_field == 1 and val_wire == 1:
                            value = float(inner_val)  # type: ignore[arg-type]
            if key == metric_key and step is not None and value is not None and np.isfinite(value):
                records.append((step, value))

    if not records:
        raise ValueError(f"未能从 {path} 中解析出指标 {metric_key}")

    # 按 step 排序并去重（保留最后一条记录）
    dedup: Dict[int, float] = {}
    for step, value in records:
        dedup[step] = value
    sorted_steps = sorted(dedup.keys())
    steps = np.asarray(sorted_steps, dtype=np.float64)
    values = np.asarray([dedup[s] for s in sorted_steps], dtype=np.float64)
    return steps, values


def find_swanlab_file(model_dir: Path) -> Path:
    """定位单个模型目录下的 `.swanlab` 日志文件。"""
    candidates = sorted(model_dir.glob("*/swanlog/run-*/*.swanlab"))
    if not candidates:
        raise FileNotFoundError(f"未在 {model_dir} 下找到 .swanlab 日志文件")
    return candidates[-1]


def centered_moving_stats(values: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    """计算居中滑动均值和窗口内滑动标准差。

    端点处采用对称截断窗口，避免相位滞后与边缘人工下坠。
    """
    n = values.size
    window = max(1, int(window))
    half_left = window // 2
    half_right = window - 1 - half_left

    means = np.empty(n, dtype=np.float64)
    stds = np.empty(n, dtype=np.float64)
    for i in range(n):
        left = max(0, i - half_left)
        right = min(n, i + half_right + 1)
        chunk = values[left:right]
        means[i] = float(np.mean(chunk))
        stds[i] = float(np.std(chunk, ddof=1)) if chunk.size > 1 else 0.0
    return means, stds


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
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelsize": 11.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_all_series(
    log_root: Path,
    metric_key: str,
    model_specs: Sequence[Dict[str, object]] = MODEL_SPECS,
) -> List[Dict[str, object]]:
    """加载指定模型集合的训练奖励序列及稳态统计信息。"""
    series_list: List[Dict[str, object]] = []
    for spec in model_specs:
        model_dir = log_root / str(spec["dir_name"])
        swanlab_path = find_swanlab_file(model_dir)
        steps, values = parse_swanlab_scalar(swanlab_path, metric_key=metric_key)
        # 统计 60M~100M 与 80M~100M 步稳态区间的均值与标准差，便于论文正文/表格引用
        steady_60_vals = values[steps >= 6e7]
        steady_80_vals = values[steps >= 8e7]
        series_list.append(
            {
                **spec,
                "swanlab_path": str(swanlab_path),
                "steps": steps,
                "steps_1e7": steps / 1e7,
                "values": values,
                "num_points": int(steps.size),
                "steady_mean": float(np.mean(steady_60_vals)),
                "steady_std": float(np.std(steady_60_vals, ddof=1)),
                "steady_80_mean": float(np.mean(steady_80_vals)),
                "steady_80_std": float(np.std(steady_80_vals, ddof=1)),
                "final_value": float(values[-1]),
            }
        )
    return series_list


def plot_reward_comparison(
    series_list: Sequence[Dict[str, object]],
    window: int,
    band_mode: str,
    output_dir: Path,
    formats: Sequence[str],
    dpi: int,
    file_prefix: str = "temporal_reward",
    ylim: Tuple[float, float] = (-25.0, 425.0),
    inset_xlim: Tuple[float, float] = (6.0, 10.0),
    inset_ylim: Tuple[float, float] = (305.0, 408.0),
    inset_xticks: Sequence[float] = (6, 7, 8, 9, 10),
    inset_yticks: Sequence[float] = (320, 350, 380, 400),
) -> List[Path]:
    """绘制单张带稳态局部放大子图的平均回合奖励对比图。

    Args:
        band_mode: 'raw' 表示淡色原始曲线底纹，'std' 表示窗口内滑动标准差阴影带。
    """
    fig, ax = plt.subplots(figsize=(7.6, 4.8))

    # 预先计算居中滑动统计量，主图与放大子图复用同一组数据
    computed = []
    for item in series_list:
        means, stds = centered_moving_stats(item["values"], window)
        computed.append((item, means, stds))

    for item, means, stds in computed:
        x = item["steps_1e7"]
        y_raw = item["values"]
        color = item["color"]
        lw = item["linewidth"]
        zorder = item["zorder"]

        if band_mode == "raw":
            ax.plot(
                x,
                y_raw,
                color=color,
                linewidth=0.75,
                alpha=0.16,
                zorder=zorder - 0.5,
            )
        elif band_mode == "std":
            ax.fill_between(
                x,
                means - stds,
                means + stds,
                color=color,
                alpha=0.12,
                linewidth=0.0,
                zorder=zorder - 0.5,
            )
        else:
            raise ValueError(f"不支持的波动显示模式: {band_mode}")

        ax.plot(
            x,
            means,
            color=color,
            linewidth=lw,
            label=item["label"],
            zorder=zorder,
        )

    ax.set_xlabel("训练步数 ($\\times 10^7$)")
    ax.set_ylabel("平均回合奖励")
    ax.set_xlim(0.0, 10.15)
    ax.set_ylim(*ylim)
    ax.set_xticks(np.arange(0, 11, 2))
    ax.grid(True, linestyle="--", linewidth=0.65, color="#CCCCCC", alpha=0.65)

    # 顶部水平图例，不遮挡任何曲线区域
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=len(series_list),
        frameon=False,
        handlelength=2.2,
        columnspacing=1.5,
    )

    # 右下角空白区域嵌入 60M~100M 稳态区间局部放大子图
    axins = inset_axes(
        ax,
        width="45%",
        height="42%",
        loc="lower right",
        bbox_to_anchor=(-0.02, 0.06, 1.0, 1.0),
        bbox_transform=ax.transAxes,
        borderpad=0.6,
    )
    for item, means, stds in computed:
        x = item["steps_1e7"]
        y_raw = item["values"]
        color = item["color"]
        lw = item["linewidth"] * 0.92
        zorder = item["zorder"]
        if band_mode == "raw":
            axins.plot(x, y_raw, color=color, linewidth=0.6, alpha=0.14, zorder=zorder - 0.5)
        else:
            axins.fill_between(
                x,
                means - stds,
                means + stds,
                color=color,
                alpha=0.12,
                linewidth=0.0,
                zorder=zorder - 0.5,
            )
        axins.plot(x, means, color=color, linewidth=lw, zorder=zorder)

    axins.set_xlim(*inset_xlim)
    axins.set_ylim(*inset_ylim)
    axins.set_xticks(list(inset_xticks))
    axins.set_yticks(list(inset_yticks))
    axins.tick_params(labelsize=8.5)
    axins.grid(True, linestyle=":", linewidth=0.55, color="#CCCCCC", alpha=0.75)
    for spine in axins.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#666666")
        spine.set_linewidth(0.8)

    # 用淡灰虚线框和连线标示放大区间（loc1=1 右上角, loc2=2 左上角）
    mark_inset(
        ax,
        axins,
        loc1=1,
        loc2=2,
        fc="none",
        ec="#777777",
        linestyle="--",
        linewidth=0.8,
        alpha=0.75,
    )

    stem = f"{file_prefix}_cma_w{window}_{band_mode}"
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for fmt in formats:
        out_path = output_dir / f"{stem}.{fmt}"
        fig.savefig(out_path, dpi=dpi)
        saved.append(out_path)
    plt.close(fig)
    return saved


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="绘制第 3 章训练平均奖励论文对比图。")
    parser.add_argument(
        "--preset",
        choices=tuple(PRESETS.keys()),
        default="temporal",
        help="实验组预设：temporal（4 种时序结构对比）或 ablation2x2（PPO/SPO × GRU/iGRU 对比）。",
    )
    parser.add_argument("--log-root", type=Path, default=DEFAULT_LOG_ROOT, help="包含各模型训练结果的目录。")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="输出图片目录；未指定时按 --preset 使用默认目录。",
    )
    parser.add_argument("--metric", default="average_episode_rewards", help="SwanLab 标量指标名。")
    parser.add_argument("--windows", type=int, nargs="+", default=[11, 21], help="居中滑动平均窗口列表（点数）。")
    parser.add_argument("--modes", choices=["raw", "std"], nargs="+", default=["raw", "std"], help="波动展示模式。")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"], help="导出格式。")
    parser.add_argument("--dpi", type=int, default=300, help="位图导出 DPI。")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    configure_thesis_style()

    preset_cfg = PRESETS[args.preset]
    model_specs = preset_cfg["models"]
    output_dir = (args.output_dir or preset_cfg["output_dir"]).resolve()  # type: ignore[union-attr]
    inset_xlim = preset_cfg["inset_xlim"]

    series_list = load_all_series(args.log_root, metric_key=args.metric, model_specs=model_specs)  # type: ignore[arg-type]
    manifest = {
        "preset": args.preset,
        "metric": args.metric,
        "smoothing": "centered_moving_average",
        "inset_range_steps": [float(inset_xlim[0]) * 1e7, float(inset_xlim[1]) * 1e7],  # type: ignore[index]
        "models": [
            {
                "label": item["label"],
                "dir_name": item["dir_name"],
                "num_points": item["num_points"],
                "steady_60M_100M_mean": round(float(item["steady_mean"]), 2),
                "steady_60M_100M_std": round(float(item["steady_std"]), 2),
                "steady_80M_100M_mean": round(float(item["steady_80_mean"]), 2),
                "steady_80M_100M_std": round(float(item["steady_80_std"]), 2),
                "final_value": round(float(item["final_value"]), 2),
            }
            for item in series_list
        ],
        "figures": [],
    }

    for window in args.windows:
        for mode in args.modes:
            paths = plot_reward_comparison(
                series_list=series_list,
                window=window,
                band_mode=mode,
                output_dir=output_dir,
                formats=args.formats,
                dpi=args.dpi,
                file_prefix=str(preset_cfg["file_prefix"]),
                ylim=preset_cfg["ylim"],  # type: ignore[arg-type]
                inset_xlim=preset_cfg["inset_xlim"],  # type: ignore[arg-type]
                inset_ylim=preset_cfg["inset_ylim"],  # type: ignore[arg-type]
                inset_xticks=preset_cfg["inset_xticks"],  # type: ignore[arg-type]
                inset_yticks=preset_cfg["inset_yticks"],  # type: ignore[arg-type]
            )
            manifest["figures"].append(
                {
                    "window_points": window,
                    "approx_window_steps_M": round(window * 0.096, 2),
                    "band_mode": mode,
                    "files": [str(p) for p in paths],
                }
            )

    manifest_path = output_dir / "summary.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
