#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
import contextlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Sequence, Tuple

if TYPE_CHECKING:
    from experiments.partial_observability_gru_eval import ExperimentCondition

HELP_REQUESTED = any(arg in {"-h", "--help"} for arg in sys.argv[1:])
RUNTIME_IMPORT_ERROR = None

try:
    import numpy as np
    import torch
    from gymnasium import spaces
except Exception as exc:
    if not HELP_REQUESTED:
        raise
    RUNTIME_IMPORT_ERROR = exc
    np = None
    spaces = None

    class _TorchHelpStub:
        def no_grad(self):
            def decorator(func):
                return func

            return decorator

    torch = _TorchHelpStub()

# matplotlib 只用于实验后处理，缺失时不影响对战评估。
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None


# 让脚本可以从 experiments/ 目录直接导入项目代码。
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from envs.JSBSim.utils.initial_states import (
    DEFAULT_INITIAL_CONFIG, DEFAULT_DISTANCE_M, config_range, sample_uniform, wrap_heading_deg,
    MIXED_HEADING_MODES, MIXED_HEADING_WEIGHTS, noisy_heading_deg, sample_heading_pair,
    sample_random_initial_states as sample_initial_states,
)

try:
    from algorithms.ppo.ppo_actor import PPOActor
    from envs.JSBSim.core.catalog import Catalog as c
    from envs.JSBSim.envs import SingleCombatEnv
    from envs.JSBSim.tasks import keep_targets
    from envs.JSBSim.tasks import mt_guidance_targets
    from experiments.keep_pairing import paired_summary
    from envs.JSBSim.envs.singlecombat_env import RadarTrackDegrader, extract_true_enemy_track
    from envs.JSBSim.tasks.singlecombat_task import TacticalActionTranslator, _get_enemy_radar_track
    from envs.JSBSim.tasks.singlecombat_with_missle_task import TacticalMissileAwareMixin
    from envs.JSBSim.utils.utils import NEU2LLA, get_AO_TA_R, parse_config
except Exception as exc:
    if not HELP_REQUESTED:
        raise
    RUNTIME_IMPORT_ERROR = RUNTIME_IMPORT_ERROR or exc
    PPOActor = None
    c = None
    SingleCombatEnv = None
    TacticalActionTranslator = object
    TacticalMissileAwareMixin = object
    NEU2LLA = None
    get_AO_TA_R = None
    parse_config = None


# =========================
# 可修改实验配置
# =========================

EXPERIMENT_NAME = "follow_2e8_A_vs_follow_1e8_B"

# 评估环境必须使用直接控制版 SingleCombat 场景。
EVAL_SCENARIO_NAME = "1v1/NoWeapon/Selfplay"

# 两个 actor 可以来自不同训练场景；脚本会按各自场景构造网络动作空间。
ACTOR_A_PATH = None
ACTOR_A_SCENARIO_NAME = "1v1/NoWeapon/Selfplay"

ACTOR_B_PATH = None
ACTOR_B_SCENARIO_NAME = "1v1/NoWeapon/Selfplay"

# 分层 actor 的默认低层控制器；若 A/B 需要各自独立低层，可分别覆盖。
DEFAULT_LOWLEVEL_ACTOR_PATH = (REPO_ROOT / "envs/JSBSim/model/actor_heading.pt").resolve()
LOWLEVEL_ACTOR_PATH = DEFAULT_LOWLEVEL_ACTOR_PATH
ACTOR_A_LOWLEVEL_ACTOR_PATH = None
ACTOR_B_LOWLEVEL_ACTOR_PATH = None

NUM_EPISODES = 100
SEED = 1
DEVICE = "cuda:0"  # auto / cpu / cuda:0
DETERMINISTIC = True
STRICT_WINNER = True  # True: 仅单方存活判胜，超时双活/双亡记平局；False: 回退奖励差判胜
WIN_REWARD_MARGIN = 100.0

# 咬尾优势窗口与舵面动作连续性判据（与 partial_observability_gru_eval.py 对齐）。
ADVANTAGE_AO_MAX_DEG = 30.0
ADVANTAGE_TA_MAX_DEG = 30.0
ADVANTAGE_DISTANCE_MAX_M = 3000.0
LARGE_ACTION_JUMP_THRESHOLD = 0.20

# 开启后逐档运行参考评估脚本的 radar E0–E5，NUM_EPISODES 为每档局数。
RADAR_DEGRADATION = False
RADAR_SENSOR_SEED = 31001
RADAR_LEVELS: Optional[List[int]] = None
WORKERS = 1

# 是否交替 actor A/B 控制 A0100 与 B0100，减少固定阵营偏差。
SWAP_ACTOR_ORDER = True

# 是否沿用 SingleCombatEnv 默认的初始状态随机换边。
RANDOM_SIDE_SWAP = True

# 可选：覆盖 YAML 初始状态。保持 None 表示使用场景 YAML。
CUSTOM_INITIAL_STATES = None
# CUSTOM_INITIAL_STATES = {
#     "A0100": {"ic_h_sl_ft": 20000, "ic_psi_true_deg": 0.0, "ic_u_fps": 800.0},
#     "B0100": {"ic_h_sl_ft": 20000, "ic_psi_true_deg": 180.0, "ic_u_fps": 800.0},
# }

# 初始状态模式：
# fixed：沿用 YAML 的两个初始状态，只可选择是否随机换边。
# random：每个 episode 重新采样双方距离、方位、高度、航向和速度。
INITIAL_STATE_MODE = "random"  # fixed / random

# 随机初始态范围。单位保持 JSBSim 初始条件习惯：高度 ft、速度 ft/s、角度 deg、距离 m。
# 按任务族对齐训练分布：NoWeapon 为近距 [4576, 6576] m，带导弹任务族为中距 [18000, 22000] m。
DEFAULT_DISTANCE_BY_FAMILY: Dict[str, List[float]] = {
    "NoWeapon": list(DEFAULT_DISTANCE_M),
    "DodgeMissile": [18000.0, 22000.0],
    "ShootMissile": [18000.0, 22000.0],
}
_DEFAULT_RANDOM_DISTANCE_M: List[float] = list(DEFAULT_DISTANCE_BY_FAMILY["NoWeapon"])

RANDOM_INITIAL_STATE_CONFIG = dict(DEFAULT_INITIAL_CONFIG)

SAVE_ACMI = True
ACMI_EPISODES = {0}  # 只保存指定回合，避免大量轨迹文件。
OUTPUT_ROOT = REPO_ROOT / "experiments/results"
OUTPUT_DIR = None

# 是否在实验结束后保存图表，默认输出到结果目录下的 plots/。
SAVE_PLOTS = True
PLOT_DPI = 180
MOVING_AVERAGE_WINDOW = 5

# 绘图颜色约定：Actor A 固定红色，Actor B 固定蓝色，方便不同实验图表横向比较。
ACTOR_A_COLOR = "#d62728"
ACTOR_B_COLOR = "#1f77b4"
TIE_COLOR = "#7f7f7f"

PLOT_ONLY_RESULT_DIR = None
#PLOT_ONLY_RESULT_DIR = OUTPUT_ROOT / "selfA_vs_hierarchyselfB_20260513_104605"

# 当前 BetaShootBernoulli 内部有调试 print，射击任务中建议保持开启。
SUPPRESS_POLICY_DEBUG_PRINT = True


def str_to_bool(value) -> bool:
    """把命令行里的 true/false 字符串转成 bool。"""
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"无法解析布尔值: {value}")


def cli_path(value: str | Path | None) -> Optional[Path]:
    if value is None:
        return None
    text = str(value).strip().strip('"').strip("'")
    if sys.platform == "win32":
        text = text.replace("/", "\\")
    if text == "":
        return None
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def parse_acmi_episodes(value: str | Iterable[int]) -> set[int]:
    """解析 0,1,2 形式的 ACMI 保存回合。"""
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() in {"none", "false", "no"}:
            return set()
        return {int(part.strip()) for part in stripped.split(",") if part.strip()}
    return {int(item) for item in value}


def parse_radar_levels(value: str | Iterable[int] | None) -> Optional[List[int]]:
    """解析 0,1,2 形式的雷达退化档位列表；为空时表示运行全部档位。"""
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() in {"all", "none"}:
            return None
        levels = [int(part.strip()) for part in stripped.split(",") if part.strip()]
    else:
        levels = [int(item) for item in value]
    return levels or None


def _load_json_or_file(value: str):
    """优先把存在的文件路径当作 JSON 文件读取，否则按 JSON 字符串解析。"""
    text = str(value).strip()
    if not text.startswith("{"):
        candidate = cli_path(text)
        if candidate is not None:
            try:
                if candidate.is_file():
                    return json.loads(candidate.read_text(encoding="utf-8"))
            except OSError:
                pass
    return json.loads(text)


def parse_custom_initial_states(value: str | Dict[str, object] | None):
    """支持直接传入字典，或从 JSON 字符串 / JSON 文件读取初始状态覆盖。"""
    if value is None:
        return None
    if isinstance(value, dict):
        return {agent_id: dict(state) for agent_id, state in value.items()}
    if not str(value).strip():
        return None
    return _load_json_or_file(str(value))


def parse_random_initial_state_override(value: str | Dict[str, object] | None) -> Dict[str, object]:
    """解析随机初始态覆盖项，返回覆盖字典（未提供时返回空字典）。"""
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    if not str(value).strip():
        return {}
    override = _load_json_or_file(str(value))
    if not isinstance(override, dict):
        raise ValueError("随机初始态覆盖配置必须是 JSON 对象。")
    return override


def parse_random_initial_state_config(value: str | Dict[str, object] | None) -> Dict[str, object]:
    """读取随机初始态配置，允许用 JSON 字符串或 JSON 文件覆盖默认范围。"""
    config = dict(RANDOM_INITIAL_STATE_CONFIG)
    config.update(parse_random_initial_state_override(value))
    return config


_RANDOM_DISTANCE_EXPLICITLY_SET = False
_LOWLEVEL_PATH_EXPLICITLY_SET = False
_ACTOR_A_LOWLEVEL_EXPLICITLY_SET = False
_ACTOR_B_LOWLEVEL_EXPLICITLY_SET = False


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="1v1 actor 对战评估脚本。")
    parser.add_argument("--experiment-name", default=EXPERIMENT_NAME)
    parser.add_argument("--eval-scenario-name", default=EVAL_SCENARIO_NAME)
    parser.add_argument("--use-artillery", type=str_to_bool, nargs="?", const=True,
                        help="支持 true/false。未指定时 KEEP 默认关闭，其他 NoWeapon 默认开启，其余场景沿用 YAML")
    parser.add_argument("--actor-a-path", default=ACTOR_A_PATH, help="Actor A 的权重文件路径")
    parser.add_argument("--actor-a-scenario-name", default=ACTOR_A_SCENARIO_NAME)
    parser.add_argument("--actor-b-path", default=ACTOR_B_PATH, help="Actor B 的权重文件路径")
    parser.add_argument("--actor-b-scenario-name", default=ACTOR_B_SCENARIO_NAME)
    parser.add_argument("--lowlevel-actor-path", default=None,
                        help="分层模型默认低层控制器路径；未指定时回退 envs/JSBSim/model/actor_heading.pt 并发出警告")
    parser.add_argument(
        "--actor-a-lowlevel-actor-path",
        default=ACTOR_A_LOWLEVEL_ACTOR_PATH,
        help="可选：Actor A 专用低层控制器路径；未指定时沿用 --lowlevel-actor-path",
    )
    parser.add_argument(
        "--actor-b-lowlevel-actor-path",
        default=ACTOR_B_LOWLEVEL_ACTOR_PATH,
        help="可选：Actor B 专用低层控制器路径；未指定时沿用 --lowlevel-actor-path",
    )
    parser.add_argument("--num-episodes", type=int, default=NUM_EPISODES,
                        help="对战局数；启用 radar 退化时为每档局数")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default=DEVICE, help="auto / cpu / cuda:0")
    parser.add_argument("--deterministic", type=str_to_bool, default=DETERMINISTIC)
    parser.add_argument("--radar-degradation", type=str_to_bool, nargs="?", const=True,
                        default=RADAR_DEGRADATION,
                        help="开启双方 radar 噪声、丢帧和时延，逐档运行 E0–E5；默认关闭")
    parser.add_argument("--radar-seed", type=int, default=RADAR_SENSOR_SEED,
                        help="独立的雷达传感器随机种子，默认 31001")
    parser.add_argument("--radar-levels", default=None,
                        help="可选：仅运行指定雷达退化档位，如 0,2,4；默认全部 E0–E5")
    parser.add_argument("--workers", type=int, default=WORKERS,
                        help="雷达退化多档评估的并行进程数，默认 1（串行）")
    parser.add_argument("--radar-worker-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--strict-winner", type=str_to_bool, nargs="?", const=True,
                        default=STRICT_WINNER,
                        help="严格生死判胜（超时双活/双亡记平局）；false 时回退奖励差判胜，默认 true")
    parser.add_argument("--win-reward-margin", type=float, default=WIN_REWARD_MARGIN)
    parser.add_argument("--swap-actor-order", type=str_to_bool, default=SWAP_ACTOR_ORDER)
    parser.add_argument("--random-side-swap", type=str_to_bool, default=RANDOM_SIDE_SWAP)
    parser.add_argument("--custom-initial-states-json", default=CUSTOM_INITIAL_STATES)
    parser.add_argument("--initial-state-mode", choices=["fixed", "random"], default=INITIAL_STATE_MODE)
    parser.add_argument("--random-initial-state-config-json", default=None)
    parser.add_argument("--save-acmi", type=str_to_bool, default=SAVE_ACMI)
    parser.add_argument("--acmi-episodes", default=",".join(str(item) for item in sorted(ACMI_EPISODES)))
    parser.add_argument("--output-root", default=str(OUTPUT_ROOT))
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--save-plots", type=str_to_bool, default=SAVE_PLOTS)
    parser.add_argument("--plot-dpi", type=int, default=PLOT_DPI)
    parser.add_argument("--moving-average-window", type=int, default=MOVING_AVERAGE_WINDOW)
    parser.add_argument("--plot-only-result-dir", default=PLOT_ONLY_RESULT_DIR)
    parser.add_argument("--suppress-policy-debug-print", type=str_to_bool, default=SUPPRESS_POLICY_DEBUG_PRINT)
    return parser


def apply_cli_args(args: argparse.Namespace) -> None:
    """把 CLI 参数写回旧脚本使用的全局配置，尽量不扰动原有评估逻辑。"""
    global EXPERIMENT_NAME, EVAL_SCENARIO_NAME
    global ACTOR_A_PATH, ACTOR_A_SCENARIO_NAME, ACTOR_B_PATH, ACTOR_B_SCENARIO_NAME
    global LOWLEVEL_ACTOR_PATH, ACTOR_A_LOWLEVEL_ACTOR_PATH, ACTOR_B_LOWLEVEL_ACTOR_PATH
    global _LOWLEVEL_PATH_EXPLICITLY_SET, _ACTOR_A_LOWLEVEL_EXPLICITLY_SET, _ACTOR_B_LOWLEVEL_EXPLICITLY_SET
    global NUM_EPISODES, SEED, DEVICE, DETERMINISTIC
    global STRICT_WINNER, WIN_REWARD_MARGIN, SWAP_ACTOR_ORDER, RANDOM_SIDE_SWAP, CUSTOM_INITIAL_STATES
    global RADAR_DEGRADATION, RADAR_SENSOR_SEED, RADAR_LEVELS, WORKERS
    global INITIAL_STATE_MODE, RANDOM_INITIAL_STATE_CONFIG, _RANDOM_DISTANCE_EXPLICITLY_SET
    global SAVE_ACMI, ACMI_EPISODES, OUTPUT_ROOT, OUTPUT_DIR, SAVE_PLOTS
    global PLOT_DPI, MOVING_AVERAGE_WINDOW, PLOT_ONLY_RESULT_DIR, SUPPRESS_POLICY_DEBUG_PRINT

    EXPERIMENT_NAME = args.experiment_name
    EVAL_SCENARIO_NAME = args.eval_scenario_name
    ACTOR_A_PATH = cli_path(args.actor_a_path)
    ACTOR_A_SCENARIO_NAME = args.actor_a_scenario_name
    ACTOR_B_PATH = cli_path(args.actor_b_path)
    ACTOR_B_SCENARIO_NAME = args.actor_b_scenario_name
    if args.lowlevel_actor_path is not None:
        LOWLEVEL_ACTOR_PATH = cli_path(args.lowlevel_actor_path)
        _LOWLEVEL_PATH_EXPLICITLY_SET = True
    else:
        LOWLEVEL_ACTOR_PATH = cli_path(LOWLEVEL_ACTOR_PATH) or DEFAULT_LOWLEVEL_ACTOR_PATH
        _LOWLEVEL_PATH_EXPLICITLY_SET = LOWLEVEL_ACTOR_PATH != DEFAULT_LOWLEVEL_ACTOR_PATH
    ACTOR_A_LOWLEVEL_ACTOR_PATH = cli_path(args.actor_a_lowlevel_actor_path)
    ACTOR_B_LOWLEVEL_ACTOR_PATH = cli_path(args.actor_b_lowlevel_actor_path)
    _ACTOR_A_LOWLEVEL_EXPLICITLY_SET = ACTOR_A_LOWLEVEL_ACTOR_PATH is not None
    _ACTOR_B_LOWLEVEL_EXPLICITLY_SET = ACTOR_B_LOWLEVEL_ACTOR_PATH is not None
    NUM_EPISODES = int(args.num_episodes)
    SEED = int(args.seed)
    DEVICE = args.device
    DETERMINISTIC = bool(args.deterministic)
    RADAR_DEGRADATION = bool(args.radar_degradation)
    RADAR_SENSOR_SEED = int(args.radar_seed)
    RADAR_LEVELS = parse_radar_levels(args.radar_levels)
    WORKERS = int(args.workers)
    STRICT_WINNER = bool(args.strict_winner)
    WIN_REWARD_MARGIN = float(args.win_reward_margin)
    SWAP_ACTOR_ORDER = bool(args.swap_actor_order)
    RANDOM_SIDE_SWAP = bool(args.random_side_swap)
    CUSTOM_INITIAL_STATES = parse_custom_initial_states(args.custom_initial_states_json)
    INITIAL_STATE_MODE = args.initial_state_mode
    random_override = parse_random_initial_state_override(args.random_initial_state_config_json)
    _RANDOM_DISTANCE_EXPLICITLY_SET = (
        "distance_m" in random_override and random_override["distance_m"] is not None
    )
    RANDOM_INITIAL_STATE_CONFIG = {**RANDOM_INITIAL_STATE_CONFIG, **random_override}
    SAVE_ACMI = bool(args.save_acmi)
    ACMI_EPISODES = parse_acmi_episodes(args.acmi_episodes)
    OUTPUT_ROOT = cli_path(args.output_root)
    OUTPUT_DIR = cli_path(args.output_dir)
    SAVE_PLOTS = bool(args.save_plots)
    PLOT_DPI = int(args.plot_dpi)
    MOVING_AVERAGE_WINDOW = int(args.moving_average_window)
    PLOT_ONLY_RESULT_DIR = cli_path(args.plot_only_result_dir)
    SUPPRESS_POLICY_DEBUG_PRINT = bool(args.suppress_policy_debug_print)


TASK_FAMILY = {
    "singlecombat": "NoWeapon",
    "hierarchical_singlecombat": "NoWeapon",
    "mt_hierarchical_singlecombat": "NoWeapon",
    "tactical_hierarchical_singlecombat": "NoWeapon",
    "singlecombat_dodge_missile": "DodgeMissile",
    "hierarchical_singlecombat_dodge_missile": "DodgeMissile",
    "tactical_hierarchical_singlecombat_dodge_missile": "DodgeMissile",
    "singlecombat_shoot": "ShootMissile",
    "hierarchical_singlecombat_shoot": "ShootMissile",
    "mt_hierarchical_singlecombat_shoot": "ShootMissile",
    "tactical_hierarchical_singlecombat_shoot": "ShootMissile",
}

DIRECT_EVAL_TASKS = {
    "singlecombat",
    "singlecombat_dodge_missile",
    "singlecombat_shoot",
}


def _t2n(x):
    return x.detach().cpu().numpy()


def make_actor_args(use_prior: bool) -> SimpleNamespace:
    """构造与训练脚本默认 PPOActor 一致的网络参数。"""
    return SimpleNamespace(
        gain=0.01,
        hidden_size="128 128",
        act_hidden_size="128 128",
        activation_id=1,
        use_feature_normalization=False,
        use_recurrent_policy=True,
        recurrent_hidden_size=128,
        recurrent_hidden_layers=1,
        use_prior=use_prior,
    )


def build_actor_args_from_checkpoint(
    actor_path: Path, obs_space, act_space, default_use_prior: bool
) -> SimpleNamespace:
    """读取 checkpoint 同目录的 model_config.json 以支持 mlp / gru / temporal_attention / gru_attention。"""
    args = make_actor_args(default_use_prior)
    config_path = actor_path.with_name("model_config.json")
    if not config_path.is_file():
        return args
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("observation_space") != str(obs_space) or config.get("action_space") != str(act_space):
        raise ValueError(f"{config_path} 的观测或动作空间与场景不匹配")
    args.memory_encoder = config["memory_encoder"]
    args.hidden_size = config["hidden_size"]
    args.act_hidden_size = config["act_hidden_size"]
    args.activation_id = config["activation_id"]
    args.use_feature_normalization = config["use_feature_normalization"]
    args.use_prior = config["use_prior"]
    if "keep_interface" in config:
        args.keep_interface = config["keep_interface"]
    if "mt_interface" in config:
        args.mt_interface = config["mt_interface"]
    if args.memory_encoder in {"mlp", "gru"}:
        args.recurrent_hidden_layers, args.recurrent_hidden_size = config["state_shape"]
    elif args.memory_encoder == "temporal_attention":
        args.history_length = config["history_length"]
        args.attention_hidden_size = config["attention_hidden_size"]
        args.attention_heads = config["attention_heads"]
    elif args.memory_encoder == "gru_attention":
        args.recurrent_hidden_size = config["recurrent_hidden_size"]
        args.recurrent_hidden_layers = config["recurrent_hidden_layers"]
        args.history_length = config["history_length"]
        args.attention_hidden_size = config["attention_hidden_size"]
        args.attention_heads = config["attention_heads"]
    elif args.memory_encoder == "igru":
        args.recurrent_hidden_size = config["recurrent_hidden_size"]
        args.recurrent_hidden_layers = config["recurrent_hidden_layers"]
    else:
        raise ValueError(f"{config_path} 的编码器不受支持: {args.memory_encoder}")
    return args


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def task_family(task_name: str) -> str:
    if task_name not in TASK_FAMILY:
        raise ValueError(f"不支持的 SingleCombat task: {task_name}")
    return TASK_FAMILY[task_name]


def action_dim(action_space) -> int:
    """统计 actor 输出动作维度，用于基础兼容性检查。"""
    if isinstance(action_space, spaces.Discrete):
        return 1
    if isinstance(action_space, spaces.MultiDiscrete):
        return int(action_space.shape[0])
    if isinstance(action_space, spaces.Tuple):
        return int(sum(action_dim(space) for space in action_space.spaces))
    raise TypeError(f"不支持的动作空间: {action_space}")


@dataclass
class ActorController(TacticalMissileAwareMixin):
    name: str
    path: Path
    scenario_name: str
    task_name: str
    family: str
    is_hierarchical: bool
    is_tactical: bool
    is_shoot: bool
    obs_dim: int
    actor_action_dim: int
    actor: PPOActor
    lowlevel_policy: Optional[PPOActor]
    device: torch.device
    lowlevel_actor_path: Optional[Path] = None
    lowlevel_encoder: Optional[str] = None
    keep_levels: Optional[tuple] = None
    keep_altitude_hold_s: float = 0.0
    keep_target_limits: Optional[tuple] = None
    keep_reference: Optional[dict] = None
    mt_spec: Optional[dict] = None
    norm_delta_altitude: np.ndarray = field(
        default_factory=lambda: np.array([0.1, 0.0, -0.1], dtype=np.float32)
    )
    norm_delta_heading: np.ndarray = field(
        default_factory=lambda: np.array([-np.pi / 6, -np.pi / 12, 0.0, np.pi / 12, np.pi / 6], dtype=np.float32)
    )
    norm_delta_velocity: np.ndarray = field(
        default_factory=lambda: np.array([0.05, 0.0, -0.05], dtype=np.float32)
    )

    def reset(self) -> None:
        self.target_state = None
        self.mt_state = None
        self._mt_substep = 0
        self._mt_shoot_cmd = 0
        # 根据策略实际 state_shape 清空记忆状态，兼容 GRU、注意力与门控递归注意力。
        self.rnn_states = np.zeros((1, *self.actor.state_shape), dtype=np.float32)
        lowlevel_shape = self.lowlevel_policy.state_shape if self.lowlevel_policy is not None else (1, 128)
        self.lowlevel_rnn_states = np.zeros((1, *lowlevel_shape), dtype=np.float32)
        self.masks = np.ones((1, 1), dtype=np.float32)

    @torch.no_grad()
    def act(self, obs: np.ndarray, env: Optional[SingleCombatEnv] = None, agent_id: Optional[str] = None) -> np.ndarray:
        if self.mt_spec is not None:
            if env is None or agent_id is None:
                raise ValueError("MT-SPO-IGRU 分层控制器需要 env 和 agent_id 以维护锁存目标和闭环误差")
            if self.lowlevel_policy is None:
                raise RuntimeError(f"{self.name} 是 MT 分层 actor，但未加载低层控制器。")
            sim = env.agents[agent_id]
            if self.mt_state is None:
                self.mt_state = mt_guidance_targets.MTGuidanceTargetState(self.mt_spec, sim)
            macro_k = int(self.mt_spec["macro_steps"])
            if self._mt_substep % macro_k == 0:
                mt_obs = self.mt_state.observation(obs, sim)
                mt_obs_batch = np.expand_dims(mt_obs, axis=0)
                if SUPPRESS_POLICY_DEBUG_PRINT:
                    stream = io.StringIO()
                    with contextlib.redirect_stdout(stream):
                        actor_action, _, self.rnn_states = self.actor(
                            mt_obs_batch, self.rnn_states, self.masks, deterministic=DETERMINISTIC
                        )
                else:
                    actor_action, _, self.rnn_states = self.actor(
                        mt_obs_batch, self.rnn_states, self.masks, deterministic=DETERMINISTIC
                    )
                raw_action = np.asarray(_t2n(actor_action).squeeze(0)).reshape(-1)
                self.rnn_states = _t2n(self.rnn_states)
                self.mt_state.latch(raw_action[:3], sim, env=env, agent_id=agent_id)
                if self.is_shoot:
                    self._mt_shoot_cmd = int(raw_action[-1])
            else:
                self.mt_state.refresh_live_los(sim, env=env, agent_id=agent_id)
            self._mt_substep += 1

            delta = self.mt_state.normalized_error(sim)
            lowlevel_obs = np.zeros(12, dtype=np.float32)
            lowlevel_obs[0:3] = delta
            lowlevel_obs[3:12] = mt_guidance_targets.clean_lowlevel_ownship_obs(sim)
            lowlevel_action, _, self.lowlevel_rnn_states = self.lowlevel_policy(
                np.expand_dims(lowlevel_obs, axis=0),
                self.lowlevel_rnn_states,
                self.masks,
                deterministic=True,
            )
            self.lowlevel_rnn_states = _t2n(self.lowlevel_rnn_states)
            low_act = _t2n(lowlevel_action).squeeze(0)
            if self.is_shoot:
                return np.concatenate([low_act, np.array([self._mt_shoot_cmd], dtype=low_act.dtype)], axis=0)
            return low_act

        if self.keep_levels is not None:
            if env is None or agent_id is None:
                raise ValueError("KEEP 控制器需要本机状态")
            sim = env.agents[agent_id]
            if self.target_state is None:
                self.target_state = keep_targets.TargetState(
                    self.keep_levels, sim, altitude_hold_s=self.keep_altitude_hold_s,
                    limits=self.keep_target_limits,
                )
            obs = self.target_state.observation(obs, sim)
        obs_batch = np.expand_dims(obs, axis=0)
        if SUPPRESS_POLICY_DEBUG_PRINT:
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                actor_action, _, self.rnn_states = self.actor(
                    obs_batch,
                    self.rnn_states,
                    self.masks,
                    deterministic=DETERMINISTIC,
                )
        else:
            actor_action, _, self.rnn_states = self.actor(
                obs_batch,
                self.rnn_states,
                self.masks,
                deterministic=DETERMINISTIC,
            )

        raw_action = np.asarray(_t2n(actor_action).squeeze(0)).reshape(-1)
        self.rnn_states = _t2n(self.rnn_states)
        if self.keep_levels is not None:
            delta = self.target_state.update(raw_action, sim)
            return self._delta_control_to_lowlevel(obs, delta, env, agent_id)

        if not self.is_hierarchical:
            return raw_action

        if self.is_tactical:
            if env is None or agent_id is None:
                raise ValueError(f"{self.name} 是 tactical_hierarchical actor，act() 需要 env 和 agent_id。")
            lowlevel_action = self._tactical_to_lowlevel(obs, raw_action, env, agent_id)
        else:
            lowlevel_action = self._hierarchical_to_lowlevel(obs, raw_action, env=env, agent_id=agent_id)
        if self.is_shoot:
            return np.concatenate([lowlevel_action, raw_action[-1:]], axis=0)
        return lowlevel_action

    @torch.no_grad()
    def _hierarchical_to_lowlevel(
        self,
        obs: np.ndarray,
        high_action: np.ndarray,
        env: Optional[SingleCombatEnv] = None,
        agent_id: Optional[str] = None,
    ) -> np.ndarray:
        if self.lowlevel_policy is None:
            raise RuntimeError(f"{self.name} 是分层 actor，但未加载低层控制器。")

        # 分层高层动作含义：高度变化、航向变化、速度变化（动态读取场景子目标网格，兼容 [3,5,3]、[3,7,5] 与 [7,9,5]）。
        high_action = high_action.astype(np.int64)
        delta_control = np.array(
            [
                self.norm_delta_altitude[high_action[0]],
                self.norm_delta_heading[high_action[1]],
                self.norm_delta_velocity[high_action[2]],
            ],
            dtype=np.float32,
        )
        return self._delta_control_to_lowlevel(obs, delta_control, env=env, agent_id=agent_id)

    def _clean_ownship_obs(
        self,
        obs: np.ndarray,
        env: Optional[SingleCombatEnv] = None,
        agent_id: Optional[str] = None,
    ) -> np.ndarray:
        """获取低层飞控内环所需的 9 维干净本机状态，对齐训练端 _run_lowlevel_policy 信息边界。"""
        if env is not None and agent_id is not None and getattr(env, "task", None) is not None:
            return np.asarray(env.task.get_obs(env, agent_id)[:9], dtype=np.float32)
        return np.asarray(obs[:9], dtype=np.float32)

    def _delta_control_to_lowlevel(
        self,
        obs: np.ndarray,
        delta_control: np.ndarray,
        env: Optional[SingleCombatEnv] = None,
        agent_id: Optional[str] = None,
    ) -> np.ndarray:
        lowlevel_obs = np.zeros(12, dtype=np.float32)
        lowlevel_obs[0:3] = np.asarray(delta_control, dtype=np.float32)
        lowlevel_obs[3:12] = self._clean_ownship_obs(obs, env=env, agent_id=agent_id)

        lowlevel_action, _, self.lowlevel_rnn_states = self.lowlevel_policy(
            np.expand_dims(lowlevel_obs, axis=0),
            self.lowlevel_rnn_states,
            self.masks,
            deterministic=True,
        )
        self.lowlevel_rnn_states = _t2n(self.lowlevel_rnn_states)
        return _t2n(lowlevel_action).squeeze(0)

    def _tactical_action_to_delta_control(
        self,
        env: SingleCombatEnv,
        agent_id: str,
        action_id: int,
    ) -> np.ndarray:
        """统一委托给任务模块单一实现；DodgeMissile 与 ShootMissile 均启用导弹威胁感知重映射。"""
        missile_aware = getattr(self, "family", "") in {"DodgeMissile", "ShootMissile"} or bool(
            getattr(self, "is_shoot", False)
        )
        if missile_aware:
            return TacticalMissileAwareMixin._tactical_action_to_delta_control(
                self, env, agent_id, action_id
            )
        return TacticalActionTranslator._tactical_action_to_delta_control(
            self, env, agent_id, action_id
        )

    def _tactical_to_lowlevel(
        self,
        obs: np.ndarray,
        raw_action: np.ndarray,
        env: SingleCombatEnv,
        agent_id: str,
    ) -> np.ndarray:
        if self.lowlevel_policy is None:
            raise RuntimeError(f"{self.name} 是 tactical_hierarchical actor，但未加载低层控制器。")
        action_id = int(np.asarray(raw_action).reshape(-1)[0])
        delta_control = self._tactical_action_to_delta_control(env, agent_id, action_id)
        return self._delta_control_to_lowlevel(obs, delta_control, env=env, agent_id=agent_id)


def scenario_is_hierarchical(scenario_name: str) -> bool:
    """判断指定训练场景是否属于分层任务（需要加载低层 Heading 控制器）。"""
    if parse_config is not None:
        try:
            task_name = str(getattr(parse_config(scenario_name), "task", ""))
            if task_name:
                return (
                    task_name.startswith("hierarchical_")
                    or task_name.startswith("mt_hierarchical_")
                    or task_name.startswith("tactical_hierarchical_")
                )
        except Exception:
            pass
    lowered = str(scenario_name).lower()
    return "hierarchy" in lowered or "mtselfplay" in lowered


def resolve_effective_use_artillery(
    eval_task: str,
    cli_override: Optional[bool],
    env_default: bool,
) -> bool:
    """确定评估环境最终生效的火炮开关：显式 CLI 优先；省略时 NoWeapon 默认开启，带导弹场景沿用 YAML。"""
    if cli_override is not None:
        return bool(cli_override)
    if eval_task in TASK_FAMILY and TASK_FAMILY[eval_task] == "NoWeapon":
        return True
    return bool(env_default)


def resolve_actor_lowlevel_path(actor_override: Optional[Path]) -> Path:
    """返回指定 actor 实际使用的低层控制器路径；未单独覆写时沿用全局低层路径。"""
    return Path(actor_override) if actor_override is not None else Path(LOWLEVEL_ACTOR_PATH)


def load_lowlevel_policy(device: torch.device, actor_path: Optional[Path] = None) -> PPOActor:
    resolved_path = Path(LOWLEVEL_ACTOR_PATH) if actor_path is None else Path(actor_path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"找不到低层控制器: {resolved_path}")

    obs_space = spaces.Box(low=-10, high=10.0, shape=(12,))
    act_space = spaces.MultiDiscrete([41, 41, 41, 30])
    lowlevel_args = build_actor_args_from_checkpoint(
        resolved_path, obs_space, act_space, default_use_prior=False
    )
    policy = PPOActor(lowlevel_args, obs_space, act_space, device=device)
    policy.load_state_dict(torch.load(str(resolved_path), map_location=device, weights_only=True))
    policy.eval()
    policy._actor_path = resolved_path.resolve()
    return policy


def load_controller(
    name: str,
    actor_path: Path,
    scenario_name: str,
    lowlevel_policy: Optional[PPOActor],
    device: torch.device,
) -> ActorController:
    if not actor_path.exists():
        raise FileNotFoundError(f"{name} actor 文件不存在: {actor_path}")

    # 用 actor 自己的训练场景读取 observation/action space 与分层子目标网格。
    keep = keep_targets.is_keep_scenario(scenario_name)
    keep_config = {}
    saved_mt_interface = None
    parsed_scn_cfg = parse_config(scenario_name)
    is_mt = mt_guidance_targets.is_mt_task(getattr(parsed_scn_cfg, "task", None))
    if keep:
        keep_config = json.loads(actor_path.with_name("model_config.json").read_text(encoding="utf-8"))
        if keep_config.get("keep_interface") != keep_targets.metadata(parsed_scn_cfg, lowlevel_policy):
            raise ValueError("KEEP 接口版本、子目标网格、反馈顺序或底层权重指纹不匹配")
        actor_env = SingleCombatEnv(scenario_name, lowlevel_actor_path=lowlevel_policy._actor_path)
    elif is_mt:
        if lowlevel_policy is None:
            raise ValueError(f"{name} 使用 MT 分层场景 {scenario_name}，必须加载配套底层控制器")
        cfg_file = actor_path.with_name("model_config.json")
        if cfg_file.is_file():
            saved_mt_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            if "mt_interface" in saved_mt_cfg:
                saved_mt_interface = saved_mt_cfg["mt_interface"]
                expected_mt = mt_guidance_targets.mt_metadata(parsed_scn_cfg, lowlevel_policy)
                if saved_mt_interface.get("lowlevel_fingerprint") != expected_mt["lowlevel_fingerprint"]:
                    raise ValueError("MT-SPO-IGRU 接口配置、宏步长、三维网格或底层飞控权重指纹不匹配")
                for dim_key in ("altitude_levels_m", "heading_levels_deg", "speed_levels_mps"):
                    if len(saved_mt_interface.get(dim_key, ())) != len(expected_mt[dim_key]):
                        raise ValueError(f"MT-SPO-IGRU 动作维度 {dim_key} 与场景不匹配")
        actor_env = SingleCombatEnv(scenario_name, lowlevel_actor_path=lowlevel_policy._actor_path)
    else:
        actor_env = SingleCombatEnv(scenario_name)
    try:
        state_dict = torch.load(str(actor_path), map_location=device, weights_only=True)
        task_name = getattr(actor_env.config, "task", "")
        family = task_family(task_name)
        obs_dim = int(actor_env.observation_space.shape[0])
        effective_act_space = actor_env.action_space
        norm_delta_altitude = np.asarray(
            getattr(actor_env.task, "norm_delta_altitude", [0.1, 0.0, -0.1]),
            dtype=np.float32,
        )
        norm_delta_heading = np.asarray(
            getattr(
                actor_env.task,
                "norm_delta_heading",
                [-np.pi / 6, -np.pi / 12, 0.0, np.pi / 12, np.pi / 6],
            ),
            dtype=np.float32,
        )
        norm_delta_velocity = np.asarray(
            getattr(actor_env.task, "norm_delta_velocity", [0.05, 0.0, -0.05]),
            dtype=np.float32,
        )

        # 自动兼容历史 [3, 5, 3] 与 [3, 7, 5] 分层子目标权重，便于与新版 [7, 9, 5] 权重跨代同场对战。
        if task_name.startswith("hierarchical_") and all(
            f"act.action_outs.{idx}.logits_net.weight" in state_dict for idx in range(3)
        ):
            ckpt_dims = tuple(
                int(state_dict[f"act.action_outs.{idx}.logits_net.weight"].shape[0])
                for idx in range(3)
            )
            env_dims = (
                len(norm_delta_altitude),
                len(norm_delta_heading),
                len(norm_delta_velocity),
            )
            known_subgoal_grids = {
                (3, 5, 3): (
                    np.array([0.1, 0.0, -0.1], dtype=np.float32),
                    np.array(
                        [-np.pi / 6, -np.pi / 12, 0.0, np.pi / 12, np.pi / 6], dtype=np.float32
                    ),
                    np.array([0.05, 0.0, -0.05], dtype=np.float32),
                ),
                (3, 7, 5): (
                    np.array([-0.10, 0.0, 0.10], dtype=np.float32),
                    np.deg2rad(
                        np.array([-45.0, -12.0, -5.0, 0.0, 5.0, 12.0, 45.0], dtype=np.float64)
                    ).astype(np.float32),
                    np.array([-0.15, -0.05, 0.0, 0.08, 0.15], dtype=np.float32),
                ),
                (7, 9, 5): (
                    np.array([-1.20, -0.45, -0.15, 0.0, 0.15, 0.40, 0.90], dtype=np.float32),
                    np.deg2rad(
                        np.array([-45.0, -10.0, -7.0, -4.0, 0.0, 4.0, 7.0, 10.0, 45.0], dtype=np.float64)
                    ).astype(np.float32),
                    np.array([-0.25, -0.08, 0.0, 0.06, 0.20], dtype=np.float32),
                ),
            }
            if keep and ckpt_dims != tuple(effective_act_space.nvec):
                raise ValueError(f"KEEP 权重必须为 {list(effective_act_space.nvec)}")
            if not keep and ckpt_dims != env_dims and ckpt_dims in known_subgoal_grids:
                compat_sub = spaces.MultiDiscrete(list(ckpt_dims))
                effective_act_space = (
                    spaces.Tuple([compat_sub, spaces.Discrete(2)])
                    if "shoot" in task_name
                    else compat_sub
                )
                norm_delta_altitude, norm_delta_heading, norm_delta_velocity = known_subgoal_grids[ckpt_dims]

        actor_action_dim = action_dim(effective_act_space)
        actor_args = build_actor_args_from_checkpoint(
            actor_path,
            actor_env.observation_space,
            effective_act_space,
            default_use_prior=True,
        )
        actor = PPOActor(
            actor_args,
            actor_env.observation_space,
            effective_act_space,
            device=device,
        )
        actor.load_state_dict(state_dict)
        actor.eval()
    finally:
        actor_env.close()

    is_tactical = task_name.startswith("tactical_hierarchical_")
    is_mt_task = mt_guidance_targets.is_mt_task(task_name)
    is_hierarchical = task_name.startswith("hierarchical_") or is_mt_task or is_tactical
    effective_lowlevel = lowlevel_policy if is_hierarchical else None
    controller = ActorController(
        name=name,
        path=actor_path,
        scenario_name=scenario_name,
        task_name=task_name,
        family=family,
        is_hierarchical=is_hierarchical,
        is_tactical=is_tactical,
        is_shoot="shoot" in task_name,
        obs_dim=obs_dim,
        actor_action_dim=actor_action_dim,
        actor=actor,
        lowlevel_policy=effective_lowlevel,
        device=device,
        lowlevel_actor_path=(
            getattr(effective_lowlevel, "_actor_path", None) if effective_lowlevel is not None else None
        ),
        lowlevel_encoder=(
            getattr(effective_lowlevel, "memory_encoder", None) if effective_lowlevel is not None else None
        ),
        norm_delta_altitude=norm_delta_altitude,
        norm_delta_heading=norm_delta_heading,
        norm_delta_velocity=norm_delta_velocity,
        keep_levels=keep_targets.grid(actor_env.config) if keep else None,
        keep_altitude_hold_s=keep_targets.altitude_hold_seconds(actor_env.config) if keep else 0.0,
        keep_target_limits=keep_targets.target_limits(actor_env.config) if keep else None,
        keep_reference=keep_config.get("keep_reference"),
        mt_spec=(saved_mt_interface or mt_guidance_targets.parse_mt_spec(actor_env.config)) if is_mt_task else None,
    )
    controller.reset()
    return controller


def validate_setup(env: SingleCombatEnv, controllers: Iterable[ActorController]) -> None:
    controllers = list(controllers)
    keep = [c for c in controllers if getattr(c, "keep_levels", None) is not None]
    if keep:
        direct = [c for c in controllers if not c.is_hierarchical]
        valid_matchup = (len(keep) == 1 and len(direct) == 1) or len(keep) == 2
        if (not valid_matchup or not SWAP_ACTOR_ORDER
                or NUM_EPISODES < 2 or NUM_EPISODES % 2 or INITIAL_STATE_MODE != "random"):
            raise ValueError("KEEP 评估需要无武器端到端对手或双 KEEP 对战、随机初态、交替换边及偶数局")
    eval_task = getattr(env.config, "task", "")
    if eval_task not in DIRECT_EVAL_TASKS:
        raise ValueError(
            f"EVAL_SCENARIO_NAME 必须是直接控制版 SingleCombat 场景，当前 task={eval_task}。"
        )
    if env.num_agents != 2:
        raise ValueError(
            "评估场景必须有两个 RL agent；请不要使用 use_baseline: true 的 vsBaseline 场景。"
        )

    eval_family = task_family(eval_task)
    eval_obs_dim = int(env.observation_space.shape[0])
    eval_act_dim = action_dim(env.action_space)

    for controller in controllers:
        if controller.family != eval_family:
            raise ValueError(
                f"{controller.name} 的训练任务族是 {controller.family}，"
                f"但评估场景任务族是 {eval_family}。"
            )

        # 分层 actor 会被转换成直接底层动作，因此最终动作维度必须匹配评估环境。
        expected_dim = 5 if controller.is_shoot else 4
        if expected_dim != eval_act_dim:
            raise ValueError(
                f"{controller.name} 转换后的动作维度为 {expected_dim}，"
                f"但评估环境需要 {eval_act_dim}。"
            )

        # 两端共享基础观测，KEEP（6/7 维）与 MT-SPO-IGRU（3 维闭环残差）的额外反馈由分层控制器自行构造。
        if getattr(controller, "mt_spec", None) is not None:
            extra = 3
        elif getattr(controller, "keep_levels", None) is not None:
            extra = (
                len(keep_targets.HOLD_FEEDBACK)
                if getattr(controller, "keep_altitude_hold_s", 0.0) > 0.0
                else len(keep_targets.FEEDBACK)
            )
        else:
            extra = 0
        if controller.obs_dim != eval_obs_dim + extra:
            raise ValueError(
                f"{controller.name} 观测维度与评估环境不一致: "
                f"actor={controller.obs_dim}, env={eval_obs_dim}"
            )


def default_distance_for_task(task_name: str) -> Tuple[float, float]:
    """按 SingleCombat 任务族返回默认随机初始水平距离范围（单位：m）。"""
    if task_name in TASK_FAMILY:
        low, high = DEFAULT_DISTANCE_BY_FAMILY[TASK_FAMILY[task_name]]
        return float(low), float(high)
    return float(_DEFAULT_RANDOM_DISTANCE_M[0]), float(_DEFAULT_RANDOM_DISTANCE_M[1])


def resolve_random_initial_state_config(
    eval_task: str,
    config: Optional[Dict[str, object]] = None,
    *,
    explicit_distance: bool = False,
) -> Dict[str, object]:
    """按评估场景任务族适配默认初始水平距离；若用户显式指定或手动改过距离则保留用户设置。"""
    resolved = dict(RANDOM_INITIAL_STATE_CONFIG if config is None else config)
    current_distance = resolved.get("distance_m")
    default_distances = {
        (float(pair[0]), float(pair[1])) for pair in DEFAULT_DISTANCE_BY_FAMILY.values()
    }
    default_distances.add((float(_DEFAULT_RANDOM_DISTANCE_M[0]), float(_DEFAULT_RANDOM_DISTANCE_M[1])))
    is_default_distance = current_distance is None or (
        isinstance(current_distance, (list, tuple))
        and len(current_distance) == 2
        and (float(current_distance[0]), float(current_distance[1])) in default_distances
    )
    if not explicit_distance and is_default_distance:
        resolved["distance_m"] = list(default_distance_for_task(eval_task))
    return resolved


def sample_random_initial_states(env, base_init_states):
    task = getattr(getattr(env, "config", None), "task", "")
    return sample_initial_states(env, base_init_states, RANDOM_INITIAL_STATE_CONFIG, default_distance_for_task(task))


def build_initial_state_info(
    env: SingleCombatEnv,
    assigned_init_states: List[Dict[str, object]],
    extra_info: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """记录本局初始态，便于后续按场景分组分析。"""
    agent_ids = list(env.agents.keys())
    info = {
        "initial_state_mode": INITIAL_STATE_MODE,
        "init_geometry_mode": "",
        "sampled_horizontal_distance_m": "",
        "init_bearing_deg": "",
        "init_distance_m": "",
        "agent_states": {},
    }
    if extra_info:
        info.update(extra_info)

    for agent_id, init_state in zip(agent_ids, assigned_init_states):
        info["agent_states"][agent_id] = {
            "init_altitude_ft": float(init_state.get("ic_h_sl_ft", 0.0)),
            "init_heading_deg": float(init_state.get("ic_psi_true_deg", 0.0)),
            "init_speed_fps": float(init_state.get("ic_u_fps", 0.0)),
        }

    if len(agent_ids) >= 2:
        first = np.asarray(env.agents[agent_ids[0]].get_position(), dtype=np.float64)
        second = np.asarray(env.agents[agent_ids[1]].get_position(), dtype=np.float64)
        info["init_distance_m"] = float(np.linalg.norm(second - first))
    return info


def reset_eval_env(env: SingleCombatEnv) -> np.ndarray:
    """按脚本配置重置 1v1 环境，支持固定或随机初始态。"""
    env.current_step = 0
    if hasattr(env, "advantage_steps"):
        env.advantage_steps = np.zeros(2, dtype=np.int64)
    if hasattr(env, "posture_margin_sum"):
        env.posture_margin_sum = 0.0
    if hasattr(env, "score_steps"):
        env.score_steps = 0

    # 保存一份不随 sim.reload() 改变的基准初始状态，避免随机换边后下一局状态漂移。
    if not hasattr(env, "_experiment_base_init_states"):
        base_init_states = []
        for agent_id, sim in env.agents.items():
            init_state = sim.init_state.copy()
            if CUSTOM_INITIAL_STATES and agent_id in CUSTOM_INITIAL_STATES:
                init_state.update(CUSTOM_INITIAL_STATES[agent_id])
            base_init_states.append(init_state)
        env._experiment_base_init_states = base_init_states

    env.init_states = [state.copy() for state in env._experiment_base_init_states]

    if INITIAL_STATE_MODE == "random":
        init_states, initial_extra_info = sample_random_initial_states(env, env.init_states)
    elif INITIAL_STATE_MODE == "fixed":
        init_states = [state.copy() for state in env.init_states]
        initial_extra_info = None
    else:
        raise ValueError(f"未知 INITIAL_STATE_MODE: {INITIAL_STATE_MODE}")

    if INITIAL_STATE_MODE == "fixed" and RANDOM_SIDE_SWAP:
        env.np_random.shuffle(init_states)

    for sim, init_state in zip(env.agents.values(), init_states):
        sim.reload(init_state)
    env._tempsims.clear()
    env.task.reset(env)
    env._experiment_last_initial_state_info = build_initial_state_info(
        env, init_states, initial_extra_info
    )
    return env._pack(env.get_obs())


def status_name(sim) -> str:
    if sim.is_alive:
        return "alive"
    if sim.is_crash:
        return "crash"
    if sim.is_shotdown:
        return "shotdown"
    return "unknown"


def missile_stats(env: SingleCombatEnv, agent_id: str) -> Dict[str, int]:
    sim = env.agents[agent_id]
    launched = len(sim.launch_missiles)
    hits = sum(1 for missile in sim.launch_missiles if missile.is_success)
    remaining_by_task = getattr(env.task, "remaining_missiles", {})
    remaining = remaining_by_task.get(agent_id, max(int(sim.num_missiles) - launched, 0))
    return {
        "missiles_launched": int(launched),
        "missile_hits": int(hits),
        "missiles_remaining": int(remaining),
    }


def strict_winner(actor_a_status: str, actor_b_status: str) -> str:
    """严格生死判胜：仅单方存活计胜，超时双活或双亡一律计平局。"""
    actor_a_alive = actor_a_status == "alive"
    actor_b_alive = actor_b_status == "alive"
    if actor_a_alive and not actor_b_alive:
        return "actor_a"
    if actor_b_alive and not actor_a_alive:
        return "actor_b"
    return "tie"


def decide_winner(
    actor_a_reward: float,
    actor_b_reward: float,
    actor_a_status: str,
    actor_b_status: str,
) -> str:
    actor_a_alive = actor_a_status == "alive"
    actor_b_alive = actor_b_status == "alive"
    if actor_a_alive and not actor_b_alive:
        return "actor_a"
    if actor_b_alive and not actor_a_alive:
        return "actor_b"

    reward_margin = actor_a_reward - actor_b_reward
    if reward_margin > WIN_REWARD_MARGIN:
        return "actor_a"
    if reward_margin < -WIN_REWARD_MARGIN:
        return "actor_b"
    return "tie"


def resolve_winner(
    actor_a_reward: float,
    actor_b_reward: float,
    actor_a_status: str,
    actor_b_status: str,
    *,
    strict: Optional[bool] = None,
) -> str:
    """按严格生死判胜或历史奖励差口径裁定单局胜负。"""
    use_strict = STRICT_WINNER if strict is None else bool(strict)
    if use_strict:
        return strict_winner(actor_a_status, actor_b_status)
    return decide_winner(actor_a_reward, actor_b_reward, actor_a_status, actor_b_status)


def classify_outcome(winner: str, actor_a_status: str, actor_b_status: str) -> str:
    """拆解单局胜负原因：击落胜、敌机坠毁胜、奖励差判胜、超时双活平局与同归于尽平局。"""
    if winner == "actor_a":
        if actor_b_status == "shotdown":
            return "actor_a_kill"
        if actor_b_status == "crash":
            return "actor_a_opponent_crash"
        return "actor_a_reward"
    if winner == "actor_b":
        if actor_a_status == "shotdown":
            return "actor_b_kill"
        if actor_a_status == "crash":
            return "actor_b_opponent_crash"
        return "actor_b_reward"
    if actor_a_status == "alive" and actor_b_status == "alive":
        return "tie_both_alive"
    if actor_a_status != "alive" and actor_b_status != "alive":
        return "tie_both_dead"
    return "tie_other"


def normalized_flight_control_action(raw_action: np.ndarray) -> np.ndarray:
    """无副作用地将直接飞控离散索引（前 4 维舵面/油门）映射为写入 JSBSim 的归一化控制量。"""
    arr = np.asarray(raw_action, dtype=np.float64).reshape(-1)
    if arr.size < 4:
        raise ValueError(f"直接飞控动作维度不足 4，当前形状={arr.shape}")
    return np.array(
        [
            arr[0] / 20.0 - 1.0,
            arr[1] / 20.0 - 1.0,
            arr[2] / 20.0 - 1.0,
            arr[3] / 58.0 + 0.4,
        ],
        dtype=np.float32,
    )


def action_continuity_metrics(actions: Sequence[np.ndarray], prefix: str) -> Dict[str, float]:
    """计算单方归一化舵面动作的一阶总变差、二阶差分与大动作跳变率。"""
    if len(actions) < 2:
        return {
            f"{prefix}_action_total_variation": 0.0,
            f"{prefix}_action_second_difference": 0.0,
            f"{prefix}_large_action_jump_rate": 0.0,
        }
    action_array = np.asarray(actions, dtype=np.float64)
    first_difference = np.diff(action_array, axis=0)
    total_variation = np.abs(first_difference).sum(axis=1)
    large_jump_rate = np.max(np.abs(first_difference), axis=1) >= LARGE_ACTION_JUMP_THRESHOLD
    second_difference = np.diff(action_array, n=2, axis=0)
    return {
        f"{prefix}_action_total_variation": float(np.mean(total_variation)),
        f"{prefix}_action_second_difference": (
            float(np.mean(np.abs(second_difference).sum(axis=1)))
            if len(second_difference)
            else 0.0
        ),
        f"{prefix}_large_action_jump_rate": float(np.mean(large_jump_rate)),
    }


def make_output_dir(output_dir: Optional[Path] = None) -> Path:
    if output_dir is not None:
        output_dir = Path(output_dir)
    elif OUTPUT_DIR is not None:
        output_dir = Path(OUTPUT_DIR)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(OUTPUT_ROOT) / f"{EXPERIMENT_NAME}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    if SAVE_ACMI:
        (output_dir / "acmi").mkdir(parents=True, exist_ok=True)
    if SAVE_PLOTS:
        (output_dir / "plots").mkdir(parents=True, exist_ok=True)
    return output_dir


def save_csv(rows: List[Dict[str, object]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_csv(path: Path) -> List[Dict[str, object]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save_summary(summary: Dict[str, object], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def load_summary(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def average(rows: List[Dict[str, object]], key: str) -> float:
    return float(np.mean([float(row[key]) for row in rows])) if rows else 0.0


def metric_values(rows: List[Dict[str, object]], key: str) -> List[float]:
    """读取某个指标列，兼容旧版 episodes.csv 中不存在新指标的情况。"""
    values = []
    for row in rows:
        if key not in row or row[key] in ("", None):
            continue
        values.append(float(row[key]))
    return values


def metric_mean(rows: List[Dict[str, object]], key: str) -> float:
    values = metric_values(rows, key)
    return float(np.mean(values)) if values else 0.0


def metric_std(rows: List[Dict[str, object]], key: str) -> float:
    """按回合样本计算标准差；只有 1 个样本时记为 0。"""
    values = metric_values(rows, key)
    if len(values) <= 1:
        return 0.0
    return float(np.std(values, ddof=1))


def has_metric(rows: List[Dict[str, object]], key: str) -> bool:
    return bool(metric_values(rows, key))


def _actor_metadata_fields(
    controllers: Optional[Dict[str, ActorController]] = None,
) -> Dict[str, object]:
    """汇总双方的网络编码器、是否分层及实际加载的低层飞控元数据。"""
    metadata: Dict[str, object] = {}
    configs = (
        ("actor_a", ACTOR_A_SCENARIO_NAME, ACTOR_A_LOWLEVEL_ACTOR_PATH),
        ("actor_b", ACTOR_B_SCENARIO_NAME, ACTOR_B_LOWLEVEL_ACTOR_PATH),
    )
    for name, scenario_name, override_path in configs:
        controller = controllers.get(name) if controllers else None
        is_hier = bool(
            getattr(controller, "is_hierarchical", scenario_is_hierarchical(scenario_name))
        )
        actor_encoder = getattr(getattr(controller, "actor", None), "memory_encoder", None)
        lowlevel_path: Optional[str] = None
        lowlevel_encoder: Optional[str] = None
        if is_hier:
            resolved = getattr(controller, "lowlevel_actor_path", None)
            if resolved is None:
                resolved = resolve_actor_lowlevel_path(override_path)
            lowlevel_path = str(resolved)
            lowlevel_encoder = getattr(controller, "lowlevel_encoder", None)
            if lowlevel_encoder is None:
                lowlevel_encoder = getattr(getattr(controller, "lowlevel_policy", None), "memory_encoder", None)
        metadata[f"{name}_is_hierarchical"] = is_hier
        metadata[f"{name}_encoder"] = actor_encoder
        metadata[f"{name}_lowlevel_actor_path"] = lowlevel_path
        metadata[f"{name}_lowlevel_encoder"] = lowlevel_encoder
    return metadata


def build_summary(
    rows: List[Dict[str, object]],
    output_dir: Path,
    radar_condition: Optional[ExperimentCondition] = None,
    *,
    controllers: Optional[Dict[str, ActorController]] = None,
) -> Dict[str, object]:
    total = len(rows)
    actor_a_wins = sum(row["winner"] == "actor_a" for row in rows)
    actor_b_wins = sum(row["winner"] == "actor_b" for row in rows)
    ties = sum(row["winner"] == "tie" for row in rows)
    outcomes = [
        str(row.get("outcome"))
        if row.get("outcome")
        else classify_outcome(str(row["winner"]), str(row["actor_a_status"]), str(row["actor_b_status"]))
        for row in rows
    ]

    actor_a_launched = sum(int(row["actor_a_missiles_launched"]) for row in rows)
    actor_b_launched = sum(int(row["actor_b_missiles_launched"]) for row in rows)
    actor_a_hits = sum(int(row["actor_a_missile_hits"]) for row in rows)
    actor_b_hits = sum(int(row["actor_b_missile_hits"]) for row in rows)
    radar_record = rows[0] if rows and "radar_level" in rows[0] else None
    strict_flag = (
        str_to_bool(rows[0]["strict_winner"])
        if rows and "strict_winner" in rows[0] and rows[0]["strict_winner"] not in ("", None)
        else STRICT_WINNER
    )
    actor_a_win_score = (actor_a_wins + 0.5 * ties) / total if total else 0.0
    actor_b_win_score = (actor_b_wins + 0.5 * ties) / total if total else 0.0
    actor_meta = _actor_metadata_fields(controllers)

    summary = {
        "experiment_name": EXPERIMENT_NAME,
        "output_dir": str(output_dir),
        "eval_scenario_name": EVAL_SCENARIO_NAME,
        "actor_a_path": str(ACTOR_A_PATH),
        "actor_a_scenario_name": ACTOR_A_SCENARIO_NAME,
        "actor_a_is_hierarchical": actor_meta["actor_a_is_hierarchical"],
        "actor_a_encoder": actor_meta["actor_a_encoder"],
        "actor_a_lowlevel_actor_path": actor_meta["actor_a_lowlevel_actor_path"],
        "actor_a_lowlevel_encoder": actor_meta["actor_a_lowlevel_encoder"],
        "actor_b_path": str(ACTOR_B_PATH),
        "actor_b_scenario_name": ACTOR_B_SCENARIO_NAME,
        "actor_b_is_hierarchical": actor_meta["actor_b_is_hierarchical"],
        "actor_b_encoder": actor_meta["actor_b_encoder"],
        "actor_b_lowlevel_actor_path": actor_meta["actor_b_lowlevel_actor_path"],
        "actor_b_lowlevel_encoder": actor_meta["actor_b_lowlevel_encoder"],
        "num_episodes": total,
        "strict_winner": strict_flag,
        "radar_degradation": radar_condition is not None or radar_record is not None,
        "initial_state_mode": INITIAL_STATE_MODE,
        "random_side_swap": RANDOM_SIDE_SWAP,
        "random_initial_state_config": RANDOM_INITIAL_STATE_CONFIG,
        "actor_a_win_rate": actor_a_wins / total if total else 0.0,
        "actor_b_win_rate": actor_b_wins / total if total else 0.0,
        "tie_rate": ties / total if total else 0.0,
        "actor_a_win_score": actor_a_win_score,
        "actor_b_win_score": actor_b_win_score,
        "actor_a_kill_win_rate": sum(item == "actor_a_kill" for item in outcomes) / total if total else 0.0,
        "actor_a_opponent_crash_win_rate": (
            sum(item == "actor_a_opponent_crash" for item in outcomes) / total if total else 0.0
        ),
        "actor_a_reward_win_rate": sum(item == "actor_a_reward" for item in outcomes) / total if total else 0.0,
        "actor_b_kill_win_rate": sum(item == "actor_b_kill" for item in outcomes) / total if total else 0.0,
        "actor_b_opponent_crash_win_rate": (
            sum(item == "actor_b_opponent_crash" for item in outcomes) / total if total else 0.0
        ),
        "actor_b_reward_win_rate": sum(item == "actor_b_reward" for item in outcomes) / total if total else 0.0,
        "tie_both_alive_rate": sum(item == "tie_both_alive" for item in outcomes) / total if total else 0.0,
        "tie_both_dead_rate": sum(item == "tie_both_dead" for item in outcomes) / total if total else 0.0,
        "actor_a_avg_reward": average(rows, "actor_a_reward"),
        "actor_b_avg_reward": average(rows, "actor_b_reward"),
        "actor_a_reward_std": metric_std(rows, "actor_a_reward"),
        "actor_b_reward_std": metric_std(rows, "actor_b_reward"),
        "avg_reward_margin": average(rows, "reward_margin"),
        "reward_margin_std": metric_std(rows, "reward_margin"),
        "avg_steps": average(rows, "steps"),
        "avg_duration_sec": average(rows, "duration_sec"),
        "actor_a_crash_rate": sum(row["actor_a_status"] == "crash" for row in rows) / total if total else 0.0,
        "actor_b_crash_rate": sum(row["actor_b_status"] == "crash" for row in rows) / total if total else 0.0,
        "actor_a_shotdown_rate": sum(row["actor_a_status"] == "shotdown" for row in rows) / total if total else 0.0,
        "actor_b_shotdown_rate": sum(row["actor_b_status"] == "shotdown" for row in rows) / total if total else 0.0,
        "actor_a_missiles_launched": actor_a_launched,
        "actor_b_missiles_launched": actor_b_launched,
        "actor_a_missile_hits": actor_a_hits,
        "actor_b_missile_hits": actor_b_hits,
        "actor_a_missile_hit_rate": actor_a_hits / actor_a_launched if actor_a_launched else 0.0,
        "actor_b_missile_hit_rate": actor_b_hits / actor_b_launched if actor_b_launched else 0.0,
    }
    if rows and "use_artillery" in rows[0]:
        summary["use_artillery"] = str_to_bool(rows[0]["use_artillery"])
    if radar_condition is not None or radar_record is not None:
        condition_id = radar_condition.condition_id if radar_condition else radar_record["condition_id"]
        summary.update(
            {
                "condition_id": condition_id,
                "condition_label": radar_condition.label if radar_condition else condition_id,
                "radar_level": radar_condition.radar_level if radar_condition else int(radar_record["radar_level"]),
                "radar_parameters": asdict(radar_condition.degradation) if radar_condition else None,
                "radar_seed": int(rows[0]["radar_seed"]) if rows else RADAR_SENSOR_SEED,
                "seed": int(rows[0]["seed"]) if rows else SEED,
                "actor_a_radar_dropout_rate": metric_mean(rows, "actor_a_radar_dropout_rate"),
                "actor_b_radar_dropout_rate": metric_mean(rows, "actor_b_radar_dropout_rate"),
            }
        )
    if has_metric(rows, "final_distance_m"):
        summary.update(
            {
                "final_distance_avg_m": metric_mean(rows, "final_distance_m"),
                "final_distance_std_m": metric_std(rows, "final_distance_m"),
                "final_distance_avg_km": metric_mean(rows, "final_distance_m") / 1000.0,
                "final_distance_std_km": metric_std(rows, "final_distance_m") / 1000.0,
            }
        )

    for prefix in ("actor_a", "actor_b"):
        if has_metric(rows, f"{prefix}_advantage_window_occupancy"):
            summary.update(
                {
                    f"{prefix}_advantage_window_occupancy": metric_mean(
                        rows, f"{prefix}_advantage_window_occupancy"
                    ),
                    f"{prefix}_advantage_window_occupancy_std": metric_std(
                        rows, f"{prefix}_advantage_window_occupancy"
                    ),
                }
            )
        if has_metric(rows, f"{prefix}_action_total_variation"):
            summary.update(
                {
                    f"{prefix}_action_total_variation": metric_mean(rows, f"{prefix}_action_total_variation"),
                    f"{prefix}_action_second_difference": metric_mean(
                        rows, f"{prefix}_action_second_difference"
                    ),
                    f"{prefix}_large_action_jump_rate": metric_mean(rows, f"{prefix}_large_action_jump_rate"),
                }
            )

        metric_prefix = f"{prefix}_final"
        if has_metric(rows, f"{metric_prefix}_ao_deg"):
            summary.update(
                {
                    f"{metric_prefix}_ao_avg_deg": metric_mean(rows, f"{metric_prefix}_ao_deg"),
                    f"{metric_prefix}_ao_std_deg": metric_std(rows, f"{metric_prefix}_ao_deg"),
                    f"{metric_prefix}_ta_avg_deg": metric_mean(rows, f"{metric_prefix}_ta_deg"),
                    f"{metric_prefix}_ta_std_deg": metric_std(rows, f"{metric_prefix}_ta_deg"),
                }
            )

        metric_prefix = f"{prefix}_episode_mean"
        if has_metric(rows, f"{metric_prefix}_ao_deg"):
            summary.update(
                {
                    f"{metric_prefix}_ao_avg_deg": metric_mean(rows, f"{metric_prefix}_ao_deg"),
                    f"{metric_prefix}_ao_std_deg": metric_std(rows, f"{metric_prefix}_ao_deg"),
                    f"{metric_prefix}_ta_avg_deg": metric_mean(rows, f"{metric_prefix}_ta_deg"),
                    f"{metric_prefix}_ta_std_deg": metric_std(rows, f"{metric_prefix}_ta_deg"),
                }
            )
    summary.update(paired_summary(rows, SEED))
    if controllers and "keep_comparison" in summary:
        summary["keep_fingerprints"] = {
            name: keep_targets.fingerprint(controller.actor.state_dict())
            for name, controller in controllers.items()
        }
        learner = controllers[summary["keep_comparison"]["keep_actor"]]
        summary["keep_fingerprints"]["lowlevel"] = keep_targets.fingerprint(learner.lowlevel_policy.state_dict())
    return summary


def configure_plot_style() -> None:
    """配置适合中文实验图表的 matplotlib 样式。"""
    if plt is None:
        return
    plt.rcParams.update(
        {
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Noto Sans CJK SC",
                "Arial Unicode MS",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "figure.autolayout": True,
        }
    )


def numeric_series(rows: List[Dict[str, object]], key: str) -> np.ndarray:
    return np.asarray([float(row[key]) for row in rows], dtype=np.float64)


def safe_numeric_series(rows: List[Dict[str, object]], key: str) -> Optional[np.ndarray]:
    values = metric_values(rows, key)
    if not values:
        return None
    return np.asarray(values, dtype=np.float64)


def simulator_feature(sim) -> np.ndarray:
    """提取计算相对态势所需的 3D 位置和速度。"""
    return np.hstack([sim.get_position(), sim.get_velocity()])


def relative_state_metrics(actor_a_sim, actor_b_sim) -> Dict[str, float]:
    """计算双方相对距离、AO 和 TA；角度同时从两个 actor 视角记录。"""
    actor_a_feature = simulator_feature(actor_a_sim)
    actor_b_feature = simulator_feature(actor_b_sim)

    actor_a_ao, actor_a_ta, distance_m = get_AO_TA_R(actor_a_feature, actor_b_feature)
    actor_b_ao, actor_b_ta, _ = get_AO_TA_R(actor_b_feature, actor_a_feature)
    return {
        "distance_m": float(distance_m),
        "actor_a_ao_deg": float(np.rad2deg(actor_a_ao)),
        "actor_a_ta_deg": float(np.rad2deg(actor_a_ta)),
        "actor_b_ao_deg": float(np.rad2deg(actor_b_ao)),
        "actor_b_ta_deg": float(np.rad2deg(actor_b_ta)),
    }


def append_metric_history(history: Dict[str, List[float]], metrics: Dict[str, float]) -> None:
    for key, value in metrics.items():
        history.setdefault(key, []).append(value)


def metric_history_mean(history: Dict[str, List[float]], key: str) -> float:
    values = history.get(key, [])
    return float(np.mean(values)) if values else 0.0


def metric_history_std(history: Dict[str, List[float]], key: str) -> float:
    values = history.get(key, [])
    if len(values) <= 1:
        return 0.0
    return float(np.std(values, ddof=1))


def summarize_relative_history(history: Dict[str, List[float]]) -> Dict[str, float]:
    """汇总单局内的末态距离、末态 AO/TA 和整局平均 AO/TA。"""
    if not history:
        return {
            "final_distance_m": 0.0,
            "actor_a_final_ao_deg": 0.0,
            "actor_a_final_ta_deg": 0.0,
            "actor_b_final_ao_deg": 0.0,
            "actor_b_final_ta_deg": 0.0,
            "actor_a_episode_mean_ao_deg": 0.0,
            "actor_a_episode_mean_ta_deg": 0.0,
            "actor_b_episode_mean_ao_deg": 0.0,
            "actor_b_episode_mean_ta_deg": 0.0,
            "actor_a_episode_std_ao_deg": 0.0,
            "actor_a_episode_std_ta_deg": 0.0,
            "actor_b_episode_std_ao_deg": 0.0,
            "actor_b_episode_std_ta_deg": 0.0,
        }

    return {
        "final_distance_m": float(history["distance_m"][-1]),
        "actor_a_final_ao_deg": float(history["actor_a_ao_deg"][-1]),
        "actor_a_final_ta_deg": float(history["actor_a_ta_deg"][-1]),
        "actor_b_final_ao_deg": float(history["actor_b_ao_deg"][-1]),
        "actor_b_final_ta_deg": float(history["actor_b_ta_deg"][-1]),
        "actor_a_episode_mean_ao_deg": metric_history_mean(history, "actor_a_ao_deg"),
        "actor_a_episode_mean_ta_deg": metric_history_mean(history, "actor_a_ta_deg"),
        "actor_b_episode_mean_ao_deg": metric_history_mean(history, "actor_b_ao_deg"),
        "actor_b_episode_mean_ta_deg": metric_history_mean(history, "actor_b_ta_deg"),
        "actor_a_episode_std_ao_deg": metric_history_std(history, "actor_a_ao_deg"),
        "actor_a_episode_std_ta_deg": metric_history_std(history, "actor_a_ta_deg"),
        "actor_b_episode_std_ao_deg": metric_history_std(history, "actor_b_ao_deg"),
        "actor_b_episode_std_ta_deg": metric_history_std(history, "actor_b_ta_deg"),
    }


def initial_state_row(
    env: SingleCombatEnv,
    actor_a_agent_id: str,
    actor_b_agent_id: str,
) -> Dict[str, object]:
    """把本局初始条件转换为 CSV 字段，方便解释不同测试场景。"""
    info = getattr(env, "_experiment_last_initial_state_info", {})
    agent_states = info.get("agent_states", {})
    actor_a_state = agent_states.get(actor_a_agent_id, {})
    actor_b_state = agent_states.get(actor_b_agent_id, {})
    return {
        "initial_state_mode": info.get("initial_state_mode", INITIAL_STATE_MODE),
        "init_geometry_mode": info.get("init_geometry_mode", ""),
        "init_distance_m": info.get("init_distance_m", ""),
        "sampled_horizontal_distance_m": info.get("sampled_horizontal_distance_m", ""),
        "init_bearing_deg": info.get("init_bearing_deg", ""),
        "actor_a_init_altitude_ft": actor_a_state.get("init_altitude_ft", ""),
        "actor_b_init_altitude_ft": actor_b_state.get("init_altitude_ft", ""),
        "actor_a_init_heading_deg": actor_a_state.get("init_heading_deg", ""),
        "actor_b_init_heading_deg": actor_b_state.get("init_heading_deg", ""),
        "actor_a_init_speed_fps": actor_a_state.get("init_speed_fps", ""),
        "actor_b_init_speed_fps": actor_b_state.get("init_speed_fps", ""),
    }


def moving_average(values: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    """计算滑动平均，用于在回合数较多时观察整体趋势。"""
    if window <= 1 or values.size < window:
        return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.float64)
    kernel = np.ones(window, dtype=np.float64) / float(window)
    averaged = np.convolve(values, kernel, mode="valid")
    x_offset = np.arange(window - 1, values.size, dtype=np.int64)
    return x_offset, averaged


def save_plot(fig, plot_dir: Path, filename: str) -> Path:
    path = plot_dir / filename
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def add_line_with_average(
    ax,
    episode_ids: np.ndarray,
    values: np.ndarray,
    label: str,
    color: str,
) -> None:
    ax.plot(episode_ids, values, marker="o", linewidth=1.8, label=label, color=color)
    avg_x, avg_y = moving_average(values, MOVING_AVERAGE_WINDOW)
    if avg_y.size:
        ax.plot(
            episode_ids[avg_x],
            avg_y,
            linestyle="--",
            linewidth=2.0,
            label=f"{label} {MOVING_AVERAGE_WINDOW}局滑动平均",
            color=color,
            alpha=0.75,
        )


def plot_reward_curve(rows: List[Dict[str, object]], plot_dir: Path) -> Path:
    episode_ids = numeric_series(rows, "episode")
    actor_a_rewards = numeric_series(rows, "actor_a_reward")
    actor_b_rewards = numeric_series(rows, "actor_b_reward")

    fig, ax = plt.subplots(figsize=(10, 5))
    add_line_with_average(ax, episode_ids, actor_a_rewards, "Actor A", ACTOR_A_COLOR)
    add_line_with_average(ax, episode_ids, actor_b_rewards, "Actor B", ACTOR_B_COLOR)
    ax.set_title("各回合累计奖励曲线")
    ax.set_xlabel("Episode")
    ax.set_ylabel("累计奖励")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return save_plot(fig, plot_dir, "reward_curve.png")


def plot_reward_margin(rows: List[Dict[str, object]], plot_dir: Path) -> Path:
    episode_ids = numeric_series(rows, "episode")
    reward_margin = numeric_series(rows, "reward_margin")
    is_strict = (
        str_to_bool(rows[0]["strict_winner"])
        if rows and "strict_winner" in rows[0] and rows[0]["strict_winner"] not in ("", None)
        else STRICT_WINNER
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    add_line_with_average(ax, episode_ids, reward_margin, "A-B 奖励差", "#2ca02c")
    ax.axhline(0.0, color="#333333", linewidth=1.0)
    if not is_strict:
        ax.axhline(WIN_REWARD_MARGIN, color="#999999", linestyle=":", linewidth=1.2)
        ax.axhline(-WIN_REWARD_MARGIN, color="#999999", linestyle=":", linewidth=1.2)
        ax.fill_between(
            episode_ids,
            -WIN_REWARD_MARGIN,
            WIN_REWARD_MARGIN,
            color="#999999",
            alpha=0.08,
            label="平局奖励差区间",
        )
    ax.set_title("各回合奖励差曲线")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Actor A 奖励 - Actor B 奖励")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return save_plot(fig, plot_dir, "reward_margin_curve.png")


def plot_outcome_curve(rows: List[Dict[str, object]], plot_dir: Path) -> Path:
    episode_ids = numeric_series(rows, "episode")
    winners = [str(row["winner"]) for row in rows]
    episode_count = np.arange(1, len(rows) + 1, dtype=np.float64)
    actor_a_rate = np.cumsum([winner == "actor_a" for winner in winners]) / episode_count
    actor_b_rate = np.cumsum([winner == "actor_b" for winner in winners]) / episode_count
    tie_rate = np.cumsum([winner == "tie" for winner in winners]) / episode_count

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    labels = ["Actor A胜", "Actor B胜", "平局"]
    counts = [
        winners.count("actor_a"),
        winners.count("actor_b"),
        winners.count("tie"),
    ]
    bars = axes[0].bar(labels, counts, color=[ACTOR_A_COLOR, ACTOR_B_COLOR, TIE_COLOR])
    axes[0].set_title("胜负结果统计")
    axes[0].set_ylabel("回合数")
    for bar in bars:
        height = bar.get_height()
        axes[0].annotate(
            f"{int(height)}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
        )

    axes[1].plot(episode_ids, actor_a_rate, marker="o", label="Actor A累计胜率", color=ACTOR_A_COLOR)
    axes[1].plot(episode_ids, actor_b_rate, marker="o", label="Actor B累计胜率", color=ACTOR_B_COLOR)
    axes[1].plot(episode_ids, tie_rate, marker="o", label="累计平局率", color=TIE_COLOR)
    axes[1].set_title("累计胜率/平局率")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("比例")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    return save_plot(fig, plot_dir, "outcome_curve.png")


def plot_terminal_metrics(rows: List[Dict[str, object]], plot_dir: Path) -> Path:
    episode_ids = numeric_series(rows, "episode")
    steps = numeric_series(rows, "steps")
    duration_sec = numeric_series(rows, "duration_sec")
    actor_a_bloods = numeric_series(rows, "actor_a_bloods")
    actor_b_bloods = numeric_series(rows, "actor_b_bloods")

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(episode_ids, steps, marker="o", label="步数", color="#9467bd")
    axes[0].plot(episode_ids, duration_sec, marker="s", label="仿真时长(s)", color="#8c564b")
    axes[0].set_title("每回合终止步数与仿真时长")
    axes[0].set_ylabel("数值")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(episode_ids, actor_a_bloods, marker="o", label="Actor A血量", color=ACTOR_A_COLOR)
    axes[1].plot(episode_ids, actor_b_bloods, marker="o", label="Actor B血量", color=ACTOR_B_COLOR)
    axes[1].set_title("每回合终局血量")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("血量")
    axes[1].set_ylim(-5, max(105.0, float(np.max([actor_a_bloods.max(), actor_b_bloods.max()])) + 5))
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    return save_plot(fig, plot_dir, "terminal_metrics.png")


def plot_tactical_metrics(rows: List[Dict[str, object]], plot_dir: Path) -> Optional[Path]:
    if not has_metric(rows, "final_distance_m"):
        return None

    episode_ids = numeric_series(rows, "episode")
    final_distance_km = numeric_series(rows, "final_distance_m") / 1000.0
    actor_a_mean_ao = safe_numeric_series(rows, "actor_a_episode_mean_ao_deg")
    actor_b_mean_ao = safe_numeric_series(rows, "actor_b_episode_mean_ao_deg")
    actor_a_mean_ta = safe_numeric_series(rows, "actor_a_episode_mean_ta_deg")
    actor_b_mean_ta = safe_numeric_series(rows, "actor_b_episode_mean_ta_deg")

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    add_line_with_average(axes[0], episode_ids, final_distance_km, "最终距离", "#9467bd")
    axes[0].set_title("最终距离曲线")
    axes[0].set_ylabel("距离(km)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    if actor_a_mean_ao is not None and actor_b_mean_ao is not None:
        add_line_with_average(axes[1], episode_ids[: actor_a_mean_ao.size], actor_a_mean_ao, "Actor A 平均 AO", ACTOR_A_COLOR)
        add_line_with_average(axes[1], episode_ids[: actor_b_mean_ao.size], actor_b_mean_ao, "Actor B 平均 AO", ACTOR_B_COLOR)
    axes[1].set_title("整局平均 AO 曲线")
    axes[1].set_ylabel("AO(deg)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    if actor_a_mean_ta is not None and actor_b_mean_ta is not None:
        add_line_with_average(axes[2], episode_ids[: actor_a_mean_ta.size], actor_a_mean_ta, "Actor A 平均 TA", ACTOR_A_COLOR)
        add_line_with_average(axes[2], episode_ids[: actor_b_mean_ta.size], actor_b_mean_ta, "Actor B 平均 TA", ACTOR_B_COLOR)
    axes[2].set_title("整局平均 TA 曲线")
    axes[2].set_xlabel("Episode")
    axes[2].set_ylabel("TA(deg)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    return save_plot(fig, plot_dir, "tactical_metrics.png")


def plot_status_counts(rows: List[Dict[str, object]], plot_dir: Path) -> Path:
    statuses = ["alive", "crash", "shotdown", "unknown"]
    status_labels = ["存活", "坠毁", "被击落", "未知"]
    actor_a_counts = [sum(row["actor_a_status"] == status for row in rows) for status in statuses]
    actor_b_counts = [sum(row["actor_b_status"] == status for row in rows) for status in statuses]
    x = np.arange(len(statuses))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, actor_a_counts, width, label="Actor A", color=ACTOR_A_COLOR)
    ax.bar(x + width / 2, actor_b_counts, width, label="Actor B", color=ACTOR_B_COLOR)
    ax.set_title("终局状态统计")
    ax.set_xticks(x)
    ax.set_xticklabels(status_labels)
    ax.set_ylabel("回合数")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    return save_plot(fig, plot_dir, "status_counts.png")


def plot_missile_stats(rows: List[Dict[str, object]], plot_dir: Path) -> Optional[Path]:
    missile_keys = [
        "actor_a_missiles_launched",
        "actor_b_missiles_launched",
        "actor_a_missile_hits",
        "actor_b_missile_hits",
        "actor_a_missiles_remaining",
        "actor_b_missiles_remaining",
    ]
    if not any(float(row[key]) > 0 for row in rows for key in missile_keys):
        return None

    episode_ids = numeric_series(rows, "episode")
    actor_a_launched = numeric_series(rows, "actor_a_missiles_launched")
    actor_b_launched = numeric_series(rows, "actor_b_missiles_launched")
    actor_a_hits = numeric_series(rows, "actor_a_missile_hits")
    actor_b_hits = numeric_series(rows, "actor_b_missile_hits")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    width = 0.35
    axes[0].bar(episode_ids - width / 2, actor_a_launched, width, label="Actor A发射", color=ACTOR_A_COLOR)
    axes[0].bar(episode_ids + width / 2, actor_b_launched, width, label="Actor B发射", color=ACTOR_B_COLOR)
    axes[0].set_title("各回合导弹发射数")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("发射数")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend()

    axes[1].bar(episode_ids - width / 2, actor_a_hits, width, label="Actor A命中", color=ACTOR_A_COLOR)
    axes[1].bar(episode_ids + width / 2, actor_b_hits, width, label="Actor B命中", color=ACTOR_B_COLOR)
    axes[1].set_title("各回合导弹命中数")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("命中数")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend()
    return save_plot(fig, plot_dir, "missile_stats.png")


def plot_advantage_and_smoothness(rows: List[Dict[str, object]], plot_dir: Path) -> Optional[Path]:
    has_adv = has_metric(rows, "actor_a_advantage_window_occupancy") and has_metric(
        rows, "actor_b_advantage_window_occupancy"
    )
    has_smooth = has_metric(rows, "actor_a_action_total_variation") and has_metric(
        rows, "actor_b_action_total_variation"
    )
    if not has_adv and not has_smooth:
        return None

    episode_ids = numeric_series(rows, "episode")
    panels = []
    if has_adv:
        panels.append("adv")
    if has_smooth:
        panels.extend(["tv", "jump"])

    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 3.6 * len(panels)), sharex=True)
    if len(panels) == 1:
        axes = [axes]

    for ax, panel in zip(axes, panels):
        if panel == "adv":
            a_adv = numeric_series(rows, "actor_a_advantage_window_occupancy") * 100.0
            b_adv = numeric_series(rows, "actor_b_advantage_window_occupancy") * 100.0
            add_line_with_average(ax, episode_ids, a_adv, "Actor A 优势窗口占用率", ACTOR_A_COLOR)
            add_line_with_average(ax, episode_ids, b_adv, "Actor B 优势窗口占用率", ACTOR_B_COLOR)
            ax.set_title("各回合咬尾优势窗口占用率（AO≤30°, TA≤30°, R≤3km）")
            ax.set_ylabel("占用率 (%)")
            ax.set_ylim(-2.0, 105.0)
        elif panel == "tv":
            a_tv = numeric_series(rows, "actor_a_action_total_variation")
            b_tv = numeric_series(rows, "actor_b_action_total_variation")
            add_line_with_average(ax, episode_ids, a_tv, "Actor A 动作总变差 TV", ACTOR_A_COLOR)
            add_line_with_average(ax, episode_ids, b_tv, "Actor B 动作总变差 TV", ACTOR_B_COLOR)
            ax.set_title("各回合舵面动作总变差（TV，越低越平稳）")
            ax.set_ylabel("TV")
        elif panel == "jump":
            a_jump = numeric_series(rows, "actor_a_large_action_jump_rate") * 100.0
            b_jump = numeric_series(rows, "actor_b_large_action_jump_rate") * 100.0
            add_line_with_average(ax, episode_ids, a_jump, "Actor A 大动作跳变率", ACTOR_A_COLOR)
            add_line_with_average(ax, episode_ids, b_jump, "Actor B 大动作跳变率", ACTOR_B_COLOR)
            ax.set_title(f"各回合大动作跳变率（相邻步变化≥{LARGE_ACTION_JUMP_THRESHOLD:.2f}）")
            ax.set_ylabel("比例 (%)")
            ax.set_ylim(-2.0, 105.0)
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[-1].set_xlabel("Episode")
    return save_plot(fig, plot_dir, "advantage_and_smoothness.png")


def plot_results(rows: List[Dict[str, object]], output_dir: Path) -> List[Path]:
    if not SAVE_PLOTS:
        return []
    if plt is None:
        print("未安装 matplotlib，跳过图表绘制。可安装 matplotlib 后重新运行。")
        return []
    if not rows:
        return []

    configure_plot_style()
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    plot_paths = [
        plot_reward_curve(rows, plot_dir),
        plot_reward_margin(rows, plot_dir),
        plot_outcome_curve(rows, plot_dir),
        plot_terminal_metrics(rows, plot_dir),
        plot_status_counts(rows, plot_dir),
    ]
    tactical_plot = plot_tactical_metrics(rows, plot_dir)
    if tactical_plot is not None:
        plot_paths.append(tactical_plot)

    adv_smooth_plot = plot_advantage_and_smoothness(rows, plot_dir)
    if adv_smooth_plot is not None:
        plot_paths.append(adv_smooth_plot)

    missile_plot = plot_missile_stats(rows, plot_dir)
    if missile_plot is not None:
        plot_paths.append(missile_plot)

    with (plot_dir / "plot_index.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "plot_files": [str(path) for path in plot_paths],
                "moving_average_window": MOVING_AVERAGE_WINDOW,
                "note": "reward_margin 为 Actor A 累计奖励减 Actor B 累计奖励。",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"图表目录: {plot_dir}")
    return plot_paths


def plot_radar_summary(
    summaries: List[Dict[str, object]],
    output_dir: Path,
) -> List[Path]:
    """在雷达退化评估根目录生成跨档位的汇总对比图表。"""
    if not SAVE_PLOTS:
        return []
    if plt is None:
        print("未安装 matplotlib，跳过雷达汇总图表绘制。")
        return []
    if not summaries:
        return []

    configure_plot_style()
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    condition_ids = [str(item.get("condition_id", f"E{idx}")) for idx, item in enumerate(summaries)]
    x = np.arange(len(condition_ids), dtype=np.float64)

    a_win = np.asarray([float(item.get("actor_a_win_rate", 0.0)) * 100.0 for item in summaries])
    b_win = np.asarray([float(item.get("actor_b_win_rate", 0.0)) * 100.0 for item in summaries])
    tie_rate = np.asarray([float(item.get("tie_rate", 0.0)) * 100.0 for item in summaries])
    has_win_score = all("actor_a_win_score" in item for item in summaries)
    a_win_score = (
        np.asarray([float(item["actor_a_win_score"]) * 100.0 for item in summaries])
        if has_win_score
        else None
    )
    a_reward = np.asarray([float(item.get("actor_a_avg_reward", 0.0)) for item in summaries])
    b_reward = np.asarray([float(item.get("actor_b_avg_reward", 0.0)) for item in summaries])
    reward_margin = np.asarray([float(item.get("avg_reward_margin", 0.0)) for item in summaries])

    fig1, axes1 = plt.subplots(1, 2, figsize=(13.5, 5.2))
    axes1[0].plot(x, a_win, marker="o", linewidth=2.0, label="Actor A 胜率", color=ACTOR_A_COLOR)
    axes1[0].plot(x, b_win, marker="s", linewidth=2.0, label="Actor B 胜率", color=ACTOR_B_COLOR)
    axes1[0].plot(x, tie_rate, marker="^", linewidth=1.8, linestyle="--", label="平局率", color=TIE_COLOR)
    if a_win_score is not None:
        axes1[0].plot(
            x,
            a_win_score,
            marker="D",
            linewidth=1.8,
            linestyle="-.",
            label="Actor A 胜负得分(×100)",
            color="#9467bd",
        )
        axes1[0].axhline(50.0, color="#9467bd", linewidth=0.9, linestyle=":", alpha=0.5)
    for idx in range(len(condition_ids)):
        axes1[0].annotate(f"{a_win[idx]:.0f}%", (x[idx], a_win[idx]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color=ACTOR_A_COLOR)
        axes1[0].annotate(f"{b_win[idx]:.0f}%", (x[idx], b_win[idx]), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=8, color=ACTOR_B_COLOR)
    axes1[0].set_title("各雷达退化档位胜率、胜负得分与平局率" if has_win_score else "各雷达退化档位胜率与平局率")
    axes1[0].set_xticks(x)
    axes1[0].set_xticklabels(condition_ids)
    axes1[0].set_xlabel("雷达退化档位")
    axes1[0].set_ylabel("比例 (%)")
    axes1[0].set_ylim(-5.0, 108.0)
    axes1[0].grid(True, alpha=0.3)
    axes1[0].legend()

    axes1[1].plot(x, a_reward, marker="o", linewidth=2.0, label="Actor A 平均奖励", color=ACTOR_A_COLOR)
    axes1[1].plot(x, b_reward, marker="s", linewidth=2.0, label="Actor B 平均奖励", color=ACTOR_B_COLOR)
    axes1[1].plot(x, reward_margin, marker="D", linewidth=1.8, linestyle="--", label="平均奖励差 (A-B)", color="#2ca02c")
    axes1[1].axhline(0.0, color="#333333", linewidth=0.9, alpha=0.6)
    axes1[1].set_title("各雷达退化档位平均累计奖励与奖励差")
    axes1[1].set_xticks(x)
    axes1[1].set_xticklabels(condition_ids)
    axes1[1].set_xlabel("雷达退化档位")
    axes1[1].set_ylabel("累计奖励")
    axes1[1].grid(True, alpha=0.3)
    axes1[1].legend()
    winrate_reward_path = save_plot(fig1, plot_dir, "radar_winrate_and_reward.png")

    a_ao = np.asarray([float(item.get("actor_a_episode_mean_ao_avg_deg", 0.0)) for item in summaries])
    b_ao = np.asarray([float(item.get("actor_b_episode_mean_ao_avg_deg", 0.0)) for item in summaries])
    a_ta = np.asarray([float(item.get("actor_a_episode_mean_ta_avg_deg", 0.0)) for item in summaries])
    b_ta = np.asarray([float(item.get("actor_b_episode_mean_ta_avg_deg", 0.0)) for item in summaries])
    a_crash = np.asarray([float(item.get("actor_a_crash_rate", 0.0)) * 100.0 for item in summaries])
    b_crash = np.asarray([float(item.get("actor_b_crash_rate", 0.0)) * 100.0 for item in summaries])
    a_dropout = np.asarray([float(item.get("actor_a_radar_dropout_rate", 0.0)) * 100.0 for item in summaries])

    fig2, axes2 = plt.subplots(1, 2, figsize=(13.5, 5.2))
    axes2[0].plot(x, a_ao, marker="o", linewidth=2.0, label="Actor A 平均 AO", color=ACTOR_A_COLOR)
    axes2[0].plot(x, b_ao, marker="s", linewidth=2.0, label="Actor B 平均 AO", color=ACTOR_B_COLOR)
    axes2[0].plot(x, a_ta, marker="o", linewidth=1.6, linestyle="--", alpha=0.8, label="Actor A 平均 TA", color=ACTOR_A_COLOR)
    axes2[0].plot(x, b_ta, marker="s", linewidth=1.6, linestyle="--", alpha=0.8, label="Actor B 平均 TA", color=ACTOR_B_COLOR)
    axes2[0].set_title("各雷达退化档位整局平均 AO / TA")
    axes2[0].set_xticks(x)
    axes2[0].set_xticklabels(condition_ids)
    axes2[0].set_xlabel("雷达退化档位")
    axes2[0].set_ylabel("角度 (deg)")
    axes2[0].grid(True, alpha=0.3)
    axes2[0].legend()

    axes2[1].plot(x, a_crash, marker="o", linewidth=2.0, label="Actor A 坠毁率", color=ACTOR_A_COLOR)
    axes2[1].plot(x, b_crash, marker="s", linewidth=2.0, label="Actor B 坠毁率", color=ACTOR_B_COLOR)
    axes2[1].plot(x, a_dropout, marker="^", linewidth=1.6, linestyle=":", label="实测雷达丢帧率", color=TIE_COLOR)
    axes2[1].set_title("各雷达退化档位坠毁率与实测丢帧率")
    axes2[1].set_xticks(x)
    axes2[1].set_xticklabels(condition_ids)
    axes2[1].set_xlabel("雷达退化档位")
    axes2[1].set_ylabel("比例 (%)")
    axes2[1].set_ylim(-2.0, max(60.0, float(np.max([a_crash.max(), b_crash.max(), a_dropout.max()])) + 8.0))
    axes2[1].grid(True, alpha=0.3)
    axes2[1].legend()
    tactical_safety_path = save_plot(fig2, plot_dir, "radar_tactical_and_safety.png")

    plot_paths = [winrate_reward_path, tactical_safety_path]

    has_adv_summary = any(
        "actor_a_advantage_window_occupancy" in item and "actor_b_advantage_window_occupancy" in item
        for item in summaries
    )
    has_smooth_summary = any(
        "actor_a_action_total_variation" in item and "actor_b_action_total_variation" in item
        for item in summaries
    )
    if has_adv_summary or has_smooth_summary:
        fig3, axes3 = plt.subplots(1, 3, figsize=(16.5, 4.8))
        a_adv = np.asarray([float(item.get("actor_a_advantage_window_occupancy", 0.0)) * 100.0 for item in summaries])
        b_adv = np.asarray([float(item.get("actor_b_advantage_window_occupancy", 0.0)) * 100.0 for item in summaries])
        axes3[0].plot(x, a_adv, marker="o", linewidth=2.0, label="Actor A 优势窗口占用率", color=ACTOR_A_COLOR)
        axes3[0].plot(x, b_adv, marker="s", linewidth=2.0, label="Actor B 优势窗口占用率", color=ACTOR_B_COLOR)
        axes3[0].set_title("各档位咬尾优势窗口占用率")
        axes3[0].set_xticks(x)
        axes3[0].set_xticklabels(condition_ids)
        axes3[0].set_xlabel("雷达退化档位")
        axes3[0].set_ylabel("占用率 (%)")
        axes3[0].set_ylim(-2.0, max(30.0, float(np.max([a_adv.max(), b_adv.max()])) + 8.0))
        axes3[0].grid(True, alpha=0.3)
        axes3[0].legend()

        a_tv = np.asarray([float(item.get("actor_a_action_total_variation", 0.0)) for item in summaries])
        b_tv = np.asarray([float(item.get("actor_b_action_total_variation", 0.0)) for item in summaries])
        axes3[1].plot(x, a_tv, marker="o", linewidth=2.0, label="Actor A 动作总变差 TV", color=ACTOR_A_COLOR)
        axes3[1].plot(x, b_tv, marker="s", linewidth=2.0, label="Actor B 动作总变差 TV", color=ACTOR_B_COLOR)
        axes3[1].set_title("各档位舵面动作总变差（TV）")
        axes3[1].set_xticks(x)
        axes3[1].set_xticklabels(condition_ids)
        axes3[1].set_xlabel("雷达退化档位")
        axes3[1].set_ylabel("TV（越低越平稳）")
        axes3[1].grid(True, alpha=0.3)
        axes3[1].legend()

        a_jump = np.asarray([float(item.get("actor_a_large_action_jump_rate", 0.0)) * 100.0 for item in summaries])
        b_jump = np.asarray([float(item.get("actor_b_large_action_jump_rate", 0.0)) * 100.0 for item in summaries])
        axes3[2].plot(x, a_jump, marker="o", linewidth=2.0, label="Actor A 大动作跳变率", color=ACTOR_A_COLOR)
        axes3[2].plot(x, b_jump, marker="s", linewidth=2.0, label="Actor B 大动作跳变率", color=ACTOR_B_COLOR)
        axes3[2].set_title(f"各档位大动作跳变率（≥{LARGE_ACTION_JUMP_THRESHOLD:.2f}）")
        axes3[2].set_xticks(x)
        axes3[2].set_xticklabels(condition_ids)
        axes3[2].set_xlabel("雷达退化档位")
        axes3[2].set_ylabel("比例 (%)")
        axes3[2].set_ylim(-2.0, max(30.0, float(np.max([a_jump.max(), b_jump.max()])) + 8.0))
        axes3[2].grid(True, alpha=0.3)
        axes3[2].legend()

        plot_paths.append(save_plot(fig3, plot_dir, "radar_advantage_and_smoothness.png"))

    with (plot_dir / "plot_index.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "plot_files": [str(path) for path in plot_paths],
                "conditions": condition_ids,
                "note": "跨雷达退化档位对比汇总图。",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"雷达退化汇总图表目录: {plot_dir}")
    return plot_paths


def controller_action(
    controller: ActorController,
    obs: np.ndarray,
    env: SingleCombatEnv,
    agent_id: str,
    radar_degrader: Optional[RadarTrackDegrader] = None,
) -> np.ndarray:
    """在一次决策中让策略观测与战术导引共用退化航迹，结束后恢复环境覆盖。"""
    if radar_degrader is None:
        return controller.act(obs, env=env, agent_id=agent_id)

    degraded_track = radar_degrader.transform(
        env.agents[agent_id].get_position(), extract_true_enemy_track(env, agent_id)
    )
    previous_overrides = getattr(env, "_radar_track_overrides", None)
    env._radar_track_overrides = {**(previous_overrides or {}), agent_id: degraded_track}
    try:
        degraded_obs = env.task.get_obs(env, agent_id).astype(np.float32)
        return controller.act(degraded_obs, env=env, agent_id=agent_id)
    finally:
        env._radar_track_overrides = previous_overrides


def run_episode(
    episode: int,
    env: SingleCombatEnv,
    actor_a: ActorController,
    actor_b: ActorController,
    output_dir: Path,
    radar_condition: Optional[ExperimentCondition] = None,
) -> Dict[str, object]:
    actor_a.reset()
    actor_b.reset()
    keep = next((c for c in (actor_a, actor_b) if getattr(c, "keep_levels", None) is not None), None)
    mt_paired = (
        any(getattr(c, "mt_spec", None) is not None for c in (actor_a, actor_b))
        and SWAP_ACTOR_ORDER
        and NUM_EPISODES >= 2
        and NUM_EPISODES % 2 == 0
        and INITIAL_STATE_MODE == "random"
    )
    use_paired_seed = bool(keep or mt_paired)
    if use_paired_seed:
        # 每对换边和所有条件复用同一初态，避免随机流随回合时长漂移。
        pair_seed = int(np.random.SeedSequence([SEED, 9901, episode // 2]).generate_state(1, dtype=np.uint64)[0])
        env.seed(pair_seed)
    obs = reset_eval_env(env)

    # 偶数局按 A/B，奇数局交换阵营。
    if SWAP_ACTOR_ORDER and episode % 2 == 1:
        slot_controllers = [actor_b, actor_a]
    else:
        slot_controllers = [actor_a, actor_b]

    agent_ids = (env.ego_ids + env.enm_ids)[: env.num_agents]
    actor_to_slot = {controller.name: idx for idx, controller in enumerate(slot_controllers)}
    actor_to_agent_id = {
        controller.name: agent_ids[idx] for idx, controller in enumerate(slot_controllers)
    }

    radar_degraders = {}
    if radar_condition is not None and radar_condition.radar_level > 0:
        # 成对换边评估按初始位置槽位复用雷达随机流，保证同初态换边严格对称。
        base_seed = RADAR_SENSOR_SEED + radar_condition.sensor_seed_group * 100000 + (episode // 2 if use_paired_seed else episode)
        for actor_index, actor_name in enumerate(("actor_a", "actor_b")):
            agent_id = actor_to_agent_id[actor_name]
            stream = actor_to_slot[actor_name] if use_paired_seed else actor_index
            rng = np.random.default_rng(base_seed + stream * 1000003)
            degrader = RadarTrackDegrader(radar_condition.degradation, rng)
            degrader.reset(extract_true_enemy_track(env, agent_id))
            radar_degraders[actor_name] = degrader

    actor_rewards = {"actor_a": 0.0, "actor_b": 0.0}
    advantage_steps = {"actor_a": 0, "actor_b": 0}
    normalized_actions: Dict[str, List[np.ndarray]] = {"actor_a": [], "actor_b": []}
    relative_history: Dict[str, List[float]] = {}
    acmi_path = None
    if SAVE_ACMI and episode in ACMI_EPISODES:
        acmi_path = output_dir / "acmi" / f"episode_{episode:04d}.txt.acmi"
        env._create_records = False
        env.render(mode="txt", filepath=str(acmi_path))

    while True:
        actions = [
            controller_action(
                controller, obs[idx], env, actor_to_agent_id[controller.name],
                radar_degraders.get(controller.name),
            )
            for idx, controller in enumerate(slot_controllers)
        ]
        for actor_name in ("actor_a", "actor_b"):
            normalized_actions[actor_name].append(
                normalized_flight_control_action(actions[actor_to_slot[actor_name]])
            )
        obs, rewards, dones, info = env.step(np.stack(actions, axis=0))

        for controller in slot_controllers:
            slot = actor_to_slot[controller.name]
            actor_rewards[controller.name] += float(rewards[slot, 0])

        actor_a_sim = env.agents[actor_to_agent_id["actor_a"]]
        actor_b_sim = env.agents[actor_to_agent_id["actor_b"]]
        step_relative = relative_state_metrics(actor_a_sim, actor_b_sim)
        append_metric_history(relative_history, step_relative)
        if step_relative["distance_m"] <= ADVANTAGE_DISTANCE_MAX_M:
            if (
                step_relative["actor_a_ao_deg"] <= ADVANTAGE_AO_MAX_DEG
                and step_relative["actor_a_ta_deg"] <= ADVANTAGE_TA_MAX_DEG
            ):
                advantage_steps["actor_a"] += 1
            if (
                step_relative["actor_b_ao_deg"] <= ADVANTAGE_AO_MAX_DEG
                and step_relative["actor_b_ta_deg"] <= ADVANTAGE_TA_MAX_DEG
            ):
                advantage_steps["actor_b"] += 1

        if acmi_path is not None:
            env.render(mode="txt", filepath=str(acmi_path))

        if bool(np.asarray(dones).all()):
            break

    actor_a_agent_id = actor_to_agent_id["actor_a"]
    actor_b_agent_id = actor_to_agent_id["actor_b"]
    actor_a_sim = env.agents[actor_a_agent_id]
    actor_b_sim = env.agents[actor_b_agent_id]

    actor_a_status = status_name(actor_a_sim)
    actor_b_status = status_name(actor_b_sim)
    winner = resolve_winner(
        actor_rewards["actor_a"],
        actor_rewards["actor_b"],
        actor_a_status,
        actor_b_status,
    )
    outcome = classify_outcome(winner, actor_a_status, actor_b_status)
    actor_a_win_score = 1.0 if winner == "actor_a" else 0.5 if winner == "tie" else 0.0
    actor_b_win_score = 1.0 - actor_a_win_score

    actor_a_missiles = missile_stats(env, actor_a_agent_id)
    actor_b_missiles = missile_stats(env, actor_b_agent_id)
    relative_summary = summarize_relative_history(relative_history)
    initial_summary = initial_state_row(env, actor_a_agent_id, actor_b_agent_id)
    total_metric_steps = max(len(relative_history.get("distance_m", [])), 1)
    actor_a_continuity = action_continuity_metrics(normalized_actions["actor_a"], "actor_a")
    actor_b_continuity = action_continuity_metrics(normalized_actions["actor_b"], "actor_b")

    row = {
        "episode": episode,
        "winner": winner,
        "outcome": outcome,
        "strict_winner": STRICT_WINNER,
        "actor_a_win_score": actor_a_win_score,
        "actor_b_win_score": actor_b_win_score,
        "steps": int(env.current_step),
        "duration_sec": float(env.current_step * env.time_interval),
        "actor_a_agent_id": actor_a_agent_id,
        "actor_b_agent_id": actor_b_agent_id,
        "actor_a_reward": actor_rewards["actor_a"],
        "actor_b_reward": actor_rewards["actor_b"],
        "reward_margin": actor_rewards["actor_a"] - actor_rewards["actor_b"],
        "actor_a_advantage_window_occupancy": advantage_steps["actor_a"] / total_metric_steps,
        "actor_b_advantage_window_occupancy": advantage_steps["actor_b"] / total_metric_steps,
        **actor_a_continuity,
        **actor_b_continuity,
        **initial_summary,
        **relative_summary,
        "use_artillery": env.task.use_artillery,
        "actor_a_bloods": float(actor_a_sim.bloods),
        "actor_b_bloods": float(actor_b_sim.bloods),
        "actor_a_status": actor_a_status,
        "actor_b_status": actor_b_status,
        "actor_a_missiles_launched": actor_a_missiles["missiles_launched"],
        "actor_b_missiles_launched": actor_b_missiles["missiles_launched"],
        "actor_a_missile_hits": actor_a_missiles["missile_hits"],
        "actor_b_missile_hits": actor_b_missiles["missile_hits"],
        "actor_a_missiles_remaining": actor_a_missiles["missiles_remaining"],
        "actor_b_missiles_remaining": actor_b_missiles["missiles_remaining"],
        "acmi_path": str(acmi_path) if acmi_path is not None else "",
    }
    if keep:
        row.update(keep_actor=keep.name, pair_seed=pair_seed, pair_id=episode // 2,
                   actor_a_early_stop=int(env.current_step < env.max_steps and not actor_a_sim.is_alive),
                   actor_b_early_stop=int(env.current_step < env.max_steps and not actor_b_sim.is_alive))
    if radar_condition is not None:
        row.update(
            {
                "condition_id": radar_condition.condition_id,
                "radar_level": radar_condition.radar_level,
                "radar_seed": RADAR_SENSOR_SEED,
                "seed": SEED,
            }
        )
        for actor_name in ("actor_a", "actor_b"):
            degrader = radar_degraders.get(actor_name)
            row[f"{actor_name}_radar_dropout_rate"] = (
                degrader.actual_dropout_rate if degrader is not None else 0.0
            )
    print(
        f"[{episode + 1}/{NUM_EPISODES}] winner={winner}({outcome}) "
        f"A_reward={row['actor_a_reward']:.2f} B_reward={row['actor_b_reward']:.2f} "
        f"adv=({row['actor_a_advantage_window_occupancy']:.2f}/{row['actor_b_advantage_window_occupancy']:.2f}) "
        f"TV=({row['actor_a_action_total_variation']:.3f}/{row['actor_b_action_total_variation']:.3f}) "
        f"final_dist={row['final_distance_m'] / 1000.0:.2f}km steps={row['steps']}"
    )
    return row


def save_results(
    rows: List[Dict[str, object]],
    output_dir: Path,
    radar_condition: Optional[ExperimentCondition] = None,
    *,
    controllers: Optional[Dict[str, ActorController]] = None,
) -> Dict[str, object]:
    """保存一组对战的逐局记录、汇总与图表。"""
    save_csv(rows, output_dir / "episodes.csv")
    summary = build_summary(rows, output_dir, radar_condition, controllers=controllers)
    summary["plot_files"] = [str(path) for path in plot_results(rows, output_dir)]
    save_summary(summary, output_dir / "summary.json")
    return summary


def select_radar_conditions() -> List[ExperimentCondition]:
    """返回本次要运行的雷达退化档位列表；未筛选时返回完整 E0–E5。"""
    from experiments.partial_observability_gru_eval import radar_conditions

    all_conditions = list(radar_conditions(quick=False))
    if not RADAR_LEVELS:
        return all_conditions
    by_level = {int(item.radar_level): item for item in all_conditions}
    selected = []
    for level in RADAR_LEVELS:
        if level not in by_level:
            raise ValueError(f"不支持的雷达退化档位: {level}，可选范围: {sorted(by_level)}")
        selected.append(by_level[level])
    return selected


def save_radar_summary_csv(summaries: List[Dict[str, object]], path: Path) -> None:
    """将多档雷达评估的标量汇总指标平铺保存为 summary.csv，便于直接制表。"""
    if not summaries:
        return
    flat_rows: List[Dict[str, object]] = []
    fieldnames: List[str] = []
    skip_keys = {"plot_files", "random_initial_state_config", "radar_parameters"}
    for item in summaries:
        flat: Dict[str, object] = {}
        for key, value in item.items():
            if key in skip_keys or isinstance(value, (list, dict)):
                continue
            flat[key] = value
        radar_params = item.get("radar_parameters")
        if isinstance(radar_params, dict):
            for p_key, p_val in radar_params.items():
                flat[f"radar_param_{p_key}"] = p_val
        for key in flat:
            if key not in fieldnames:
                fieldnames.append(key)
        flat_rows.append(flat)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(flat_rows)


def build_radar_summary(
    summaries: List[Dict[str, object]],
    all_rows: List[Dict[str, object]],
    output_dir: Path,
    *,
    controllers: Optional[Dict[str, ActorController]] = None,
) -> Dict[str, object]:
    """汇总雷达多档评估结果、跨档位图表与 summary.csv 并写盘。"""
    radar_summary_plots = [str(path) for path in plot_radar_summary(summaries, output_dir)]
    actor_meta = _actor_metadata_fields(controllers)
    first_summary = summaries[0] if summaries else {}
    for key in (
        "actor_a_is_hierarchical",
        "actor_a_encoder",
        "actor_a_lowlevel_actor_path",
        "actor_a_lowlevel_encoder",
        "actor_b_is_hierarchical",
        "actor_b_encoder",
        "actor_b_lowlevel_actor_path",
        "actor_b_lowlevel_encoder",
    ):
        if actor_meta.get(key) is None and first_summary.get(key) is not None:
            actor_meta[key] = first_summary[key]
    summary = {
        "experiment_name": EXPERIMENT_NAME,
        "output_dir": str(output_dir),
        "eval_scenario_name": EVAL_SCENARIO_NAME,
        "actor_a_path": str(ACTOR_A_PATH),
        "actor_a_scenario_name": ACTOR_A_SCENARIO_NAME,
        "actor_a_is_hierarchical": actor_meta["actor_a_is_hierarchical"],
        "actor_a_encoder": actor_meta["actor_a_encoder"],
        "actor_a_lowlevel_actor_path": actor_meta["actor_a_lowlevel_actor_path"],
        "actor_a_lowlevel_encoder": actor_meta["actor_a_lowlevel_encoder"],
        "actor_b_path": str(ACTOR_B_PATH),
        "actor_b_scenario_name": ACTOR_B_SCENARIO_NAME,
        "actor_b_is_hierarchical": actor_meta["actor_b_is_hierarchical"],
        "actor_b_encoder": actor_meta["actor_b_encoder"],
        "actor_b_lowlevel_actor_path": actor_meta["actor_b_lowlevel_actor_path"],
        "actor_b_lowlevel_encoder": actor_meta["actor_b_lowlevel_encoder"],
        "strict_winner": first_summary.get("strict_winner", STRICT_WINNER),
        "radar_degradation": True,
        "radar_seed": RADAR_SENSOR_SEED,
        "seed": SEED,
        "num_episodes_per_condition": NUM_EPISODES,
        "num_episodes": len(all_rows),
        "conditions": summaries,
        "radar_summary_plot_files": radar_summary_plots,
        "plot_files": radar_summary_plots + [path for item in summaries for path in item["plot_files"]],
    }
    if summaries and "use_artillery" in summaries[0]:
        summary["use_artillery"] = summaries[0]["use_artillery"]
    summary.update(paired_summary(all_rows, SEED))
    if "keep_fingerprints" in first_summary:
        summary["keep_fingerprints"] = first_summary["keep_fingerprints"]
    save_csv(all_rows, output_dir / "all_episodes.csv")
    save_radar_summary_csv(summaries, output_dir / "summary.csv")
    save_summary(summary, output_dir / "summary.json")
    return summary


def run_radar_evaluation(
    env: SingleCombatEnv,
    actor_a: ActorController,
    actor_b: ActorController,
    output_dir: Path,
    *,
    worker_child: bool = False,
) -> Dict[str, object]:
    """双方同档退化，按参考脚本的 E0–E5 逐档评估并保存。"""
    controllers = {"actor_a": actor_a, "actor_b": actor_b}
    all_rows = []
    summaries = []
    for condition in select_radar_conditions():
        print(f"\n{condition.condition_id} {condition.label}，双方同档，每档 {NUM_EPISODES} 局")
        # 初态与动作采样使用相同种子，传感器另用独立随机流。
        env.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        condition_dir = make_output_dir(output_dir / condition.condition_id)
        rows = [
            run_episode(episode, env, actor_a, actor_b, condition_dir, condition)
            for episode in range(NUM_EPISODES)
        ]
        summaries.append(save_results(rows, condition_dir, condition, controllers=controllers))
        all_rows.extend(rows)

    if worker_child:
        return summaries[0] if len(summaries) == 1 else {"conditions": summaries}
    return build_radar_summary(summaries, all_rows, output_dir, controllers=controllers)


def build_radar_worker_command(
    level: int, output_dir: Path, *, use_artillery: Optional[bool] = None
) -> List[str]:
    """构造单档雷达退化子进程命令，确保每个档位物理进程隔离且种子与串行严格一致。"""
    command = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--experiment-name",
        str(EXPERIMENT_NAME),
        "--eval-scenario-name",
        str(EVAL_SCENARIO_NAME),
        "--actor-a-path",
        str(ACTOR_A_PATH),
        "--actor-a-scenario-name",
        str(ACTOR_A_SCENARIO_NAME),
        "--actor-b-path",
        str(ACTOR_B_PATH),
        "--actor-b-scenario-name",
        str(ACTOR_B_SCENARIO_NAME),
        "--lowlevel-actor-path",
        str(LOWLEVEL_ACTOR_PATH),
        "--actor-a-lowlevel-actor-path",
        str(resolve_actor_lowlevel_path(ACTOR_A_LOWLEVEL_ACTOR_PATH)),
        "--actor-b-lowlevel-actor-path",
        str(resolve_actor_lowlevel_path(ACTOR_B_LOWLEVEL_ACTOR_PATH)),
        "--num-episodes",
        str(NUM_EPISODES),
        "--seed",
        str(SEED),
        "--device",
        str(DEVICE),
        "--deterministic",
        "true" if DETERMINISTIC else "false",
        "--radar-degradation",
        "true",
        "--radar-seed",
        str(RADAR_SENSOR_SEED),
        "--radar-levels",
        str(level),
        "--workers",
        "1",
        "--radar-worker-child",
        "--strict-winner",
        "true" if STRICT_WINNER else "false",
        "--win-reward-margin",
        str(WIN_REWARD_MARGIN),
        "--swap-actor-order",
        "true" if SWAP_ACTOR_ORDER else "false",
        "--random-side-swap",
        "true" if RANDOM_SIDE_SWAP else "false",
        "--initial-state-mode",
        str(INITIAL_STATE_MODE),
        "--random-initial-state-config-json",
        json.dumps(RANDOM_INITIAL_STATE_CONFIG, ensure_ascii=False),
        "--save-acmi",
        "true" if SAVE_ACMI else "false",
        "--acmi-episodes",
        ",".join(str(item) for item in sorted(ACMI_EPISODES)) if ACMI_EPISODES else "none",
        "--output-dir",
        str(output_dir),
        "--save-plots",
        "true" if SAVE_PLOTS else "false",
        "--plot-dpi",
        str(PLOT_DPI),
        "--moving-average-window",
        str(MOVING_AVERAGE_WINDOW),
        "--suppress-policy-debug-print",
        "true" if SUPPRESS_POLICY_DEBUG_PRINT else "false",
    ]
    if CUSTOM_INITIAL_STATES is not None:
        command.extend(
            ["--custom-initial-states-json", json.dumps(CUSTOM_INITIAL_STATES, ensure_ascii=False)]
        )
    if use_artillery is not None:
        command.extend(["--use-artillery", "true" if use_artillery else "false"])
    return command


def run_radar_evaluation_parallel(
    output_dir: Path,
    *,
    use_artillery: Optional[bool] = None,
    controllers: Optional[Dict[str, ActorController]] = None,
) -> Dict[str, object]:
    """使用多个独立子进程按雷达退化档位并行运行，完成后按档位顺序汇总结果。"""
    conditions = select_radar_conditions()
    max_workers = min(int(WORKERS), len(conditions))
    print(
        f"启用多进程按雷达档位并行评估：共 {len(conditions)} 档，并行数 {max_workers}，每档 {NUM_EPISODES} 局",
        flush=True,
    )

    def _run_one(condition: ExperimentCondition) -> Tuple[int, str]:
        cmd = build_radar_worker_command(
            int(condition.radar_level), output_dir, use_artillery=use_artillery
        )
        completed = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"雷达档位 {condition.condition_id} 子进程失败 (exit={completed.returncode}):\n"
                f"STDOUT:\n{completed.stdout[-2000:]}\nSTDERR:\n{completed.stderr[-2000:]}"
            )
        return int(condition.radar_level), condition.condition_id

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_run_one, condition): condition for condition in conditions}
        for future in as_completed(futures):
            level, cid = future.result()
            cond_summary = load_summary(output_dir / cid / "summary.json")
            print(
                f"[完成 {cid}] A胜分={float(cond_summary.get('actor_a_win_score', 0.0)):.3f} "
                f"A胜率={float(cond_summary.get('actor_a_win_rate', 0.0)) * 100:.1f}% "
                f"B胜率={float(cond_summary.get('actor_b_win_rate', 0.0)) * 100:.1f}% "
                f"平局={float(cond_summary.get('tie_rate', 0.0)) * 100:.1f}% "
                f"A均奖={float(cond_summary.get('actor_a_avg_reward', 0.0)):.2f} "
                f"B均奖={float(cond_summary.get('actor_b_avg_reward', 0.0)):.2f}",
                flush=True,
            )

    summaries: List[Dict[str, object]] = []
    all_rows: List[Dict[str, object]] = []
    for condition in conditions:
        condition_dir = output_dir / condition.condition_id
        summaries.append(load_summary(condition_dir / "summary.json"))
        all_rows.extend(load_csv(condition_dir / "episodes.csv"))
    return build_radar_summary(summaries, all_rows, output_dir, controllers=controllers)


def plot_existing_results(result_dir: Path) -> Dict[str, object]:
    """读取已有单组或多档雷达结果，补充生成图表。"""
    episodes_path = result_dir / "episodes.csv"
    summary_path = result_dir / "summary.json"
    summary = load_summary(summary_path)
    if not episodes_path.exists() and summary.get("conditions"):
        summary["conditions"] = [
            plot_existing_results(result_dir / item["condition_id"])
            for item in summary["conditions"]
        ]
        radar_summary_plots = [
            str(path) for path in plot_radar_summary(summary["conditions"], result_dir)
        ]
        summary["radar_summary_plot_files"] = radar_summary_plots
        summary["plot_files"] = radar_summary_plots + [
            path for item in summary["conditions"] for path in item["plot_files"]
        ]
        save_radar_summary_csv(summary["conditions"], result_dir / "summary.csv")
        save_summary(summary, summary_path)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return summary
    if not episodes_path.exists():
        raise FileNotFoundError(f"未找到已有结果文件: {episodes_path}")

    rows = load_csv(episodes_path)
    if not summary and rows and "radar_level" in rows[0]:
        condition_id = rows[0]["condition_id"]
        if result_dir.name == condition_id:
            # 档位编号可能沿用旧参数，优先从本次评估的总汇总恢复。
            parent_summary = load_summary(result_dir.parent / "summary.json")
            summary = next(
                (item for item in parent_summary.get("conditions", []) if item["condition_id"] == condition_id),
                {},
            )
    if not summary:
        summary = build_summary(rows, result_dir)
    plot_files = plot_results(rows, result_dir)
    summary["plot_files"] = [str(path) for path in plot_files]
    save_summary(summary, summary_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main(argv: Optional[List[str]] = None) -> None:
    global RANDOM_INITIAL_STATE_CONFIG
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not args.plot_only_result_dir and not (args.actor_a_path and args.actor_b_path):
        parser.error("对战评估需要指定 --actor-a-path 和 --actor-b-path。")
    if args.radar_seed < 0:
        parser.error("--radar-seed 不能为负数。")
    if args.workers < 1:
        parser.error("--workers 必须为正整数。")
    if not args.plot_only_result_dir:
        for side in ("a", "b"):
            if not keep_targets.is_keep_scenario(getattr(args, f"actor_{side}_scenario_name")):
                continue
            if args.use_artillery is None:
                args.use_artillery = False
    apply_cli_args(args)

    if PLOT_ONLY_RESULT_DIR is not None:
        plot_existing_results(Path(PLOT_ONLY_RESULT_DIR))
        return

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = resolve_device(DEVICE)
    if device.type == "cpu":
        # batch=1 小网络推理在多核 CPU 上默认 OpenMP 多线程反而显著变慢，固定为单线程。
        torch.set_num_threads(1)
    output_dir = make_output_dir()
    print(f"输出目录: {output_dir}")
    print(f"使用设备: {device}")

    env = SingleCombatEnv(EVAL_SCENARIO_NAME)
    env.seed(SEED)
    run_parallel_radar = False
    controllers: Dict[str, ActorController] = {}

    try:
        eval_task = getattr(env.config, "task", "")
        effective_artillery = resolve_effective_use_artillery(
            eval_task,
            args.use_artillery,
            bool(getattr(env.task, "use_artillery", False)),
        )
        env.config.use_artillery = effective_artillery
        env.task.use_artillery = effective_artillery

        actor_a_is_hier = scenario_is_hierarchical(ACTOR_A_SCENARIO_NAME)
        actor_b_is_hier = scenario_is_hierarchical(ACTOR_B_SCENARIO_NAME)
        actor_a_lowlevel_path = resolve_actor_lowlevel_path(ACTOR_A_LOWLEVEL_ACTOR_PATH)
        actor_b_lowlevel_path = resolve_actor_lowlevel_path(ACTOR_B_LOWLEVEL_ACTOR_PATH)
        lowlevel_cache: Dict[Path, PPOActor] = {}

        def get_lowlevel_policy(path: Path) -> PPOActor:
            if path not in lowlevel_cache:
                if path == Path(LOWLEVEL_ACTOR_PATH):
                    lowlevel_cache[path] = load_lowlevel_policy(device)
                else:
                    lowlevel_cache[path] = load_lowlevel_policy(device, actor_path=path)
            return lowlevel_cache[path]

        actor_a_lowlevel_policy = get_lowlevel_policy(actor_a_lowlevel_path) if actor_a_is_hier else None
        actor_b_lowlevel_policy = get_lowlevel_policy(actor_b_lowlevel_path) if actor_b_is_hier else None

        if not args.radar_worker_child:
            for actor_name, scenario_name, is_hier, explicit_override, resolved_path, lowlevel_pol in (
                (
                    "actor_a",
                    ACTOR_A_SCENARIO_NAME,
                    actor_a_is_hier,
                    _ACTOR_A_LOWLEVEL_EXPLICITLY_SET or _LOWLEVEL_PATH_EXPLICITLY_SET,
                    actor_a_lowlevel_path,
                    actor_a_lowlevel_policy,
                ),
                (
                    "actor_b",
                    ACTOR_B_SCENARIO_NAME,
                    actor_b_is_hier,
                    _ACTOR_B_LOWLEVEL_EXPLICITLY_SET or _LOWLEVEL_PATH_EXPLICITLY_SET,
                    actor_b_lowlevel_path,
                    actor_b_lowlevel_policy,
                ),
            ):
                if is_hier and not explicit_override and resolved_path.resolve() == DEFAULT_LOWLEVEL_ACTOR_PATH:
                    lowlevel_enc = getattr(lowlevel_pol, "memory_encoder", "unknown")
                    print(
                        f"[警告] {actor_name} 为分层策略（{scenario_name}），但未显式指定低层控制器路径，"
                        f"当前回退使用默认权重: {resolved_path}（低层编码器={lowlevel_enc}）。"
                        f"若训练时使用了自定义低层飞控，请传入 --{actor_name.replace('_', '-')}-lowlevel-actor-path！"
                    )

        actor_a = load_controller(
            "actor_a",
            Path(ACTOR_A_PATH),
            ACTOR_A_SCENARIO_NAME,
            actor_a_lowlevel_policy,
            device,
        )
        actor_b = load_controller(
            "actor_b",
            Path(ACTOR_B_PATH),
            ACTOR_B_SCENARIO_NAME,
            actor_b_lowlevel_policy,
            device,
        )
        controllers = {"actor_a": actor_a, "actor_b": actor_b}
        validate_setup(env, [actor_a, actor_b])
        RANDOM_INITIAL_STATE_CONFIG = resolve_random_initial_state_config(
            eval_task,
            RANDOM_INITIAL_STATE_CONFIG,
            explicit_distance=_RANDOM_DISTANCE_EXPLICITLY_SET,
        )
        if not args.radar_worker_child:
            meta = _actor_metadata_fields(controllers)
            print(
                f"评估口径: eval={EVAL_SCENARIO_NAME} | 初始距离={RANDOM_INITIAL_STATE_CONFIG.get('distance_m')}m | "
                f"火炮={effective_artillery} | 严格判胜={STRICT_WINNER}"
            )
            for actor_name, scenario_name in (
                ("actor_a", ACTOR_A_SCENARIO_NAME),
                ("actor_b", ACTOR_B_SCENARIO_NAME),
            ):
                enc = meta.get(f"{actor_name}_encoder") or "unknown"
                if meta.get(f"{actor_name}_is_hierarchical"):
                    print(
                        f"  {actor_name}: scenario={scenario_name} | encoder={enc} | "
                        f"lowlevel={meta.get(f'{actor_name}_lowlevel_actor_path')} "
                        f"(encoder={meta.get(f'{actor_name}_lowlevel_encoder')})"
                    )
                else:
                    print(f"  {actor_name}: scenario={scenario_name} | encoder={enc} | 端到端直控")

        if RADAR_DEGRADATION and WORKERS > 1 and not args.radar_worker_child and len(select_radar_conditions()) > 1:
            run_parallel_radar = True
        elif RADAR_DEGRADATION:
            summary = run_radar_evaluation(
                env,
                actor_a,
                actor_b,
                output_dir,
                worker_child=bool(args.radar_worker_child),
            )
        else:
            rows = [
                run_episode(episode, env, actor_a, actor_b, output_dir)
                for episode in range(NUM_EPISODES)
            ]
    finally:
        env.close()

    if run_parallel_radar:
        summary = run_radar_evaluation_parallel(
            output_dir, use_artillery=args.use_artillery, controllers=controllers
        )
    elif not RADAR_DEGRADATION:
        summary = save_results(rows, output_dir, controllers=controllers)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
