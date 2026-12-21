from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from .settings import REPO_ROOT
from .tactical_actions import coerce_action_id


DEFAULT_LEGACY_ALTITUDE_LEVELS = np.array([0.1, 0.0, -0.1], dtype=np.float32)
DEFAULT_LEGACY_HEADING_LEVELS = np.array(
    [-np.pi / 6, -np.pi / 12, 0.0, np.pi / 12, np.pi / 6], dtype=np.float32
)
DEFAULT_LEGACY_VELOCITY_LEVELS = np.array([0.05, 0.0, -0.05], dtype=np.float32)

LEGACY_375_ALTITUDE_LEVELS = np.array([-0.10, 0.0, 0.10], dtype=np.float32)
LEGACY_375_HEADING_LEVELS = np.deg2rad(
    np.array([-45.0, -12.0, -5.0, 0.0, 5.0, 12.0, 45.0], dtype=np.float64)
).astype(np.float32)
LEGACY_375_VELOCITY_LEVELS = np.array([-0.15, -0.05, 0.0, 0.08, 0.15], dtype=np.float32)

CALIBRATED_ALTITUDE_LEVELS = np.array([-1.20, -0.45, -0.15, 0.0, 0.15, 0.40, 0.90], dtype=np.float32)
CALIBRATED_HEADING_LEVELS = np.deg2rad(
    np.array([-45.0, -10.0, -7.0, -4.0, 0.0, 4.0, 7.0, 10.0, 45.0], dtype=np.float64)
).astype(np.float32)
CALIBRATED_VELOCITY_LEVELS = np.array([-0.25, -0.08, 0.0, 0.06, 0.20], dtype=np.float32)


def make_actor_args(*, use_prior: bool = False) -> SimpleNamespace:
    """构造与本项目 PPO 训练脚本默认结构一致的 actor 网络参数。"""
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
        algorithm_name="ppo",
    )


def build_actor_args_from_checkpoint(
    actor_path: Path,
    obs_space: Any,
    act_space: Any,
    *,
    default_use_prior: bool = False,
) -> SimpleNamespace:
    """读取权重同目录 model_config.json，支持 mlp/gru/igru/temporal_attention/gru_attention。"""
    args = make_actor_args(use_prior=default_use_prior)
    config_path = actor_path.with_name("model_config.json")
    if not config_path.is_file():
        return args

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("observation_space") != str(obs_space) or config.get("action_space") != str(act_space):
        raise ValueError(
            f"{config_path} 的观测或动作空间与加载场景不匹配："
            f"ckpt=({config.get('observation_space')}, {config.get('action_space')}), "
            f"target=({obs_space}, {act_space})"
        )

    args.memory_encoder = config["memory_encoder"]
    args.hidden_size = config["hidden_size"]
    args.act_hidden_size = config["act_hidden_size"]
    args.activation_id = config["activation_id"]
    args.use_feature_normalization = config["use_feature_normalization"]
    args.use_prior = config["use_prior"]
    if "keep_interface" in config:
        args.keep_interface = config["keep_interface"]

    if args.memory_encoder in {"mlp", "gru"}:
        args.use_recurrent_policy = args.memory_encoder == "gru"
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


def resolve_torch_device(device_name: str):
    import torch

    if device_name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def resolve_actor_checkpoint_path(actor_path: str | Path) -> Path:
    path = Path(actor_path).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    path = path.resolve()
    if path.is_dir():
        best_candidate = path / "actor_best.pt"
        latest_candidate = path / "actor_latest.pt"
        if latest_candidate.exists():
            return latest_candidate
        if best_candidate.exists():
            return best_candidate
        return latest_candidate
    return path


@dataclass(frozen=True)
class SubgoalOutput:
    """统一三维物理子目标总线输出（含带弹场景的自主开火意向）。"""

    delta_control: np.ndarray
    shoot_intent: int = 0
    raw_action: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.int64))
    policy_mode: str = "subgoal"
    action_id: int | None = None


def _infer_policy_space_from_state_dict(
    state_dict: dict[str, Any],
    obs_dim: int,
    *,
    is_shoot: bool,
    task_grid: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
):
    from gymnasium import spaces

    obs_space = spaces.Box(low=-10.0, high=10.0, shape=(obs_dim,))

    # 1. 端到端直接飞控策略（[41, 41, 41, 30]，需优先于 3 头子目标分支判断）
    if all(f"act.action_outs.{idx}.logits_net.weight" in state_dict for idx in range(4)):
        dims4 = tuple(int(state_dict[f"act.action_outs.{idx}.logits_net.weight"].shape[0]) for idx in range(4))
        if dims4 == (41, 41, 41, 30):
            has_shoot_head = any(key.startswith("act.action_outs.4.") for key in state_dict)
            sub_space = spaces.MultiDiscrete([41, 41, 41, 30])
            act_space = spaces.Tuple([sub_space, spaces.Discrete(2)]) if has_shoot_head else sub_space
            return obs_space, act_space, "direct", has_shoot_head, None

    # 2. 多离散子目标策略（无武器 MultiDiscrete 或 带弹 Tuple([MultiDiscrete, Discrete(2)])）
    if all(f"act.action_outs.{idx}.logits_net.weight" in state_dict for idx in range(3)):
        dims = tuple(int(state_dict[f"act.action_outs.{idx}.logits_net.weight"].shape[0]) for idx in range(3))
        has_shoot_head = any(key.startswith("act.action_outs.3.") for key in state_dict)
        sub_space = spaces.MultiDiscrete(list(dims))
        act_space = spaces.Tuple([sub_space, spaces.Discrete(2)]) if (has_shoot_head or is_shoot) else sub_space

        if task_grid is not None and tuple(len(arr) for arr in task_grid) == dims:
            grid = tuple(np.asarray(arr, dtype=np.float32) for arr in task_grid)
        elif dims == (7, 9, 5):
            grid = (CALIBRATED_ALTITUDE_LEVELS.copy(), CALIBRATED_HEADING_LEVELS.copy(), CALIBRATED_VELOCITY_LEVELS.copy())
        elif dims == (3, 7, 5):
            grid = (LEGACY_375_ALTITUDE_LEVELS.copy(), LEGACY_375_HEADING_LEVELS.copy(), LEGACY_375_VELOCITY_LEVELS.copy())
        elif dims == (3, 5, 3):
            grid = (DEFAULT_LEGACY_ALTITUDE_LEVELS.copy(), DEFAULT_LEGACY_HEADING_LEVELS.copy(), DEFAULT_LEGACY_VELOCITY_LEVELS.copy())
        else:
            raise ValueError(f"无法为子目标维度 {dims} 自动匹配物理刻度网格，请提供对应的任务配置。")
        return obs_space, act_space, "subgoal", bool(has_shoot_head or is_shoot), grid

    # 3. 旧版离散战术原语策略（Discrete(12) 或 Tuple([Discrete(12), Discrete(2)])）
    if "act.action_out.logits_net.weight" in state_dict:
        n_actions = int(state_dict["act.action_out.logits_net.weight"].shape[0])
        if n_actions != 12:
            raise ValueError(f"仅支持 Discrete(12) 战术策略或三维子目标策略，当前动作数={n_actions}")
        return obs_space, spaces.Discrete(12), "tactical", False, None

    if "act.action_outs.0.logits_net.weight" in state_dict and any(
        key.startswith("act.action_outs.1.") for key in state_dict
    ):
        n_actions = int(state_dict["act.action_outs.0.logits_net.weight"].shape[0])
        if n_actions == 12:
            return (
                obs_space,
                spaces.Tuple([spaces.Discrete(12), spaces.Discrete(2)]),
                "tactical",
                True,
                None,
            )

    raise ValueError("无法从权重 state_dict 识别支持的策略动作空间结构。")


@dataclass
class HierarchicalSubgoalPolicy:
    """兼容第四章 KEEP 和历史分层权重，KEEP 仅在原配无武器仿真中加载。"""

    actor_path: Path
    actor: Any
    device: Any
    policy_mode: str  # "keep" | "subgoal" | "tactical" | "direct"
    is_shoot: bool
    norm_delta_altitude: np.ndarray = field(default_factory=lambda: CALIBRATED_ALTITUDE_LEVELS.copy())
    norm_delta_heading: np.ndarray = field(default_factory=lambda: CALIBRATED_HEADING_LEVELS.copy())
    norm_delta_velocity: np.ndarray = field(default_factory=lambda: CALIBRATED_VELOCITY_LEVELS.copy())
    missile_aware: bool = False
    deterministic: bool = True

    def reset(self) -> None:
        """按编码器实际 state_shape 清空循环/注意力隐状态。"""
        state_shape = getattr(self.actor, "state_shape", (1, 128))
        self.rnn_states = np.zeros((1, *state_shape), dtype=np.float32)
        self.masks = np.ones((1, 1), dtype=np.float32)
        self._step_count = 0

    @property
    def state_shape(self) -> tuple[int, ...]:
        return tuple(getattr(self.actor, "state_shape", (1, 128)))

    @classmethod
    def load(
        cls,
        actor_path: str | Path,
        *,
        obs_dim: int | None = None,
        env: Any | None = None,
        is_shoot: bool | None = None,
        device_name: str = "auto",
        deterministic: bool = True,
    ) -> "HierarchicalSubgoalPolicy":
        import torch
        from algorithms.ppo.ppo_actor import PPOActor

        path = resolve_actor_checkpoint_path(actor_path)
        if not path.exists():
            raise FileNotFoundError(f"actor 文件不存在: {path}")

        device = resolve_torch_device(device_name)
        state_dict = torch.load(str(path), map_location=device, weights_only=True)

        if obs_dim is None:
            if env is not None and getattr(env, "observation_space", None) is not None:
                obs_dim = int(env.observation_space.shape[0])
            else:
                # 若未传入环境，尝试从 model_config.json 读取观测维度，默认 15。
                cfg_path = path.with_name("model_config.json")
                if cfg_path.is_file():
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    obs_text = str(cfg.get("observation_space", ""))
                    obs_dim = 22 if "(22,)" in obs_text else 21 if "(21,)" in obs_text else 15
                else:
                    obs_dim = 15

        from envs.JSBSim.tasks.keep_targets import VERSION

        task = getattr(env, "task", None)
        interface = getattr(task, "interface", None)
        if interface and interface.get("version") == VERSION:
            config = json.loads(path.with_name("model_config.json").read_text(encoding="utf-8"))
            if config.get("keep_interface") != interface or is_shoot:
                raise ValueError("KEEP 接口、刻度、观测顺序或低层权重指纹不匹配")
            obs_space, act_space = env.observation_space, env.action_space
            policy_mode, has_shoot, grid = "keep", False, None
        else:
            task_grid = None
            if all(hasattr(task, attr) for attr in ("norm_delta_altitude", "norm_delta_heading", "norm_delta_velocity")):
                task_grid = (task.norm_delta_altitude, task.norm_delta_heading, task.norm_delta_velocity)
            obs_space, act_space, policy_mode, has_shoot, grid = _infer_policy_space_from_state_dict(
                state_dict, obs_dim, is_shoot=bool(is_shoot) if is_shoot is not None else obs_dim == 21,
                task_grid=task_grid,
            )
        actor_args = build_actor_args_from_checkpoint(
            path,
            obs_space,
            act_space,
            default_use_prior=has_shoot,
        )
        actor = PPOActor(actor_args, obs_space, act_space, device=device)
        actor.load_state_dict(state_dict)
        actor.eval()
        actor.requires_grad_(False)

        alt_grid, hdg_grid, vel_grid = (
            grid
            if grid is not None
            else (
                CALIBRATED_ALTITUDE_LEVELS.copy(),
                CALIBRATED_HEADING_LEVELS.copy(),
                CALIBRATED_VELOCITY_LEVELS.copy(),
            )
        )
        policy = cls(
            actor_path=path,
            actor=actor,
            device=device,
            policy_mode=policy_mode,
            is_shoot=has_shoot,
            norm_delta_altitude=alt_grid,
            norm_delta_heading=hdg_grid,
            norm_delta_velocity=vel_grid,
            missile_aware=(obs_dim == 21 and policy_mode != "keep"),
            deterministic=deterministic,
        )
        policy.reset()
        return policy

    def decode_subgoal(self, raw_action: np.ndarray) -> np.ndarray:
        idx = np.asarray(raw_action, dtype=np.int64).reshape(-1)
        return np.array(
            [
                self.norm_delta_altitude[idx[0]],
                self.norm_delta_heading[idx[1]],
                self.norm_delta_velocity[idx[2]],
            ],
            dtype=np.float32,
        )

    def step_hidden_and_predict(
        self,
        obs: np.ndarray,
        *,
        env: Any | None = None,
        agent_id: str | None = None,
        manual: bool = False,
    ) -> SubgoalOutput:
        """执行一次无梯度前向推理并推进循环隐状态（用于自主执行及人工接管期间的隐状态保活）。"""
        import torch
        from envs.JSBSim.tasks.singlecombat_task import TacticalActionTranslator
        from envs.JSBSim.tasks.singlecombat_with_missle_task import TacticalMissileAwareMixin

        obs_batch = np.expand_dims(np.asarray(obs, dtype=np.float32), axis=0)
        with torch.no_grad():
            action, _, rnn_states = self.actor(
                obs_batch,
                self.rnn_states,
                self.masks,
                deterministic=self.deterministic,
            )
        raw_action = np.asarray(action.detach().cpu().numpy()).reshape(-1)
        self.rnn_states = rnn_states.detach().cpu().numpy()
        self._step_count += 1

        if self.policy_mode == "keep":
            from envs.JSBSim.tasks.keep_targets import measurements

            target, sim = env.task.targets[agent_id], env.agents[agent_id]
            # 接管时只更新神经网络记忆，未采用的自主动作不能覆盖人工目标。
            delta = target.error(measurements(sim)) if manual else target.update(raw_action, sim)
            return SubgoalOutput(delta_control=delta, raw_action=raw_action, policy_mode="keep")

        shoot_intent = int(raw_action[-1]) if self.is_shoot else 0

        if self.policy_mode == "subgoal":
            delta_control = self.decode_subgoal(raw_action[:3])
            return SubgoalOutput(
                delta_control=delta_control,
                shoot_intent=shoot_intent,
                raw_action=raw_action,
                policy_mode="subgoal",
                action_id=None,
            )

        if self.policy_mode == "tactical":
            action_id = coerce_action_id(raw_action[0])
            if action_id is None:
                raise ValueError(f"actor 输出非法 tactical action id: {raw_action[0]}")
            if env is not None and agent_id is not None:
                grounder = TacticalMissileAwareMixin() if self.missile_aware else TacticalActionTranslator()
                delta_control = grounder._tactical_action_to_delta_control(
                    env, agent_id, action_id, apply_safety=False
                )
            else:
                delta_control = np.zeros(3, dtype=np.float32)
            return SubgoalOutput(
                delta_control=delta_control,
                shoot_intent=shoot_intent,
                raw_action=raw_action,
                policy_mode="tactical",
                action_id=action_id,
            )

        # direct 策略不经过子目标总线，仅原样透传 raw_action。
        return SubgoalOutput(
            delta_control=np.zeros(3, dtype=np.float32),
            shoot_intent=shoot_intent,
            raw_action=raw_action,
            policy_mode="direct",
            action_id=None,
        )


class LowLevelControllerAdapter:
    """第三章冻结底层飞控适配器：接收统一三维子目标总线 g_safe 与 9 维干净本机状态，输出 4 维离散舵面与油门。"""

    def __init__(self, lowlevel_actor_path: str | Path | None = None, *, device_name: str = "cpu") -> None:
        from envs.JSBSim.tasks.singlecombat_task import load_lowlevel_policy

        self.device = resolve_torch_device(device_name)
        self.policy = load_lowlevel_policy(lowlevel_actor_path, device=self.device)
        self.reset()

    def reset(self) -> None:
        self.rnn_states = np.zeros((1, *self.policy.state_shape), dtype=np.float32)
        self.masks = np.ones((1, 1), dtype=np.float32)

    def act(self, delta_control: np.ndarray, clean_ownship_obs: np.ndarray) -> np.ndarray:
        import torch

        input_obs = np.zeros(12, dtype=np.float32)
        input_obs[0:3] = np.asarray(delta_control, dtype=np.float32).reshape(3)
        input_obs[3:12] = np.asarray(clean_ownship_obs, dtype=np.float32).reshape(-1)[:9]
        with torch.no_grad():
            action, _, rnn_states = self.policy(
                np.expand_dims(input_obs, axis=0),
                self.rnn_states,
                self.masks,
                deterministic=True,
            )
        self.rnn_states = rnn_states.detach().cpu().numpy()
        return np.asarray(action.detach().cpu().numpy()).reshape(-1).astype(np.int64)


def _ensure_tactical_space(env: Any) -> None:
    action_space = getattr(env, "action_space", None)
    if action_space is None or action_space.__class__.__name__ != "Discrete" or int(action_space.n) != 12:
        raise ValueError("TacticalActorPolicy 只支持 Discrete(12) 的 TacticalHierarchySelfplay 场景。")


@dataclass
class TacticalActorPolicy:
    """兼容旧版 Discrete(12) 战术原语策略的轻量封装（同步支持 model_config.json 与动态 state_shape）。"""

    actor_path: Path
    actor: Any
    device: Any

    def reset(self) -> None:
        state_shape = getattr(self.actor, "state_shape", (1, 128))
        self.rnn_states = np.zeros((1, *state_shape), dtype=np.float32)
        self.masks = np.ones((1, 1), dtype=np.float32)

    @classmethod
    def load(cls, actor_path: str | Path, env: Any, *, device_name: str = "auto") -> "TacticalActorPolicy":
        import torch
        from algorithms.ppo.ppo_actor import PPOActor

        _ensure_tactical_space(env)
        path = resolve_actor_checkpoint_path(actor_path)
        if not path.exists():
            raise FileNotFoundError(f"actor 文件不存在: {path}")

        device = resolve_torch_device(device_name)
        actor_args = build_actor_args_from_checkpoint(path, env.observation_space, env.action_space)
        actor = PPOActor(actor_args, env.observation_space, env.action_space, device=device)
        state_dict = torch.load(str(path), map_location=device, weights_only=True)
        actor.load_state_dict(state_dict)
        actor.eval()

        policy = cls(path, actor, device)
        policy.reset()
        return policy

    def act(self, obs: np.ndarray) -> int:
        import torch

        obs_batch = np.expand_dims(np.asarray(obs, dtype=np.float32), axis=0)
        with torch.no_grad():
            action, _, rnn_states = self.actor(
                obs_batch,
                self.rnn_states,
                self.masks,
                deterministic=True,
            )
        raw_action = np.asarray(action.detach().cpu().numpy()).reshape(-1)[0]
        self.rnn_states = rnn_states.detach().cpu().numpy()
        action_id = coerce_action_id(raw_action)
        if action_id is None:
            raise ValueError(f"actor 输出非法 tactical action id: {raw_action}")
        return action_id
