"""统一 JSBSim 自然语言人机协同闭环仿真引擎。

同时支撑：
1. DogFight 2 3D 仿真平台实时中文交互模式（dogfight2/nl_live.py）；
2. 第五章实验二离线闭环评测与消融脚本（experiments/chapter5_closedloop_eval.py）。

核心特性：
- 自主策略适配器 AutopilotAdapter：主路径支持第四章 KEEP / KeepHold 分层模型，
  并兼容无武器 1v1 端到端（Selfplay）及传统/战术分层模型；
- 目标机 A 统一驱动 OpponentDriver：支持 PID 固定航线领机（level/gentle/route）、
  规则基线对手（pursue/maneuver/straight）与已训练 RL 模型对手；
- 控制权仲裁与防护：复用 FlightTasks、隐状态同步保活（Warm Hidden State）与
  航电柔性包线安全护栏（apply_avionics_safety_guardrail），并支持消融开关。
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dogfight2.dogfight_client import dogfight_quaternion
from dogfight2.follow_simulation import (
    DECISION_STEPS,
    DEFAULT_LOWLEVEL_MODEL,
    LEADER_ALTITUDE_FT,
    LEADER_SPEED_MPS,
    ORIGIN,
    PHYSICS_HZ,
    ROUTE,
    _normalize_discrete_controls,
    model_scenario,
)
from dogfight2.leader_pid import LEADER_ACTION_VARS, LeaderPIDController, route_reference
from envs.JSBSim.core.catalog import Catalog as c
from envs.JSBSim.envs import SingleCombatEnv
from envs.JSBSim.tasks import keep_targets
from envs.JSBSim.tasks.singlecombat_task import (
    ManeuverAgent,
    PursueAgent,
    SingleCombatTask,
    StraightFlyAgent,
)
from envs.JSBSim.utils.utils import NEU2LLA, get_AO_TA_R, in_range_deg

from .flight_control import FOLLOW_GAP, FlightTasks, _describe_step, format_status
from .flight_plan import RESUME, check_targets, parse_command
from .llm import SiliconFlowClient
from .settings import AgentSettings, REPO_ROOT
from .tactical_policy import HierarchicalSubgoalPolicy, LowLevelControllerAdapter
from .tactical_safety import apply_avionics_safety_guardrail, avionics_state_from_env


LEVEL_ROUTE = ((0, 0.0, LEADER_ALTITUDE_FT * 0.3048),)
GENTLE_ROUTE = LEVEL_ROUTE + (
    (15, 0.0, 6096.0),
    (50, 15.0, 6400.0),
    (85, 0.0, 6096.0),
    (120, 0.0, 6096.0),
)
PID_ROUTES: dict[str, tuple[tuple[float, float, float], ...]] = {
    "pid_level": LEVEL_ROUTE,
    "pid_gentle": GENTLE_ROUTE,
    "pid_route": ROUTE,
}
OPPONENT_MODES = ("pid_level", "pid_gentle", "pid_route", "baseline", "rl")

# 缓存按权重指纹匹配到的低层控制器路径，避免反复扫描磁盘。
_LOWLEVEL_FP_CACHE: dict[str, Path] = {}


def _resolve_repo_path(path: str | Path | None) -> Path | None:
    if path is None:
        return None
    text = str(path).strip().strip('"').strip("'")
    if not text:
        return None
    p = Path(text).expanduser()
    if not p.is_absolute():
        candidate = REPO_ROOT / p
        p = candidate if candidate.exists() else p
    return p.resolve()


def resolve_lowlevel_for_model(
    actor_path: Path,
    scenario: str,
    explicit_lowlevel: Path | None = None,
) -> Path | None:
    """为本机策略解析配套第三章低层飞控权重；KEEP 场景按指纹自动匹配或校验。"""
    resolved_explicit = _resolve_repo_path(explicit_lowlevel)
    if resolved_explicit is not None:
        return resolved_explicit

    env_low = _resolve_repo_path(os.getenv("ASTRA_LOWLEVEL_ACTOR_PATH"))
    if keep_targets.is_keep_scenario(scenario):
        cfg_path = actor_path.with_name("model_config.json")
        expected_fp = None
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            expected_fp = (cfg.get("keep_interface") or {}).get("lowlevel_sha256")
        if env_low is not None and env_low.is_file():
            if not expected_fp:
                return env_low
            try:
                if keep_targets.fingerprint(torch.load(env_low, map_location="cpu", weights_only=True)) == expected_fp:
                    return env_low
            except Exception:
                pass
        if expected_fp:
            if expected_fp in _LOWLEVEL_FP_CACHE and _LOWLEVEL_FP_CACHE[expected_fp].is_file():
                return _LOWLEVEL_FP_CACHE[expected_fp]
            search_root = REPO_ROOT / "scripts" / "results" / "SingleControl"
            if search_root.is_dir():
                for candidate in sorted(search_root.rglob("actor_*.pt")):
                    try:
                        fp = keep_targets.fingerprint(
                            torch.load(candidate, map_location="cpu", weights_only=True)
                        )
                    except Exception:
                        continue
                    _LOWLEVEL_FP_CACHE[fp] = candidate.resolve()
                    if fp == expected_fp:
                        return candidate.resolve()
            raise ValueError(
                f"未找到与 KEEP 模型低层指纹 ({expected_fp[:12]}...) 匹配的飞控权重，请显式指定 --lowlevel-actor-path"
            )
        raise ValueError("KEEP 模型需要配套低层飞控权重，请显式指定 --lowlevel-actor-path 或配置 ASTRA_LOWLEVEL_ACTOR_PATH")

    # 非 KEEP 无武器模型：人工接管阶段统一使用第三章底层飞控执行三轴目标。
    if env_low is not None and env_low.is_file():
        return env_low
    return DEFAULT_LOWLEVEL_MODEL


def _read_raw15_obs(env: SingleCombatEnv, agent_id: str) -> np.ndarray:
    """始终返回标准 15 维无武器空战相对观测，屏蔽底层环境是否为 KEEP 扩展观测。"""
    return np.asarray(SingleCombatTask.get_obs(env.task, env, agent_id), dtype=np.float32)


def _initial_follow_state(lon: float, lat: float, speed_mps: float) -> dict[str, float]:
    return {
        "ic_long_gc_deg": lon,
        "ic_lat_geod_deg": lat,
        "ic_h_sl_ft": LEADER_ALTITUDE_FT,
        "ic_psi_true_deg": 0.0,
        "ic_u_fps": speed_mps / 0.3048,
    }


@dataclass(frozen=True)
class NLSimConfig:
    """统一 JSBSim 自然语言人机协同闭环仿真配置。"""

    actor_path: Path
    lowlevel_actor_path: Path | None = None
    opponent_mode: str = "pid_level"  # pid_level | pid_gentle | pid_route | baseline | rl
    opponent_model_path: Path | None = None
    opponent_lowlevel_path: Path | None = None
    baseline_type: str = "pursue"
    initial_mode: str = "auto"  # auto | follow | combat
    follow_gap_m: float = FOLLOW_GAP
    follow_right_m: float = 50.0
    seed: int = 1
    duration_sec: float = 240.0
    use_llm: bool = True
    warm_hidden_state: bool = True
    enable_guardrail: bool = True


class AutopilotAdapter:
    """统一自主策略适配器：兼容 KEEP / KeepHold、传统分层、战术分层与端到端直接飞控。"""

    def __init__(
        self,
        actor_path: Path,
        scenario: str,
        env: SingleCombatEnv,
        lowlevel_actor_path: Path | None,
        *,
        warm_hidden_state: bool = True,
        enable_guardrail: bool = True,
    ) -> None:
        self.path = actor_path
        self.scenario = scenario
        self.warm_hidden_state = bool(warm_hidden_state)
        self.enable_guardrail = bool(enable_guardrail)
        self.policy = HierarchicalSubgoalPolicy.load(actor_path, env=env, device_name="cpu")
        self.policy_mode = self.policy.policy_mode
        if self.policy.is_shoot:
            raise ValueError("自然语言飞行干预闭环当前仅支持无武器模型")

        # 端到端模型在人工接管期使用第三章底层飞控执行三轴目标。
        self.manual_lowlevel: LowLevelControllerAdapter | None = None
        if self.policy_mode == "direct":
            self.manual_lowlevel = LowLevelControllerAdapter(lowlevel_actor_path, device_name="cpu")

        self.tasks = FlightTasks()
        self.pending_cmd: Any = None
        self.manual_target: keep_targets.TargetState | None = None
        self._was_manual = False
        self.last_record: dict[str, Any] = {}

    def reset_for_env(self, env: SingleCombatEnv, own_id: str) -> None:
        self.policy.reset()
        if self.manual_lowlevel is not None:
            self.manual_lowlevel.reset()
        self.tasks = FlightTasks()
        self.pending_cmd = None
        self._was_manual = False
        if self.policy_mode == "keep":
            self.manual_target = env.task.targets[own_id]
        else:
            self.manual_target = keep_targets.TargetState(None, env.agents[own_id])

    def _target_state(self, env: SingleCombatEnv, own_id: str) -> keep_targets.TargetState:
        if self.policy_mode == "keep":
            return env.task.targets[own_id]
        if self.manual_target is None:
            self.manual_target = keep_targets.TargetState(None, env.agents[own_id])
        return self.manual_target

    def step_controls(
        self,
        env: SingleCombatEnv,
        own_id: str,
        opponent,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        task = env.task
        own = env.agents[own_id]
        target = self._target_state(env, own_id)

        incoming = self.pending_cmd
        self.pending_cmd = None
        if incoming is not None and not self._was_manual and self.policy_mode != "keep":
            # 非 KEEP 模型切入人工接管前，以当前三轴姿态同步目标基准。
            target.target[:] = keep_targets.measurements(own)
            target.written[:] = float(own.get_sim_time())

        event = self.tasks.update(own, opponent, target, incoming)
        manual = bool(self.tasks.steps)
        waiting = self.tasks.wait_since is not None

        # 交还自主时：若关闭隐状态保活（消融 A），重置循环记忆以对比冷启动抖动。
        if self._was_manual and not manual and not self.warm_hidden_state:
            self.policy.reset()
        if not self._was_manual and manual and self.manual_lowlevel is not None:
            self.manual_lowlevel.reset()

        obs = task.get_obs(env, own_id)
        raw15 = _read_raw15_obs(env, own_id)

        # 1. 自主策略推理与隐状态推进
        if manual and not self.warm_hidden_state:
            # 消融模式：人工期不推进 RL 隐状态
            high_raw = np.zeros(3 if self.policy_mode != "direct" else 4, dtype=np.int64)
            rl_delta = target.error(keep_targets.measurements(own))
        else:
            high = self.policy.step_hidden_and_predict(obs, env=env, agent_id=own_id, manual=manual)
            high_raw = high.raw_action
            rl_delta = high.delta_control

        hidden_norm = float(np.linalg.norm(self.policy.rnn_states))
        guardrail_reasons: tuple[str, ...] = ()
        guardrail_triggered = False

        # 2. 模式仲裁与航电安全护栏
        if self.policy_mode == "direct" and not manual:
            controls = _normalize_discrete_controls(high_raw)
            applied_delta = np.zeros(3, dtype=np.float32)
            # 非 KEEP 自主模式同步当前实测三轴，便于遥测显示平滑。
            target.target[:] = keep_targets.measurements(own)
            target.written[:] = float(own.get_sim_time())
        else:
            if manual:
                desired_delta = target.error(keep_targets.measurements(own))
            else:
                desired_delta = rl_delta
                if self.policy_mode != "keep":
                    # 分层自主期将相对子目标映射为等效瞬时目标，便于遥测对比。
                    cur = keep_targets.measurements(own)
                    target.target[:] = np.array([
                        cur[0] + float(desired_delta[0]) * 1000.0,
                        (cur[1] + float(np.rad2deg(desired_delta[1]))) % 360.0,
                        cur[2] + float(desired_delta[2]) * 340.0,
                    ], dtype=float)
                    target.written[:] = float(own.get_sim_time())

            if self.enable_guardrail:
                safety = apply_avionics_safety_guardrail(
                    desired_delta,
                    0,
                    avionics_state_from_env(env, own_id),
                    enable_flight_guard=True,
                    enable_weapon_guard=False,
                )
                applied_delta = np.asarray(safety.delta_control, dtype=np.float32)
                guardrail_reasons = tuple(safety.flight_reasons)
                guardrail_triggered = bool(safety.flight_overridden)
            else:
                applied_delta = np.asarray(desired_delta, dtype=np.float32)

            if self.policy_mode == "direct":
                assert self.manual_lowlevel is not None
                discrete_ctrl = self.manual_lowlevel.act(applied_delta, raw15[:9])
                controls = _normalize_discrete_controls(discrete_ctrl)
            else:
                controls = task._run_lowlevel_policy(env, own_id, applied_delta)

        self._was_manual = manual
        mode_name = "waiting" if (manual and waiting) else ("manual" if manual else "autonomous")
        state_vec = keep_targets.measurements(own)
        target_vec = target.target.copy()
        err_vec = target_vec - state_vec
        err_vec[1] = in_range_deg(err_vec[1])

        record = {
            "time": round(float(own.get_sim_time()), 3),
            "mode": mode_name,
            "source": "manual" if manual else "autonomous",
            "policy_mode": self.policy_mode,
            "waiting": waiting,
            "step": self.tasks.steps[0] if manual else None,
            "queue": [_describe_step(s) for s in self.tasks.steps],
            "event": event,
            "state": state_vec.tolist(),
            "target": target_vec.tolist(),
            "error": err_vec.tolist(),
            "actor": np.asarray(high_raw).tolist(),
            "delta_control": np.asarray(applied_delta, dtype=float).tolist(),
            "guardrail_triggered": guardrail_triggered,
            "corrections": list(guardrail_reasons),
            "hidden_norm": round(hidden_norm, 4),
            "controls": np.asarray(controls, dtype=float).tolist(),
        }
        self.last_record = record
        return np.asarray(controls, dtype=np.float64), record


class OpponentDriver:
    """目标机 A（蓝机）统一驱动基类。"""

    is_substep_driven: bool = False
    label: str = "opponent"

    def reset(self, env: SingleCombatEnv, opp_id: str) -> None:
        pass

    def decision_controls(self, env: SingleCombatEnv, opp_id: str) -> np.ndarray | None:
        return None

    def substep_controls(self, env: SingleCombatEnv, opp_id: str, sim_time_sec: float) -> np.ndarray | None:
        return None


class PidRouteOpponent(OpponentDriver):
    """60 Hz 连续级联 PID 固定航线领机。"""

    is_substep_driven = True

    def __init__(self, route_key: str = "pid_level") -> None:
        if route_key not in PID_ROUTES:
            raise ValueError(f"不支持的 PID 航线类型：{route_key}")
        self.route_key = route_key
        self.route = PID_ROUTES[route_key]
        self.label = route_key
        self.controller = LeaderPIDController(dt=1.0 / PHYSICS_HZ)

    def reset(self, env: SingleCombatEnv, opp_id: str) -> None:
        self.controller = LeaderPIDController(dt=1.0 / PHYSICS_HZ)

    def substep_controls(self, env: SingleCombatEnv, opp_id: str, sim_time_sec: float) -> np.ndarray:
        target_heading, target_altitude_m, ff_heading_rate, ff_climb_rate = route_reference(
            sim_time_sec, self.route
        )
        return self.controller.compute(
            env.agents[opp_id],
            target_heading,
            target_altitude_m,
            LEADER_SPEED_MPS,
            ff_heading_rate_dps=ff_heading_rate,
            ff_climb_rate_mps=ff_climb_rate,
        )


class BaselineOpponent(OpponentDriver):
    """JSBSim 内置规则基线对手（pursue / maneuver / straight）。"""

    def __init__(self, baseline_type: str = "pursue") -> None:
        self.baseline_type = baseline_type
        self.label = f"baseline:{baseline_type}"
        self.agent = self._build_agent(baseline_type)

    @staticmethod
    def _build_agent(baseline_type: str):
        if baseline_type == "pursue":
            return PursueAgent()
        if baseline_type == "maneuver":
            return ManeuverAgent(maneuver="n")
        if baseline_type == "straight":
            return StraightFlyAgent()
        raise ValueError(f"不支持的规则基线对手类型：{baseline_type}")

    def reset(self, env: SingleCombatEnv, opp_id: str) -> None:
        self.agent.reset()

    def decision_controls(self, env: SingleCombatEnv, opp_id: str) -> np.ndarray:
        return np.asarray(self.agent.get_action(env.agents[opp_id]), dtype=np.float64)


class RLOpponent(OpponentDriver):
    """使用任意已训练无武器 1v1 RL 模型驱动目标机 A（支持端到端/分层/KEEP）。"""

    def __init__(self, model_path: Path, lowlevel_actor_path: Path | None = None) -> None:
        self.model_path = model_path.resolve()
        self.scenario = model_scenario(self.model_path)
        self.label = f"rl:{self.model_path.name}"
        self.lowlevel_path = (
            resolve_lowlevel_for_model(self.model_path, self.scenario, lowlevel_actor_path)
            if self.scenario != "1v1/NoWeapon/Selfplay"
            else None
        )
        self.policy: HierarchicalSubgoalPolicy | None = None
        self.lowlevel: LowLevelControllerAdapter | None = None
        self.keep_target: keep_targets.TargetState | None = None
        self.keep_levels: tuple[np.ndarray, ...] | None = None
        self.keep_hold_s: float = 0.0

    def reset(self, env: SingleCombatEnv, opp_id: str) -> None:
        if keep_targets.is_keep_scenario(self.scenario):
            # 蓝机独立维护 KEEP 目标状态，兼容主环境非 KEEP 或不同 KEEP 版本。
            cfg = json.loads(self.model_path.with_name("model_config.json").read_text(encoding="utf-8"))
            interface = cfg["keep_interface"]
            self.keep_levels = tuple(np.asarray(arr, dtype=float) for arr in interface["grid"])
            self.keep_hold_s = float(interface.get("altitude_hold_seconds", 0.0))
            self.keep_target = keep_targets.TargetState(
                self.keep_levels, env.agents[opp_id], altitude_hold_s=self.keep_hold_s
            )
            # 通过轻量临时 env 代理加载 KEEP actor，避免与主环境 task 接口耦合。
            from gymnasium import spaces
            from algorithms.ppo.ppo_actor import PPOActor
            from .tactical_policy import build_actor_args_from_checkpoint

            obs_dim = 22 if self.keep_hold_s > 0.0 else 21
            obs_space = spaces.Box(-10.0, 10.0, shape=(obs_dim,))
            act_space = spaces.MultiDiscrete(np.add(keep_targets.KEEP, 1))
            actor_args = build_actor_args_from_checkpoint(self.model_path, obs_space, act_space)
            actor = PPOActor(actor_args, obs_space, act_space, device=torch.device("cpu"))
            actor.load_state_dict(torch.load(str(self.model_path), map_location="cpu", weights_only=True))
            actor.eval()
            actor.requires_grad_(False)
            self.policy = HierarchicalSubgoalPolicy(
                actor_path=self.model_path,
                actor=actor,
                device=torch.device("cpu"),
                policy_mode="keep",
                is_shoot=False,
                deterministic=True,
            )
            self.policy.reset()
            self.lowlevel = LowLevelControllerAdapter(self.lowlevel_path, device_name="cpu")
        else:
            self.policy = HierarchicalSubgoalPolicy.load(
                self.model_path, obs_dim=15, is_shoot=False, device_name="cpu"
            )
            if self.policy.policy_mode != "direct":
                self.lowlevel = LowLevelControllerAdapter(self.lowlevel_path, device_name="cpu")
            else:
                self.lowlevel = None

    def decision_controls(self, env: SingleCombatEnv, opp_id: str) -> np.ndarray:
        assert self.policy is not None
        raw15 = _read_raw15_obs(env, opp_id)
        if self.policy.policy_mode == "keep":
            assert self.keep_target is not None and self.lowlevel is not None
            obs = self.keep_target.observation(raw15, env.agents[opp_id])
            obs_batch = np.expand_dims(obs, axis=0)
            with torch.no_grad():
                action, _, rnn = self.policy.actor(
                    obs_batch, self.policy.rnn_states, self.policy.masks, deterministic=True
                )
            self.policy.rnn_states = rnn.detach().cpu().numpy()
            raw_act = np.asarray(action.detach().cpu().numpy()).reshape(-1)
            delta = self.keep_target.update(raw_act, env.agents[opp_id])
            return _normalize_discrete_controls(self.lowlevel.act(delta, raw15[:9]))

        out = self.policy.step_hidden_and_predict(raw15, env=env, agent_id=opp_id)
        if self.policy.policy_mode == "direct":
            return _normalize_discrete_controls(out.raw_action)
        assert self.lowlevel is not None
        return _normalize_discrete_controls(self.lowlevel.act(out.delta_control, raw15[:9]))


def _build_opponent(cfg: NLSimConfig) -> OpponentDriver:
    if cfg.opponent_mode in PID_ROUTES:
        return PidRouteOpponent(cfg.opponent_mode)
    if cfg.opponent_mode == "baseline":
        return BaselineOpponent(cfg.baseline_type)
    if cfg.opponent_mode == "rl":
        if cfg.opponent_model_path is None:
            raise ValueError("对手模式为 rl 时必须指定 opponent_model_path")
        return RLOpponent(cfg.opponent_model_path, cfg.opponent_lowlevel_path)
    raise ValueError(f"不支持的对手模式：{cfg.opponent_mode}")


class NLJSBSimSession:
    """统一 JSBSim 自然语言人机协同闭环仿真会话。"""

    def __init__(self, config: NLSimConfig, *, llm_client: Any | None = None) -> None:
        self.config = config
        self.actor_path = _resolve_repo_path(config.actor_path)
        if self.actor_path is None or not self.actor_path.is_file():
            raise FileNotFoundError(f"找不到本机 RL 权重文件：{config.actor_path}")

        self.scenario = model_scenario(self.actor_path)
        self.lowlevel_path = resolve_lowlevel_for_model(
            self.actor_path, self.scenario, config.lowlevel_actor_path
        )

        # KEEP / 分层环境直接按场景构建；端到端 Selfplay 不向 SingleCombatEnv 传 lowlevel_actor_path。
        env_low = self.lowlevel_path if self.scenario != "1v1/NoWeapon/Selfplay" else None
        self.env = SingleCombatEnv(self.scenario, lowlevel_actor_path=env_low)
        try:
            if (self.env.sim_freq, self.env.agent_interaction_steps) != (PHYSICS_HZ, DECISION_STEPS):
                raise ValueError("仿真物理频率或决策步长与标准 60Hz/5Hz 接口不匹配")
            self.own_id = self.env.ego_ids[0]
            self.opp_id = self.env.enm_ids[0]
            self.own = self.env.agents[self.own_id]
            self.opponent = self.env.agents[self.opp_id]

            self.autopilot = AutopilotAdapter(
                self.actor_path,
                self.scenario,
                self.env,
                self.lowlevel_path,
                warm_hidden_state=config.warm_hidden_state,
                enable_guardrail=config.enable_guardrail,
            )
            self.opponent_driver = _build_opponent(config)

            if llm_client is not None:
                self.llm_client = llm_client
            elif config.use_llm and AgentSettings.load().has_llm_credentials:
                self.llm_client = SiliconFlowClient(timeout=30)
            else:
                self.llm_client = None

            self.tick = 0
            self.done = False
            self.end_reason: str | None = None
            self.score: float | None = None
            self.origin = np.zeros(3, dtype=float)
            self._last_record: dict[str, Any] = {}
            self._last_notice: str | None = None
            self.reset()
        except BaseException:
            self.env.close()
            raise

    @property
    def sim_time(self) -> float:
        return round(self.tick / PHYSICS_HZ, 6)

    def reset(self) -> dict[str, Any]:
        self.env.seed(int(self.config.seed))
        self.env.center_lon, self.env.center_lat, self.env.center_alt = ORIGIN
        self.env.current_step = 0
        self.env._tempsims.clear()

        use_follow_init = (
            self.config.initial_mode == "follow"
            or (self.config.initial_mode == "auto" and self.config.opponent_mode in PID_ROUTES)
        )
        if use_follow_init:
            # 协同跟飞/领机航线初态：领机 A 在前，本机在后方偏右同向起飞。
            self.opponent.reload(_initial_follow_state(*ORIGIN[:2], LEADER_SPEED_MPS), ORIGIN)
            lon, lat, _ = NEU2LLA(-self.config.follow_gap_m, self.config.follow_right_m, 0.0, *ORIGIN)
            self.own.reload(_initial_follow_state(lon, lat, 244.0), ORIGIN)
        else:
            # 1v1 自主对抗固定开局：沿用场景配置的对称机位，便于复现与消融对比。
            for sim in self.env.agents.values():
                sim.reload(sim.init_state.copy())

        self.env.task.reset(self.env)
        self.autopilot.reset_for_env(self.env, self.own_id)
        self.opponent_driver.reset(self.env, self.opp_id)
        self.origin = self.own.get_position().copy()
        self.tick = 0
        self.done = False
        self.end_reason = None
        self.score = None
        self._last_notice = None
        state_vec = keep_targets.measurements(self.own)
        self._last_record = {
            "time": 0.0,
            "mode": "autonomous",
            "source": "autonomous",
            "policy_mode": self.autopilot.policy_mode,
            "waiting": False,
            "step": None,
            "queue": [],
            "event": "",
            "state": state_vec.tolist(),
            "target": state_vec.tolist(),
            "error": [0.0, 0.0, 0.0],
            "actor": [],
            "delta_control": [0.0, 0.0, 0.0],
            "guardrail_triggered": False,
            "corrections": [],
            "hidden_norm": 0.0,
            "controls": [0.0, 0.0, 0.0, 0.65],
        }
        return self.snapshot()

    def close(self) -> None:
        self.env.close()

    def parse_instruction(self, text: str) -> dict[str, Any]:
        """使用规则–LLM 协同解析器解析中文指令，并对当前存活目标做整队预检。"""
        cmd = parse_command(text, self.llm_client)
        available = {"A"} if self.opponent is not None and self.opponent.is_alive else set()
        check_targets(cmd, available)
        return cmd

    def submit_command(self, cmd: dict[str, Any] | list[dict[str, Any]]) -> None:
        """提交已通过校验的结构化指令包，在下一个决策步生效。"""
        self.autopilot.pending_cmd = cmd

    def apply_instruction(self, text: str) -> dict[str, Any]:
        """同步解析并提交一条中文指令，返回解析结果（失败抛 ValueError 且不破坏现役任务）。"""
        cmd = self.parse_instruction(text)
        self.submit_command(cmd)
        return cmd

    def resume_autonomous(self) -> None:
        """立即请求交还 RL 自主控制。"""
        self.submit_command({"op": "replace", "steps": []})

    def _aircraft_telemetry(self, sim) -> dict[str, Any]:
        north, east, _ = sim.get_position() - self.origin
        vel = sim.get_velocity()
        roll_deg = float(np.rad2deg(sim.get_property_value(c.attitude_roll_rad)))
        pitch_deg = float(np.rad2deg(sim.get_property_value(c.attitude_pitch_rad)))
        nz_g = float(sim.get_property_value(c.accelerations_n_pilot_z_norm))
        return {
            "position": [float(east), float(sim.get_geodetic()[2]), float(north)],
            "rotation": dogfight_quaternion(sim.get_rpy()).tolist(),
            "heading": float(sim.get_property_value(c.attitude_psi_deg) % 360.0),
            "altitude": float(sim.get_property_value(c.position_h_sl_m)),
            "speed": float(sim.get_property_value(c.velocities_u_mps)),
            "throttle": float(sim.get_property_value(c.fcs_throttle_cmd_norm)),
            "vz": float(vel[2]),
            "roll_deg": round(roll_deg, 2),
            "pitch_deg": round(pitch_deg, 2),
            "nz_g": round(nz_g, 3),
            "alive": bool(sim.is_alive),
        }

    def snapshot(self, *, notice: str | None = None, recording: str | None = None) -> dict[str, Any]:
        own_plane = self._aircraft_telemetry(self.own)
        opp_plane = self._aircraft_telemetry(self.opponent)
        distance = float(np.linalg.norm(self.own.get_position() - self.opponent.get_position()))
        ego_feat = np.concatenate((self.own.get_position(), self.own.get_velocity()))
        opp_feat = np.concatenate((self.opponent.get_position(), self.opponent.get_velocity()))
        ao_rad, ta_rad, _ = get_AO_TA_R(ego_feat, opp_feat)
        status_text = format_status(self.own, self.opponent, self.autopilot.tasks, "all", "A")
        rec = self._last_record
        return {
            "type": "frame",
            "time": round(self.tick / PHYSICS_HZ, 6),
            "interval": DECISION_STEPS / PHYSICS_HZ,
            "aircraft": [own_plane, opp_plane],
            "distance": round(distance, 2),
            "ao_deg": round(float(np.rad2deg(ao_rad)), 2),
            "ta_deg": round(float(np.rad2deg(ta_rad)), 2),
            "mode": rec.get("mode", "autonomous"),
            "source": rec.get("source", "autonomous"),
            "policy_mode": self.autopilot.policy_mode,
            "opponent_mode": self.config.opponent_mode,
            "waiting": bool(rec.get("waiting", False)),
            "target": rec.get("target", [own_plane["altitude"], own_plane["heading"], own_plane["speed"]]),
            "error": rec.get("error", [0.0, 0.0, 0.0]),
            "queue": rec.get("queue", []),
            "active_step": rec.get("step"),
            "event": rec.get("event", ""),
            "guardrail_triggered": bool(rec.get("guardrail_triggered", False)),
            "corrections": rec.get("corrections", []),
            "hidden_norm": rec.get("hidden_norm", 0.0),
            "controls": rec.get("controls", [0.0, 0.0, 0.0, 0.65]),
            "status_text": status_text,
            "score": self.score,
            "recording": recording,
            "notice": notice if notice is not None else self._last_notice,
            "end_reason": self.end_reason,
        }

    def acmi_frame_text(self, *, include_throttle: bool = False) -> str:
        own = self.own.log(include_throttle=include_throttle)
        opponent = self.opponent.log(include_throttle=include_throttle)
        return f"#{self.tick / PHYSICS_HZ:.2f}\n{own}\n{opponent}\n"

    @torch.inference_mode()
    def step(self, *, recording: str | None = None) -> dict[str, Any]:
        """推进 1 个决策步（0.2 s，包含 12 个 60 Hz JSBSim 物理子步）。"""
        if self.done:
            return self.snapshot(recording=recording)

        own_controls, record = self.autopilot.step_controls(self.env, self.own_id, self.opponent)
        self.own.set_property_values(LEADER_ACTION_VARS, own_controls)

        opp_decision_controls = None
        if not self.opponent_driver.is_substep_driven:
            opp_decision_controls = self.opponent_driver.decision_controls(self.env, self.opp_id)
            if opp_decision_controls is not None:
                self.opponent.set_property_values(LEADER_ACTION_VARS, opp_decision_controls)

        self.env.current_step += 1
        for _ in range(DECISION_STEPS):
            if self.opponent_driver.is_substep_driven:
                sub_ctrl = self.opponent_driver.substep_controls(
                    self.env, self.opp_id, self.tick / PHYSICS_HZ
                )
                if sub_ctrl is not None:
                    self.opponent.set_property_values(LEADER_ACTION_VARS, sub_ctrl)
            self.own.run()
            self.opponent.run()
            self.tick += 1

        self._last_record = record

        alt_limit = float(getattr(self.env.config, "altitude_limit", 2500.0))
        own_alt = float(self.own.get_geodetic()[2])
        opp_alt = float(self.opponent.get_geodetic()[2])
        if not np.isfinite(own_alt) or not np.isfinite(opp_alt):
            self.done = True
            self.end_reason = "simulation_error"
            self._last_notice = "JSBSim 状态出现非有限数值，仿真中止"
        elif own_alt < alt_limit:
            self.own.crash()
            self.done = True
            self.end_reason = "own_low_altitude"
            self._last_notice = f"本机低于高度下限 {alt_limit:.0f} 米，仿真终止"
        elif opp_alt < alt_limit:
            self.opponent.crash()
            self.done = True
            self.end_reason = "opponent_low_altitude"
            self._last_notice = f"目标机 A 低于高度下限 {alt_limit:.0f} 米，仿真终止"
        elif self.tick / PHYSICS_HZ >= self.config.duration_sec - 1e-6:
            self.done = True
            self.end_reason = "completed"

        return self.snapshot(recording=recording)
