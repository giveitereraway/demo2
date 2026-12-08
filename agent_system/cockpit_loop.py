from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .tactical_actions import action_name
from .tactical_parser import TacticalDecision
from .tactical_policy import (
    HierarchicalSubgoalPolicy,
    LowLevelControllerAdapter,
    SubgoalOutput,
)
from .tactical_safety import (
    AvionicsSafetyResult,
    AvionicsSafetyState,
    apply_avionics_safety_guardrail,
    avionics_state_from_env,
)
from .tactical_scheduler import ScheduledSubgoalCommand, SubgoalBusScheduler


METERS_PER_LAT_DEG = 111320.0
FT_PER_M = 3.280839895013123


@dataclass
class CockpitStepRecord:
    """单步座舱“人-LLM-HRL”共驾闭环遥测与控制输出记录。"""

    env_action: np.ndarray
    rl_output: SubgoalOutput
    scheduled: ScheduledSubgoalCommand
    safety: AvionicsSafetyResult
    safety_state: AvionicsSafetyState
    hidden_state_norm: float
    roll_deg: float
    pitch_deg: float
    nz_g: float
    ta_deg: float


def resolve_direct_eval_scenario(scenario_name: str) -> tuple[str, bool]:
    """将任意 1v1 场景名归一化到对应的直接控制仿真环境名，并返回是否为带弹射击场景。"""
    text = str(scenario_name or "").strip()
    lower = text.lower()
    if "shootmissile" in lower or "shoot" in lower:
        return "1v1/ShootMissile/Selfplay", True
    if "dodgemissile" in lower or "dodge" in lower:
        return "1v1/DodgeMissile/Selfplay", False
    return "1v1/NoWeapon/Selfplay", False


def make_cockpit_env(
    scenario_name: str,
    *,
    seed: int = 1,
    radar_level: int = 0,
) -> tuple[Any, bool]:
    """创建座舱共驾直接控制 JSBSim 仿真环境（支持可选机载雷达退化档位 E0~E5）。"""
    from envs.JSBSim.envs.singlecombat_env import SingleCombatEnv, SingleCombatRadarDegradationEnv

    direct_scenario, is_shoot = resolve_direct_eval_scenario(scenario_name)
    if int(radar_level) > 0:
        env = SingleCombatRadarDegradationEnv(
            direct_scenario,
            radar_level=int(radar_level),
            sensor_seed=int(seed),
        )
    else:
        env = SingleCombatEnv(direct_scenario)
    env.seed(int(seed))
    return env, is_shoot


def apply_custom_initial_states(
    env: Any,
    *,
    distance_m: float | None = None,
    ego_alt_m: float = 6096.0,
    enm_alt_m: float = 6096.0,
    ego_u_mps: float = 243.84,
    enm_u_mps: float = 243.84,
    ego_heading_deg: float = 0.0,
    enm_heading_deg: float = 180.0,
    bearing_deg: float = 0.0,
    ego_id: str = "A0100",
) -> np.ndarray:
    """按显式物理几何参数重置红蓝双机初态（用于 WVR 近距 3~6km、BVR 18~22km 与高危注入测试）。"""
    obs = env.reset()
    ordered_ids = (env.ego_ids + env.enm_ids)[: env.num_agents]
    if ego_id not in ordered_ids:
        return obs
    enm_id = next(uid for uid in ordered_ids if uid != ego_id)

    base_lon = float(getattr(env, "center_lon", 120.0))
    base_lat = float(getattr(env, "center_lat", 60.0))
    sep_m = float(distance_m) if distance_m is not None else 4500.0
    bearing_rad = np.deg2rad(float(bearing_deg))
    d_north_m = sep_m * np.cos(bearing_rad)
    d_east_m = sep_m * np.sin(bearing_rad)
    cos_lat = max(float(np.cos(np.deg2rad(base_lat))), 0.1)

    ego_state = env.agents[ego_id].init_state.copy()
    ego_state.update(
        {
            "ic_long_gc_deg": base_lon,
            "ic_lat_geod_deg": base_lat,
            "ic_h_sl_ft": float(ego_alt_m) * FT_PER_M,
            "ic_psi_true_deg": float(ego_heading_deg) % 360.0,
            "ic_u_fps": float(ego_u_mps) * FT_PER_M,
        }
    )

    enm_state = env.agents[enm_id].init_state.copy()
    enm_state.update(
        {
            "ic_long_gc_deg": base_lon + d_east_m / (METERS_PER_LAT_DEG * cos_lat),
            "ic_lat_geod_deg": base_lat + d_north_m / METERS_PER_LAT_DEG,
            "ic_h_sl_ft": float(enm_alt_m) * FT_PER_M,
            "ic_psi_true_deg": float(enm_heading_deg) % 360.0,
            "ic_u_fps": float(enm_u_mps) * FT_PER_M,
        }
    )

    env.agents[ego_id].reload(ego_state)
    env.agents[enm_id].reload(enm_state)
    env._tempsims.clear()
    env.current_step = 0
    env.advantage_steps = np.zeros(2, dtype=np.int64)
    env.score_steps = 0
    env.task.reset(env)
    return env._pack(env.get_obs())


def extract_aircraft_telemetry(env: Any, agent_id: str) -> dict[str, float]:
    """提取载机姿态、法向过载与相对敌机 TA 角（度）。"""
    from envs.JSBSim.core.catalog import Catalog as c
    from envs.JSBSim.utils.utils import get_AO_TA_R

    ego = env.agents[agent_id]
    enm = ego.enemies[0]
    roll_deg = float(np.rad2deg(ego.get_property_value(c.attitude_roll_rad)))
    pitch_deg = float(np.rad2deg(ego.get_property_value(c.attitude_pitch_rad)))
    nz_g = float(ego.get_property_value(c.accelerations_n_pilot_z_norm))
    ego_feat = np.concatenate((ego.get_position(), ego.get_velocity()))
    enm_feat = np.concatenate((enm.get_position(), enm.get_velocity()))
    ao_rad, ta_rad, dist_m = get_AO_TA_R(ego_feat, enm_feat)
    return {
        "roll_deg": roll_deg,
        "pitch_deg": pitch_deg,
        "nz_g": nz_g,
        "ao_deg": float(np.rad2deg(ao_rad)),
        "ta_deg": float(np.rad2deg(ta_rad)),
        "distance_m": float(dist_m),
    }


class CockpitAgentController:
    """
    第五章座舱“人-LLM-HRL”共驾闭环核心控制器：
    统一子目标总线 [Δh, Δψ, Δv] + 武器 ROE 通道 + 隐状态同步保活 + 双层航电安全护栏 + 第三章底层飞控。
    """

    def __init__(
        self,
        *,
        policy: HierarchicalSubgoalPolicy | None = None,
        lowlevel_actor_path: str | Path | None = None,
        device_name: str = "cpu",
        hold_steps: int = 10,
        initial_weapon_roe: str = "AUTO",
        is_shoot: bool = False,
        missile_aware: bool = False,
        enable_flight_guard: bool = True,
        enable_weapon_guard: bool = True,
        default_fallback_action_id: int = 0,
    ) -> None:
        self.policy = policy
        self.lowlevel = LowLevelControllerAdapter(lowlevel_actor_path, device_name=device_name)
        self.scheduler = SubgoalBusScheduler(
            hold_steps=hold_steps,
            initial_weapon_roe=initial_weapon_roe,
            missile_aware=missile_aware or is_shoot,
        )
        self.is_shoot = bool(is_shoot)
        self.missile_aware = bool(missile_aware or is_shoot)
        self.enable_flight_guard = bool(enable_flight_guard)
        self.enable_weapon_guard = bool(enable_weapon_guard)
        self.default_fallback_action_id = int(default_fallback_action_id)

    def reset(self) -> None:
        if self.policy is not None:
            self.policy.reset()
        self.lowlevel.reset()
        self.scheduler.reset()

    def _predict_rl_subgoal(self, obs: np.ndarray, env: Any, agent_id: str) -> tuple[SubgoalOutput, float]:
        if self.policy is not None:
            output = self.policy.step_hidden_and_predict(obs, env=env, agent_id=agent_id)
            hidden_norm = float(np.linalg.norm(self.policy.rnn_states))
            return output, hidden_norm

        # 无外部权重时的确定性规则回退（便于离线单测或纯护栏消融实验）。
        delta_control = self.scheduler.ground_tactical_action(env, agent_id, self.default_fallback_action_id)
        shoot_intent = 0
        if self.is_shoot:
            state = avionics_state_from_env(env, agent_id)
            if (
                state.remaining_missiles > 0
                and state.shoot_interval_steps >= state.min_attack_interval
                and state.distance_3d_m <= state.max_attack_distance_m
                and state.ao_deg <= state.max_attack_angle_deg
            ):
                shoot_intent = 1
        return (
            SubgoalOutput(
                delta_control=delta_control,
                shoot_intent=shoot_intent,
                raw_action=np.array([self.default_fallback_action_id], dtype=np.int64),
                policy_mode="rule_fallback",
                action_id=self.default_fallback_action_id,
            ),
            0.0,
        )

    def step(
        self,
        obs: np.ndarray,
        env: Any,
        agent_id: str,
        *,
        manual_decision: TacticalDecision | None = None,
    ) -> CockpitStepRecord:
        # 1. 隐状态同步保活：无论当前是否处于人工接管期，始终推进第四章 HRL 隐状态。
        rl_output, hidden_norm = self._predict_rl_subgoal(obs, env, agent_id)

        # 2. 双模子目标总线与武器 ROE 正交调度。
        scheduled = self.scheduler.select(
            rl_output=rl_output,
            env=env,
            agent_id=agent_id,
            manual_decision=manual_decision,
        )

        # 3. 双层航电硬安全护栏（飞行包线子目标护栏 + 火控发射窗口护栏）。
        safety_state = avionics_state_from_env(env, agent_id)
        safety = apply_avionics_safety_guardrail(
            scheduled.delta_control,
            scheduled.shoot_cmd,
            safety_state,
            enable_flight_guard=self.enable_flight_guard,
            enable_weapon_guard=self.enable_weapon_guard,
        )

        # 4. 喂入第三章冻结底层飞控（始终读取干净本机前 9 维状态，隔离高层退化）。
        if rl_output.policy_mode == "direct" and scheduled.source == "actor_fallback" and not safety.flight_overridden:
            low_action = np.asarray(rl_output.raw_action[:4], dtype=np.int64)
        else:
            clean_ownship = np.asarray(env.task.get_obs(env, agent_id)[:9], dtype=np.float32)
            low_action = self.lowlevel.act(safety.delta_control, clean_ownship)

        if self.is_shoot:
            env_action = np.concatenate([low_action, np.array([safety.shoot_cmd], dtype=np.int64)], axis=0)
        else:
            env_action = low_action

        telemetry = extract_aircraft_telemetry(env, agent_id)
        return CockpitStepRecord(
            env_action=env_action,
            rl_output=rl_output,
            scheduled=scheduled,
            safety=safety,
            safety_state=safety_state,
            hidden_state_norm=hidden_norm,
            roll_deg=telemetry["roll_deg"],
            pitch_deg=telemetry["pitch_deg"],
            nz_g=telemetry["nz_g"],
            ta_deg=telemetry["ta_deg"],
        )


class EnemyCockpitController:
    """座舱闭环对手适配器：支持加载 HRL/端到端模型或固定战术原语。"""

    def __init__(
        self,
        *,
        policy: HierarchicalSubgoalPolicy | None = None,
        fixed_action_id: int | None = None,
        lowlevel_actor_path: str | Path | None = None,
        device_name: str = "cpu",
        is_shoot: bool = False,
        missile_aware: bool = False,
        rule_shoot_distance_m: float = 12000.0,
    ) -> None:
        from envs.JSBSim.tasks.singlecombat_task import TacticalActionTranslator
        from envs.JSBSim.tasks.singlecombat_with_missle_task import TacticalMissileAwareMixin

        self.policy = policy
        self.fixed_action_id = fixed_action_id
        self.lowlevel = LowLevelControllerAdapter(lowlevel_actor_path, device_name=device_name)
        self.is_shoot = bool(is_shoot)
        self.missile_aware = bool(missile_aware or is_shoot)
        self.rule_shoot_distance_m = float(rule_shoot_distance_m)
        self._grounder = TacticalMissileAwareMixin() if self.missile_aware else TacticalActionTranslator()

    @property
    def source_label(self) -> str:
        if self.fixed_action_id is not None:
            return f"fixed_action:{action_name(self.fixed_action_id)}"
        if self.policy is not None:
            return f"enemy_actor:{self.policy.policy_mode}"
        return "rule_pursuit"

    def reset(self) -> None:
        if self.policy is not None:
            self.policy.reset()
        self.lowlevel.reset()

    def act(self, obs: np.ndarray, env: Any, agent_id: str) -> tuple[np.ndarray, int | None]:
        clean_ownship = np.asarray(env.task.get_obs(env, agent_id)[:9], dtype=np.float32)

        if self.fixed_action_id is None and self.policy is not None:
            out = self.policy.step_hidden_and_predict(obs, env=env, agent_id=agent_id)
            if out.policy_mode == "direct":
                low_action = np.asarray(out.raw_action[:4], dtype=np.int64)
            else:
                low_action = self.lowlevel.act(out.delta_control, clean_ownship)
            shoot_cmd = int(out.shoot_intent) if self.is_shoot else 0
            if self.is_shoot:
                state = avionics_state_from_env(env, agent_id)
                safe = apply_avionics_safety_guardrail(
                    out.delta_control, shoot_cmd, state, enable_flight_guard=False, enable_weapon_guard=True
                )
                shoot_cmd = safe.shoot_cmd
                return np.concatenate([low_action, np.array([shoot_cmd], dtype=np.int64)], axis=0), out.action_id
            return low_action, out.action_id

        action_id = 0 if self.fixed_action_id is None else int(self.fixed_action_id)
        delta_control = self._grounder._tactical_action_to_delta_control(env, agent_id, action_id, apply_safety=True)
        low_action = self.lowlevel.act(delta_control, clean_ownship)
        if not self.is_shoot:
            return low_action, action_id

        state = avionics_state_from_env(env, agent_id)
        shoot_cmd = int(
            state.remaining_missiles > 0
            and state.shoot_interval_steps >= state.min_attack_interval
            and state.distance_3d_m <= min(state.max_attack_distance_m, self.rule_shoot_distance_m)
            and state.ao_deg <= state.max_attack_angle_deg
        )
        return np.concatenate([low_action, np.array([shoot_cmd], dtype=np.int64)], axis=0), action_id
