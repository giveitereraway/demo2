from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .tactical_actions import ACTION_BY_ID, coerce_action_id


@dataclass(frozen=True)
class TacticalSafetyState:
    altitude_m: float | None = None
    altitude_limit_m: float = 2500.0
    distance_m: float | None = None
    speed_mps: float | None = None
    ao_rad: float | None = None
    ta_rad: float | None = None


@dataclass(frozen=True)
class TacticalSafetyResult:
    action_id: int
    original_action_id: int | None
    overridden: bool
    reason: str = ""


def state_from_obs(obs: Any, *, altitude_limit_m: float = 2500.0) -> TacticalSafetyState:
    try:
        values = list(obs)
    except TypeError:
        return TacticalSafetyState(altitude_limit_m=altitude_limit_m)

    altitude_m = float(values[0]) * 5000.0 if len(values) > 0 else None
    speed_mps = float(values[5]) * 340.0 if len(values) > 5 else None
    ao_rad = float(values[11]) if len(values) > 11 else None
    ta_rad = float(values[12]) if len(values) > 12 else None
    distance_m = float(values[13]) * 10000.0 if len(values) > 13 else None
    return TacticalSafetyState(
        altitude_m=altitude_m,
        altitude_limit_m=altitude_limit_m,
        distance_m=distance_m,
        speed_mps=speed_mps,
        ao_rad=ao_rad,
        ta_rad=ta_rad,
    )


def state_from_env(env: Any, agent_id: str) -> TacticalSafetyState:
    altitude_limit = float(getattr(getattr(env, "config", object()), "altitude_limit", 2500.0))
    try:
        obs = env.task.get_obs(env, agent_id)
    except Exception:
        return TacticalSafetyState(altitude_limit_m=altitude_limit)
    return state_from_obs(obs, altitude_limit_m=altitude_limit)


def _safe_fallback(fallback_action_id: int | None, default_action_id: int = 0) -> int:
    action_id = coerce_action_id(fallback_action_id)
    if action_id is not None:
        return action_id
    return default_action_id


def apply_tactical_safety(
    action_id: int | None,
    *,
    state: TacticalSafetyState | None = None,
    fallback_action_id: int | None = None,
    low_altitude_margin_m: float = 1000.0,
    close_distance_m: float = 1200.0,
    high_speed_mps: float = 260.0,
) -> TacticalSafetyResult:
    """兼容旧版 Discrete(12) 动作级安全替换函数。"""
    original_action_id = coerce_action_id(action_id)
    if original_action_id is None:
        fallback = _safe_fallback(fallback_action_id)
        return TacticalSafetyResult(fallback, None, True, "动作编号非法，回退到备用动作。")

    state = state or TacticalSafetyState()
    final_action_id = original_action_id
    reason = ""

    # 低空附近禁止继续俯冲，避免 LLM 或 actor 把飞机推向低高度终止线。
    if (
        state.altitude_m is not None
        and state.altitude_m <= state.altitude_limit_m + low_altitude_margin_m
        and original_action_id in (5, 11)
    ):
        final_action_id = 4
        reason = "高度接近低空阈值，俯冲类动作改为爬升占位。"

    # 近距且速度较高时避免纯追/提前追继续压向目标，优先减速防止过冲。
    elif (
        state.distance_m is not None
        and state.speed_mps is not None
        and state.distance_m <= close_distance_m
        and state.speed_mps >= high_speed_mps
        and original_action_id in (0, 1)
    ):
        final_action_id = 7
        reason = "近距高速追击存在过冲风险，改为平飞减速。"

    # 极端不利姿态下保留防御/脱离类动作；若仍要求进攻，先脱离重整。
    elif (
        state.ao_rad is not None
        and state.ta_rad is not None
        and state.ao_rad > 2.4
        and state.ta_rad < 0.8
        and original_action_id in (0, 1, 5, 11)
    ):
        final_action_id = 3
        reason = "当前姿态不利，进攻动作改为脱离。"

    if final_action_id not in ACTION_BY_ID:
        fallback = _safe_fallback(fallback_action_id)
        return TacticalSafetyResult(fallback, original_action_id, True, "安全覆盖结果非法，回退到备用动作。")

    return TacticalSafetyResult(
        final_action_id,
        original_action_id,
        final_action_id != original_action_id,
        reason,
    )


@dataclass(frozen=True)
class AvionicsSafetyState:
    """第五章双层航电安全护栏所需的实时飞行包线与火控发射包线物理状态。"""

    altitude_m: float = 6000.0
    altitude_limit_m: float = 2500.0
    safe_altitude_m: float = 4000.0
    vz_mps: float = 0.0
    speed_mps: float = 240.0
    distance_xy_m: float = 5000.0
    distance_3d_m: float = 5000.0
    closing_speed_mps: float = 0.0
    ao_deg: float = 0.0
    has_weapon: bool = False
    is_alive: bool = True
    remaining_missiles: int = 0
    shoot_interval_steps: int = 999
    min_attack_interval: int = 25
    max_attack_distance_m: float = 14000.0
    max_attack_angle_deg: float = 45.0


@dataclass(frozen=True)
class AvionicsSafetyResult:
    """双层航电安全护栏（飞行包线子目标护栏 + 火控包线护栏）校验结果。"""

    delta_control: np.ndarray
    original_delta_control: np.ndarray
    flight_overridden: bool
    flight_reasons: tuple[str, ...]
    shoot_cmd: int
    original_shoot_cmd: int
    weapon_overridden: bool
    weapon_reason: str
    overridden: bool
    reason: str


FLIGHT_REASON_LABELS: dict[str, str] = {
    "LOW_ALT_CRITICAL_PULL_UP": "低空危险区强制拉起并收窄转弯滚转",
    "LOW_ALT_CAUTION_CLAMP": "低空警戒区禁止俯冲/抑制大下沉率",
    "HIGH_ALT_CEILING_CLAMP": "高空升限封顶防止稀薄大气失速",
    "LOW_SPEED_STALL_RECOVERY": "低速防失速强制补油并抑制大仰角爬升",
    "CLOSE_RANGE_OVERSHOOT_CLAMP": "近距高速逼近拦截加速防止过冲",
}

WEAPON_REASON_LABELS: dict[str, str] = {
    "NO_WEAPON_CONFIG": "无武器构型拦截盲射",
    "AGENT_NOT_ALIVE": "载机非存活状态禁止击发",
    "NO_MISSILE_LEFT": "余弹耗尽拦截发射",
    "COOLDOWN_ACTIVE": "导弹发射冷却期未满拦截",
    "OUT_OF_RANGE": "目标超出最大攻击射程拦截盲射",
    "OUT_OF_ATTACK_CONE": "目标超出攻击离轴角包线拦截盲射",
}


def avionics_state_from_env(env: Any, agent_id: str) -> AvionicsSafetyState:
    """从 JSBSim 物理仿真状态直接提取飞行包线与火控包线安全状态。"""
    from envs.JSBSim.core.catalog import Catalog as c

    ego = env.agents[agent_id]
    enm = ego.enemies[0]
    cfg = getattr(env, "config", object())
    task = getattr(env, "task", object())

    ego_pos = np.asarray(ego.get_position(), dtype=np.float64)
    enm_pos = np.asarray(enm.get_position(), dtype=np.float64)
    ego_vel = np.asarray(ego.get_velocity(), dtype=np.float64)
    enm_vel = np.asarray(enm.get_velocity(), dtype=np.float64)

    rel = enm_pos - ego_pos
    distance_3d = float(np.linalg.norm(rel))
    distance_xy = float(np.linalg.norm(rel[:2]))
    rel_vel = enm_vel - ego_vel
    closing_speed = float(-np.dot(rel, rel_vel) / (distance_3d + 1e-8)) if distance_3d > 1e-6 else 0.0

    vel_norm = float(np.linalg.norm(ego_vel))
    if distance_3d > 1e-6 and vel_norm > 1e-6:
        cos_ao = float(np.clip(np.dot(rel, ego_vel) / (distance_3d * vel_norm), -1.0, 1.0))
        ao_deg = float(np.rad2deg(np.arccos(cos_ao)))
    else:
        ao_deg = 0.0

    altitude_m = float(ego.get_property_value(c.position_h_sl_m))
    speed_mps = float(ego.get_property_value(c.velocities_u_mps))
    vz_mps = float(ego_vel[2])

    altitude_limit_m = float(getattr(cfg, "altitude_limit", 2500.0))
    safe_altitude_m = float(getattr(cfg, "AltitudeReward_safe_altitude", 4.0)) * 1000.0

    remaining_map = getattr(task, "remaining_missiles", None)
    has_weapon = isinstance(remaining_map, dict) and (
        "shoot" in str(getattr(cfg, "task", "")).lower() or int(getattr(ego, "num_missiles", 0)) > 0
    )
    remaining_missiles = int(remaining_map.get(agent_id, 0)) if isinstance(remaining_map, dict) else 0
    last_shoot_map = getattr(task, "_last_shoot_time", None)
    last_shoot_step = int(last_shoot_map.get(agent_id, -999)) if isinstance(last_shoot_map, dict) else -999
    current_step = int(getattr(env, "current_step", 0))
    shoot_interval = current_step - last_shoot_step

    max_attack_distance = float(getattr(task, "max_attack_distance", getattr(cfg, "max_attack_distance", 14000.0)))
    if not np.isfinite(max_attack_distance):
        max_attack_distance = 14000.0
    max_attack_angle = float(getattr(task, "max_attack_angle", getattr(cfg, "max_attack_angle", 45.0)))
    if max_attack_angle >= 180.0:
        max_attack_angle = 45.0
    min_attack_interval = int(getattr(task, "min_attack_interval", getattr(cfg, "min_attack_interval", 25)))

    return AvionicsSafetyState(
        altitude_m=altitude_m,
        altitude_limit_m=altitude_limit_m,
        safe_altitude_m=safe_altitude_m,
        vz_mps=vz_mps,
        speed_mps=speed_mps,
        distance_xy_m=distance_xy,
        distance_3d_m=distance_3d,
        closing_speed_mps=closing_speed,
        ao_deg=ao_deg,
        has_weapon=has_weapon,
        is_alive=bool(getattr(ego, "is_alive", True)),
        remaining_missiles=remaining_missiles,
        shoot_interval_steps=shoot_interval,
        min_attack_interval=min_attack_interval,
        max_attack_distance_m=max_attack_distance,
        max_attack_angle_deg=max_attack_angle,
    )


def apply_avionics_safety_guardrail(
    delta_control: Any,
    shoot_cmd: int,
    state: AvionicsSafetyState,
    *,
    enable_flight_guard: bool = True,
    enable_weapon_guard: bool = True,
) -> AvionicsSafetyResult:
    """
    第五章双层航电硬安全护栏：
    - 第一层（飞行包线子目标护栏）：直接作用于三维物理子目标 g_t = [Δh, Δψ, Δv]；
    - 第二层（火控包线安全护栏）：直接校验武器通道 shoot_cmd ∈ {0, 1}。
    """
    orig_delta = np.asarray(delta_control, dtype=np.float32).reshape(3).copy()
    dh, dpsi, dv = float(orig_delta[0]), float(orig_delta[1]), float(orig_delta[2])
    orig_shoot = int(bool(shoot_cmd))
    safe_shoot = orig_shoot

    flight_reasons: list[str] = []
    weapon_reason = ""

    if enable_flight_guard:
        critical_alt = state.altitude_limit_m + 700.0
        caution_alt = max(state.altitude_limit_m + 1300.0, state.safe_altitude_m - 200.0)

        # 1. 低空两级防撞地
        if state.altitude_m <= critical_alt:
            new_dh = max(dh, 0.18)
            new_dpsi = float(np.clip(dpsi, -np.pi / 4, np.pi / 4))
            if abs(new_dh - dh) > 1e-6 or abs(new_dpsi - dpsi) > 1e-6:
                flight_reasons.append("LOW_ALT_CRITICAL_PULL_UP")
            dh, dpsi = new_dh, new_dpsi
        elif state.altitude_m <= caution_alt:
            new_dh = max(dh, 0.0)
            if state.vz_mps < -15.0:
                new_dh = max(new_dh, 0.08)
            if abs(new_dh - dh) > 1e-6:
                flight_reasons.append("LOW_ALT_CAUTION_CLAMP")
            dh = new_dh

        # 2. 高空升限封顶
        if state.altitude_m >= 12500.0:
            new_dh = min(dh, -0.10)
            if abs(new_dh - dh) > 1e-6:
                flight_reasons.append("HIGH_ALT_CEILING_CLAMP")
            dh = new_dh
        elif state.altitude_m >= 11500.0:
            new_dh = min(dh, 0.0)
            if abs(new_dh - dh) > 1e-6:
                flight_reasons.append("HIGH_ALT_CEILING_CLAMP")
            dh = new_dh

        # 3. 低速防失速补油（对齐实测 actor_heading.pt 满推力刻度 +0.15）
        if state.speed_mps <= 155.0:
            new_dv = max(dv, 0.15)
            new_dh = min(dh, 0.05) if state.altitude_m > critical_alt else dh
            if abs(new_dv - dv) > 1e-6 or abs(new_dh - dh) > 1e-6:
                flight_reasons.append("LOW_SPEED_STALL_RECOVERY")
            dv, dh = new_dv, new_dh

        # 4. 近距高速逼近防冲前
        if (
            state.distance_xy_m < 1050.0
            and state.closing_speed_mps > 40.0
            and state.speed_mps > 155.0
            and dv > 0.0
        ):
            dv = 0.0
            flight_reasons.append("CLOSE_RANGE_OVERSHOOT_CLAMP")

    if enable_weapon_guard and safe_shoot == 1:
        if not state.has_weapon:
            safe_shoot = 0
            weapon_reason = "NO_WEAPON_CONFIG"
        elif not state.is_alive:
            safe_shoot = 0
            weapon_reason = "AGENT_NOT_ALIVE"
        elif state.remaining_missiles <= 0:
            safe_shoot = 0
            weapon_reason = "NO_MISSILE_LEFT"
        elif state.shoot_interval_steps < state.min_attack_interval:
            safe_shoot = 0
            weapon_reason = "COOLDOWN_ACTIVE"
        elif state.distance_3d_m > state.max_attack_distance_m:
            safe_shoot = 0
            weapon_reason = "OUT_OF_RANGE"
        elif state.ao_deg > state.max_attack_angle_deg:
            safe_shoot = 0
            weapon_reason = "OUT_OF_ATTACK_CONE"

    safe_delta = np.array([dh, dpsi, dv], dtype=np.float32)
    flight_overridden = len(flight_reasons) > 0
    weapon_overridden = safe_shoot != orig_shoot
    overridden = flight_overridden or weapon_overridden

    reason_texts = [FLIGHT_REASON_LABELS.get(code, code) for code in flight_reasons]
    if weapon_reason:
        reason_texts.append(WEAPON_REASON_LABELS.get(weapon_reason, weapon_reason))

    return AvionicsSafetyResult(
        delta_control=safe_delta,
        original_delta_control=orig_delta,
        flight_overridden=flight_overridden,
        flight_reasons=tuple(flight_reasons),
        shoot_cmd=safe_shoot,
        original_shoot_cmd=orig_shoot,
        weapon_overridden=weapon_overridden,
        weapon_reason=weapon_reason,
        overridden=overridden,
        reason="；".join(reason_texts),
    )
