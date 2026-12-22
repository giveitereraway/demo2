"""第四章双时间尺度制导-飞控分层架构（MT-SPO-IGRU）共享目标锁存与闭环残差状态模块。"""
from __future__ import annotations

import numpy as np

from ..core.catalog import Catalog as c
from ..utils.utils import in_range_deg
from .keep_targets import fingerprint


MT_VERSION = "mt_v2"
MT_UNARMED_TASK = "mt_hierarchical_singlecombat"
MT_SHOOT_TASK = "mt_hierarchical_singlecombat_shoot"
MT_TASKS = frozenset({MT_UNARMED_TASK, MT_SHOOT_TASK})

MT_UNARMED_SCENARIO = "1v1/NoWeapon/MTSelfplay"
MT_SHOOT_SCENARIO = "1v1/ShootMissile/MTSelfplay"
MT_SCENARIOS = frozenset({MT_UNARMED_SCENARIO, MT_SHOOT_SCENARIO})

DEFAULT_MT_MACRO_STEPS = 4
DEFAULT_MT_HEADING_FRAME = "los"
DEFAULT_MT_SUBSTEP_LIVE_LOS = True
DEFAULT_MT_SMDP_GAMMA = 0.99
DEFAULT_MT_ALTITUDE_LEVELS_M = (-800.0, -400.0, -150.0, 0.0, 150.0, 400.0, 800.0)
DEFAULT_MT_HEADING_LEVELS_DEG = (
    -135.0, -90.0, -60.0, -35.0, -20.0, -10.0, -4.0,
    0.0,
    4.0, 10.0, 20.0, 35.0, 60.0, 90.0, 135.0,
)
DEFAULT_MT_SPEED_LEVELS_MPS = (-80.0, -30.0, 0.0, 25.0, 60.0)
DEFAULT_MT_ALTITUDE_LIMITS_M = (3000.0, 10000.0)
DEFAULT_MT_SPEED_LIMITS_MPS = (160.0, 315.0)


def is_mt_task(task_name: str | None) -> bool:
    return str(task_name or "") in MT_TASKS


def _validated_1d_array(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 1 or not np.isfinite(arr).all():
        raise ValueError(f"{name} 必须为非空有限一维数值数组")
    return arr


def _validated_bounds(bounds, name: str) -> tuple[float, float]:
    arr = np.asarray(bounds, dtype=np.float64)
    if arr.shape != (2,) or not np.isfinite(arr).all() or arr[0] >= arr[1]:
        raise ValueError(f"{name} 必须为严格递增的有限二元上下界")
    return float(arr[0]), float(arr[1])


def parse_mt_spec(config) -> dict:
    """从场景配置解析并校验 MT-SPO-IGRU 的宏步长、制导参考系、SMDP 子步折扣、三维离散制导刻度与安全边界。"""
    macro_steps = int(getattr(config, "mt_macro_steps", DEFAULT_MT_MACRO_STEPS))
    if macro_steps < 1:
        raise ValueError(f"mt_macro_steps 必须为正整数，当前={macro_steps}")

    heading_frame = str(getattr(config, "mt_heading_frame", DEFAULT_MT_HEADING_FRAME)).strip().lower()
    if heading_frame not in {"los", "ego"}:
        raise ValueError(f"mt_heading_frame 仅支持 'los' 或 'ego'，当前={heading_frame}")

    raw_live_los = getattr(
        config,
        "mt_substep_live_los",
        DEFAULT_MT_SUBSTEP_LIVE_LOS if heading_frame == "los" else False,
    )
    if isinstance(raw_live_los, str):
        substep_live_los = raw_live_los.strip().lower() in {"1", "true", "yes", "on"}
    else:
        substep_live_los = bool(raw_live_los)
    substep_live_los = bool(substep_live_los and heading_frame == "los")

    smdp_gamma = float(getattr(config, "mt_smdp_gamma", DEFAULT_MT_SMDP_GAMMA))
    if not np.isfinite(smdp_gamma) or not (0.0 < smdp_gamma <= 1.0):
        raise ValueError(f"mt_smdp_gamma 必须位于 (0, 1] 区间，当前={smdp_gamma}")

    alt_levels = _validated_1d_array(
        getattr(config, "mt_altitude_levels_m", DEFAULT_MT_ALTITUDE_LEVELS_M),
        "mt_altitude_levels_m",
    )
    hdg_levels = _validated_1d_array(
        getattr(config, "mt_heading_levels_deg", DEFAULT_MT_HEADING_LEVELS_DEG),
        "mt_heading_levels_deg",
    )
    spd_levels = _validated_1d_array(
        getattr(config, "mt_speed_levels_mps", DEFAULT_MT_SPEED_LEVELS_MPS),
        "mt_speed_levels_mps",
    )
    alt_limits = _validated_bounds(
        getattr(config, "mt_altitude_limits_m", DEFAULT_MT_ALTITUDE_LIMITS_M),
        "mt_altitude_limits_m",
    )
    spd_limits = _validated_bounds(
        getattr(config, "mt_speed_limits_mps", DEFAULT_MT_SPEED_LIMITS_MPS),
        "mt_speed_limits_mps",
    )
    return {
        "version": MT_VERSION if heading_frame == "los" else "mt_v1",
        "macro_steps": macro_steps,
        "heading_frame": heading_frame,
        "substep_live_los": substep_live_los,
        "smdp_gamma": smdp_gamma,
        "altitude_levels_m": [float(x) for x in alt_levels],
        "heading_levels_deg": [float(x) for x in hdg_levels],
        "speed_levels_mps": [float(x) for x in spd_levels],
        "altitude_limits_m": [alt_limits[0], alt_limits[1]],
        "speed_limits_mps": [spd_limits[0], spd_limits[1]],
    }


def mt_metadata(config, lowlevel_policy) -> dict:
    """生成写入 model_config.json 的接口指纹元数据，确保训练与评估使用完全一致的底层飞控与网格。"""
    spec = parse_mt_spec(config)
    spec["lowlevel_fingerprint"] = fingerprint(lowlevel_policy.state_dict())
    return spec


def _lookup_enemy_radar_track(env, agent_id: str | None) -> np.ndarray | None:
    """读取环境中的退化雷达敌机航迹覆盖（兼容训练环境与 1v1 离线评估环境），严禁泄露退化外真值。"""
    if env is None or not agent_id:
        return None
    overrides = getattr(env, "_radar_track_overrides", None)
    if overrides and agent_id in overrides:
        return overrides[agent_id]
    getter = getattr(env, "get_enemy_radar_track", None)
    if callable(getter):
        return getter(agent_id)
    return None


def measured_los_heading_deg(sim, env=None, agent_id: str | None = None) -> float:
    """由本机位置与（退化雷达测得的）敌机水平位置解算当前目标视线方位角 ψ_LOS ∈ [0°, 360°)。"""
    ego_pos = sim.get_position()
    radar_track = _lookup_enemy_radar_track(env, agent_id)
    if radar_track is not None:
        enm_n, enm_e = float(radar_track[0]), float(radar_track[1])
    elif getattr(sim, "enemies", None):
        enm_pos = sim.enemies[0].get_position()
        enm_n, enm_e = float(enm_pos[0]), float(enm_pos[1])
    else:
        return float(sim.get_property_value(c.attitude_psi_deg)) % 360.0

    dn = enm_n - float(ego_pos[0])
    de = enm_e - float(ego_pos[1])
    if float(np.hypot(dn, de)) < 1.0:
        return float(sim.get_property_value(c.attitude_psi_deg)) % 360.0
    return float(np.degrees(np.arctan2(de, dn)) % 360.0)


def clean_lowlevel_ownship_obs(sim) -> np.ndarray:
    """直接从本机仿真器提取与 HeadingTask 严格一致的 9 维干净惯导状态，隔离外部雷达退化噪声。"""
    h_m, roll_rad, pitch_rad, u_mps, v_mps, w_mps, vc_mps = sim.get_property_values([
        c.position_h_sl_m,
        c.attitude_roll_rad,
        c.attitude_pitch_rad,
        c.velocities_u_mps,
        c.velocities_v_mps,
        c.velocities_w_mps,
        c.velocities_vc_mps,
    ])
    ownship = np.array(
        [
            h_m / 5000.0,
            np.sin(roll_rad),
            np.cos(roll_rad),
            np.sin(pitch_rad),
            np.cos(pitch_rad),
            u_mps / 340.0,
            v_mps / 340.0,
            w_mps / 340.0,
            vc_mps / 340.0,
        ],
        dtype=np.float32,
    )
    return np.clip(ownship, -10.0, 10.0)


class MTGuidanceTargetState:
    """单架飞机的惯性系锁存制导参考目标与闭环跟踪残差计算器（训练任务与 1v1 评估共用，兼容 mt_v1/mt_v2）。"""

    def __init__(self, spec: dict, sim):
        self.macro_steps = int(spec["macro_steps"])
        # 旧版 mt_v1 / mt_v2 model_config.json 未记录字段时默认回退 'ego' 与 False，保证历史权重 100% 兼容
        self.heading_frame = str(spec.get("heading_frame", "ego")).strip().lower()
        self.substep_live_los = bool(spec.get("substep_live_los", False)) and self.heading_frame == "los"
        self.latched_dpsi_deg: float | None = None
        self.alt_levels = np.asarray(spec["altitude_levels_m"], dtype=np.float64)
        self.hdg_levels = np.asarray(spec["heading_levels_deg"], dtype=np.float64)
        self.spd_levels = np.asarray(spec["speed_levels_mps"], dtype=np.float64)
        self.alt_low, self.alt_high = float(spec["altitude_limits_m"][0]), float(spec["altitude_limits_m"][1])
        self.spd_low, self.spd_high = float(spec["speed_limits_mps"][0]), float(spec["speed_limits_mps"][1])

        h0, psi0, u0 = sim.get_property_values([
            c.position_h_sl_m,
            c.attitude_psi_deg,
            c.velocities_u_mps,
        ])
        self.h_ref = float(np.clip(h0, self.alt_low, self.alt_high))
        self.psi_ref = float(psi0 % 360.0)
        self.u_ref = float(np.clip(u0, self.spd_low, self.spd_high))

    def normalized_error(self, sim) -> np.ndarray:
        """按当前本机实测状态实时重算与底层飞控前 3 维严格一致的归一化跟踪误差 [e_h, e_ψ, e_u]。"""
        h_cur, psi_cur, u_cur = sim.get_property_values([
            c.position_h_sl_m,
            c.attitude_psi_deg,
            c.velocities_u_mps,
        ])
        e_h = (self.h_ref - float(h_cur)) / 1000.0
        e_psi = np.deg2rad(in_range_deg(self.psi_ref - float(psi_cur)))
        e_u = (self.u_ref - float(u_cur)) / 340.0
        err = np.array([e_h, e_psi, e_u], dtype=np.float32)
        return np.clip(err, -10.0, 10.0)

    def observation(self, base_obs: np.ndarray, sim) -> np.ndarray:
        """无副作用地将 3 维剩余跟踪误差拼接到原版 15 维或 21 维外部观测末尾。"""
        base = np.asarray(base_obs, dtype=np.float32).reshape(-1)
        residual = self.normalized_error(sim)
        return np.clip(np.concatenate((base, residual), axis=0), -10.0, 10.0)

    def refresh_live_los(self, sim, env=None, agent_id: str | None = None) -> None:
        """在宏步内部子步 (5Hz) 基于最新退化雷达航迹实时刷新 ψ_LOS(t+k) + Δψ*，消除近距高速交汇的 0.6s 惯性视线滞后。"""
        if not self.substep_live_los or self.latched_dpsi_deg is None:
            return
        base_psi = measured_los_heading_deg(sim, env=env, agent_id=agent_id)
        self.psi_ref = float((base_psi + self.latched_dpsi_deg) % 360.0)

    def latch(self, action_indices, sim, env=None, agent_id: str | None = None) -> np.ndarray:
        """在宏步起点解码三维离散制导指令（mt_v2 航向锚定退化雷达视线角 ψ_LOS + Δψ*），更新并锁存参考目标。"""
        idx = np.asarray(action_indices, dtype=np.int64).reshape(-1)
        if idx.size < 3:
            raise ValueError(f"MT 高层制导动作至少包含 3 个离散索引，当前={idx.shape}")
        h_cur, psi_cur, u_cur = sim.get_property_values([
            c.position_h_sl_m,
            c.attitude_psi_deg,
            c.velocities_u_mps,
        ])
        dpsi_cmd = float(self.hdg_levels[idx[1]])
        if self.heading_frame == "los":
            base_psi = measured_los_heading_deg(sim, env=env, agent_id=agent_id)
            self.latched_dpsi_deg = dpsi_cmd
        else:
            base_psi = float(psi_cur)
            self.latched_dpsi_deg = None
        self.h_ref = float(np.clip(float(h_cur) + self.alt_levels[idx[0]], self.alt_low, self.alt_high))
        self.psi_ref = float((base_psi + dpsi_cmd) % 360.0)
        self.u_ref = float(np.clip(float(u_cur) + self.spd_levels[idx[2]], self.spd_low, self.spd_high))
        return self.normalized_error(sim)
