"""无武器分层场景的目标状态。训练与独立评估使用同一套时序和物理单位。"""
import hashlib

import numpy as np

from ..core.catalog import Catalog as c
from ..utils.utils import in_range_deg, parse_config


SCENARIO = "1v1/NoWeapon/HierarchySelfplayKeep"
HOLD_SCENARIO = "1v1/NoWeapon/HierarchySelfplayKeepHold"
V2_SCENARIO = "1v1/NoWeapon/HierarchySelfplayKeepHoldV2"
SCENARIOS = (SCENARIO, HOLD_SCENARIO, V2_SCENARIO)
VERSION = "keep_v1"
KEEP = (5, 5, 3)
# 初始单轴 KEEP 先验概率（由 0.70 下调至 0.40，使三轴同时 KEEP 的联合先验从 34.3% 降至 6.4%，提升早期探索与垂直机动活性）
INITIAL_KEEP_PROB = 0.40
FEEDBACK = ("altitude_error", "heading_error", "u_error", "altitude_age", "heading_age", "u_age")
HOLD_FEEDBACK = FEEDBACK + ("altitude_lock_remaining",)
ALTITUDE_LOCK_OBS_INDEX = 21
HOLD_TIME_EPS = 1e-6
SCALE = np.array([1000., 180. / np.pi, 340.])


def is_keep_scenario(scenario_name) -> bool:
    return scenario_name in SCENARIOS


def altitude_hold_seconds(config) -> float:
    raw = getattr(config, "altitude_hold_seconds", 0.0)
    hold_s = 0.0 if raw is None else float(raw)
    if not np.isfinite(hold_s) or hold_s < 0.0:
        raise ValueError(f"altitude_hold_seconds 必须为非负有限数值，当前={raw}")
    return hold_s


def feedback_fields(config):
    return HOLD_FEEDBACK if altitude_hold_seconds(config) > 0.0 else FEEDBACK


def obs_dim(config) -> int:
    return 15 + len(feedback_fields(config))


def fingerprint(weights):
    """按参数内容计算指纹，避免同一权重另存文件后压缩包字节发生变化。"""
    digest = hashlib.sha256()
    for key, value in sorted(weights.items()):
        digest.update(f"{key}:{value.dtype}:{tuple(value.shape)};".encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def grid(config):
    result = (
        np.asarray(config.subgoal_altitude_levels, dtype=float) * 1000.,
        np.asarray(config.subgoal_heading_levels_deg, dtype=float),
        np.asarray(config.subgoal_velocity_levels, dtype=float) * 340.,
    )
    if (getattr(config, "subgoal_interface", None) != VERSION or config.task != "hierarchical_singlecombat"
            or getattr(config, "use_artillery", False) or getattr(config, "use_baseline", False)
            or any(v.shape != (n,) or not np.isfinite(v).all() or 0 not in v for v, n in zip(result, KEEP))):
        raise ValueError("无武器 KEEP 场景的版本或三轴档位不匹配")
    return result


def target_limits(config):
    """V2 边界只在单机场景定义，旧 KEEP 与 KeepHold 不限幅。"""
    if getattr(config, "task", None) != "heading_agile_v2":
        profile = getattr(config, "target_profile", None)
        if profile is None:
            return None
        if profile != "heading_agile_v2":
            raise ValueError(f"未知目标边界配置 {profile}")
        config = parse_config("1/heading_agile_v2")
    limits = np.asarray([config.v2_altitude_limits_m, config.v2_speed_limits_mps], dtype=float)
    if limits.shape != (2, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("高度和前向速度目标边界必须为递增的有限数对")
    return tuple(map(tuple, limits.tolist()))


def bounded(value, limits):
    return min(max(value, limits[0]), limits[1])


def metadata(config, lowlevel):
    if lowlevel is None:
        raise ValueError("KEEP 需要加载有效的底层飞控策略")
    hold_s = altitude_hold_seconds(config)
    info = dict(version=VERSION, feedback=list(feedback_fields(config)), keep=list(KEEP),
                grid=[v.tolist() for v in grid(config)], lowlevel_sha256=fingerprint(lowlevel.state_dict()))
    if hold_s > 0.0:
        info["altitude_hold_seconds"] = hold_s
        info["altitude_lock_obs_index"] = ALTITUDE_LOCK_OBS_INDEX
    limits = target_limits(config)
    if limits is not None:
        info["target_profile"] = config.target_profile
        info["target_limits_m_mps"] = [list(pair) for pair in limits]
    return info


def measurements(sim):
    return np.asarray(sim.get_property_values(
        [c.position_h_sl_m, c.attitude_psi_deg, c.velocities_u_mps]), dtype=float)


class TargetState:
    def __init__(self, levels, sim, altitude_hold_s=0.0, *, limits=None):
        hold_s = float(altitude_hold_s)
        if not np.isfinite(hold_s) or hold_s < 0.0:
            raise ValueError(f"altitude_hold_s 必须为非负有限数值，当前={altitude_hold_s}")
        self.levels = levels
        self.altitude_hold_s = hold_s
        now = float(sim.get_sim_time())
        self.target = measurements(sim)
        self.limits = limits
        self._bound_target()
        self.written = np.full(3, now, dtype=float)
        # 首步 t=0 默认未锁定，允许立即下发第一条高度目标指令。
        self.altitude_unlock_time = now
        self.last_change = np.zeros(3)

    def _bound_target(self):
        if self.limits is not None:
            self.target[0] = bounded(self.target[0], self.limits[0])
            self.target[2] = bounded(self.target[2], self.limits[1])

    def error(self, current):
        delta = self.target - current
        delta[1] = in_range_deg(delta[1])
        return np.clip(delta / SCALE, -10., 10.).astype(np.float32)

    def altitude_lock_remaining(self, sim) -> float:
        """返回高度轴剩余锁定比例 [0, 1]，0 表示当前可改写，>0 表示处于 3 s 保持期内。"""
        if self.altitude_hold_s <= 0.0:
            return 0.0
        remaining = self.altitude_unlock_time - float(sim.get_sim_time())
        if remaining <= HOLD_TIME_EPS:
            return 0.0
        return float(min(1.0, remaining / self.altitude_hold_s))

    def is_altitude_locked(self, sim) -> bool:
        return self.altitude_lock_remaining(sim) > 0.0

    def unlock_altitude(self, sim) -> None:
        self.altitude_unlock_time = float(sim.get_sim_time())

    def observation(self, raw, sim):
        elapsed = np.maximum(0., sim.get_sim_time() - self.written)
        parts = [raw[:15], self.error(measurements(sim)), elapsed / (1. + elapsed)]
        if self.altitude_hold_s > 0.0:
            parts.append(np.array([self.altitude_lock_remaining(sim)], dtype=float))
        return np.concatenate(parts).astype(np.float32)

    def update(self, action, sim):
        current = measurements(sim)
        previous = self.target.copy()
        now = float(sim.get_sim_time())
        if self.is_altitude_locked(sim) and int(action[0]) != len(self.levels[0]):
            raise ValueError(f"高度轴处于保持锁定期，只能执行 KEEP，收到动作 {action}")
        for axis, (index, levels) in enumerate(zip(action, self.levels)):
            if index == len(levels):
                continue
            if not 0 <= index < len(levels) or int(index) != index:
                raise ValueError(f"子目标索引越界 {action}")
            self.target[axis] = current[axis] + levels[int(index)]
            self.written[axis] = now
            # 所有非 KEEP 高度写入（含 0 m 改平）均触发高度保持锁定。
            if axis == 0 and self.altitude_hold_s > 0.0:
                self.altitude_unlock_time = now + self.altitude_hold_s
        self.target[1] %= 360.
        # 先限幅绝对目标，再计算实际改写量、策略反馈和底层跟踪误差。
        self._bound_target()
        self.last_change = self.target - previous
        self.last_change[1] = in_range_deg(self.last_change[1])
        return self.error(current)


def random_fraction(progress):
    """前 20% 从 0 升至 0.5，至 60% 升至 1。"""
    return float(np.interp(progress, [0., .2, .6], [0., .5, 1.]))
