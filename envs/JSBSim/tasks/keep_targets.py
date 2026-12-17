"""无武器分层场景的目标状态。训练与独立评估使用同一套时序和物理单位。"""
import hashlib

import numpy as np

from ..core.catalog import Catalog as c
from ..utils.utils import in_range_deg


SCENARIO = "1v1/NoWeapon/HierarchySelfplayKeep"
VERSION = "keep_v1"
KEEP = (5, 5, 3)
# 初始单轴 KEEP 先验概率（由 0.70 下调至 0.40，使三轴同时 KEEP 的联合先验从 34.3% 降至 6.4%，提升早期探索与垂直机动活性）
INITIAL_KEEP_PROB = 0.40
FEEDBACK = ("altitude_error", "heading_error", "u_error", "altitude_age", "heading_age", "u_age")
SCALE = np.array([1000., 180. / np.pi, 340.])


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


def metadata(config, lowlevel):
    if lowlevel is None:
        raise ValueError("KEEP 需要加载有效的底层飞控策略")
    return dict(version=VERSION, feedback=list(FEEDBACK), keep=list(KEEP),
                grid=[v.tolist() for v in grid(config)], lowlevel_sha256=fingerprint(lowlevel.state_dict()))


def measurements(sim):
    return np.asarray(sim.get_property_values(
        [c.position_h_sl_m, c.attitude_psi_deg, c.velocities_u_mps]), dtype=float)


class TargetState:
    def __init__(self, levels, sim):
        self.levels = levels
        self.target = measurements(sim)
        self.written = np.full(3, sim.get_sim_time(), dtype=float)
        self.last_change = np.zeros(3)

    def error(self, current):
        delta = self.target - current
        delta[1] = in_range_deg(delta[1])
        return np.clip(delta / SCALE, -10., 10.).astype(np.float32)

    def observation(self, raw, sim):
        elapsed = np.maximum(0., sim.get_sim_time() - self.written)
        return np.concatenate((raw[:15], self.error(measurements(sim)), elapsed / (1. + elapsed))).astype(np.float32)

    def update(self, action, sim):
        current = measurements(sim)
        previous = self.target.copy()
        for axis, (index, levels) in enumerate(zip(action, self.levels)):
            if index == len(levels):
                continue
            if not 0 <= index < len(levels) or int(index) != index:
                raise ValueError(f"子目标索引越界 {action}")
            self.target[axis] = current[axis] + levels[int(index)]
            self.written[axis] = sim.get_sim_time()
        self.target[1] %= 360.
        self.last_change = self.target - previous
        self.last_change[1] = in_range_deg(self.last_change[1])
        return self.error(current)


def random_fraction(progress):
    """前 20% 从 0 升至 0.5，至 60% 升至 1。"""
    return float(np.interp(progress, [0., .2, .6], [0., .5, 1.]))
