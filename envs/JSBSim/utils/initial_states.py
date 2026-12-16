"""训练与评估共享的双机初态采样，导入时不加载仿真器。"""
from typing import Dict, List, Tuple


DEFAULT_DISTANCE_M = (4576.0, 6576.0)
DEFAULT_INITIAL_CONFIG = {
    "distance_m": list(DEFAULT_DISTANCE_M),  # 初始水平距离
    "center_north_m": [-1500.0, 1500.0],  # 两机连线中心点相对战场中心的北向偏移
    "center_east_m": [-1500.0, 1500.0],  # 两机连线中心点相对战场中心的东向偏移
    "altitude_ft": [18000.0, 26000.0],  # 两机平均初始高度（留出低空机动裕度）
    "altitude_difference_ft": [-2000.0, 2000.0],  # 两机高度差
    "speed_fps": [650.0, 950.0],  # 双方初始速度范围
    # 与 partial_observability_gru_eval.py 一致：mixed 按迎头(40%)、交叉(40%)、随机航向(20%)抽样。
    "heading_mode": "mixed",  # mixed / head_on / tail_chase / crossing / random
    "heading_noise_deg": 20.0,  # 航向扰动角度
}


def config_range(config: Dict[str, object], key: str, default: Tuple[float, float]) -> Tuple[float, float]:
    """从配置中读取 [min, max] 范围；单个数值会被视为固定值。"""
    value = config.get(key)
    if value is None:
        value = default
    if isinstance(value, (int, float)):
        return float(value), float(value)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return float(value[0]), float(value[1])
    raise ValueError(f"随机初始态配置 {key} 必须是单个数值或长度为 2 的范围，当前值={value}")


def sample_uniform(rng, config: Dict[str, object], key: str, default: Tuple[float, float]) -> float:
    low, high = config_range(config, key, default)
    if low > high:
        raise ValueError(f"随机初始态配置 {key} 下界不能大于上界: {low} > {high}")
    return float(rng.uniform(low, high))


def wrap_heading_deg(value: float) -> float:
    """把航向角约束到 [0, 360) deg。"""
    return float(value % 360.0)


def noisy_heading_deg(rng, base_heading_deg: float, noise_deg: float) -> float:
    return wrap_heading_deg(base_heading_deg + float(rng.uniform(-noise_deg, noise_deg)))


MIXED_HEADING_MODES: Tuple[str, ...] = ("head_on", "crossing", "random")
MIXED_HEADING_WEIGHTS: Tuple[float, ...] = (0.4, 0.4, 0.2)


def sample_heading_pair(rng, bearing_deg: float, config: Dict[str, object]) -> Tuple[float, float, str]:
    """根据交战几何采样双方初始航向。"""
    mode = str(config.get("heading_mode", "mixed")).lower()
    if mode == "mixed":
        mode = str(rng.choice(MIXED_HEADING_MODES, p=MIXED_HEADING_WEIGHTS))

    noise_deg = float(config.get("heading_noise_deg", 20.0))
    if mode == "head_on":
        a_heading = noisy_heading_deg(rng, bearing_deg, noise_deg)
        b_heading = noisy_heading_deg(rng, bearing_deg + 180.0, noise_deg)
    elif mode == "tail_chase":
        a_heading = noisy_heading_deg(rng, bearing_deg, noise_deg)
        b_heading = noisy_heading_deg(rng, bearing_deg, noise_deg)
    elif mode == "crossing":
        sign = float(rng.choice([-1.0, 1.0]))
        a_heading = noisy_heading_deg(rng, bearing_deg + sign * 90.0, noise_deg)
        b_heading = noisy_heading_deg(rng, bearing_deg - sign * 90.0, noise_deg)
    elif mode == "random":
        a_heading = float(rng.uniform(0.0, 360.0))
        b_heading = float(rng.uniform(0.0, 360.0))
    else:
        raise ValueError(f"未知 heading_mode: {mode}")
    return a_heading, b_heading, mode


def sample_random_initial_states(
    env,
    base_init_states: List[Dict[str, object]],
    config: Dict[str, object],
    default_distance=DEFAULT_DISTANCE_M,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """为 1v1 每局生成新的初始交战几何。"""
    if len(base_init_states) != 2:
        raise ValueError("随机初始态采样目前只支持 1v1 两架飞机。")
    import numpy as np
    from .utils import NEU2LLA

    rng = env.np_random
    horizontal_distance_m = sample_uniform(
        rng, config, "distance_m", default_distance
    )
    center_north_m = sample_uniform(rng, config, "center_north_m", (-1500.0, 1500.0))
    center_east_m = sample_uniform(rng, config, "center_east_m", (-1500.0, 1500.0))
    altitude_ft = sample_uniform(rng, config, "altitude_ft", (18000.0, 26000.0))
    altitude_difference_ft = sample_uniform(
        rng, config, "altitude_difference_ft", (-2000.0, 2000.0)
    )
    a_speed_fps = sample_uniform(rng, config, "speed_fps", (650.0, 950.0))
    b_speed_fps = sample_uniform(rng, config, "speed_fps", (650.0, 950.0))

    bearing_rad = float(rng.uniform(0.0, 2.0 * np.pi))
    bearing_deg = wrap_heading_deg(np.rad2deg(bearing_rad))
    direction_ne = np.array([np.cos(bearing_rad), np.sin(bearing_rad)], dtype=np.float64)
    half_distance = horizontal_distance_m / 2.0

    a_ne = np.array([center_north_m, center_east_m], dtype=np.float64) - direction_ne * half_distance
    b_ne = np.array([center_north_m, center_east_m], dtype=np.float64) + direction_ne * half_distance
    a_alt_ft = altitude_ft - altitude_difference_ft / 2.0
    b_alt_ft = altitude_ft + altitude_difference_ft / 2.0
    a_alt_m = a_alt_ft * 0.3048
    b_alt_m = b_alt_ft * 0.3048

    a_lon, a_lat, _ = NEU2LLA(
        a_ne[0], a_ne[1], a_alt_m, env.center_lon, env.center_lat, env.center_alt
    )
    b_lon, b_lat, _ = NEU2LLA(
        b_ne[0], b_ne[1], b_alt_m, env.center_lon, env.center_lat, env.center_alt
    )
    a_heading_deg, b_heading_deg, geometry_mode = sample_heading_pair(rng, bearing_deg, config)

    init_states = [state.copy() for state in base_init_states]
    sampled_values = [
        (a_lon, a_lat, a_alt_ft, a_heading_deg, a_speed_fps),
        (b_lon, b_lat, b_alt_ft, b_heading_deg, b_speed_fps),
    ]
    for init_state, (lon, lat, alt_ft, heading_deg, speed_fps) in zip(init_states, sampled_values):
        init_state.update(
            {
                "ic_long_gc_deg": float(lon),
                "ic_lat_geod_deg": float(lat),
                "ic_h_sl_ft": float(alt_ft),
                "ic_psi_true_deg": float(heading_deg),
                "ic_u_fps": float(speed_fps),
                "ic_v_fps": 0.0,
                "ic_w_fps": 0.0,
                "ic_p_rad_sec": 0.0,
                "ic_q_rad_sec": 0.0,
                "ic_r_rad_sec": 0.0,
                "ic_roc_fpm": 0.0,
            }
        )

    return init_states, {
        "init_geometry_mode": geometry_mode,
        "sampled_horizontal_distance_m": float(horizontal_distance_m),
        "init_bearing_deg": float(bearing_deg),
    }
