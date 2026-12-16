"""60 Hz 连续级联 PID 领机自动驾驶控制器。

直接驱动 JSBSim F-16 的电传增稳（FBW）内环，按预定 (时间, 真航向, 海拔) 调度表
与目标速度飞行，不依赖任何强化学习权重，也不修改 envs/JSBSim/data/ 下的飞机配置。
"""

from __future__ import annotations

import math

import numpy as np

from envs.JSBSim.core.catalog import Catalog as c
from envs.JSBSim.utils.utils import in_range_deg

GRAVITY = 9.80665
# F-16 舵面输入通道，与 SingleCombatTask.action_var 保持一致。
LEADER_ACTION_VARS = (
    c.fcs_aileron_cmd_norm,
    c.fcs_elevator_cmd_norm,
    c.fcs_rudder_cmd_norm,
    c.fcs_throttle_cmd_norm,
)


def route_reference(time_sec: float, route) -> tuple[float, float, float, float]:
    """按时间对航线调度表线性插值，返回 (真航向°, 海拔m, 航向变化率°/s, 爬升率m/s)。"""
    times, headings, altitudes = zip(*route)
    heading = float(np.interp(time_sec, times, headings))
    altitude = float(np.interp(time_sec, times, altitudes))
    if len(route) < 2 or time_sec < times[0] or time_sec >= times[-1]:
        return heading, altitude, 0.0, 0.0
    index = int(np.searchsorted(times, time_sec, side="right")) - 1
    index = max(0, min(index, len(route) - 2))
    span = float(times[index + 1] - times[index])
    if span <= 0.0:
        return heading, altitude, 0.0, 0.0
    heading_rate = float(headings[index + 1] - headings[index]) / span
    climb_rate = float(altitudes[index + 1] - altitudes[index]) / span
    return heading, altitude, heading_rate, climb_rate


class LeaderPIDController:
    """面向 JSBSim F-16 的 60 Hz 连续三轴级联 PID 领机控制器。

    利用 f16.xml 自带的滚转速率、俯仰速率/过载限制与偏航阻尼电传内环：
    - 横侧向：航向误差 + 航线转弯率前馈 -> 升力门控协调滚转角（限幅 ±68°）-> 副翼指令；
    - 纵向：海拔误差 + 爬升率前馈 -> 航迹角闭环 + 协调转弯俯仰率补偿 -> 升降舵指令；
    - 速度：机体前向速度 PI + 航迹角前馈 -> 油门指令；方向舵交由自带偏航阻尼归零。
    """

    def __init__(
        self,
        dt: float = 1.0 / 60.0,
        max_bank_deg: float = 68.0,
        max_bank_rate_dps: float = 45.0,
        max_climb_mps: float = 90.0,
        max_descent_mps: float = 100.0,
        max_gamma_deg: float = 30.0,
        max_gamma_rate_dps: float = 12.0,
    ) -> None:
        self.dt = float(dt)
        self.max_bank_rad = math.radians(max_bank_deg)
        self.max_bank_rate_rad = math.radians(max_bank_rate_dps)
        self.max_climb_mps = float(max_climb_mps)
        self.max_descent_mps = float(max_descent_mps)
        self.max_gamma_rad = math.radians(max_gamma_deg)
        self.max_gamma_rate_rad = math.radians(max_gamma_rate_dps)
        self.reset()

    def reset(self) -> None:
        """清空积分器与速率限制内部状态。"""
        self._bank_cmd = 0.0
        self._gamma_cmd = 0.0
        self._gamma_int = 0.0
        self._alt_int = 0.0
        self._speed_int = 0.0

    def compute(
        self,
        aircraft,
        target_heading_deg: float,
        target_altitude_m: float,
        target_speed_mps: float,
        ff_heading_rate_dps: float = 0.0,
        ff_climb_rate_mps: float = 0.0,
    ) -> np.ndarray:
        """根据当前领机状态与目标参考，计算连续飞控指令 [aileron, elevator, rudder, throttle]。"""
        alt_m, psi_deg, roll_rad, pitch_rad, u_mps, p_rad_s, q_rad_s, nz_raw = aircraft.get_property_values(
            [
                c.position_h_sl_m,
                c.attitude_psi_deg,
                c.attitude_roll_rad,
                c.attitude_pitch_rad,
                c.velocities_u_mps,
                c.velocities_p_rad_sec,
                c.velocities_q_rad_sec,
                c.accelerations_n_pilot_z_norm,
            ]
        )
        vel = aircraft.get_velocity()
        vz_mps = float(vel[2])
        v_true = max(float(np.linalg.norm(vel)), 100.0)
        gamma_rad = math.asin(float(np.clip(vz_mps / v_true, -0.95, 0.95)))
        cos_gamma = math.cos(gamma_rad)

        # 1. 横侧向：航向误差 + 航线前馈转弯率 -> 升力门控协调滚转角（限幅 ±68°）-> 副翼指令。
        # 下推改平接近零升力/负过载时，门控自动放平机翼，避免横滚引起航向反向漂移。
        heading_err_rad = math.radians(float(in_range_deg(target_heading_deg - psi_deg)))
        psi_dot_cmd = math.radians(ff_heading_rate_dps) + 0.35 * heading_err_rad
        lift_gate = float(np.clip((-nz_raw - 0.1) / 0.5, 0.0, 1.0))
        raw_bank_cmd = math.atan2(v_true * psi_dot_cmd, GRAVITY) * lift_gate
        raw_bank_cmd = float(np.clip(raw_bank_cmd, -self.max_bank_rad, self.max_bank_rad))
        max_bank_step = self.max_bank_rate_rad * self.dt
        self._bank_cmd += float(np.clip(raw_bank_cmd - self._bank_cmd, -max_bank_step, max_bank_step))

        # f16.xml 滚转内环为 aileron_cmd ≈ p_cmd / pi，辅以滚转角速率阻尼抑制超调。
        bank_err = self._bank_cmd - roll_rad
        p_cmd = 3.0 * bank_err - 0.15 * p_rad_s
        aileron_cmd = float(np.clip(p_cmd / math.pi, -0.65, 0.65))

        # 2. 纵向：海拔误差 + 爬升率前馈 -> 航迹角闭环 + 协调转弯俯仰率前馈 -> 升降舵指令。
        alt_err = target_altitude_m - alt_m
        self._alt_int = float(np.clip(self._alt_int + alt_err * self.dt, -400.0, 400.0))
        vz_cmd = ff_climb_rate_mps + 0.35 * alt_err + 0.02 * self._alt_int
        vz_cmd = float(np.clip(vz_cmd, -self.max_descent_mps, self.max_climb_mps))

        raw_gamma_cmd = math.asin(float(np.clip(vz_cmd / v_true, -0.6, 0.6)))
        raw_gamma_cmd = float(np.clip(raw_gamma_cmd, -self.max_gamma_rad, self.max_gamma_rad))
        max_gamma_step = self.max_gamma_rate_rad * self.dt
        self._gamma_cmd += float(np.clip(raw_gamma_cmd - self._gamma_cmd, -max_gamma_step, max_gamma_step))

        gamma_err = self._gamma_cmd - gamma_rad
        gamma_dot_cmd = 1.4 * gamma_err + 0.30 * self._gamma_int

        cos_roll = max(math.cos(roll_rad), 0.30)
        sin_roll = math.sin(roll_rad)
        q_turn_ff = (GRAVITY * cos_gamma * math.tan(roll_rad) * sin_roll) / v_true
        q_cmd = gamma_dot_cmd / cos_roll + q_turn_ff
        delta_g_ff = (cos_gamma / cos_roll + v_true * gamma_dot_cmd / (GRAVITY * cos_roll)) - math.cos(pitch_rad) * math.cos(roll_rad)

        # f16.xml 俯仰通道负值为拉杆抬头，限制操纵幅度在 [-0.55, 0.24] 保证平滑与安全过载。
        raw_elevator = -6.2 * q_cmd + 0.02 * delta_g_ff - 0.40 * (q_cmd - q_rad_s)
        elevator_cmd = float(np.clip(raw_elevator, -0.55, 0.24))
        if (-0.55 < raw_elevator < 0.24) or (raw_elevator <= -0.55 and gamma_err < 0.0) or (raw_elevator >= 0.24 and gamma_err > 0.0):
            self._gamma_int = float(np.clip(self._gamma_int + gamma_err * self.dt, -0.5, 0.5))

        # 3. 速度：机体前向速度 PI + 航迹角前馈，油门限制在 Catalog 合法区间 [0.0, 0.9]。
        speed_err = target_speed_mps - u_mps
        # 20000 ft、252 m/s 平飞基准油门约 0.42（f16.xml 内增益 2 对应约 0.84 推力）。
        raw_throttle = 0.42 + 0.025 * speed_err + 0.006 * self._speed_int + 0.75 * math.sin(gamma_rad)
        throttle_cmd = float(np.clip(raw_throttle, 0.0, 0.9))
        if (0.0 < raw_throttle < 0.9) or (raw_throttle <= 0.0 and speed_err > 0.0) or (raw_throttle >= 0.9 and speed_err < 0.0):
            self._speed_int = float(np.clip(self._speed_int + speed_err * self.dt, -80.0, 80.0))

        return np.array([aileron_cmd, elevator_cmd, 0.0, throttle_cmd], dtype=np.float64)
