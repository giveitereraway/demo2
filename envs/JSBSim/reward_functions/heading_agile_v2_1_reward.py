"""V2.1 高机动空战飞控奖励：小角度严格对齐 V2 稳态精度，大角度松绑木桶项并激励大过载协调急转与防倒扣。"""
import math

from .reward_function_base import BaseRewardFunction
from ..core.catalog import Catalog as c


class HeadingAgileV2_1Reward(BaseRewardFunction):
    """转弯自适应解耦三轴跟踪奖励，支持换令时同步航向误差基准以准确计量物理转弯角速度。"""

    def __init__(self, config):
        super().__init__(config)
        self.dt = float(config.agent_interaction_steps) / float(config.sim_freq)
        self._prev_abs_heading = {}
        self.reward_item_names += [
            "v21_heading",
            "v21_altitude",
            "v21_speed",
            "v21_turn_rate_bonus",
            "v21_roll_cost",
            "v21_sideslip_cost",
            "v21_low_speed_cost",
        ]

    @staticmethod
    def axis(error: float, broad: float, fine: float) -> float:
        return 0.6 / (1.0 + (error / broad) ** 2) + 0.4 * math.exp(-((error / fine) ** 2))

    @staticmethod
    def turn_blend(heading_error_deg: float) -> float:
        """大航向误差混合因子：|e_ψ| <= 18° 时为 0（完全保持 V2 精确跟踪），>= 45° 时为 1（满过载急转）。"""
        return min(1.0, max(0.0, (abs(heading_error_deg) - 18.0) / 27.0))

    @classmethod
    def components(
        cls,
        heading_error: float,
        altitude_error: float,
        speed_error: float,
        roll_deg: float,
        u_mps: float,
        v_body_y_mps: float = 0.0,
        heading_conv_rate_dps: float = 0.0,
    ):
        beta = cls.turn_blend(heading_error)

        heading = cls.axis(heading_error, 35.0 + 45.0 * beta, 5.0)
        altitude = cls.axis(altitude_error, 450.0 + 250.0 * beta, 45.0 + 55.0 * beta)
        speed = cls.axis(speed_error, 45.0 + 25.0 * beta, 12.0 + 16.0 * beta)

        w_h = 0.35 + 0.30 * beta
        w_a = 0.40 - 0.20 * beta
        w_v = 0.25 - 0.10 * beta
        barrel_w = 0.40 - 0.28 * beta

        weighted = w_h * heading + w_a * altitude + w_v * speed
        tracking = (1.0 - barrel_w) * weighted + barrel_w * min(heading, altitude, speed)

        # 大角度急转阶段直接奖励朝向目标航向的真实收敛角速度（度/秒），解锁 7.5~8.5G 盘旋能力。
        rate_bonus = 0.18 * beta * math.tanh(max(0.0, heading_conv_rate_dps) / 16.0)

        # 平飞/爬升允许坡度至 98°；俯冲急转（e_h < -150m）允许斜扣至 128°，严防 >140° 倒扣失控掉高。
        dive_blend = min(1.0, max(0.0, (-altitude_error - 150.0) / 350.0))
        max_roll_deg = 98.0 + 30.0 * dive_blend
        level_roll_cost = 0.02 * (1.0 - beta) * (1.0 - math.exp(-((roll_deg / 40.0) ** 2)))
        over_bank_cost = 0.12 * (1.0 - math.exp(-((max(0.0, abs(roll_deg) - max_roll_deg) / 12.0) ** 2)))
        roll_cost = level_roll_cost + over_bank_cost

        # 急转阶段约束机体侧滑速度 v_body_y，实现低诱导阻力的协调转弯。
        sideslip_cost = 0.05 * beta * (1.0 - math.exp(-((v_body_y_mps / 8.0) ** 2)))
        speed_cost = 0.50 * min(1.0, (max(0.0, 165.0 - u_mps) / 30.0) ** 2)

        total = tracking + rate_bonus - roll_cost - sideslip_cost - speed_cost
        items = (heading, altitude, speed, rate_bonus, roll_cost, sideslip_cost, speed_cost)
        return total, items

    def sync_target(self, env) -> None:
        """在回合重置或目标指令更新后立即同步航向误差基准，避免换令跳变污染收敛角速度。"""
        for agent_id, sim in env.agents.items():
            self._prev_abs_heading[agent_id] = abs(float(sim.get_property_value(c.delta_heading)))

    def reset(self, task, env) -> None:
        self.sync_target(env)
        super().reset(task, env)

    def get_reward(self, task, env, agent_id: str) -> float:
        psi_err, h_err, v_err, roll_rad, u_mps, vy_mps = env.agents[agent_id].get_property_values([
            c.delta_heading,
            c.delta_altitude,
            c.delta_velocities_u,
            c.attitude_roll_rad,
            c.velocities_u_mps,
            c.velocities_v_mps,
        ])
        cur_abs_psi = abs(float(psi_err))
        prev_abs_psi = self._prev_abs_heading.get(agent_id, cur_abs_psi)
        conv_rate_dps = (prev_abs_psi - cur_abs_psi) / max(self.dt, 1e-6)
        self._prev_abs_heading[agent_id] = cur_abs_psi

        value, items = self.components(
            psi_err,
            h_err,
            v_err,
            math.degrees(roll_rad),
            u_mps,
            vy_mps,
            conv_rate_dps,
        )
        return self._process(value, agent_id, items)
