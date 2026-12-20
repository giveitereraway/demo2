"""V2.2 高机动近距格斗飞控奖励：小角度保持 V2 稳态瞄准精度，大角度彻底松绑木桶项、去除侧滑惩罚并放宽 118°/145° 斜扣坡度上限。"""
import math

from .reward_function_base import BaseRewardFunction
from ..core.catalog import Catalog as c


class HeadingAgileV2_2Reward(BaseRewardFunction):
    """高度感知防触地斜扣急转三轴跟踪奖励，解锁 F-16 大迎角方向舵助转与斜扣切半径能力。"""

    def __init__(self, config):
        super().__init__(config)
        self.dt = float(config.agent_interaction_steps) / float(config.sim_freq)
        self._prev_abs_heading = {}
        self.reward_item_names += [
            "v22_heading",
            "v22_altitude",
            "v22_speed",
            "v22_turn_rate_bonus",
            "v22_roll_cost",
            "v22_low_speed_cost",
        ]

    @staticmethod
    def axis(error: float, broad: float, fine: float) -> float:
        return 0.6 / (1.0 + (error / broad) ** 2) + 0.4 * math.exp(-((error / fine) ** 2))

    @staticmethod
    def turn_blend(heading_error_deg: float) -> float:
        """大航向误差混合因子：|e_ψ| <= 15°（火炮杀伤锥内）为 0，>= 40° 为 1（满过载格斗急转）。"""
        return min(1.0, max(0.0, (abs(heading_error_deg) - 15.0) / 25.0))

    @classmethod
    def components(
        cls,
        heading_error: float,
        altitude_error: float,
        speed_error: float,
        roll_deg: float,
        u_mps: float,
        altitude_m: float = 6000.0,
        heading_conv_rate_dps: float = 0.0,
    ):
        beta = cls.turn_blend(heading_error)

        heading = cls.axis(heading_error, 35.0 + 45.0 * beta, 5.0)
        altitude = cls.axis(altitude_error, 450.0 + 350.0 * beta, 45.0 + 75.0 * beta)
        speed = cls.axis(speed_error, 45.0 + 35.0 * beta, 12.0 + 20.0 * beta)

        # 大角度急转阶段完全松绑 min(H,A,V) 木桶项，允许瞬时能量置换换取极限指向角速度
        w_h = 0.35 + 0.47 * beta
        w_a = 0.40 - 0.30 * beta
        w_v = 0.25 - 0.17 * beta
        barrel_w = 0.40 * (1.0 - beta)

        weighted = w_h * heading + w_a * altitude + w_v * speed
        tracking = (1.0 - barrel_w) * weighted + barrel_w * min(heading, altitude, speed)

        # 强化大角度朝向目标航向的收敛角速度激励，去除侧滑惩罚以解锁大迎角协调/助转方向舵
        rate_bonus = 0.32 * beta * math.tanh(max(0.0, heading_conv_rate_dps) / 20.0)

        # 中高空（>=3450m）允许平飞急转坡度至 118°、俯冲斜扣至 145°；近地（<=3000m）自动收紧至 92°~108° 防倒扣触地
        dive_blend = min(1.0, max(0.0, (-altitude_error - 80.0) / 320.0))
        max_roll_high = 118.0 + 27.0 * dive_blend
        max_roll_low = 92.0 + 16.0 * dive_blend
        low_deck_guard = min(1.0, max(0.0, (3450.0 - altitude_m) / 450.0))
        max_roll_deg = (1.0 - low_deck_guard) * max_roll_high + low_deck_guard * max_roll_low

        level_roll_cost = 0.02 * (1.0 - beta) * (1.0 - math.exp(-((roll_deg / 40.0) ** 2)))
        over_bank_cost = 0.15 * (1.0 - math.exp(-((max(0.0, abs(roll_deg) - max_roll_deg) / 12.0) ** 2)))
        roll_cost = level_roll_cost + over_bank_cost

        # 失速保护阈值下移至 150 m/s，完整支持高层 160 m/s 交汇满收油门切最小盘旋半径
        speed_cost = 0.50 * min(1.0, (max(0.0, 150.0 - u_mps) / 30.0) ** 2)

        total = tracking + rate_bonus - roll_cost - speed_cost
        items = (heading, altitude, speed, rate_bonus, roll_cost, speed_cost)
        return total, items

    def sync_target(self, env) -> None:
        """在回合重置或目标指令更新后立即同步航向误差基准，避免换令跳变污染收敛角速度。"""
        for agent_id, sim in env.agents.items():
            self._prev_abs_heading[agent_id] = abs(float(sim.get_property_value(c.delta_heading)))

    def reset(self, task, env) -> None:
        self.sync_target(env)
        super().reset(task, env)

    def get_reward(self, task, env, agent_id: str) -> float:
        psi_err, h_err, v_err, roll_rad, u_mps, h_m = env.agents[agent_id].get_property_values([
            c.delta_heading,
            c.delta_altitude,
            c.delta_velocities_u,
            c.attitude_roll_rad,
            c.velocities_u_mps,
            c.position_h_sl_m,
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
            h_m,
            conv_rate_dps,
        )
        return self._process(value, agent_id, items)
