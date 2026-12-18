"""单机三轴跟踪奖励，误差按度、米、米每秒计。"""
import math

from .reward_function_base import BaseRewardFunction
from ..core.catalog import Catalog as c


class HeadingAgileV2Reward(BaseRewardFunction):
    def __init__(self, config):
        super().__init__(config)
        self.reward_item_names += [
            "v2_heading", "v2_altitude", "v2_speed", "v2_roll_cost", "v2_low_speed_cost",
        ]

    @staticmethod
    def axis(error, broad, fine):
        return 0.6 / (1 + (error / broad) ** 2) + 0.4 * math.exp(-(error / fine) ** 2)

    @classmethod
    def components(cls, heading_error, altitude_error, speed_error, roll_deg, u):
        heading = cls.axis(heading_error, 35, 5)
        altitude = cls.axis(altitude_error, 450, 45)
        speed = cls.axis(speed_error, 45, 12)
        weighted = 0.35 * heading + 0.40 * altitude + 0.25 * speed
        tracking = 0.6 * weighted + 0.4 * min(heading, altitude, speed)
        # 姿态代价不随航向误差改变。低速项仅使用机体前向速度。
        roll_cost = (0.02 * (1 - math.exp(-(roll_deg / 40) ** 2))
                     + 0.08 * (1 - math.exp(-(max(0, abs(roll_deg) - 95) / 15) ** 2)))
        speed_cost = 0.5 * min(1, (max(0, 165 - u) / 30) ** 2)
        return tracking - roll_cost - speed_cost, (heading, altitude, speed, roll_cost, speed_cost)

    def get_reward(self, task, env, agent_id):
        psi, h, v, roll, u = env.agents[agent_id].get_property_values([
            c.delta_heading, c.delta_altitude, c.delta_velocities_u,
            c.attitude_roll_rad, c.velocities_u_mps,
        ])
        value, items = self.components(psi, h, v, math.degrees(roll), u)
        return self._process(value, agent_id, items)
