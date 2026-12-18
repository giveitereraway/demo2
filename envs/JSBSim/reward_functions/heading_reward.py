import math
from .reward_function_base import BaseRewardFunction
from ..core.catalog import Catalog as c


class HeadingReward(BaseRewardFunction):
    """
    Measure the difference between the current heading and the target heading
    """
    def __init__(self, config):
        super().__init__(config)
        self.agile = bool(getattr(config, "agile_heading_reward", False))
        self.reward_item_names = [self.__class__.__name__ + item for item in ['', '_heading', '_alt', '_roll', '_speed']]

    def _get_agile_reward(self, env, agent_id):
        """空战敏捷奖励：双尺度航向、自适应高度、急转放开滚转至 95° 并保护低速不失速。"""
        sim = env.agents[agent_id]
        d_hdg = abs(sim.get_property_value(c.delta_heading))
        d_alt = abs(sim.get_property_value(c.delta_altitude))
        d_vel = abs(sim.get_property_value(c.delta_velocities_u))
        roll_deg = abs(math.degrees(sim.get_property_value(c.attitude_roll_rad)))
        speed_u = sim.get_property_value(c.velocities_u_mps)

        heading_r = 0.5 * math.exp(-((d_hdg / 35.0) ** 2)) + 0.5 * math.exp(-((d_hdg / 5.0) ** 2))
        turn_blend = min(1.0, max(0.0, (d_hdg - 10.0) / 25.0))
        alt_scale = 45.0 + 75.0 * turn_blend
        alt_r = math.exp(-((d_alt / alt_scale) ** 2))
        level_roll_r = math.exp(-((roll_deg / 20.0) ** 2))
        turn_roll_r = 1.0 if roll_deg <= 95.0 else math.exp(-(((roll_deg - 95.0) / 15.0) ** 2))
        roll_r = (1.0 - turn_blend) * level_roll_r + turn_blend * turn_roll_r
        speed_r = math.exp(-((d_vel / 24.0) ** 2))
        stall_penalty = min(1.0, ((165.0 - speed_u) / 30.0) ** 2) if speed_u < 165.0 else 0.0

        reward = 0.45 * heading_r + 0.25 * alt_r + 0.20 * speed_r + 0.10 * roll_r - 0.50 * stall_penalty
        return self._process(reward, agent_id, (heading_r, alt_r, roll_r, speed_r))

    def get_reward(self, task, env, agent_id):
        """
        Reward is built as a geometric mean of scaled gaussian rewards for each relevant variable

        Args:
            task: task instance
            env: environment instance

        Returns:
            (float): reward
        """
        if self.agile:
            return self._get_agile_reward(env, agent_id)
        # scale越小，AI越“苛刻”地追求与目标一致

        heading_error_scale = 5.0  # degrees
        heading_r = math.exp(-((env.agents[agent_id].get_property_value(c.delta_heading) / heading_error_scale) ** 2))

        alt_error_scale = 15.24  # m
        alt_r = math.exp(-((env.agents[agent_id].get_property_value(c.delta_altitude) / alt_error_scale) ** 2))

        roll_error_scale = 0.35  # radians ~= 20 degrees
        roll_r = math.exp(-((env.agents[agent_id].get_property_value(c.attitude_roll_rad) / roll_error_scale) ** 2))

        speed_error_scale = 24  # mps (~10%)
        speed_r = math.exp(-((env.agents[agent_id].get_property_value(c.delta_velocities_u) / speed_error_scale) ** 2))

        reward = (heading_r * alt_r * roll_r * speed_r) ** (1 / 4)
        return self._process(reward, agent_id, (heading_r, alt_r, roll_r, speed_r))
