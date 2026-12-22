import numpy as np
from gymnasium import spaces
from collections import deque

from .singlecombat_task import (
    SingleCombatTask,
    HierarchicalSingleCombatTask,
    MTSingleCombatTask,
    TacticalActionTranslator,
    TacticalHierarchicalSingleCombatTask,
    _get_enemy_radar_track,
)
from . import mt_guidance_targets
from ..reward_functions import AltitudeReward, PostureReward, MissilePostureReward, EventDrivenReward, ShootPenaltyReward
from ..core.simulatior import MissileSimulator
from ..utils.utils import LLA2NEU, get_AO_TA_R


class SingleCombatDodgeMissileTask(SingleCombatTask):
    """This task aims at training agent to dodge missile attacking
    """
    def __init__(self, config):
        super().__init__(config)

        self.max_attack_angle = getattr(self.config, 'max_attack_angle', 180)
        self.max_attack_distance = getattr(self.config, 'max_attack_distance', np.inf)
        self.min_attack_interval = getattr(self.config, 'min_attack_interval', 125)
        self.reward_functions = [
            PostureReward(self.config),
            MissilePostureReward(self.config),
            AltitudeReward(self.config),
            EventDrivenReward(self.config)
        ]

    def load_observation_space(self):
        self.observation_space = spaces.Box(low=-10, high=10., shape=(21,))

    def get_obs(self, env, agent_id):
        """
        Convert simulation states into the format of observation_space

        ------
        Returns: (np.ndarray)
        - ego info
            - [0] ego altitude           (unit: 5km)
            - [1] ego_roll_sin
            - [2] ego_roll_cos
            - [3] ego_pitch_sin
            - [4] ego_pitch_cos
            - [5] ego v_body_x           (unit: mh)
            - [6] ego v_body_y           (unit: mh)
            - [7] ego v_body_z           (unit: mh)
            - [8] ego_vc                 (unit: mh)
        - relative enm info
            - [9] delta_v_body_x         (unit: mh)
            - [10] delta_altitude        (unit: km)
            - [11] ego_AO                (unit: rad) [0, pi]
            - [12] ego_TA                (unit: rad) [0, pi]
            - [13] relative distance     (unit: 10km)
            - [14] side_flag             1 or 0 or -1
        - relative missile info
            - [15] delta_v_body_x
            - [16] delta altitude
            - [17] ego_AO
            - [18] ego_TA
            - [19] relative distance
            - [20] side flag
        """
        norm_obs = np.zeros(21)
        ego_obs_list = np.array(env.agents[agent_id].get_property_values(self.state_var))
        enm_obs_list = np.array(env.agents[agent_id].enemies[0].get_property_values(self.state_var))
        # (0) extract feature: [north(km), east(km), down(km), v_n(mh), v_e(mh), v_d(mh)]
        ego_cur_ned = LLA2NEU(*ego_obs_list[:3], env.center_lon, env.center_lat, env.center_alt)
        enm_cur_ned = LLA2NEU(*enm_obs_list[:3], env.center_lon, env.center_lat, env.center_alt)
        ego_feature = np.array([*ego_cur_ned, *ego_obs_list[6:9]])
        enm_feature = np.array([*enm_cur_ned, *enm_obs_list[6:9]])
        enm_v_body_x = enm_obs_list[9]
        enm_alt_m = enm_obs_list[2]
        radar_track = _get_enemy_radar_track(env, agent_id)
        if radar_track is not None:
            enm_feature = np.array([
                radar_track[0], radar_track[1], radar_track[2],
                radar_track[4], radar_track[5], radar_track[6],
            ])
            enm_v_body_x = radar_track[7]
            enm_alt_m = radar_track[3]
        # (1) ego info normalization
        norm_obs[0] = ego_obs_list[2] / 5000
        norm_obs[1] = np.sin(ego_obs_list[3])
        norm_obs[2] = np.cos(ego_obs_list[3])
        norm_obs[3] = np.sin(ego_obs_list[4])
        norm_obs[4] = np.cos(ego_obs_list[4])
        norm_obs[5] = ego_obs_list[9] / 340
        norm_obs[6] = ego_obs_list[10] / 340
        norm_obs[7] = ego_obs_list[11] / 340
        norm_obs[8] = ego_obs_list[12] / 340
        # (2) relative enm info
        ego_AO, ego_TA, R, side_flag = get_AO_TA_R(ego_feature, enm_feature, return_side=True)
        norm_obs[9] = (enm_v_body_x - ego_obs_list[9]) / 340
        norm_obs[10] = (enm_alt_m - ego_obs_list[2]) / 1000
        norm_obs[11] = ego_AO
        norm_obs[12] = ego_TA
        norm_obs[13] = R / 10000
        norm_obs[14] = side_flag
        # (3) relative missile info
        missile_sim = env.agents[agent_id].check_missile_warning()
        if missile_sim is not None:
            missile_feature = np.concatenate((missile_sim.get_position(), missile_sim.get_velocity()))
            ego_AO, ego_TA, R, side_flag = get_AO_TA_R(ego_feature, missile_feature, return_side=True)
            norm_obs[15] = (np.linalg.norm(missile_sim.get_velocity()) - ego_obs_list[9]) / 340
            norm_obs[16] = (missile_feature[2] - ego_obs_list[2]) / 1000
            norm_obs[17] = ego_AO
            norm_obs[18] = ego_TA
            norm_obs[19] = R / 10000
            norm_obs[20] = side_flag
        return norm_obs

    def reset(self, env):
        """Reset fighter blood & missile status
        """
        self._last_shoot_time = {agent_id: -self.min_attack_interval for agent_id in env.agents.keys()}
        self.remaining_missiles = {agent_id: agent.num_missiles for agent_id, agent in env.agents.items()}
        self.lock_duration = {agent_id: deque(maxlen=int(1 / env.time_interval)) for agent_id in env.agents.keys()}
        return super().reset(env)

    def step(self, env):
        SingleCombatTask.step(self, env)
        for agent_id, agent in env.agents.items():
            # [Rule-based missile launch]
            target = agent.enemies[0].get_position() - agent.get_position()
            heading = agent.get_velocity()
            distance = np.linalg.norm(target)
            attack_angle = np.rad2deg(np.arccos(np.clip(np.sum(target * heading) / (distance * np.linalg.norm(heading) + 1e-8), -1, 1)))
            self.lock_duration[agent_id].append(attack_angle < self.max_attack_angle)
            shoot_interval = env.current_step - self._last_shoot_time[agent_id]

            shoot_flag = agent.is_alive and np.sum(self.lock_duration[agent_id]) >= self.lock_duration[agent_id].maxlen \
                and distance <= self.max_attack_distance and self.remaining_missiles[agent_id] > 0 and shoot_interval >= self.min_attack_interval
            if shoot_flag:
                new_missile_uid = agent_id + str(self.remaining_missiles[agent_id])
                env.add_temp_simulator(
                    MissileSimulator.create(parent=agent, target=agent.enemies[0], uid=new_missile_uid))
                self.remaining_missiles[agent_id] -= 1
                self._last_shoot_time[agent_id] = env.current_step


class HierarchicalSingleCombatDodgeMissileTask(HierarchicalSingleCombatTask, SingleCombatDodgeMissileTask):

    def __init__(self, config: str, lowlevel_actor_path=None):
        HierarchicalSingleCombatTask.__init__(self, config, lowlevel_actor_path=lowlevel_actor_path)

        self.reward_functions = [
            PostureReward(self.config),
            MissilePostureReward(self.config),
            AltitudeReward(self.config),
            EventDrivenReward(self.config)
        ]

    def load_observation_space(self):
        return SingleCombatDodgeMissileTask.load_observation_space(self)

    def load_action_space(self):
        return HierarchicalSingleCombatTask.load_action_space(self)

    def get_obs(self, env, agent_id):
        return SingleCombatDodgeMissileTask.get_obs(self, env, agent_id)

    def normalize_action(self, env, agent_id, action):
        return HierarchicalSingleCombatTask.normalize_action(self, env, agent_id, action)

    def reset(self, env):
        self._inner_rnn_states = self._init_inner_rnn_states(env)
        return SingleCombatDodgeMissileTask.reset(self, env)

    def step(self, env):
        return SingleCombatDodgeMissileTask.step(self, env)


class TacticalMissileAwareMixin(TacticalActionTranslator):
    """导弹威胁感知的攻防解耦转换混入类：保留强攻动作对敌指向，将偏置与防御动作映射为 Crank/Beam/Pump。"""

    def _incoming_missile_geometry(self, env, agent_id):
        ego = env.agents[agent_id]
        missile_sim = ego.check_missile_warning()
        if missile_sim is None:
            return None

        ego_pos = np.asarray(ego.get_position(), dtype=np.float32)
        missile_pos = np.asarray(missile_sim.get_position(), dtype=np.float32)
        ego_vel = np.asarray(ego.get_velocity(), dtype=np.float32)
        missile_vel = np.asarray(missile_sim.get_velocity(), dtype=np.float32)

        relative = missile_pos - ego_pos
        relative_xy = relative[:2]
        distance = float(np.linalg.norm(relative))
        los_xy = self._safe_unit_vector(relative_xy, fallback=self._ego_heading_vector(env, agent_id))
        relative_velocity = missile_vel - ego_vel
        closing_speed = max(0.0, -float(np.dot(relative, relative_velocity) / (distance + 1e-6)))

        config = self._get_tactical_config(env)
        danger_distance = float(getattr(config, "tactical_missile_danger_distance", 9000.0))
        watch_distance = float(getattr(config, "max_attack_distance", 14000.0))
        danger_closing_speed = float(getattr(config, "tactical_missile_danger_closing_speed", 150.0))
        dangerous = distance <= danger_distance or (
            distance <= watch_distance and closing_speed >= danger_closing_speed
        )

        # NEU 坐标系下 -pi/2 为相对导弹视线逆时针左切向，+pi/2 为顺时针右切向。
        return {
            "distance": distance,
            "closing_speed": closing_speed,
            "los_xy": los_xy,
            "away_xy": -los_xy,
            "left_beam_xy": self._rotate_vector(los_xy, -np.pi / 2),
            "right_beam_xy": self._rotate_vector(los_xy, np.pi / 2),
            "dangerous": dangerous,
        }

    def _mix_tactical_vectors(self, primary, secondary, primary_weight):
        primary_vector = self._safe_unit_vector(primary)
        secondary_vector = self._safe_unit_vector(secondary, fallback=primary_vector)
        return primary_vector * primary_weight + secondary_vector * (1.0 - primary_weight)

    def _preferred_missile_beam(self, missile_geometry, ego_heading_xy):
        left_score = np.dot(ego_heading_xy, missile_geometry["left_beam_xy"])
        right_score = np.dot(ego_heading_xy, missile_geometry["right_beam_xy"])
        return missile_geometry["left_beam_xy"] if left_score >= right_score else missile_geometry["right_beam_xy"]

    def _crank_target_vector(self, relative_xy, ego_heading_xy, preferred_beam_xy, crank_deg=32.0):
        """围绕敌机视线向更顺应导弹切向的一侧偏置固定 Crank 角（默认 32° < 45° 发射锥上限）。"""
        enm_unit_xy = self._safe_unit_vector(relative_xy, fallback=ego_heading_xy)
        crank_rad = np.deg2rad(crank_deg)
        left_crank = self._rotate_vector(enm_unit_xy, -crank_rad)
        right_crank = self._rotate_vector(enm_unit_xy, crank_rad)
        if np.dot(left_crank, preferred_beam_xy) >= np.dot(right_crank, preferred_beam_xy):
            return left_crank
        return right_crank

    def _missile_aware_action_to_delta_control(
        self, env, agent_id, action_id, missile_geometry, apply_safety=True
    ):
        # 强攻反击组：保持对敌追击几何，不强行偏出 45° 导弹发射窗口，由高层策略自主权衡抢射或规避。
        if action_id in (self.PURE_PURSUIT, self.LEAD_PURSUIT):
            return TacticalActionTranslator._tactical_action_to_delta_control(
                self, env, agent_id, action_id, apply_safety=apply_safety
            )

        geometry = self._combat_geometry(env, agent_id)
        relative_xy = geometry["relative_xy"]
        ego_heading_xy = geometry["ego_heading_xy"]
        preferred_beam_xy = self._preferred_missile_beam(missile_geometry, ego_heading_xy)

        delta_altitude = 0.0
        delta_velocity = 0.0
        max_heading = self.MAX_TURN_HEADING_RAD

        if action_id == self.LAG_PURSUIT:
            # 偏置 Crank 占位：保持在 45° 发射锥内向导弹切向偏转 32°，兼顾照射/反击条件与降低接近率。
            target_xy = self._crank_target_vector(relative_xy, ego_heading_xy, preferred_beam_xy, crank_deg=32.0)
            max_heading = 11.0 * np.pi / 36.0
            delta_altitude = self._altitude_track(geometry["delta_alt"] + 120.0, 0.16)
            delta_velocity = 0.08
        elif action_id == self.CLIMB_POSITION:
            # 偏置 Crank 爬升：32° 锥内偏置配合爬升占位。
            target_xy = self._crank_target_vector(relative_xy, ego_heading_xy, preferred_beam_xy, crank_deg=32.0)
            max_heading = np.pi / 4
            delta_altitude = 0.22
            delta_velocity = 0.08
        elif action_id == self.HIGH_YOYO:
            # 偏置 Crank 高悠悠：32° 锥内偏置拉起，避免威胁期收油失速。
            target_xy = self._crank_target_vector(relative_xy, ego_heading_xy, preferred_beam_xy, crank_deg=32.0)
            max_heading = 11.0 * np.pi / 36.0
            delta_altitude = 0.16
            delta_velocity = 0.08
        elif action_id == self.DEFENSIVE_TURN_LEFT:
            # 左横切规避（Left Beam / Notch）：相对来袭导弹视线逆时针横切并加速保能。
            target_xy = missile_geometry["left_beam_xy"]
            delta_velocity = 0.12
        elif action_id == self.DEFENSIVE_TURN_RIGHT:
            # 右横切规避（Right Beam / Notch）：相对来袭导弹视线顺时针横切并加速保能。
            target_xy = missile_geometry["right_beam_xy"]
            delta_velocity = 0.12
        elif action_id == self.LEVEL_DECELERATE:
            # 顺势横切：导弹威胁下不主动减速，转为顺势 Beam 消耗导弹过载。
            target_xy = preferred_beam_xy
            delta_velocity = 0.12
        elif action_id == self.DISENGAGE:
            # 置尾拖拽脱离（Pump / Drag）：背离来袭导弹微降减阻并全速拉开。
            target_xy = missile_geometry["away_xy"]
            delta_altitude = -0.08
            delta_velocity = self.MAX_ACCEL_DELTA_V
        elif action_id == self.DIVE_ACCELERATE:
            # 置尾下劈俯冲：向浓密低空置尾俯冲加速，利用大气阻力消耗导弹末段能量。
            target_xy = self._mix_tactical_vectors(missile_geometry["away_xy"], preferred_beam_xy, 0.65)
            delta_altitude = -0.20
            delta_velocity = self.MAX_ACCEL_DELTA_V
        elif action_id == self.LEVEL_ACCELERATE:
            # 置尾偏切冲刺：在远离与切向合成方向上平飞全推力加速维持规避能量。
            target_xy = self._mix_tactical_vectors(missile_geometry["away_xy"], preferred_beam_xy, 0.70)
            delta_velocity = self.MAX_ACCEL_DELTA_V
        elif action_id == self.LOW_YOYO:
            # 切向下劈规避：侧重横切方向的俯冲加速机动。
            target_xy = self._mix_tactical_vectors(preferred_beam_xy, missile_geometry["away_xy"], 0.65)
            delta_altitude = -0.20
            delta_velocity = self.MAX_ACCEL_DELTA_V
        else:
            raise ValueError(f"Unknown tactical action id: {action_id}")

        delta_heading = self._heading_error_to_vector(env, agent_id, target_xy, max_heading=max_heading)
        if apply_safety:
            delta_altitude, delta_heading, delta_velocity = self._apply_tactical_safety(
                env, agent_id, action_id, delta_altitude, delta_heading, delta_velocity, geometry
            )
        return np.array([delta_altitude, delta_heading, delta_velocity], dtype=np.float32)

    def _tactical_action_to_delta_control(self, env, agent_id, action_id, apply_safety=True):
        missile_geometry = self._incoming_missile_geometry(env, agent_id)
        if missile_geometry is None or not missile_geometry["dangerous"]:
            return TacticalActionTranslator._tactical_action_to_delta_control(
                self, env, agent_id, action_id, apply_safety=apply_safety
            )
        return self._missile_aware_action_to_delta_control(
            env, agent_id, action_id, missile_geometry, apply_safety=apply_safety
        )


class TacticalHierarchicalSingleCombatDodgeMissileTask(
    TacticalMissileAwareMixin, TacticalHierarchicalSingleCombatTask, SingleCombatDodgeMissileTask
):

    def __init__(self, config: str, lowlevel_actor_path=None):
        TacticalHierarchicalSingleCombatTask.__init__(self, config, lowlevel_actor_path=lowlevel_actor_path)

        self.reward_functions = [
            PostureReward(self.config),
            MissilePostureReward(self.config),
            AltitudeReward(self.config),
            EventDrivenReward(self.config)
        ]

    def load_observation_space(self):
        return SingleCombatDodgeMissileTask.load_observation_space(self)

    def load_action_space(self):
        return TacticalHierarchicalSingleCombatTask.load_action_space(self)

    def get_obs(self, env, agent_id):
        return SingleCombatDodgeMissileTask.get_obs(self, env, agent_id)

    def normalize_action(self, env, agent_id, action):
        return TacticalHierarchicalSingleCombatTask.normalize_action(self, env, agent_id, action)

    def reset(self, env):
        self._inner_rnn_states = self._init_inner_rnn_states(env)
        return SingleCombatDodgeMissileTask.reset(self, env)

    def step(self, env):
        return SingleCombatDodgeMissileTask.step(self, env)


class SingleCombatShootMissileTask(SingleCombatDodgeMissileTask):
    def __init__(self, config):
        super().__init__(config)

        self.reward_functions = [
            PostureReward(self.config),
            AltitudeReward(self.config),
            EventDrivenReward(self.config),
            ShootPenaltyReward(self.config)
        ]

    def load_observation_space(self):
        self.observation_space = spaces.Box(low=-10, high=10., shape=(21,))

    def load_action_space(self):
        # aileron, elevator, rudder, throttle, shoot control
        self.action_space = spaces.Tuple([spaces.MultiDiscrete([41, 41, 41, 30]), spaces.Discrete(2)])
    
    def get_obs(self, env, agent_id):
        return super().get_obs(env, agent_id)
    
    def normalize_action(self, env, agent_id, action):
        self._shoot_action[agent_id] = action[-1]
        return super().normalize_action(env, agent_id, action[:-1].astype(np.int32))
    
    def reset(self, env):
        self._shoot_action = {agent_id: 0 for agent_id in env.agents.keys()}
        self.remaining_missiles = {agent_id: agent.num_missiles for agent_id, agent in env.agents.items()}
        super().reset(env)

    def _get_launch_geometry(self, agent):
        target = agent.enemies[0].get_position() - agent.get_position()
        heading = agent.get_velocity()
        distance = np.linalg.norm(target)
        attack_angle = np.rad2deg(np.arccos(np.clip(
            np.sum(target * heading) / (distance * np.linalg.norm(heading) + 1e-8), -1, 1
        )))
        return distance, attack_angle

    def _can_launch_missile(self, env, agent_id, agent):
        # 1v1 RL 射击也使用 YAML 中的发射窗口，避免策略只凭 shoot_flag 打光导弹。
        distance, attack_angle = self._get_launch_geometry(agent)
        shoot_interval = env.current_step - self._last_shoot_time[agent_id]
        return agent.is_alive and self._shoot_action[agent_id] and self.remaining_missiles[agent_id] > 0 \
            and attack_angle <= self.max_attack_angle and distance <= self.max_attack_distance \
            and shoot_interval >= self.min_attack_interval
    
    def step(self, env):
        SingleCombatTask.step(self, env)
        for agent_id, agent in env.agents.items():
            # [RL-based missile launch with limited condition]
            shoot_flag = self._can_launch_missile(env, agent_id, agent)
            if shoot_flag:
                new_missile_uid = agent_id + str(self.remaining_missiles[agent_id])
                env.add_temp_simulator(
                    MissileSimulator.create(parent=agent, target=agent.enemies[0], uid=new_missile_uid))
                self.remaining_missiles[agent_id] -= 1
                self._last_shoot_time[agent_id] = env.current_step


class HierarchicalSingleCombatShootTask(HierarchicalSingleCombatTask, SingleCombatShootMissileTask):
    def __init__(self, config: str, lowlevel_actor_path=None):
        HierarchicalSingleCombatTask.__init__(self, config, lowlevel_actor_path=lowlevel_actor_path)
        self.reward_functions = [
            PostureReward(self.config),
            AltitudeReward(self.config),
            EventDrivenReward(self.config),
            ShootPenaltyReward(self.config)
        ]

    def load_observation_space(self):
        return SingleCombatShootMissileTask.load_observation_space(self)

    def load_action_space(self):
        # 高度差 + 航向差 + 速度差 + 导弹发射控制，自动继承 YAML 配置的子目标网格。
        self._init_subgoal_grid()
        self.action_space = spaces.Tuple([
            spaces.MultiDiscrete([
                len(self.norm_delta_altitude),
                len(self.norm_delta_heading),
                len(self.norm_delta_velocity),
            ]),
            spaces.Discrete(2),
        ])

    def get_obs(self, env, agent_id):
        return SingleCombatShootMissileTask.get_obs(self, env, agent_id)

    def normalize_action(self, env, agent_id, action):
        """Convert high-level action into low-level action."""
        if self.use_baseline and agent_id in env.enm_ids:
            self._shoot_action[agent_id] = 0
            return self.baseline_agent.get_action(env.agents[agent_id])
        action = np.asarray(action, dtype=np.int32).reshape(-1)
        self._shoot_action[agent_id] = action[-1]
        return HierarchicalSingleCombatTask.normalize_action(self, env, agent_id, action[:-1])

    def reset(self, env):
        self._inner_rnn_states = self._init_inner_rnn_states(env)
        SingleCombatShootMissileTask.reset(self, env)

    def step(self, env):
        SingleCombatShootMissileTask.step(self, env)


class TacticalHierarchicalSingleCombatShootTask(
    TacticalMissileAwareMixin, TacticalHierarchicalSingleCombatTask, SingleCombatShootMissileTask
):
    def __init__(self, config: str, lowlevel_actor_path=None):
        TacticalHierarchicalSingleCombatTask.__init__(self, config, lowlevel_actor_path=lowlevel_actor_path)
        self.reward_functions = [
            PostureReward(self.config),
            AltitudeReward(self.config),
            EventDrivenReward(self.config),
            ShootPenaltyReward(self.config)
        ]

    def load_observation_space(self):
        return SingleCombatShootMissileTask.load_observation_space(self)

    def load_action_space(self):
        # 战术机动动作 + 导弹发射动作。
        self.action_space = spaces.Tuple([spaces.Discrete(12), spaces.Discrete(2)])

    def get_obs(self, env, agent_id):
        return SingleCombatShootMissileTask.get_obs(self, env, agent_id)

    def normalize_action(self, env, agent_id, action):
        """将战术动作和发射标志转换为低层飞控动作。"""
        if self.use_baseline and agent_id in env.enm_ids:
            self._shoot_action[agent_id] = 0
            return self.baseline_agent.get_action(env.agents[agent_id])
        action = np.asarray(action, dtype=np.int32).reshape(-1)
        self._shoot_action[agent_id] = action[-1]
        return TacticalHierarchicalSingleCombatTask.normalize_action(self, env, agent_id, action[0])

    def reset(self, env):
        self._inner_rnn_states = self._init_inner_rnn_states(env)
        return SingleCombatShootMissileTask.reset(self, env)

    def step(self, env):
        SingleCombatShootMissileTask.step(self, env)


class MTSingleCombatShootTask(MTSingleCombatTask, SingleCombatShootMissileTask):
    """第四章双时间尺度制导-飞控分层任务（MT-SPO-IGRU，带导弹 1v1）。"""

    def __init__(self, config: str, lowlevel_actor_path=None):
        MTSingleCombatTask.__init__(self, config, lowlevel_actor_path=lowlevel_actor_path)
        self.max_attack_angle = getattr(self.config, "max_attack_angle", 180)
        self.max_attack_distance = getattr(self.config, "max_attack_distance", np.inf)
        self.min_attack_interval = getattr(self.config, "min_attack_interval", 125)
        self.reward_functions = [
            PostureReward(self.config),
            AltitudeReward(self.config),
            EventDrivenReward(self.config),
            ShootPenaltyReward(self.config),
        ]

    def load_observation_space(self):
        # 21 维原版外部观测（本机 9 + 敌机 6 + 导弹告警 6）+ 3 维层间闭环剩余跟踪误差 = 24 维
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(24,), dtype=np.float32)

    def load_action_space(self):
        spec = mt_guidance_targets.parse_mt_spec(self.config)
        subgoal_space = spaces.MultiDiscrete([
            len(spec["altitude_levels_m"]),
            len(spec["heading_levels_deg"]),
            len(spec["speed_levels_mps"]),
        ])
        self.action_space = spaces.Tuple([subgoal_space, spaces.Discrete(2)])

    def get_obs(self, env, agent_id):
        base_obs = SingleCombatShootMissileTask.get_obs(self, env, agent_id)
        return self.mt_targets[agent_id].observation(base_obs, env.agents[agent_id])

    def latch_macro_action(self, env, unpacked_action):
        MTSingleCombatTask.latch_macro_action(self, env, unpacked_action)
        for agent_id, act in unpacked_action.items():
            if self.use_baseline and agent_id in env.enm_ids:
                self._shoot_action[agent_id] = 0
            else:
                self._shoot_action[agent_id] = int(np.asarray(act).reshape(-1)[-1])

    def normalize_action(self, env, agent_id, action):
        if self.use_baseline and agent_id in env.enm_ids:
            self._shoot_action[agent_id] = 0
            return self.baseline_agent.get_action(env.agents[agent_id])
        if not self._latched_this_macro:
            arr = np.asarray(action).reshape(-1)
            self._shoot_action[agent_id] = int(arr[-1])
            self.mt_targets[agent_id].latch(arr[:3], env.agents[agent_id], env=env, agent_id=agent_id)
        else:
            self.mt_targets[agent_id].refresh_live_los(env.agents[agent_id], env=env, agent_id=agent_id)
        delta = self.mt_targets[agent_id].normalized_error(env.agents[agent_id])
        return self._run_mt_lowlevel_policy(env, agent_id, delta)

    def reset(self, env):
        self.mt_targets = {
            uid: mt_guidance_targets.MTGuidanceTargetState(self.mt_spec, sim)
            for uid, sim in env.agents.items()
        }
        self._latched_this_macro = False
        self._inner_rnn_states = self._init_inner_rnn_states(env)
        return SingleCombatShootMissileTask.reset(self, env)

    def step(self, env):
        return SingleCombatShootMissileTask.step(self, env)
