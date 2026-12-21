from collections import deque
from dataclasses import dataclass
import numpy as np
from .env_base import BaseEnv
from ..core.catalog import Catalog as c
from ..tasks.singlecombat_task import KeepSingleCombatTask
from ..tasks.keep_targets import VERSION, random_fraction
from ..utils.initial_states import DEFAULT_INITIAL_CONFIG, sample_random_initial_states
from ..utils.utils import get_AO_TA_R
from ..tasks import SingleCombatTask, SingleCombatDodgeMissileTask, HierarchicalSingleCombatDodgeMissileTask, \
    HierarchicalSingleCombatShootTask, SingleCombatShootMissileTask, HierarchicalSingleCombatTask, \
    MTSingleCombatTask, MTSingleCombatShootTask, \
    TacticalHierarchicalSingleCombatTask, TacticalHierarchicalSingleCombatDodgeMissileTask, \
    TacticalHierarchicalSingleCombatShootTask
from ..human_task.HumanSingleCombatTask import HumanSingleCombatTask, HumanSingleCombat_shoot_Task


@dataclass(frozen=True)
class RadarDegradationSpec:
    """机载火控雷达目标航迹退化参数（脱锁丢帧率、滤波时延步数、距离/方位角/高度/速度噪声标准差）。"""

    dropout_probability: float = 0.0
    delay_steps: int = 0
    range_noise_std_m: float = 0.0
    azimuth_noise_std_deg: float = 0.0
    altitude_noise_std_m: float = 0.0
    velocity_noise_std_mps: float = 0.0


# E0 干净；E1–E2 用于训练域随机化与分布内测试；E3–E4 用于分布外强退化泛化测试。
RADAR_DEGRADATION_SPECS = (
    RadarDegradationSpec(0.0, 0, 0.0, 0.0, 0.0, 0.0),
    RadarDegradationSpec(0.10, 1, 100.0, 1.5, 30.0, 3.0),
    RadarDegradationSpec(0.20, 2, 200.0, 3.0, 60.0, 6.0),
    RadarDegradationSpec(0.35, 3, 350.0, 5.0, 100.0, 10.0),
    RadarDegradationSpec(0.50, 5, 500.0, 8.0, 150.0, 15.0),
)
RADAR_TRAIN_PROBABILITIES = (0.30, 0.35, 0.35)


def extract_true_enemy_track(env: BaseEnv, agent_id: str) -> np.ndarray:
    """提取敌机真实 8 维运动航迹 [n_m, e_m, u_m, alt_m, vn_mps, ve_mps, vd_mps, u_body_mps]。"""
    enm = env.agents[agent_id].enemies[0]
    enm_pos = enm.get_position()
    props = enm.get_property_values([
        c.position_h_sl_m,
        c.velocities_v_north_mps,
        c.velocities_v_east_mps,
        c.velocities_v_down_mps,
        c.velocities_u_mps,
    ])
    return np.array([
        enm_pos[0], enm_pos[1], enm_pos[2],
        props[0], props[1], props[2], props[3], props[4],
    ], dtype=np.float64)


def get_enemy_radar_track_from_env(env: BaseEnv, agent_id: str) -> np.ndarray | None:
    """统一查询环境中是否存在针对指定智能体的退化雷达敌机航迹覆盖。"""
    overrides = getattr(env, "_radar_track_overrides", None)
    if overrides and agent_id in overrides:
        return overrides[agent_id]
    getter = getattr(env, "get_enemy_radar_track", None)
    if callable(getter):
        return getter(agent_id)
    return None


class RadarTrackDegrader:
    """对机载火控雷达测得的敌机相对距离/方位角/高度与多普勒速度执行加噪、丢帧保持与延迟队列处理。"""

    def __init__(self, spec: RadarDegradationSpec, rng: np.random.Generator):
        if not 0.0 <= spec.dropout_probability <= 1.0:
            raise ValueError("dropout_probability 必须位于 [0, 1]")
        if spec.delay_steps < 0:
            raise ValueError("delay_steps 不能为负数")
        self.spec = spec
        self.rng = rng
        self._last_valid: np.ndarray | None = None
        self._delay_buffer: deque[np.ndarray] = deque()
        self.transform_count = 0
        self.dropout_count = 0

    def reset(self, initial_track: np.ndarray) -> None:
        track = np.asarray(initial_track, dtype=np.float64).copy()
        self._last_valid = track
        self._delay_buffer = deque(track.copy() for _ in range(self.spec.delay_steps))
        self.transform_count = 0
        self.dropout_count = 0

    def _measure_noisy_track(self, ego_pos: np.ndarray, true_track: np.ndarray) -> np.ndarray:
        measured = np.asarray(true_track, dtype=np.float64).copy()
        spec = self.spec
        if spec.range_noise_std_m > 0.0 or spec.azimuth_noise_std_deg > 0.0:
            rel_n = measured[0] - ego_pos[0]
            rel_e = measured[1] - ego_pos[1]
            horiz_range = float(np.hypot(rel_n, rel_e))
            azimuth = float(np.arctan2(rel_e, rel_n))
            if spec.range_noise_std_m > 0.0:
                horiz_range = max(0.0, horiz_range + float(self.rng.normal(0.0, spec.range_noise_std_m)))
            if spec.azimuth_noise_std_deg > 0.0:
                azimuth += float(self.rng.normal(0.0, np.deg2rad(spec.azimuth_noise_std_deg)))
            measured[0] = ego_pos[0] + horiz_range * np.cos(azimuth)
            measured[1] = ego_pos[1] + horiz_range * np.sin(azimuth)

        if spec.altitude_noise_std_m > 0.0:
            alt_err = float(self.rng.normal(0.0, spec.altitude_noise_std_m))
            measured[2] += alt_err
            measured[3] += alt_err

        if spec.velocity_noise_std_mps > 0.0:
            vel_err = self.rng.normal(0.0, spec.velocity_noise_std_mps, size=4)
            measured[4:8] += vel_err
            measured[7] = max(0.0, measured[7])
        return measured

    def transform(self, ego_pos: np.ndarray, true_track: np.ndarray) -> np.ndarray:
        if self._last_valid is None:
            self.reset(true_track)
        if (
            self.spec.dropout_probability == 0.0
            and self.spec.delay_steps == 0
            and self.spec.range_noise_std_m == 0.0
            and self.spec.azimuth_noise_std_deg == 0.0
            and self.spec.altitude_noise_std_m == 0.0
            and self.spec.velocity_noise_std_mps == 0.0
        ):
            self._last_valid = np.asarray(true_track, dtype=np.float64).copy()
            return self._last_valid.copy()

        measured = self._measure_noisy_track(ego_pos, true_track)
        self.transform_count += 1
        if self.rng.random() < self.spec.dropout_probability:
            self.dropout_count += 1
            current_valid = self._last_valid.copy()
        else:
            self._last_valid = measured
            current_valid = measured.copy()

        if self.spec.delay_steps > 0:
            self._delay_buffer.append(current_valid)
            return self._delay_buffer.popleft().copy()
        return current_valid

    @property
    def actual_dropout_rate(self) -> float:
        return self.dropout_count / self.transform_count if self.transform_count else 0.0


HIERARCHICAL_SINGLECOMBAT_TASKS = frozenset({
    "hierarchical_singlecombat",
    "mt_hierarchical_singlecombat",
    "tactical_hierarchical_singlecombat",
    "hierarchical_singlecombat_dodge_missile",
    "hierarchical_singlecombat_shoot",
    "mt_hierarchical_singlecombat_shoot",
    "tactical_hierarchical_singlecombat_dodge_missile",
    "tactical_hierarchical_singlecombat_shoot",
})

SELFPLAY_ADVANTAGE_ANGLE_RAD = np.deg2rad(30.0)
SELFPLAY_ADVANTAGE_RANGE_M = 3000.0
SELFPLAY_POSTURE_FAR_RANGE_M = 6000.0
SELFPLAY_SCORE_PRIOR_STEPS = 20.0
SELFPLAY_POSTURE_SCORE_SCALE = 4.0
SELFPLAY_SCORE_VERSION = 3


def selfplay_step_posture_margin(ao: float, ta: float, distance: float) -> float:
    """计算单步连续空战态势净优势 [-1, 1]。

    由几何关系 AO_enm = pi - TA_ego、TA_enm = pi - AO_ego 可得
    0.5 * (cos(AO_ego) + cos(TA_ego)) = 0.5 * (cos(AO_ego) - cos(AO_enm))，
    正追尾为 +1、被正追尾为 -1，对头/背离/平行均为 0。
    距离权重在 3km 内为 1，3km–6km 线性衰减，超过 6km 归零。
    """
    if distance >= SELFPLAY_POSTURE_FAR_RANGE_M:
        return 0.0
    if distance <= SELFPLAY_ADVANTAGE_RANGE_M:
        range_weight = 1.0
    else:
        range_weight = (SELFPLAY_POSTURE_FAR_RANGE_M - distance) / (
            SELFPLAY_POSTURE_FAR_RANGE_M - SELFPLAY_ADVANTAGE_RANGE_M
        )
    return float(range_weight * 0.5 * (np.cos(ao) + np.cos(ta)))


def selfplay_posture_score(posture_margin_sum: float, score_steps: int) -> float:
    """将整局累计连续态势净优势经先验步数平滑后映射为 (0, 1) 零和胜分。"""
    denom = float(score_steps) + float(SELFPLAY_SCORE_PRIOR_STEPS)
    if denom <= 0.0:
        return 0.5
    mean_margin = float(posture_margin_sum) / denom
    z = float(np.clip(SELFPLAY_POSTURE_SCORE_SCALE * mean_margin, -20.0, 20.0))
    return float(1.0 / (1.0 + np.exp(-z)))


class SingleCombatEnv(BaseEnv):
    """
    SingleCombatEnv is an one-to-one competitive environment.
    """
    def __init__(self, config_name: str, *, lowlevel_actor_path=None):
        self.lowlevel_actor_path = lowlevel_actor_path
        super().__init__(config_name)
        # Env-Specific initialization here!
        assert len(self.agents.keys()) == 2, f"{self.__class__.__name__} only supports 1v1 scenarios!"
        self.init_states = None
        self.advantage_steps = np.zeros(2, dtype=np.int64)
        self.posture_margin_sum = 0.0
        self.score_steps = 0
        # 会执行BaseEnv的__init__方法，包括load_task(),load_simulator(),seed()

    def load_task(self):
        taskname = getattr(self.config, 'task', None)
        if self.lowlevel_actor_path is not None:
            if taskname not in HIERARCHICAL_SINGLECOMBAT_TASKS:
                raise ValueError(f"任务 {taskname} 不是分层 SingleCombat 任务，不支持指定 lowlevel_actor_path")
            self.config.lowlevel_actor_path = self.lowlevel_actor_path
        if taskname == 'singlecombat':
            self.task = SingleCombatTask(self.config)
        elif taskname == 'hierarchical_singlecombat' and getattr(self.config, "subgoal_interface", None) == VERSION:
            self.task = KeepSingleCombatTask(self.config)
        elif taskname == 'hierarchical_singlecombat':
            self.task = HierarchicalSingleCombatTask(self.config)
        elif taskname == 'mt_hierarchical_singlecombat':
            self.task = MTSingleCombatTask(self.config)
        elif taskname == 'tactical_hierarchical_singlecombat':
            self.task = TacticalHierarchicalSingleCombatTask(self.config)
        elif taskname == 'singlecombat_dodge_missile':
            self.task = SingleCombatDodgeMissileTask(self.config)
        elif taskname == 'singlecombat_shoot':
            self.task = SingleCombatShootMissileTask(self.config)
        elif taskname == 'hierarchical_singlecombat_dodge_missile':
            self.task = HierarchicalSingleCombatDodgeMissileTask(self.config)
        elif taskname == 'hierarchical_singlecombat_shoot':
            self.task = HierarchicalSingleCombatShootTask(self.config)
        elif taskname == 'mt_hierarchical_singlecombat_shoot':
            self.task = MTSingleCombatShootTask(self.config)
        elif taskname == 'tactical_hierarchical_singlecombat_dodge_missile':
            self.task = TacticalHierarchicalSingleCombatDodgeMissileTask(self.config)
        elif taskname == 'tactical_hierarchical_singlecombat_shoot':
            self.task = TacticalHierarchicalSingleCombatShootTask(self.config)
        elif taskname == 'HumanSingleCombat':
            self.task = HumanSingleCombatTask(self.config)
        elif taskname == 'HumanSingleCombat_shoot':
            self.task = HumanSingleCombat_shoot_Task(self.config)
        else:
            raise NotImplementedError(f"Unknown taskname: {taskname}")

    def reset(self) -> np.ndarray:
        self.current_step = 0
        self.advantage_steps = np.zeros(2, dtype=np.int64)
        self.posture_margin_sum = 0.0
        self.score_steps = 0
        self.reset_simulators()
        self.task.reset(self)
        obs = self.get_obs()
        return self._pack(obs)

    def _step_once(self, action: np.ndarray):
        obs, rewards, dones, info = super().step(action)
        if isinstance(self.task, KeepSingleCombatTask):
            if hasattr(self, "course_steps"):
                self.course_steps += 1
            target = self.task.targets[self.ego_ids[0]]
            info["target_change"] = np.abs(target.last_change)
        # 基于 JSBSim 物理真值统计双方稳定咬尾优势步数与连续态势净优势，并在自动 reset 前写入终局计分。
        aircraft = [self.agents[uid] for uid in self.ego_ids + self.enm_ids]
        features = [np.concatenate((sim.get_position(), sim.get_velocity())) for sim in aircraft]
        step_margins = [0.0, 0.0]
        for index in range(2):
            ao, ta, distance = get_AO_TA_R(features[index], features[1 - index])
            if (
                ao <= SELFPLAY_ADVANTAGE_ANGLE_RAD
                and ta <= SELFPLAY_ADVANTAGE_ANGLE_RAD
                and distance <= SELFPLAY_ADVANTAGE_RANGE_M
            ):
                self.advantage_steps[index] += 1
            step_margins[index] = selfplay_step_posture_margin(ao, ta, distance)
        # 显式反对称化，确保在极近距或浮点舍入边界下交换双方也严格满足零和。
        self.posture_margin_sum = float(getattr(self, "posture_margin_sum", 0.0)) + 0.5 * (
            step_margins[0] - step_margins[1]
        )
        self.score_steps += 1
        if np.all(dones):
            alive = [bool(sim.is_alive) for sim in aircraft]
            occupancy = self.advantage_steps / max(self.score_steps, 1)
            posture_margin_mean = float(self.posture_margin_sum) / max(self.score_steps, 1)
            use_artillery = bool(getattr(self.task, "use_artillery", False))
            if alive[0] != alive[1]:
                score = float(alive[0])
            elif not any(alive):
                score = 0.5
            elif use_artillery:
                hp_margin = (
                    max(0.0, float(aircraft[0].bloods)) - max(0.0, float(aircraft[1].bloods))
                ) / 100.0
                if abs(hp_margin) > 1e-6:
                    score = float(0.5 + 0.35 * np.tanh(2.5 * hp_margin + 0.5 * posture_margin_mean))
                else:
                    score = selfplay_posture_score(self.posture_margin_sum, self.score_steps)
            else:
                score = selfplay_posture_score(self.posture_margin_sum, self.score_steps)
            info["selfplay_result"] = {
                "score": score,
                "advantage_steps": [int(step_count) for step_count in self.advantage_steps],
                "advantage_occupancy": [float(occ) for occ in occupancy],
                "posture_margin_mean": posture_margin_mean,
                "alive": alive,
                "use_artillery": use_artillery,
                "steps": int(self.score_steps),
            }
        return obs, rewards, dones, info

    def step(self, action: np.ndarray):
        macro_k = int(getattr(self.task, "macro_steps", 1))
        if macro_k <= 1 or not hasattr(self.task, "latch_macro_action"):
            return self._step_once(action)

        unpacked = self._unpack(action)
        self.task.latch_macro_action(self, unpacked)
        smdp_gamma = float(getattr(self.task, "smdp_step_gamma", 1.0))
        discount = 1.0
        cum_rewards = None
        try:
            for _ in range(macro_k):
                obs, step_rewards, dones, info = self._step_once(action)
                weighted = step_rewards * discount if smdp_gamma != 1.0 else step_rewards.copy()
                cum_rewards = weighted if cum_rewards is None else (cum_rewards + weighted)
                discount *= smdp_gamma
                if np.all(dones):
                    break
        finally:
            self.task._latched_this_macro = False
        return obs, cum_rewards, dones, info

    def set_initial_course(self, start, budget):
        """进度按单个并行环境累计步数计算，自动重置和手动重置都只在开局采样。"""
        self.course_steps = start
        self.course_budget = max(1, budget)

    def reset_simulators(self):
        # switch side 换边训练
        if self.init_states is None:
            self.init_states = [sim.init_state.copy() for sim in self.agents.values()]
        # self.init_states[0].update({
        #     'ic_psi_true_deg': (self.np_random.uniform(270, 540))%360,
        #     'ic_h_sl_ft': self.np_random.uniform(17000, 23000),
        # })
        mt_rand_prob = float(getattr(self.config, "mt_random_init_prob", 0.0))
        if mt_rand_prob > 0.0 and self.np_random.random() < mt_rand_prob:
            init_states, _ = sample_random_initial_states(self, self.init_states, DEFAULT_INITIAL_CONFIG)
        elif hasattr(self, "course_steps") and self.np_random.random() < random_fraction(
                self.course_steps / self.course_budget):
            init_states, _ = sample_random_initial_states(self, self.init_states, DEFAULT_INITIAL_CONFIG)
        else:
            init_states = self.init_states.copy()
            self.np_random.shuffle(init_states)
        for idx, sim in enumerate(self.agents.values()):
            sim.reload(init_states[idx])
        self._tempsims.clear()


class SingleCombatRadarDegradationEnv(SingleCombatEnv):
    """在 1v1 空战训练与验证中对敌机雷达航迹施加加噪、脱锁丢帧保持与滤波时延，同时作用于观测与战术导引解算。"""

    def __init__(
        self, config_name: str, *, radar_level=None, agent_radar_levels=None, sensor_seed=0,
        shared_episode_level=False, lowlevel_actor_path=None,
    ):
        self.radar_level = radar_level
        self.agent_radar_levels = dict(agent_radar_levels) if agent_radar_levels is not None else None
        self.sensor_seed = sensor_seed
        self._radar_episode_seeds = np.random.SeedSequence()
        self._degraders = {}
        self._latest_radar_tracks = {}
        self._radar_track_steps = {}
        super().__init__(config_name, lowlevel_actor_path=lowlevel_actor_path)
        self._share_episode_level = (
            shared_episode_level
            and self.config.task in {
                "tactical_hierarchical_singlecombat",
                "hierarchical_singlecombat",
                "mt_hierarchical_singlecombat",
                "hierarchical_singlecombat_shoot",
                "mt_hierarchical_singlecombat_shoot",
            }
            and not self.task.use_artillery
        )

    def seed(self, seed=None):
        seeds = super().seed(seed)
        self._radar_episode_seeds = np.random.SeedSequence([seeds[0], self.sensor_seed], spawn_key=(3,))
        return seeds

    def _choose_agent_level(self, agent_id: str, rng: np.random.Generator) -> int:
        if self.agent_radar_levels is not None and agent_id in self.agent_radar_levels:
            return int(self.agent_radar_levels[agent_id])
        if self.radar_level is not None:
            return int(self.radar_level)
        return int(rng.choice(len(RADAR_TRAIN_PROBABILITIES), p=RADAR_TRAIN_PROBABILITIES))

    def reset(self) -> np.ndarray:
        episode_rng = np.random.default_rng(self._radar_episode_seeds.spawn(1)[0])
        self._degraders = {}
        self._latest_radar_tracks = {}
        self._radar_track_steps = {}
        self._agent_levels = {}
        episode_level = None
        if self._share_episode_level and self.radar_level is None and self.agent_radar_levels is None:
            # 每局只抽一次档位，双方的传感器随机流仍分别初始化。
            episode_level = int(episode_rng.choice(len(RADAR_TRAIN_PROBABILITIES), p=RADAR_TRAIN_PROBABILITIES))
        for agent_id, child_seed in zip(self.agents.keys(), self._radar_episode_seeds.spawn(len(self.agents))):
            level = episode_level if episode_level is not None else self._choose_agent_level(agent_id, episode_rng)
            self._agent_levels[agent_id] = level
            self._degraders[agent_id] = RadarTrackDegrader(
                RADAR_DEGRADATION_SPECS[level], np.random.default_rng(child_seed)
            )
        return super().reset()

    def get_enemy_radar_track(self, agent_id: str) -> np.ndarray | None:
        if self._agent_levels.get(agent_id, 0) == 0:
            return None
        return self._latest_radar_tracks.get(agent_id)

    def get_obs(self):
        for agent_id, sim in self.agents.items():
            if self._radar_track_steps.get(agent_id) != self.current_step:
                self._radar_track_steps[agent_id] = self.current_step
                if self._agent_levels.get(agent_id, 0) > 0:
                    true_track = extract_true_enemy_track(self, agent_id)
                    self._latest_radar_tracks[agent_id] = self._degraders[agent_id].transform(
                        sim.get_position(), true_track
                    )
        return super().get_obs()
