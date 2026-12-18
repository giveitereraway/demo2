"""V2 单机指令课程和固定验证集。所有三元组依次为航向、高度、前向速度。"""
import numpy as np

from .heading_task import HeadingTask
from .heading_v2_stream import CommandStream, command_bank
from .keep_targets import bounded, target_limits
from .task_base import BaseTask
from ..core.catalog import Catalog as c
from ..reward_functions import AltitudeReward
from ..reward_functions.heading_agile_v2_reward import HeadingAgileV2Reward
from ..termination_conditions import ExtremeState, LowAltitude, Overload, Timeout


SCENARIO = "1/heading_agile_v2"
# H 为航向，A 为高度，V 为前向速度。前两阶段按可选类别重新归一化。
COMMANDS = ("", "H", "A", "V", "HA", "HV", "AV", "HAV")
WEIGHTS = (10, 15, 15, 10, 10, 10, 10, 20)
ERRORS = (c.delta_heading, c.delta_altitude, c.delta_velocities_u)
CURRENT = (c.attitude_psi_deg, c.position_h_sl_m, c.velocities_u_mps)
TARGET = (c.target_heading_deg, c.target_altitude_ft, c.target_velocities_u_mps)
CASES = ("hold", "H7", "H45", "A450", "A900", "V-68", "V+34", "HA", "HAV")


def validation_case(seed, index):
    """同一初态比较九类指令，每八组遍历三轴符号组合，不复用旧测试集。"""
    group, case = divmod(index, len(CASES))
    rng = np.random.default_rng([seed, group])
    initial = (rng.uniform(0, 360), rng.uniform(5600, 8000) / 0.3048, rng.uniform(238, 285) / 0.3048)
    h = 1 if group & 1 else -1
    a = 1 if group & 2 else -1
    v = 34 if group & 4 else -68
    offsets = ((0, 0, 0), (7 * h, 0, 0), (45 * h, 0, 0), (0, 450 * a, 0),
               (0, 900 * a, 0), (0, 0, -68), (0, 0, 34), (45 * h, 450 * a, 0), (45 * h, 450 * a, v))
    return initial, CASES[case], offsets[case]


def feasible_offset(rng, value, choices, limits):
    """在可达区间内选整档指令，避免边界裁剪把大指令变成很小的指令。"""
    low, high = limits
    valid = [x for x in choices if low <= value + x <= high]
    if valid:
        return float(rng.choice(valid))
    return bounded(value, limits) - value


def write_target(sim, offsets, altitude_limits, speed_limits):
    """None 保持上次绝对目标，零增量把此刻的真值写为目标。"""
    current = sim.get_property_values(CURRENT)
    for i, delta in enumerate(offsets):
        if delta is None:
            continue
        value = current[i] + delta
        if i == 0:
            value %= 360.0
        elif i == 1:
            value = bounded(value, altitude_limits) / 0.3048
        else:
            value = bounded(value, speed_limits)
        sim.set_property_value(TARGET[i], value)


class HeadingAgileV2Task(HeadingTask):
    def __init__(self, config):
        # 复用 HeadingTask 的观测与动作映射，不构造旧的换令终止器。
        BaseTask.__init__(self, config)
        self.reward_functions = [HeadingAgileV2Reward(config), AltitudeReward(config)]
        self.timeout = Timeout(config)
        self.termination_conditions = [ExtremeState(config), Overload(config), LowAltitude(config), self.timeout]
        self.total_steps = 0
        self.step_stride = 1
        self.evaluating = False
        self.stream = None
        self.limits = target_limits(config)
        if not 0 <= config.v2_stream_probability <= 1:
            raise ValueError("连续指令回合采样概率必须在 [0, 1] 内")
        # 启动时检查档位、回合分组与高度锁，避免长训练到中途才发现数据错误。
        command_bank()
        self.dt = config.agent_interaction_steps / config.sim_freq
        self.courses = []
        for row in config.v2_curriculum:
            n = sum(len(key) <= row["axes"] for key in COMMANDS)
            p = np.array(WEIGHTS[:n], dtype=float)
            self.courses.append((row, p / p.sum()))

    def configure_evaluation(self, env, rank, threads, fixed_episodes=576):
        self.fixed_episodes = fixed_episodes
        self.evaluating = True
        self.rank, self.threads = rank, threads
        self.seed_evaluation(2026 + rank)
        env.record_heading_tracking = True
        env.max_steps = self.timeout.max_steps = round(12 / self.dt)

    def seed_evaluation(self, seed):
        # 验证入口按基础种子加进程编号重置，每轮从第一组初态开始。
        self.eval_seed = seed - self.rank
        self.eval_index = self.rank

    def eval_initial(self):
        # 先完整执行原固定验证集，再按相同组号复用初态进行连续验证。
        index = self.eval_index - self.fixed_episodes
        self.stream_index = index if index >= 0 else None
        case_index = index * len(CASES) if index >= 0 else self.eval_index
        initial, self.case, self.offsets = validation_case(self.eval_seed, case_index)
        self.eval_index += self.threads
        return initial

    def reset(self, env):
        sim = env.agents[env.ego_ids[0]]
        self.stream = None
        if self.evaluating:
            if self.stream_index is None:
                write_target(sim, self.offsets, *self.limits)
                length = round(12 / self.dt)
            else:
                self.case = "stream"
                self.stream = CommandStream(sim, self.config, env.np_random, validation_index=self.stream_index)
                length = len(self.stream.commands)
            env.max_steps = self.timeout.max_steps = length
        elif (self.total_steps >= self.config.v2_stream_start
              and env.np_random.random() < self.config.v2_stream_probability):
            self.stage = self.current_stage()
            self.case = "stream"
            self.stream = CommandStream(sim, self.config, env.np_random)
        else:
            self.new_command(env, sim)
        super().reset(env)

    def current_stage(self):
        return max(i for i, (row, _) in enumerate(self.courses) if row["start"] <= self.total_steps)

    def new_command(self, env, sim):
        rng = env.np_random
        self.stage = self.current_stage()
        row, weights = self.courses[self.stage]
        self.case = COMMANDS[rng.choice(len(weights), p=weights)]
        altitude_limits, speed_limits = self.limits
        _, altitude, speed = sim.get_property_values(CURRENT)
        # 后期仍保留小幅指令，其他样本使用实际三轴档位。
        small = self.stage == 0 or rng.random() < 0.15
        keep_p = row["keep_probability"] if self.case and env.current_step else 0.0
        offsets = [None if axis not in self.case and keep_p and rng.random() < keep_p else 0.0
                   for axis in "HAV"]
        if "H" in self.case:
            offsets[0] = float(rng.choice((-7, 7) if small else (-45, -7, 7, 45)))
        if "A" in self.case:
            levels = (-150, 150) if small else (-900, -450, 450, 900)
            offsets[1] = feasible_offset(rng, altitude, levels, altitude_limits)
        if "V" in self.case:
            levels = (-12, 12) if small else (-68, 34)
            offsets[2] = feasible_offset(rng, speed, levels, speed_limits)
        self.offsets = tuple(offsets)
        write_target(sim, self.offsets, altitude_limits, speed_limits)
        low, high = (round(s / self.dt) for s in row["duration_s"])
        self.earliest = env.current_step + low
        self.deadline = env.current_step + int(rng.integers(low, high + 1))
        self.fixed = rng.random() < self.config.v2_fixed_probability
        self.stable = 0

    def finish_step(self, env, info):
        """结算动作所见的旧目标，完成换令后才由环境生成一次下一步观测。"""
        uid = env.ego_ids[0]
        sim = env.agents[uid]
        reward, info = self.get_reward(env, uid, info)
        errors = sim.get_property_values(ERRORS)
        done, info = BaseTask.get_termination(self, env, uid, info)
        if not self.evaluating:
            self.total_steps += self.step_stride
        if self.stream is not None:
            self.stream.after_action(sim, env.current_step, errors, done, info, self.evaluating)
        elif self.evaluating:
            if done:
                info.update(v2_case=self.case, heading_tracking_errors=errors)
        else:
            stable = all(abs(x) <= b for x, b in zip(errors, self.config.v2_stable_limits))
            self.stable = self.stable + 1 if stable else 0
            early = (not self.fixed and env.current_step >= self.earliest
                     and self.stable >= self.config.v2_stable_steps)
            if not done and (early or env.current_step >= self.deadline):
                info.update(v2_stage=self.stage + 1, v2_command=self.case or "hold",
                            v2_offsets=self.offsets, v2_errors=errors,
                            v2_early=env.current_step < self.deadline)
                env.heading_turn_counts += 1
                self.new_command(env, sim)
            if done:
                info["heading_turn_counts"] = env.heading_turn_counts
        return reward, done, info
