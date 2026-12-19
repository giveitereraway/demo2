"""第四章底层高机动飞控 V2.1 任务：全向 ±180° 机动采样、低空改出增强与 K=4 高层制导流跟踪。"""
import numpy as np

from .heading_agile_v2_task import COMMANDS, CURRENT, ERRORS, TARGET, WEIGHTS, write_target
from .heading_task import HeadingTask
from .keep_targets import bounded
from .task_base import BaseTask
from ..reward_functions import AltitudeReward
from ..reward_functions.heading_agile_v2_1_reward import HeadingAgileV2_1Reward
from ..termination_conditions import ExtremeState, LowAltitude, Overload, Timeout


SCENARIO_V2_1 = "1/heading_agile_v2_1"
CASES_V2_1 = (
    "hold",
    "H7",
    "H45",
    "H90",
    "H135",
    "H175",
    "A450",
    "A900",
    "V-68",
    "V+34",
    "HA",
    "HAV",
)


def validation_case_v2_1(seed: int, index: int):
    """每组初态遍历 12 类验证指令（含 90°/135°/175° 大角度破向急转），48 组共 576 局。"""
    group, case = divmod(index, len(CASES_V2_1))
    rng = np.random.default_rng([seed, group, 21])
    initial = (
        float(rng.uniform(0.0, 360.0)),
        float(rng.uniform(5400.0, 8200.0) / 0.3048),
        float(rng.uniform(205.0, 285.0) / 0.3048),
    )
    h = 1 if group & 1 else -1
    a = 1 if group & 2 else -1
    v = 34 if group & 4 else -68
    offsets = (
        (0.0, 0.0, 0.0),
        (7.0 * h, 0.0, 0.0),
        (45.0 * h, 0.0, 0.0),
        (90.0 * h, 0.0, 0.0),
        (135.0 * h, 0.0, 0.0),
        (175.0 * h, 0.0, 0.0),
        (0.0, 450.0 * a, 0.0),
        (0.0, 900.0 * a, 0.0),
        (0.0, 0.0, -68.0),
        (0.0, 0.0, 34.0),
        (90.0 * h, 450.0 * a, 0.0),
        (90.0 * h, 450.0 * a, float(v)),
    )
    return initial, CASES_V2_1[case], offsets[case]


def extract_v2_1_limits(config):
    """提取并校验 V2.1 的高度（米）与机体前向速度（米/秒）目标边界。"""
    limits = np.asarray([config.v2_altitude_limits_m, config.v2_speed_limits_mps], dtype=float)
    if limits.shape != (2, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("V2.1 高度和前向速度目标边界必须为递增的有限数对")
    return tuple(map(tuple, limits.tolist()))


class MacroGuidanceStream:
    """按第四章高层 K=4 (0.8s) 异频节奏与 [7, 15, 5] 网格生成惯性锁存连续机动序列。"""

    def __init__(self, sim, config, rng, *, length_steps: int, validation_index: int | None = None):
        self.macro_k = int(getattr(config, "v2_1_stream_macro_k", 4))
        self.alt_grid = np.asarray(config.v2_1_grid_altitude_m, dtype=np.float64)
        self.hdg_grid = np.asarray(config.v2_1_grid_heading_deg, dtype=np.float64)
        self.spd_grid = np.asarray(config.v2_1_grid_speed_mps, dtype=np.float64)
        self.alt_limits, self.spd_limits = extract_v2_1_limits(config)
        self.length_steps = int(length_steps)
        stream_rng = np.random.default_rng([202621, int(validation_index)]) if validation_index is not None else rng
        self.macro_deltas = self._build_macro_sequence(stream_rng)
        self.errors = np.empty((self.length_steps, 3), dtype=np.float32)
        self.issue_if_needed(sim, 0)

    def _build_macro_sequence(self, rng) -> list[tuple[float, float, float]]:
        """生成具有战术持续性（如连续盘旋咬尾、Crank 偏置、急转下劈规避）的 K=4 宏步指令流。"""
        n_macros = (self.length_steps + self.macro_k - 1) // self.macro_k
        seq = []
        turn_dir = float(rng.choice([-1.0, 1.0]))
        mode_steps_left = 0
        mode = "turn"

        for _ in range(n_macros):
            if mode_steps_left <= 0:
                mode = str(rng.choice(["fine_aim", "sustained_turn", "yoyo_3d", "break_evade"], p=[0.25, 0.35, 0.25, 0.15]))
                turn_dir = float(rng.choice([-1.0, 1.0]))
                mode_steps_left = int(rng.integers(2, 6))
            mode_steps_left -= 1

            if mode == "fine_aim":
                d_psi = float(rng.choice([-10.0, -4.0, 0.0, 4.0, 10.0]))
                d_h = float(rng.choice([-150.0, 0.0, 150.0]))
                d_u = float(rng.choice([-25.0, 0.0, 25.0]))
            elif mode == "sustained_turn":
                d_psi = turn_dir * float(rng.choice([35.0, 60.0, 90.0]))
                d_h = float(rng.choice([-150.0, 0.0, 150.0]))
                d_u = float(rng.choice([-25.0, 0.0, 25.0]))
            elif mode == "yoyo_3d":
                d_psi = turn_dir * float(rng.choice([35.0, 60.0, 90.0]))
                d_h = float(rng.choice([-800.0, -400.0, 400.0, 800.0]))
                d_u = -25.0 if d_h > 0 else 25.0
            else:
                d_psi = turn_dir * float(rng.choice([90.0, 135.0]))
                d_h = float(rng.choice([-800.0, -400.0, 0.0]))
                d_u = float(rng.choice([25.0, 60.0]))
            seq.append((d_psi, d_h, d_u))
        return seq

    def issue_if_needed(self, sim, step_idx: int) -> bool:
        """仅在宏步边界 (step_idx % K == 0) 基于当前真值锁存新惯性目标，其余子步保持目标不变。"""
        if step_idx % self.macro_k != 0:
            return False
        macro_idx = min(step_idx // self.macro_k, len(self.macro_deltas) - 1)
        d_psi, d_h, d_u = self.macro_deltas[macro_idx]
        write_target(sim, (d_psi, d_h, d_u), self.alt_limits, self.spd_limits)
        return True

    def after_action(self, sim, step: int, errors, done: bool, info: dict, evaluating: bool) -> bool:
        self.errors[step - 1] = np.abs(errors)
        if done:
            info["v2_stream_mae"] = self.errors[:step].mean(axis=0)
            info["v2_stream_length"] = self.length_steps
            if evaluating:
                info["v2_stream_errors"] = self.errors[:step].copy()
            return False
        return self.issue_if_needed(sim, step)


class HeadingAgileV2_1Task(HeadingTask):
    """V2.1 高机动飞控任务，接口与 HeadingTask / HeadingAgileV2Task 100% 兼容。"""

    def __init__(self, config):
        BaseTask.__init__(self, config)
        self.v21_reward = HeadingAgileV2_1Reward(config)
        self.reward_functions = [self.v21_reward, AltitudeReward(config)]
        self.timeout = Timeout(config)
        self.termination_conditions = [ExtremeState(config), Overload(config), LowAltitude(config), self.timeout]

        self.total_steps = 0
        self.step_stride = 1
        self.evaluating = False
        self.stream = None
        self.limits = extract_v2_1_limits(config)
        self.dt = float(config.agent_interaction_steps) / float(config.sim_freq)
        self.eval_seconds = float(getattr(config, "v2_1_eval_seconds", 16.0))
        self.stream_eval_seconds = float(getattr(config, "v2_1_stream_eval_seconds", 24.0))
        self.stream_prob = float(getattr(config, "v2_1_stream_probability", 0.25))
        if not 0.0 <= self.stream_prob <= 1.0:
            raise ValueError("v2_1_stream_probability 必须在 [0, 1] 范围内")

        weights = np.asarray(WEIGHTS, dtype=np.float64)
        self.command_probs = weights / weights.sum()
        self._low_alt_drill = False

    def configure_evaluation(self, env, rank: int, threads: int, fixed_episodes: int = 576):
        self.fixed_episodes = int(fixed_episodes)
        self.evaluating = True
        self.rank, self.threads = int(rank), int(threads)
        self.seed_evaluation(2026 + self.rank)
        env.record_heading_tracking = True
        env.max_steps = self.timeout.max_steps = round(self.eval_seconds / self.dt)

    def seed_evaluation(self, seed: int):
        self.eval_seed = int(seed) - self.rank
        self.eval_index = self.rank

    def eval_initial(self):
        index = self.eval_index - self.fixed_episodes
        self.stream_index = index if index >= 0 else None
        case_index = index * len(CASES_V2_1) if index >= 0 else self.eval_index
        initial, self.case, self.offsets = validation_case_v2_1(self.eval_seed, case_index)
        self.eval_index += self.threads
        return initial

    def sample_initial_state(self, env):
        """训练时以 20% 概率采样 2850~3850m 低空初态，专项训练近地大坡度拉起与防触地保护。"""
        if self.evaluating:
            self._low_alt_drill = False
            return self.eval_initial()
        rng = env.np_random
        init_heading = float(rng.uniform(0.0, 360.0))
        min_u = float(getattr(self.config, "min_init_velocities_u_fps", 575.0))
        max_u = float(getattr(self.config, "max_init_velocities_u_fps", 1033.0))
        init_u_fps = float(rng.uniform(min_u, max_u))

        low_alt_prob = float(getattr(self.config, "v2_1_low_alt_prob", 0.20))
        if rng.random() < low_alt_prob:
            self._low_alt_drill = True
            low_m, high_m = getattr(self.config, "v2_1_low_alt_init_m", [2850.0, 3850.0])
            init_alt_ft = float(rng.uniform(low_m, high_m) / 0.3048)
        else:
            self._low_alt_drill = False
            init_alt_ft = float(rng.uniform(13500.0, 30000.0))
        return init_heading, init_alt_ft, init_u_fps

    def reset(self, env):
        sim = env.agents[env.ego_ids[0]]
        self.stream = None
        if self.evaluating:
            if self.stream_index is None:
                write_target(sim, self.offsets, *self.limits)
                length = round(self.eval_seconds / self.dt)
            else:
                self.case = "stream"
                length = round(self.stream_eval_seconds / self.dt)
                self.stream = MacroGuidanceStream(
                    sim, self.config, env.np_random, length_steps=length, validation_index=self.stream_index
                )
            env.max_steps = self.timeout.max_steps = length
        elif not self._low_alt_drill and env.np_random.random() < self.stream_prob:
            self.case = "stream"
            env.max_steps = self.timeout.max_steps = int(self.config.max_steps)
            self.stream = MacroGuidanceStream(sim, self.config, env.np_random, length_steps=int(self.config.max_steps))
        else:
            env.max_steps = self.timeout.max_steps = int(self.config.max_steps)
            self.new_command(env, sim, force_low_alt_recovery=self._low_alt_drill)
            self._low_alt_drill = False
        super().reset(env)

    def _sample_heading_offset(self, rng) -> float:
        """采样全向航向增量：15% 精细瞄准 [3°,12°]，35% 中角机动 [15°,65°]，50% 大角破向 [65°,180°]。"""
        sign = float(rng.choice([-1.0, 1.0]))
        bucket = float(rng.random())
        if bucket < 0.15:
            mag = float(rng.uniform(3.0, 12.0))
        elif bucket < 0.50:
            mag = float(rng.uniform(15.0, 65.0))
        else:
            mag = float(rng.uniform(65.0, 180.0))
        return sign * mag

    def new_command(self, env, sim, *, force_low_alt_recovery: bool = False):
        rng = env.np_random
        altitude_limits, speed_limits = self.limits
        _, altitude_m, speed_mps = sim.get_property_values(CURRENT)

        if force_low_alt_recovery:
            self.case = "HAV"
            tgt_low, tgt_high = getattr(self.config, "v2_1_low_alt_target_m", [4200.0, 5600.0])
            dh = float(rng.uniform(tgt_low, tgt_high) - altitude_m)
            dpsi = float(rng.choice([-1.0, 1.0]) * rng.uniform(35.0, 140.0))
            du = float(rng.uniform(210.0, 285.0) - speed_mps)
            self.offsets = (dpsi, dh, du)
        else:
            self.case = COMMANDS[int(rng.choice(len(COMMANDS), p=self.command_probs))]
            keep_p = float(getattr(self.config, "v2_1_keep_probability", 0.40)) if (self.case and env.current_step) else 0.0
            offsets = [
                None if (axis not in self.case and keep_p > 0.0 and rng.random() < keep_p) else 0.0
                for axis in "HAV"
            ]
            if "H" in self.case:
                offsets[0] = self._sample_heading_offset(rng)
            if "A" in self.case:
                raw_dh = float(rng.choice([-1.0, 1.0]) * rng.uniform(120.0, 1000.0))
                offsets[1] = bounded(altitude_m + raw_dh, altitude_limits) - altitude_m
            if "V" in self.case:
                raw_du = float(rng.uniform(-70.0, 60.0))
                offsets[2] = bounded(speed_mps + raw_du, speed_limits) - speed_mps
            self.offsets = tuple(offsets)

        write_target(sim, self.offsets, altitude_limits, speed_limits)
        self.v21_reward.sync_target(env)

        dur_low_s, dur_high_s = getattr(self.config, "v2_1_duration_s", [2.4, 14.0])
        low_steps, high_steps = round(dur_low_s / self.dt), round(dur_high_s / self.dt)
        self.earliest = env.current_step + low_steps
        self.deadline = env.current_step + int(rng.integers(low_steps, high_steps + 1))
        self.fixed = rng.random() < float(getattr(self.config, "v2_fixed_probability", 0.45))
        self.stable = 0

    def finish_step(self, env, info):
        """先按旧目标结算奖励与误差，再检查终止或切换新目标，切换后同步航向误差基准。"""
        uid = env.ego_ids[0]
        sim = env.agents[uid]
        reward, info = self.get_reward(env, uid, info)
        errors = sim.get_property_values(ERRORS)
        done, info = BaseTask.get_termination(self, env, uid, info)
        if not self.evaluating:
            self.total_steps += self.step_stride

        if self.stream is not None:
            switched = self.stream.after_action(sim, env.current_step, errors, done, info, self.evaluating)
            if switched:
                self.v21_reward.sync_target(env)
        elif self.evaluating:
            if done:
                info.update(v2_case=self.case, heading_tracking_errors=errors)
        else:
            stable = all(abs(x) <= b for x, b in zip(errors, self.config.v2_stable_limits))
            self.stable = self.stable + 1 if stable else 0
            early = (
                not self.fixed
                and env.current_step >= self.earliest
                and self.stable >= int(self.config.v2_stable_steps)
            )
            if not done and (early or env.current_step >= self.deadline):
                info.update(
                    v2_stage=1,
                    v2_command=self.case or "hold",
                    v2_offsets=self.offsets,
                    v2_errors=errors,
                    v2_early=env.current_step < self.deadline,
                )
                env.heading_turn_counts += 1
                self.new_command(env, sim)
            if done:
                info["heading_turn_counts"] = env.heading_turn_counts
        return reward, done, info
