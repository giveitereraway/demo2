"""第四章底层高机动飞控 V2.2 任务：解锁斜扣切半径、交汇满收油门减速急转与 3000m 低空机动包线。"""
import numpy as np

from .heading_agile_v2_1_task import (
    CASES_V2_1,
    CURRENT,
    HeadingAgileV2_1Task,
    MacroGuidanceStream,
    extract_v2_1_limits,
    write_target,
)
from .heading_agile_v2_task import COMMANDS
from .keep_targets import bounded
from .task_base import BaseTask
from ..reward_functions import AltitudeReward
from ..reward_functions.heading_agile_v2_2_reward import HeadingAgileV2_2Reward
from ..termination_conditions import ExtremeState, LowAltitude, Overload, Timeout


SCENARIO_V2_2 = "1/heading_agile_v2_2"
CASES_V2_2 = CASES_V2_1


class MacroGuidanceStreamV2_2(MacroGuidanceStream):
    """按校准后 [7, 15, 5] 网格（含 -80m/s 交汇收油门切半径与斜扣俯冲急转）生成 K=4 连续流。"""

    def _build_macro_sequence(self, rng) -> list[tuple[float, float, float]]:
        n_macros = (self.length_steps + self.macro_k - 1) // self.macro_k
        seq = []
        turn_dir = float(rng.choice([-1.0, 1.0]))
        mode_steps_left = 0
        mode = "sustained_turn"

        fine_hdg = [x for x in self.hdg_grid if abs(x) <= 10.0] or [0.0]
        mid_hdg = [abs(x) for x in self.hdg_grid if 20.0 <= abs(x) <= 90.0] or [60.0]
        hard_hdg = [abs(x) for x in self.hdg_grid if abs(x) >= 60.0] or [90.0, 135.0]
        min_spd = float(np.min(self.spd_grid))
        max_spd = float(np.max(self.spd_grid))

        for _ in range(n_macros):
            if mode_steps_left <= 0:
                mode = str(
                    rng.choice(
                        ["fine_aim", "sustained_turn", "oblique_merge_cut", "yoyo_3d", "break_evade"],
                        p=[0.20, 0.28, 0.22, 0.18, 0.12],
                    )
                )
                turn_dir = float(rng.choice([-1.0, 1.0]))
                mode_steps_left = int(rng.integers(2, 6))
            mode_steps_left -= 1

            if mode == "fine_aim":
                d_psi = float(rng.choice(fine_hdg))
                d_h = float(rng.choice([-150.0, 0.0, 150.0]))
                d_u = float(rng.choice([x for x in self.spd_grid if abs(x) <= 30.0] or [0.0]))
            elif mode == "sustained_turn":
                d_psi = turn_dir * float(rng.choice(mid_hdg))
                d_h = float(rng.choice([-150.0, 0.0, 150.0]))
                d_u = float(rng.choice(self.spd_grid))
            elif mode == "oblique_merge_cut":
                # 模拟近距狗斗交汇瞬间满收油门 + 斜扣压坡度切最小转弯半径
                d_psi = turn_dir * float(rng.choice(hard_hdg))
                d_h = float(rng.choice([-400.0, -150.0, 0.0]))
                d_u = float(rng.choice([min_spd, -30.0, 0.0]))
            elif mode == "yoyo_3d":
                d_psi = turn_dir * float(rng.choice(mid_hdg))
                d_h = float(rng.choice([-800.0, -400.0, 400.0, 800.0]))
                d_u = -30.0 if d_h > 0 else max_spd
            else:
                d_psi = turn_dir * float(rng.choice(hard_hdg))
                d_h = float(rng.choice([-800.0, -400.0, 0.0]))
                d_u = float(rng.choice([25.0, max_spd]))
            seq.append((d_psi, d_h, d_u))
        return seq


class HeadingAgileV2_2Task(HeadingAgileV2_1Task):
    """V2.2 高机动近距格斗飞控任务，保持 12 维输入与 [41, 41, 41, 30] 输出完全兼容。"""

    def __init__(self, config):
        BaseTask.__init__(self, config)
        self.v21_reward = HeadingAgileV2_2Reward(config)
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
        self.stream_prob = float(getattr(config, "v2_1_stream_probability", 0.30))
        if not 0.0 <= self.stream_prob <= 1.0:
            raise ValueError("v2_1_stream_probability 必须在 [0, 1] 范围内")

        from .heading_agile_v2_task import WEIGHTS
        weights = np.asarray(WEIGHTS, dtype=np.float64)
        self.command_probs = weights / weights.sum()
        self._low_alt_drill = False

    def sample_initial_state(self, env):
        """常规初态覆盖 3200~9144m 以直接训练 [3000, 3800]m 格斗包线，20% 概率采样 2620~3150m 近地拉起初态。"""
        if self.evaluating:
            self._low_alt_drill = False
            return self.eval_initial()
        rng = env.np_random
        init_heading = float(rng.uniform(0.0, 360.0))
        min_u = float(getattr(self.config, "min_init_velocities_u_fps", 525.0))
        max_u = float(getattr(self.config, "max_init_velocities_u_fps", 1033.0))
        init_u_fps = float(rng.uniform(min_u, max_u))

        low_alt_prob = float(getattr(self.config, "v2_1_low_alt_prob", 0.20))
        if rng.random() < low_alt_prob:
            self._low_alt_drill = True
            low_m, high_m = getattr(self.config, "v2_1_low_alt_init_m", [2620.0, 3150.0])
            init_alt_ft = float(rng.uniform(low_m, high_m) / 0.3048)
        else:
            self._low_alt_drill = False
            norm_low_m, norm_high_m = getattr(self.config, "v2_1_normal_alt_init_m", [3200.0, 9144.0])
            init_alt_ft = float(rng.uniform(norm_low_m, norm_high_m) / 0.3048)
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
                self.stream = MacroGuidanceStreamV2_2(
                    sim, self.config, env.np_random, length_steps=length, validation_index=self.stream_index
                )
            env.max_steps = self.timeout.max_steps = length
        elif not self._low_alt_drill and env.np_random.random() < self.stream_prob:
            self.case = "stream"
            env.max_steps = self.timeout.max_steps = int(self.config.max_steps)
            self.stream = MacroGuidanceStreamV2_2(sim, self.config, env.np_random, length_steps=int(self.config.max_steps))
        else:
            env.max_steps = self.timeout.max_steps = int(self.config.max_steps)
            self.new_command(env, sim, force_low_alt_recovery=self._low_alt_drill)
            self._low_alt_drill = False
        HeadingAgileV2_1Task.__bases__[0].reset(self, env)

    def new_command(self, env, sim, *, force_low_alt_recovery: bool = False):
        rng = env.np_random
        altitude_limits, speed_limits = self.limits
        _, altitude_m, speed_mps = sim.get_property_values(CURRENT)

        if force_low_alt_recovery:
            self.case = "HAV"
            tgt_low, tgt_high = getattr(self.config, "v2_1_low_alt_target_m", [3800.0, 5400.0])
            dh = float(rng.uniform(tgt_low, tgt_high) - altitude_m)
            dpsi = float(rng.choice([-1.0, 1.0]) * rng.uniform(35.0, 150.0))
            du = float(rng.uniform(200.0, 285.0) - speed_mps)
            self.offsets = (dpsi, dh, du)
        else:
            self.case = COMMANDS[int(rng.choice(len(COMMANDS), p=self.command_probs))]
            keep_p = float(getattr(self.config, "v2_1_keep_probability", 0.35)) if (self.case and env.current_step) else 0.0
            offsets = [
                None if (axis not in self.case and keep_p > 0.0 and rng.random() < keep_p) else 0.0
                for axis in "HAV"
            ]
            if "H" in self.case:
                offsets[0] = self._sample_heading_offset(rng)
            if "A" in self.case:
                raw_dh = float(rng.choice([-1.0, 1.0]) * rng.uniform(100.0, 1100.0))
                offsets[1] = bounded(altitude_m + raw_dh, altitude_limits) - altitude_m
            if "V" in self.case:
                raw_du = float(rng.uniform(-95.0, 75.0))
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
