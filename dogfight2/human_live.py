"""让玩家用键盘控制无武器场景中的红机，蓝机由已训练模型控制。"""

import argparse
import csv
import importlib
import json
from pathlib import Path
import sys
from threading import Condition, Thread
from time import perf_counter

import numpy as np
import torch

from dogfight2.dual_live import MODEL_SCENARIO, SEED, TELEMETRY_FIELDS, DualFlight, FixedStartEnv, publish, send_frame
from dogfight2.flight_recording import REPO_ROOT, checkpoint_info, create_recording_dir
from dogfight2.timing import precise_timer


OUTPUT_ROOT = REPO_ROOT / "experiments" / "results" / "dogfight_human_live"
INIT_ACTION = (20, 20, 20, 15)
NEUTRAL_KEYS = (0, 0, 0, 0)
PILOT_FIELDS = ("roll_command", "pitch_command", "yaw_command", "throttle")
SLEW_PER_SEC = 2.5
RETURN_PER_SEC = 4.0
THROTTLE_PER_SEC = 0.35
THROTTLE_MIN = 0.4
THROTTLE_MAX = 0.9


class PilotStopped(Exception):
    """窗口停止本局或关闭输入管道。"""


class PilotInput:
    def __init__(self):
        self.condition = Condition()
        self.keys = NEUTRAL_KEYS
        self.paused = True
        self.reset_direction = True
        self.closed = False
        self.error = None

    def read(self, stream):
        try:
            for line in stream:
                packet = json.loads(line)
                keys = tuple(packet["keys"])
                paused = packet["paused"]
                if len(keys) != 4 or any(key not in (-1, 0, 1) for key in keys) or type(paused) is not bool:
                    raise ValueError("Invalid keyboard input.")
                with self.condition:
                    self.keys = NEUTRAL_KEYS if paused else keys
                    self.paused = paused
                    self.reset_direction |= paused
                    self.condition.notify()
        except (TypeError, ValueError, KeyError, OSError) as error:
            self.error = error
        finally:
            with self.condition:
                self.closed = True
                self.condition.notify()

    def sample(self, deadline):
        with self.condition:
            while not self.closed:
                if self.paused:
                    self.condition.wait()
                    continue
                if self.reset_direction:
                    deadline = perf_counter()
                remaining = deadline - perf_counter()
                if remaining <= 0:
                    reset, self.reset_direction = self.reset_direction, False
                    return self.keys, reset, deadline
                self.condition.wait(remaining)
        if self.error is not None:
            raise self.error
        raise PilotStopped


class HumanFlightEnv(FixedStartEnv):
    def __init__(self, pilot_input):
        super().__init__(MODEL_SCENARIO)
        self.pilot_input = pilot_input
        self.pilot = [0.0, 0.0, 0.0, 0.65]
        self.deadline = perf_counter()
        self.physics_ticks = 0
        self.after_substep = None

    def _run_physics_substep(self):
        dt = 1.0 / self.sim_freq
        keys, reset, deadline = self.pilot_input.sample(self.deadline)
        self.deadline = max(deadline + dt, perf_counter() - dt)

        if reset:
            self.pilot[:3] = NEUTRAL_KEYS[:3]
        for i, target in enumerate(keys[:3]):
            limit = (SLEW_PER_SEC if target else RETURN_PER_SEC) * dt
            error = target - self.pilot[i]
            self.pilot[i] += max(-limit, min(limit, error))
        throttle = self.pilot[3] + keys[3] * THROTTLE_PER_SEC * dt
        self.pilot[3] = max(THROTTLE_MIN, min(THROTTLE_MAX, throttle))
        self.agents[self.ego_ids[0]].set_property_values(self.task.action_var, self.pilot)

        super()._run_physics_substep()
        self.physics_ticks += 1
        self.after_substep()


class HumanFlight(DualFlight):
    def actions(self):
        # 玩家舵量在每个物理子步写入，蓝方沿用原有离散动作接口。
        return np.stack((INIT_ACTION, self.controllers[0].act(self.obs[1])))

    def snapshot(self):
        frame = super().snapshot()
        frame["time"] = round(self.env.physics_ticks / self.env.sim_freq, 8)
        frame["interval"] = 2 / self.env.sim_freq
        frame["pilot"] = self.env.pilot.copy()
        return frame

    def display_substep(self):
        tick = self.env.physics_ticks
        # 每两个物理子步更新画面，策略步末的画面由轨迹输出一并发送。
        if tick % 2 == 0 and tick % self.env.agent_interaction_steps != 0:
            send_frame(self.snapshot())


def run(args):
    torch.set_num_threads(1)
    evaluation = importlib.import_module("experiments.1v1")
    model = evaluation.load_controller("Blue", args.blue_model, MODEL_SCENARIO, None, torch.device("cpu"))
    checkpoint = checkpoint_info(args.blue_model)
    controls = PilotInput()
    env = HumanFlightEnv(controls)
    try:
        if env.task.use_artillery or env.num_agents != 2:
            raise ValueError("Human vs AI requires the two-aircraft no-weapon scene.")
        output = create_recording_dir(args.output_root)
        flight = HumanFlight(env, [model], output / "flight.txt.acmi")
        env.after_substep = flight.display_substep
        reader = Thread(target=controls.read, args=(sys.stdin,), daemon=True)
        reader.start()
        reason = "interrupted"
        recorded_sec = 0.0
        try:
            with (output / "telemetry.csv").open("x", encoding="utf-8", newline="") as stream, precise_timer():
                writer = csv.writer(stream)
                writer.writerow((*TELEMETRY_FIELDS, *PILOT_FIELDS))
                publish(flight, writer)
                while not flight.done:
                    flight.step()
                    publish(flight, writer)
                    recorded_sec = round(env.physics_ticks / env.sim_freq, 8)
            reason = "finished"
        except PilotStopped:
            reason = "stopped"
        finally:
            summary = {
                "scenario": MODEL_SCENARIO, "seed": SEED, "initial_state": "fixed",
                "red_controller": "keyboard", "blue_model": checkpoint, "end_reason": reason,
                "simulation_sec": recorded_sec, "red_score": flight.score, "recording": flight.recording.name,
            }
            (output / "session.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blue_model", type=Path)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    args.output_root = args.output_root.resolve()
    try:
        run(args)
    except BrokenPipeError:
        return 1
    except Exception as error:
        print(f"人机演示失败：{error}", file=sys.stderr, flush=True)
        print(json.dumps({"type": "error", "message": str(error)}), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
