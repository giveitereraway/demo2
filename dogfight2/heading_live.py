"""训练仿真平台的单机 JSBSim 进程，通过标准输入输出交换指令和遥测。"""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from dogfight2.dogfight_client import dogfight_quaternion
from dogfight2.flight_recording import REPO_ROOT, checkpoint_info, create_recording_dir
from envs.JSBSim.core.catalog import Catalog as c
from experiments import evaluate_lowlevel_controller as heading


OUTPUT_ROOT = REPO_ROOT / "experiments" / "results" / "dogfight_heading_live"
SEED = 1
TELEMETRY_FIELDS = ("time_sec", "stage", *(
    f"{kind}_{axis}" for kind in ("target", "current", "error")
    for axis in ("heading_deg", "altitude_m", "speed_mps")
))


class HeadingFlight:
    def __init__(self, env, actor, seed):
        self.env = env
        self.actor = actor
        env.seed(seed)
        env.reset()
        self.aircraft = env.agents[heading.AGENT_ID]
        self.origin = self.aircraft.get_position().copy()
        self.reference = heading.read_command_target(env)
        self.policy_state = torch.zeros((1, *actor.state_shape))
        self.masks = torch.ones((1, 1))
        self.preset_horizon = heading.fixed_sequence_horizon_steps(env)
        self.stage_steps = self.preset_horizon // len(heading.FIXED_SEQUENCE)
        self.preset_steps = 0
        self.stage_index = 0
        self.manual = False
        self.end_reason = None
        self.set_preset_stage(0)

    def set_preset_stage(self, index):
        self.stage_index = index
        _, command = heading.FIXED_SEQUENCE[index]
        heading.set_command_target(self.env, command, self.reference)

    def set_targets(self, targets):
        heading_deg, altitude_m, speed_mps = map(float, targets)
        if not all(map(math.isfinite, (heading_deg, altitude_m, speed_mps))):
            raise ValueError("航向、高度和速度目标均须为有限数值。")
        if not heading.MIN_TARGET_ALTITUDE_M <= altitude_m <= heading.MAX_TARGET_ALTITUDE_M:
            raise ValueError(f"高度目标须在 {heading.MIN_TARGET_ALTITUDE_M:g} 至 {heading.MAX_TARGET_ALTITUDE_M:g} m 之间。")
        if not heading.MIN_TARGET_SPEED_MPS <= speed_mps <= heading.MAX_TARGET_SPEED_MPS:
            raise ValueError(f"前向速度目标须在 {heading.MIN_TARGET_SPEED_MPS:g} 至 {heading.MAX_TARGET_SPEED_MPS:g} m/s 之间。")
        heading.set_absolute_target(self.env, heading_deg, altitude_m, speed_mps)
        self.manual = True

    @torch.inference_mode()
    def step(self, request):
        notice = None
        if "targets" in request:
            try:
                self.set_targets(request["targets"])
            except (TypeError, ValueError, OverflowError) as error:
                notice = str(error)
        elif request.get("resume_preset") and self.manual:
            self.manual = False
            self.set_preset_stage(self.preset_steps // self.stage_steps)

        if not self.manual:
            index = self.preset_steps // self.stage_steps
            if index != self.stage_index:
                self.set_preset_stage(index)

        # 写目标后立即读取观测，当前决策步就使用新的三轴误差。
        obs = self.env.task.get_obs(self.env, heading.AGENT_ID).astype(np.float32)
        action, _, self.policy_state = self.actor(
            obs[None, :], self.policy_state, self.masks, deterministic=True,
        )
        _, _, dones, _ = self.env.step(action.cpu().numpy().reshape(1, -1).astype(np.int64, copy=False))
        if not self.manual:
            self.preset_steps += 1

        if bool(dones[0, 0]):
            record = heading.get_state_record(self.env)
            self.end_reason = heading.infer_termination_reason(record, done=True)
        elif self.preset_steps == self.preset_horizon:
            self.end_reason = "preset_complete"
        return self.snapshot(notice)

    def snapshot(self, notice=None):
        values = heading.read_command_target(self.env)
        north, east, _ = self.aircraft.get_position() - self.origin
        return {
            "type": "frame",
            "time": round(self.env.current_step * self.env.time_interval, 8),
            "interval": self.env.time_interval,
            "position": [east, self.aircraft.get_geodetic()[2], north],
            "rotation": dogfight_quaternion(self.aircraft.get_rpy()).tolist(),
            "throttle": self.aircraft.get_property_value(c.fcs_throttle_cmd_norm),
            "stage": "manual" if self.manual else heading.FIXED_SEQUENCE[self.stage_index][0],
            "target": [values["target_heading_deg"], values["target_altitude_m"], values["target_speed_mps"]],
            "current": [values["initial_heading_deg"], values["initial_altitude_m"], values["initial_speed_mps"]],
            "error": [values["actual_delta_heading_deg"], values["actual_delta_altitude_m"],
                      values["actual_delta_velocity_mps"]],
            "notice": notice,
            "end_reason": self.end_reason,
        }


def write_message(message):
    print(json.dumps(message, allow_nan=False), flush=True)


def record_flight(flight, output, model, requests):
    recording = output / "flight.txt.acmi"
    checkpoint = checkpoint_info(model)
    reason = "interrupted"
    recorded_sec = 0.0
    frame = flight.snapshot()
    try:
        with (output / "telemetry.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(TELEMETRY_FIELDS)
            recorded_sec = record_frame(flight, recording, writer, frame)
            write_message(frame)
            for request in requests:
                frame = flight.step(json.loads(request))
                recorded_sec = record_frame(flight, recording, writer, frame)
                if frame["end_reason"] is not None:
                    break
                write_message(frame)
        reason = frame["end_reason"] or "stopped"
    finally:
        summary = {
            "scenario": heading.SCENARIO_NAME, "seed": SEED, "model": checkpoint,
            "simulation_sec": recorded_sec, "end_reason": reason, "recording": recording.name,
        }
        (output / "session.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    # 轨迹和会话数据落盘后，窗口才显示本次演示的回放入口。
    frame["end_reason"] = reason
    write_message(frame)


def record_frame(flight, recording, writer, frame):
    flight.env.render(mode="txt", filepath=str(recording), include_throttle=True)
    writer.writerow([frame["time"], frame["stage"], *frame["target"], *frame["current"], *frame["error"]])
    frame["recording"] = str(recording)
    return frame["time"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", type=Path)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    env = None
    try:
        torch.set_num_threads(1)
        actor = heading.build_actor(args.model_path, torch.device("cpu"))
        env = heading.SingleControlEnv(heading.SCENARIO_NAME)
        flight = HeadingFlight(env, actor, seed=SEED)
        record_flight(flight, create_recording_dir(args.output_root.resolve()), args.model_path, sys.stdin)
    except BrokenPipeError:
        return 1
    except Exception as error:
        print(f"单机演示失败：{error}", file=sys.stderr, flush=True)
        write_message({"type": "error", "message": str(error)})
        return 1
    finally:
        if env is not None:
            env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
