"""在固定开局的无武器 1v1 场景中运行已训练模型并记录轨迹。"""

import argparse
import csv
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from dogfight2.dogfight_client import dogfight_quaternion
from dogfight2.flight_recording import REPO_ROOT, checkpoint_info, create_recording_dir
from dogfight2.follow_simulation import DURATION_SEC, LEADER_SPEED_MPS, ROUTE
from dogfight2.leader_pid import LEADER_ACTION_VARS, LeaderPIDController, route_reference
from envs.JSBSim.core.catalog import Catalog as c
from envs.JSBSim.envs.singlecombat_env import SingleCombatEnv


MODEL_SCENARIO = "1v1/NoWeapon/Selfplay"
BASELINE_SCENARIO = "1v1/NoWeapon/vsBaseline"
OUTPUT_ROOT = REPO_ROOT / "experiments" / "results" / "dogfight_dual_live"
SEED = 1
TELEMETRY_FIELDS = (
    "time_sec", "distance_m", "red_heading_deg", "red_altitude_m", "red_speed_mps",
    "red_alive", "blue_heading_deg", "blue_altitude_m", "blue_speed_mps", "blue_alive", "red_score",
)


class FixedStartEnv(SingleCombatEnv):
    def reset_simulators(self):
        # 演示直接按场景指定的机位恢复初态，便于同一组合复跑。
        for sim in self.agents.values():
            sim.reload(sim.init_state.copy())
        self._tempsims.clear()


class PresetRouteEnv(FixedStartEnv):
    def __init__(self):
        super().__init__(MODEL_SCENARIO)
        self.blue = self.agents[self.enm_ids[0]]
        self.blue_controller = LeaderPIDController(dt=1.0 / self.sim_freq)
        self.physics_ticks = 0
        _, heading, altitude = ROUTE[0]
        self.blue.init_state = dict(
            self.blue.init_state, ic_psi_true_deg=heading,
            ic_h_sl_ft=altitude / 0.3048, ic_u_fps=LEADER_SPEED_MPS / 0.3048,
        )

    def reset_simulators(self):
        self.physics_ticks = 0
        self.blue_controller.reset()
        super().reset_simulators()

    def _run_physics_substep(self):
        if self.blue.is_alive:
            heading, altitude, heading_rate, climb_rate = route_reference(self.physics_ticks / self.sim_freq, ROUTE)
            controls = self.blue_controller.compute(
                self.blue, heading, altitude, LEADER_SPEED_MPS,
                ff_heading_rate_dps=heading_rate, ff_climb_rate_mps=climb_rate,
            )
            self.blue.set_property_values(LEADER_ACTION_VARS, controls)
        super()._run_physics_substep()
        self.physics_ticks += 1


class DualFlight:
    def __init__(self, env, controllers, recording):
        self.env = env
        self.controllers = controllers
        self.recording = recording
        env.seed(SEED)
        self.obs = env.reset()
        self.aircraft = [env.agents[uid] for uid in env.ego_ids + env.enm_ids]
        self.origin = self.aircraft[0].get_position().copy()
        self.score = None
        self.done = False

    def actions(self):
        return np.stack([controller.act(obs) for controller, obs in zip(self.controllers, self.obs)])

    def step(self):
        self.obs, _, dones, info = self.env.step(self.actions())
        if bool(np.all(dones)):
            self.score = info["selfplay_result"]["score"]
            self.done = True

    def snapshot(self):
        aircraft = []
        for sim in self.aircraft:
            north, east, _ = sim.get_position() - self.origin
            aircraft.append({
                "position": [east, sim.get_geodetic()[2], north],
                "rotation": dogfight_quaternion(sim.get_rpy()).tolist(),
                "heading": sim.get_property_value(c.attitude_psi_deg) % 360.0,
                "altitude": sim.get_property_value(c.position_h_sl_m),
                "speed": sim.get_property_value(c.velocities_u_mps),
                "throttle": sim.get_property_value(c.fcs_throttle_cmd_norm),
                "alive": bool(sim.is_alive),
            })
        return {
            "type": "frame",
            "time": round(self.env.current_step * self.env.time_interval, 8),
            "interval": self.env.time_interval,
            "aircraft": aircraft,
            "distance": float(np.linalg.norm(self.aircraft[0].get_position() - self.aircraft[1].get_position())),
            "score": self.score,
            "recording": str(self.recording),
            "notice": None,
            "end_reason": "finished" if self.done else None,
        }


class PresetRouteFlight(DualFlight):
    def actions(self):
        # 占位动作满足双机接口，蓝方舵量在物理积分前由 PID 写入。
        return np.stack((self.controllers[0].act(self.obs[0]), (20, 20, 20, 15)))

    def step(self):
        super().step()
        if self.env.physics_ticks >= DURATION_SEC * self.env.sim_freq:
            self.done = True

    def snapshot(self):
        frame = super().snapshot()
        heading, altitude, _, _ = route_reference(frame["time"], ROUTE)
        frame["blue_target"] = {"heading": heading % 360.0, "altitude": altitude, "speed": LEADER_SPEED_MPS}
        return frame


def record_frame(flight, writer):
    frame = flight.snapshot()
    flight.env.render(mode="txt", filepath=str(flight.recording), include_throttle=True)
    fields = ("heading", "altitude", "speed", "alive")
    telemetry = [plane[field] for plane in frame["aircraft"] for field in fields]
    writer.writerow([frame["time"], frame["distance"], *telemetry, frame["score"], *frame.get("pilot", ())])
    return frame


def publish(flight, writer):
    send_frame(record_frame(flight, writer))


def send_frame(frame):
    print(json.dumps(frame, allow_nan=False), flush=True)


def run(args):
    torch.set_num_threads(1)
    evaluation = importlib.import_module("experiments.1v1")
    device = torch.device("cpu")
    model_paths = [args.red_model, args.blue_model] if args.blue_model else [args.red_model]
    controllers = [
        evaluation.load_controller(side, path, MODEL_SCENARIO, None, device)
        for side, path in zip(("Red", "Blue"), model_paths)
    ]
    checkpoints = [checkpoint_info(path) for path in model_paths]
    scenario = MODEL_SCENARIO if args.blue_model or args.blue_preset else BASELINE_SCENARIO
    env = PresetRouteEnv() if args.blue_preset else FixedStartEnv(scenario)
    try:
        if env.task.use_artillery or env.num_agents != len(controllers) + int(args.blue_preset):
            raise ValueError("1v1 场景与所选无武器配置不匹配。")
        output = create_recording_dir(args.output_root)
        flight_type = PresetRouteFlight if args.blue_preset else DualFlight
        flight = flight_type(env, controllers, output / "flight.txt.acmi")
        reason = "interrupted"
        final_frame = None
        try:
            with (output / "telemetry.csv").open("x", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(TELEMETRY_FIELDS)
                publish(flight, writer)
                for _ in sys.stdin:
                    flight.step()
                    frame = record_frame(flight, writer)
                    if flight.done:
                        final_frame = frame
                        break
                    send_frame(frame)
            reason = "finished" if flight.done else "stopped"
        finally:
            summary = {
                "scenario": scenario, "seed": SEED, "initial_state": "fixed",
                "red_model": checkpoints[0], "blue_model": checkpoints[1] if args.blue_model else None,
                "blue_baseline": getattr(env.config, "baseline_type", None) if scenario == BASELINE_SCENARIO else None,
                "simulation_sec": round(env.current_step * env.time_interval, 8),
                "end_reason": reason, "red_score": flight.score, "recording": flight.recording.name,
            }
            if args.blue_preset:
                summary["blue_preset"] = {
                    "route": "follow_demo", "duration_sec": DURATION_SEC,
                    "speed_mps": LEADER_SPEED_MPS, "nodes": ROUTE,
                }
            (output / "session.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if final_frame is not None:
            send_frame(final_frame)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("red_model", type=Path)
    opponent = parser.add_mutually_exclusive_group()
    opponent.add_argument("--blue-model", type=Path)
    opponent.add_argument("--blue-preset", action="store_true", help="让蓝方沿预设航线飞行")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    args.output_root = args.output_root.resolve()
    try:
        run(args)
    except BrokenPipeError:
        return 1
    except Exception as error:
        print(f"双机演示失败：{error}", file=sys.stderr, flush=True)
        print(json.dumps({"type": "error", "message": str(error)}), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
