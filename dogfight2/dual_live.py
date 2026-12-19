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


def publish(flight, writer):
    frame = flight.snapshot()
    flight.env.render(mode="txt", filepath=str(flight.recording))
    fields = ("heading", "altitude", "speed", "alive")
    telemetry = [plane[field] for plane in frame["aircraft"] for field in fields]
    writer.writerow([frame["time"], frame["distance"], *telemetry, frame["score"], *frame.get("pilot", ())])
    send_frame(frame)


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
    scenario = MODEL_SCENARIO if args.blue_model else BASELINE_SCENARIO
    env = FixedStartEnv(scenario)
    try:
        if env.task.use_artillery or env.num_agents != len(controllers):
            raise ValueError("The 1v1 scene does not match the selected no-weapon setup.")
        output = create_recording_dir(args.output_root)
        flight = DualFlight(env, controllers, output / "flight.txt.acmi")
        reason = "interrupted"
        try:
            with (output / "telemetry.csv").open("x", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(TELEMETRY_FIELDS)
                publish(flight, writer)
                for _ in sys.stdin:
                    flight.step()
                    publish(flight, writer)
                    if flight.done:
                        break
            reason = "finished" if flight.done else "stopped"
        finally:
            summary = {
                "scenario": scenario, "seed": SEED, "initial_state": "fixed",
                "red_model": checkpoints[0], "blue_model": checkpoints[1] if args.blue_model else None,
                "blue_baseline": None if args.blue_model else env.config.baseline_type,
                "simulation_sec": round(env.current_step * env.time_interval, 8),
                "end_reason": reason, "red_score": flight.score, "recording": flight.recording.name,
            }
            (output / "session.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("red_model", type=Path)
    parser.add_argument("--blue-model", type=Path)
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
