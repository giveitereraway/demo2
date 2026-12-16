#!/usr/bin/env python
"""
运行标准跟飞演示，同时输出双机 ACMI 和跟飞指标。
$model = "scripts/results/SingleCombat/1v1/NoWeapon/TacticalHierarchySelfplay/ppo/1v1_follow_tactical_demo2/wandb/offline-run-20260602_155345-wfdbhlmv/files/actor_latest.pt"
python dogfight2/run_follow_dogfight.py --model-path "$model"
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import socket
import sys
from threading import Event, Lock
import time

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(REPO_ROOT))

from dogfight2.dogfight_client import SOCKET_TIMEOUT_SEC, DogfightClient, Pose
from dogfight2.follow_simulation import (
    DECISION_STEPS, DURATION_SEC, FORMATION_DWELL_SEC, FORMATION_TOLERANCES_M,
    PHYSICS_HZ, ROUTE, SCENARIOS, TARGET_GAP_M, FollowSimulation, Frame,
    formation_errors, model_scenario,
)
from dogfight2.replay_acmi_dogfight import LABEL_COLORS
from dogfight2.timing import precise_timer


RENDER_HZ = 60
DOGFIGHT_PORT = 50888
DECISION_PERIOD = DECISION_STEPS / PHYSICS_HZ
DISPLAY_BUFFER_SEC = DECISION_PERIOD


class PoseBuffer:
    def __init__(self, initial: Frame):
        self.frames = deque([initial], maxlen=2 * PHYSICS_HZ)
        self.lock = Lock()

    def add(self, frames: list[Frame]) -> None:
        with self.lock:
            self.frames.extend(frames)

    def sample(self, tick: float) -> tuple[float, tuple[Pose, Pose], bool]:
        with self.lock:
            first = self.frames[0].tick
            last = self.frames[-1].tick
            tick = min(last, max(first, tick))
            lower = self.frames[math.floor(tick) - first]
            upper = self.frames[math.ceil(tick) - first]
        if lower is upper:
            return tick, lower.poses, tick == last
        fraction = tick - lower.tick
        lead = lower.poses[0].interpolate(upper.poses[0], fraction)
        follow = lower.poses[1].interpolate(upper.poses[1], fraction)
        return tick, (lead, follow), False


def produce(sim: FollowSimulation, initial: Frame, buffer: PoseBuffer, output: Path,
            duration: int, epoch: float | None, stop: Event) -> None:
    tracker = []
    began_at = None
    established_at = None
    frame = initial
    status = "interrupted"
    try:
        with (output / "follow_demo.txt.acmi").open("x", encoding="utf-8") as acmi, \
                (output / "follow_metrics.csv").open("x", newline="", encoding="utf-8-sig") as metrics:
            acmi.write("FileType=text/acmi/tacview\nFileVersion=2.1\n0,ReferenceTime=2020-04-01T00:00:00Z\n")
            writer = csv.writer(metrics)
            writer.writerow(["time_sec", "along_gap_m", "along_error_m", "cross_error_m",
                             "altitude_error_m", "in_formation"])
            while True:
                gap, cross, altitude = formation_errors(*frame.poses)
                errors = (gap - TARGET_GAP_M, cross, altitude)
                fits = all(abs(err) <= limit for err, limit in zip(errors, FORMATION_TOLERANCES_M))
                tracker.append(fits)
                if fits:
                    if began_at is None:
                        began_at = frame.tick
                    if established_at is None and frame.tick - began_at >= PHYSICS_HZ * FORMATION_DWELL_SEC:
                        established_at = frame.time
                else:
                    began_at = None
                writer.writerow([f"{frame.time:.2f}", f"{gap:.3f}",
                                 *(f"{value:.3f}" for value in errors), int(fits)])
                acmi.write(f"#{frame.time:.2f}\n{sim.leader.log()}\n{sim.follower.log()}\n")
                if frame.tick % PHYSICS_HZ == 0:
                    acmi.flush()
                    metrics.flush()
                if frame.tick % (5 * PHYSICS_HZ) == 0:
                    print(f"{frame.time:5.1f} s  后距 {gap:.0f} m  横偏 {cross:+.0f} m  高差 {altitude:+.0f} m",
                          flush=True)
                if frame.tick == duration * PHYSICS_HZ:
                    status = "completed"
                    break
                if min(pose.position[1] for pose in frame.poses) < sim.env.config.altitude_limit:
                    status = "low_altitude"
                    break
                if epoch is not None:
                    stop.wait(max(0.0, epoch + frame.time - time.perf_counter()))
                if stop.is_set():
                    break
                frames = sim.step()
                buffer.add(frames)
                frame = frames[-1]
    except Exception:
        status = "simulation_error"
        raise
    finally:
        established_index = round(established_at / DECISION_PERIOD) if established_at is not None else len(tracker)
        after_established = tracker[established_index:]
        summary = {
            "status": status, "simulated_sec": frame.time, "target_gap_m": TARGET_GAP_M,
            "tolerance_m": dict(zip(("along", "cross", "altitude"), FORMATION_TOLERANCES_M)),
            "required_continuous_sec": FORMATION_DWELL_SEC,
            "formation_established_sec": established_at,
            "in_formation_fraction_after_established": (sum(after_established) / len(after_established)
                                                        if after_established else None),
            "in_formation_fraction": sum(tracker) / len(tracker) if tracker else None,
            "leader_controller": "pid",
            "leader_heading_schedule": [(t, angle) for t, angle, _ in ROUTE],
            "leader_altitude_schedule_m": [(t, altitude) for t, _, altitude in ROUTE],
            "model": sim.controller.path.name,
            "model_sha256": sim.model_sha256,
            "model_scenario": sim.scenario,
            "lowlevel_model": sim.lowlevel_path.name if sim.lowlevel_path else None,
        }
        (output / "follow_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def stream(client: DogfightClient, slots: tuple[str, str], buffer: PoseBuffer, job: Future,
           epoch: float, render_hz: int, duration: int) -> dict:
    start = epoch + DISPLAY_BUFFER_SEC
    next_frame = 0
    last_tick = -1.0
    published = []
    skipped = 0
    starved = 0
    while True:
        deadline = start + next_frame / render_hz
        time.sleep(max(0.0, deadline - time.perf_counter()))
        elapsed = time.perf_counter() - start
        due = max(next_frame, math.floor(elapsed * render_hz))
        skipped += due - next_frame
        next_frame = due + 1
        done = job.done()
        if done:
            job.result()
        requested_tick = min(due / render_hz, duration) * PHYSICS_HZ
        tick, poses, at_end = buffer.sample(requested_tick)
        if tick > last_tick:
            for slot, pose in zip(slots, poses):
                client.send_pose(slot, pose)
            for label, color, pose in zip(("LEADER", "FOLLOWER"), ("blue", "red"), poses):
                client.command("DISPLAY_VECTOR", position=pose.position.tolist(), direction=[0.0, 0.0, 0.0],
                               label=label, label_offset2D=[0.012, 0.022], label_size=0.020,
                               color=LABEL_COLORS[color])
            client.command("UPDATE_SCENE")
            published.append(time.perf_counter())
            last_tick = tick
        else:
            starved += 1
        if done and at_end:
            break

    intervals = np.diff(published) * 1000.0
    return {
        "requested_hz": render_hz, "published_frames": len(published),
        "published_hz": float(1000.0 / np.mean(intervals)) if intervals.size else None,
        "interval_p95_ms": float(np.percentile(intervals, 95)) if intervals.size else None,
        "interval_max_ms": float(np.max(intervals)) if intervals.size else None,
        "skipped_display_slots": skipped, "simulation_buffer_waits": starved,
    }


def run_live(sim: FollowSimulation, output: Path, args: argparse.Namespace, client: DogfightClient,
             producer=produce) -> None:
    slots = (args.leader_plane_id, args.follower_plane_id)
    available = client.planes()
    if not all(slot in available for slot in slots):
        raise ValueError(f"Dogfight 2 机位不可用。当前机位为 {', '.join(available)}")
    initial = sim.frame()
    client.command("DISABLE_LOG")
    for slot in slots:
        client.use_external_pose(slot)
    for slot, pose in zip(slots, initial.poses):
        client.send_pose(slot, pose)
    for slot, pose in zip(slots, initial.poses):
        client.confirm_pose(slot, pose)
    print(f"领机 A {slots[0]}，本机 {slots[1]}。", flush=True)

    buffer = PoseBuffer(initial)
    stop = Event()
    client.command("SET_CLIENT_UPDATE_MODE", flag=True)
    try:
        with precise_timer(), ThreadPoolExecutor(max_workers=1) as pool:
            epoch = time.perf_counter()
            job = pool.submit(producer, sim, initial, buffer, output, args.duration_sec, epoch, stop)
            try:
                timing = stream(client, slots, buffer, job, epoch, args.render_hz, args.duration_sec)
            finally:
                stop.set()
    finally:
        with suppress(OSError):
            client.command("SET_CLIENT_UPDATE_MODE", flag=False)
    (output / "display_timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    if timing["published_hz"] is not None:
        print(f"实际发送 {timing['published_hz']:.1f} Hz，帧间隔 P95 {timing['interval_p95_ms']:.1f} ms。", flush=True)


def display(sim, args, output, producer=produce):
    if args.offline:
        initial = sim.frame()
        producer(sim, initial, PoseBuffer(initial), output, args.duration_sec, None, Event())
        return
    host = args.host or socket.gethostbyname(socket.gethostname())
    with socket.create_connection((host, args.port), timeout=SOCKET_TIMEOUT_SEC) as connection:
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        client = DogfightClient(connection)
        try:
            run_live(sim, output, args, client, producer)
        finally:
            client.disconnect()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True, help="无武器分层或端到端 PPO actor 权重")
    parser.add_argument("--model-scenario", choices=SCENARIOS, help="训练场景，默认按仓库的动作头识别")
    parser.add_argument("--lowlevel-actor-path", type=Path, help="分层模型配套的低层飞控权重")
    parser.add_argument("--host", help="Network mode 左上角的地址，默认使用本机主机名对应地址")
    parser.add_argument("--port", type=int, default=DOGFIGHT_PORT)
    parser.add_argument("--leader-plane-id", default="ennemy_1")
    parser.add_argument("--follower-plane-id", default="ally_2")
    parser.add_argument("--render-hz", type=int, default=RENDER_HZ, help="显示位姿发送频率，默认 60 Hz")
    parser.add_argument("--duration-sec", type=int, default=DURATION_SEC, help="演示时长，可缩短用于联调")
    parser.add_argument("--output-dir", type=Path, help="结果目录，指定时需为新目录")
    parser.add_argument("--offline", action="store_true", help="只生成轨迹和指标，不连接 Dogfight 2")
    args = parser.parse_args()
    if not 5 <= args.render_hz <= PHYSICS_HZ or not 1 <= args.port <= 65535:
        parser.error("--render-hz 必须在 5–60 之间，--port 必须在 1–65535 之间")
    if not 1 <= args.duration_sec <= DURATION_SEC:
        parser.error(f"--duration-sec 必须在 1–{DURATION_SEC} 之间")
    if args.leader_plane_id == args.follower_plane_id:
        parser.error("领机与跟随机必须使用不同机位")
    return args


def main() -> int:
    if sys.platform == "win32" and os.environ.get("MSYSTEM") and "PYTHONIOENCODING" not in os.environ:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = parse_args()
    try:
        torch.set_num_threads(1)
        scenario = args.model_scenario or model_scenario(args.model_path)
        sim = FollowSimulation(args.model_path, scenario, args.lowlevel_actor_path)
        try:
            output = args.output_dir or (REPO_ROOT / "experiments/results/dogfight_follow"
                                         / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f"))
            output.mkdir(parents=True)
            print(f"模型场景 {scenario}，结果写入 {output.resolve()}", flush=True)
            display(sim, args, output)
        finally:
            sim.close()
    except KeyboardInterrupt:
        print("演示已停止，已生成的轨迹和指标已保存。", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"跟飞演示失败（{args.host or '本机'}，端口 {args.port}）\n{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
