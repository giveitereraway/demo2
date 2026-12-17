#!/usr/bin/env python
"""Astra 中文指令终端。先打开 Dogfight 2 的 Network mode，或用 --offline 生成轨迹。"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from queue import SimpleQueue
import sys
from threading import Thread
import time

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_system.flight_control import FOLLOW_GAP
from agent_system.flight_plan import RESUME, check_targets, parse_command
from agent_system.llm import SiliconFlowClient
from agent_system.settings import AgentSettings, REPO_ROOT
from dogfight2.follow_simulation import FollowSimulation, LEADER_ALTITUDE_FT, model_scenario
from dogfight2.run_follow_dogfight import DOGFIGHT_PORT, RENDER_HZ, display
from envs.JSBSim.tasks.keep_targets import SCENARIO, is_keep_scenario


LEVEL = ((0, 0, LEADER_ALTITUDE_FT * .3048),)
GENTLE = LEVEL + ((15, 0, 6096), (50, 15, 6400), (85, 0, 6096), (120, 0, 6096))


class Astra(FollowSimulation):
    gap_m = FOLLOW_GAP
    right_m = 50

    def __init__(self, args):
        try:
            detected = model_scenario(args.actor_path)
        except Exception:
            detected = SCENARIO
        scenario = detected if is_keep_scenario(detected) else SCENARIO
        super().__init__(args.actor_path, scenario, args.lowlevel_actor_path)
        self.route = GENTLE if args.route == "gentle" else LEVEL
        self.inbox = SimpleQueue()
        self.client = SiliconFlowClient(timeout=30) if args.llm else None

    def parse_instruction(self, text):
        cmd = parse_command(text, self.client)
        check_targets(cmd, {"A"} if self.leader is not None and self.leader.is_alive else set())
        return cmd

    def read_commands(self):
        # 解析与仿真分开。交还或退出时，延迟返回的模型结果自动失效。
        def resolve(text, serial):
            try:
                plan = self.parse_instruction(text)
                if serial == version:
                    self.inbox.put((text, plan))
            except (ValueError, RuntimeError, OSError) as exc:
                if serial == version:
                    print(f"指令未生效：{exc}", flush=True)

        version = 0
        while True:
            try:
                text = input().strip()
            except EOFError:
                return
            if not text:
                continue
            version += 1
            if text in ("退出", "quit"):
                self.inbox.put((text, None))
                return
            if self.client and text not in RESUME:
                Thread(target=resolve, args=(text, version), daemon=True).start()
            else:
                resolve(text, version)


def produce(sim, initial, buffer, output, duration, epoch, stop):
    if epoch is not None:
        print("输入中文指令，如“如果 A 爬升，就稍微加速”。输入“恢复自主”或“退出”。", flush=True)
        Thread(target=sim.read_commands, daemon=True).start()
    frame = initial
    with (output / "flight.txt.acmi").open("x", encoding="utf-8") as acmi, \
            (output / "steps.jsonl").open("x", encoding="utf-8") as log:
        acmi.write("FileType=text/acmi/tacview\nFileVersion=2.1\n0,ReferenceTime=2020-04-01T00:00:00Z\n")
        while True:
            acmi.write(f"#{frame.time:.2f}\n{sim.leader.log()}\n{sim.follower.log()}\n")
            if frame.time >= duration or stop.is_set():
                break
            if min(pose.position[1] for pose in frame.poses) < sim.env.config.altitude_limit:
                print("低于仿真高度下限，停止运行。")
                break
            if epoch is not None and stop.wait(max(0, epoch + frame.time - time.perf_counter())):
                break
            command = {}
            while not sim.inbox.empty():
                text, cmd = sim.inbox.get()
                if cmd is None:
                    return
                sim.controller.plan = cmd
                command = {"instruction": text, "plan": cmd["steps"] if isinstance(cmd, dict) and cmd.get("op") == "replace" else cmd}
            frames = sim.step()
            record = sim.controller.record
            if record["event"]:
                print(f'{frame.time:.1f}s  {record["event"]}', flush=True)
            log.write(json.dumps({**command, **record}, ensure_ascii=False, allow_nan=False) + "\n")
            buffer.add(frames)
            frame = frames[-1]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    settings = AgentSettings.load()
    for arg, key in (("--actor-path", "ASTRA_ACTOR_PATH"), ("--lowlevel-actor-path", "ASTRA_LOWLEVEL_ACTOR_PATH")):
        path = os.getenv(key)
        parser.add_argument(arg, type=Path, default=path, required=not path, help=f"权重文件，可在 .env 配置 {key}")
    parser.add_argument("--instruction", help="在第一个仿真步开始执行的中文指令")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--llm", action="store_true", help="使用已配置的大模型解析指令（默认）")
    mode.add_argument("--local", dest="llm", action="store_false", help="仅在本地解析，不调用模型服务")
    parser.add_argument("--route", choices=("level", "gentle"), default="level")
    parser.add_argument("--offline", action="store_true", help="仅运行仿真，不连接 Dogfight 2 或读取终端")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int, default=DOGFIGHT_PORT)
    parser.add_argument("--leader-plane-id", default="ennemy_1")
    parser.add_argument("--follower-plane-id", default="ally_2")
    parser.add_argument("--duration-sec", type=int, default=240)
    parser.add_argument("--output-dir", type=Path, help="新建的结果目录")
    parser.set_defaults(render_hz=RENDER_HZ, llm=True)
    args = parser.parse_args(argv)
    for path in (args.actor_path, args.lowlevel_actor_path):
        if not path.is_file() or not path.with_name("model_config.json").is_file():
            parser.error(f"需要权重文件及同目录的 model_config.json：{path}")
    if args.duration_sec <= 0 or not 1 <= args.port <= 65535 or args.leader_plane_id == args.follower_plane_id:
        parser.error("请检查演示时长、端口和双机机位")
    if args.llm and not settings.has_llm_credentials:
        print("未配置 SILICONFLOW_API_KEY，改用本地解析。", file=sys.stderr)
        args.llm = False
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(1)
    try:
        sim = Astra(args)
        try:
            if args.instruction:
                sim.inbox.put((args.instruction, sim.parse_instruction(args.instruction)))
            output = args.output_dir or REPO_ROOT / "experiments/results/astra" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            output.mkdir(parents=True)
            mode = "LLM" if sim.client else "本地"
            print(f"KEEP 模型已加载，使用{mode}解析。结果目录：{output.resolve()}", flush=True)
            display(sim, args, output, produce)
        finally:
            sim.close()
    except KeyboardInterrupt:
        return 130
    except (ValueError, RuntimeError, KeyError, OSError) as exc:
        print(f"Astra 运行失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
