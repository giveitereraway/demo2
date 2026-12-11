#!/usr/bin/env python
"""
第五章座舱级“人-LLM-HRL”实时共驾闭环演示脚本（支持无武器与带弹双场景、正交双通道指令与统一三维子目标总线）：
    python scripts/agent/agent_tactical_1v1_demo.py --scenario-name 1v1/NoWeapon/HierarchySelfplay --actor-path <ckpt> --render-mode txt
    python scripts/agent/agent_tactical_1v1_demo.py --scenario-name 1v1/ShootMissile/HierarchySelfplay --actor-path <ckpt> --render-mode real_time
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.cockpit_loop import (
    CockpitAgentController,
    EnemyCockpitController,
    apply_custom_initial_states,
    make_cockpit_env,
)
from agent_system.llm import SiliconFlowClient
from agent_system.settings import AgentSettings, DEFAULT_TACTICAL_ACTOR_PATH
from agent_system.tactical_actions import (
    ACTION_BY_ID,
    action_chinese_name,
    action_name,
    parse_action_reference,
    weapon_roe_chinese_name,
)
from agent_system.tactical_parser import TacticalDecision, decision_to_log, parse_tactical_instruction
from agent_system.tactical_policy import HierarchicalSubgoalPolicy, resolve_actor_checkpoint_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="1v1 cockpit Human-LLM-HRL shared autonomy demo.")
    parser.add_argument(
        "--actor-path",
        default=str(DEFAULT_TACTICAL_ACTOR_PATH),
        help="第四章 HierarchySelfplay（[7,9,5] / [3,7,5] 无武器/带弹）或旧版 TacticalHierarchySelfplay 权重路径。",
    )
    parser.add_argument(
        "--enemy-path",
        default=None,
        help="敌机策略权重路径；不传时复用 --actor-path。显式传 --enemy-action 时优先使用固定战术动作。",
    )
    parser.add_argument(
        "--lowlevel-actor-path",
        default=None,
        help="第三章低层姿态控制器权重路径；默认使用 envs/JSBSim/model/actor_heading.pt。",
    )
    parser.add_argument("--scenario-name", default="1v1/NoWeapon/HierarchySelfplay")
    parser.add_argument("--agent-id", default="A0100")
    parser.add_argument("--enemy-action", default=None, help="敌机固定战术动作；传入后优先于 --enemy-path。")
    parser.add_argument("--hold-steps", type=int, default=10)
    parser.add_argument("--initial-roe", choices=["AUTO", "HOLD"], default="AUTO")
    parser.add_argument("--initial-distance-m", type=float, default=None, help="可选初始间距（米）；无武器建议 4500，带弹建议 20000。")
    parser.add_argument("--radar-level", type=int, default=0, help="可选机载雷达退化档位（0..5）。")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda:0")
    parser.add_argument("--render-mode", choices=["none", "txt", "real_time"], default="txt")
    parser.add_argument("--log-path", default="output/agent_tactical_1v1/demo_log.jsonl")
    parser.add_argument("--acmi-path", default="output/agent_tactical_1v1/demo.txt.acmi")
    parser.add_argument("--step-sleep", type=float, default=0.2)
    parser.add_argument("--status-interval", type=int, default=0, help="终端状态打印间隔；0 表示只在人工指令或安全覆盖时打印。")
    parser.add_argument("--verbose-steps", action="store_true", help="每个仿真步都打印状态，主要用于调试。")
    parser.add_argument("--disable-llm", action="store_true", help="只使用关键词解析，不调用 LLM。")
    parser.add_argument("--disable-safety", action="store_true", help="关闭双层航电安全护栏（仅用于对照调试）。")
    return parser


def start_input_thread() -> queue.Queue[str]:
    input_queue: queue.Queue[str] = queue.Queue()

    def worker() -> None:
        while True:
            try:
                line = input()
            except EOFError:
                break
            input_queue.put(line)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    return input_queue


def drain_latest_instruction(input_queue: queue.Queue[str]) -> str | None:
    latest: str | None = None
    while True:
        try:
            latest = input_queue.get_nowait()
        except queue.Empty:
            return latest


def resolve_agent_index(env, agent_id: str) -> int:
    ordered_ids = (env.ego_ids + env.enm_ids)[: env.num_agents]
    if agent_id not in ordered_ids:
        raise ValueError(f"agent-id {agent_id} 不在当前 1v1 环境智能体列表中: {ordered_ids}")
    return ordered_ids.index(agent_id)


def resolve_opponent_index(env, agent_id: str) -> int:
    ordered_ids = (env.ego_ids + env.enm_ids)[: env.num_agents]
    opponent_indices = [index for index, current_agent_id in enumerate(ordered_ids) if current_agent_id != agent_id]
    if len(opponent_indices) != 1:
        raise ValueError(f"当前 demo 只支持 1v1，无法为 {agent_id} 唯一确定敌机: {ordered_ids}")
    return opponent_indices[0]


def make_client(disable_llm: bool) -> SiliconFlowClient | None:
    if disable_llm:
        return None
    settings = AgentSettings.load()
    return SiliconFlowClient(settings) if settings.has_llm_credentials else None


def resolve_repo_path(path_text: str) -> Path:
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def write_log(log_file, payload: dict[str, object]) -> None:
    log_file.write(json.dumps(payload, ensure_ascii=False) + "\n")
    log_file.flush()


def should_print_status(
    *,
    step: int,
    status_interval: int,
    verbose_steps: bool,
    had_instruction: bool,
    safety_overridden: bool,
) -> bool:
    if verbose_steps:
        return True
    if had_instruction or safety_overridden:
        return True
    return status_interval > 0 and step % status_interval == 0


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    fixed_enemy_action_id: int | None = None
    if args.enemy_action:
        fixed_enemy_action_id = parse_action_reference(args.enemy_action)
        if fixed_enemy_action_id is None:
            raise ValueError(f"无法识别 enemy-action: {args.enemy_action}")

    actor_path = resolve_actor_checkpoint_path(args.actor_path) if args.actor_path else None
    enemy_path = resolve_actor_checkpoint_path(args.enemy_path or args.actor_path) if (args.enemy_path or args.actor_path) else None
    log_path = resolve_repo_path(args.log_path)
    acmi_path = resolve_repo_path(args.acmi_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    acmi_path.parent.mkdir(parents=True, exist_ok=True)

    env, is_shoot = make_cockpit_env(args.scenario_name, seed=args.seed, radar_level=args.radar_level)
    obs_dim = int(env.observation_space.shape[0])

    own_policy = (
        HierarchicalSubgoalPolicy.load(
            actor_path, obs_dim=obs_dim, is_shoot=is_shoot, device_name=args.device
        )
        if actor_path is not None and actor_path.exists()
        else None
    )
    enemy_policy = (
        HierarchicalSubgoalPolicy.load(
            enemy_path, obs_dim=obs_dim, is_shoot=is_shoot, device_name=args.device
        )
        if fixed_enemy_action_id is None and enemy_path is not None and enemy_path.exists()
        else None
    )

    cockpit = CockpitAgentController(
        policy=own_policy,
        lowlevel_actor_path=args.lowlevel_actor_path,
        device_name="cpu",
        hold_steps=args.hold_steps,
        initial_weapon_roe=args.initial_roe,
        is_shoot=is_shoot,
        missile_aware=is_shoot,
        enable_flight_guard=not args.disable_safety,
        enable_weapon_guard=not args.disable_safety,
    )
    enemy = EnemyCockpitController(
        policy=enemy_policy,
        fixed_action_id=fixed_enemy_action_id,
        lowlevel_actor_path=args.lowlevel_actor_path,
        device_name="cpu",
        is_shoot=is_shoot,
        missile_aware=is_shoot,
    )

    input_queue = start_input_thread()
    client = make_client(args.disable_llm)
    tacview = None
    if args.render_mode == "real_time":
        from runner.tacview import Tacview

        tacview = Tacview()

    print("1v1 cockpit Human-LLM-HRL shared autonomy demo started.")
    print("支持正交双通道指令：机动原语（如“向左防御转弯”“高悠悠”）与武器 ROE（“武器静默”“允许自由开火”“立即发射导弹”）。")
    print("输入 quit/exit/退出 结束演示。")
    print(f"scenario: {args.scenario_name} (shoot={is_shoot}), actor: {actor_path} (mode={own_policy.policy_mode if own_policy else 'rule_fallback'})")
    print(f"enemy: {enemy.source_label}, log: {log_path}")

    default_distance = 20000.0 if is_shoot else 4500.0
    if args.initial_distance_m is not None or not is_shoot:
        obs = apply_custom_initial_states(
            env,
            distance_m=float(args.initial_distance_m if args.initial_distance_m is not None else default_distance),
            ego_id=args.agent_id,
        )
    else:
        obs = env.reset()
    cockpit.reset()
    enemy.reset()

    agent_index = resolve_agent_index(env, args.agent_id)
    enemy_index = resolve_opponent_index(env, args.agent_id)
    ordered_ids = (env.ego_ids + env.enm_ids)[: env.num_agents]
    enemy_id = ordered_ids[enemy_index]
    dones = np.zeros((env.num_agents, 1), dtype=bool)

    if args.render_mode == "txt":
        env.render(mode="txt", filepath=str(acmi_path))
    elif args.render_mode == "real_time":
        env.render(mode="real_time", tacview=tacview)

    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            write_log(
                log_file,
                {
                    "event": "start",
                    "time": datetime.now().isoformat(timespec="seconds"),
                    "scenario_name": args.scenario_name,
                    "is_shoot": is_shoot,
                    "agent_id": args.agent_id,
                    "actor_path": str(actor_path) if actor_path else "",
                    "policy_mode": own_policy.policy_mode if own_policy else "rule_fallback",
                    "enemy_source": enemy.source_label,
                    "hold_steps": args.hold_steps,
                    "initial_roe": args.initial_roe,
                    "safety_enabled": not args.disable_safety,
                },
            )

            while env.current_step < args.max_steps and not bool(np.asarray(dones).all()):
                raw_instruction = drain_latest_instruction(input_queue)
                if raw_instruction is not None and raw_instruction.strip().lower() in {"quit", "exit", "q", "退出", "结束"}:
                    break

                manual_decision: TacticalDecision | None = None
                if raw_instruction is not None and raw_instruction.strip():
                    manual_decision = parse_tactical_instruction(
                        raw_instruction,
                        client=client,
                        agent_id=args.agent_id,
                    )
                    if not manual_decision.valid:
                        print(f"[manual rejected] {raw_instruction}: {manual_decision.reason}")

                step_record = cockpit.step(obs[agent_index], env, args.agent_id, manual_decision=manual_decision)
                enemy_action, enemy_tactical_id = enemy.act(obs[enemy_index], env, enemy_id)

                actions = [None, None]
                actions[agent_index] = step_record.env_action
                actions[enemy_index] = enemy_action
                obs, rewards, dones, info = env.step(np.asarray(actions, dtype=np.int64))

                if args.render_mode == "txt":
                    env.render(mode="txt", filepath=str(acmi_path))
                elif args.render_mode == "real_time":
                    env.render(mode="real_time", tacview=tacview)

                g_raw = step_record.safety.original_delta_control
                g_safe = step_record.safety.delta_control
                log_payload = {
                    "event": "step",
                    "step": int(env.current_step),
                    "source": step_record.scheduled.source,
                    "instruction": raw_instruction or "",
                    "maneuver_action_id": step_record.scheduled.maneuver_action_id,
                    "maneuver_action_name": (
                        action_name(step_record.scheduled.maneuver_action_id)
                        if step_record.scheduled.maneuver_action_id is not None
                        else "SUBGOAL_RL"
                    ),
                    "weapon_roe": step_record.scheduled.weapon_roe,
                    "requested_weapon_roe": step_record.scheduled.requested_weapon_roe,
                    "subgoal_raw": [float(v) for v in g_raw],
                    "subgoal_safe": [float(v) for v in g_safe],
                    "shoot_raw": int(step_record.safety.original_shoot_cmd),
                    "shoot_safe": int(step_record.safety.shoot_cmd),
                    "safety_overridden": bool(step_record.safety.overridden),
                    "flight_reasons": list(step_record.safety.flight_reasons),
                    "weapon_reason": step_record.safety.weapon_reason,
                    "safety_reason": step_record.safety.reason,
                    "remaining_manual_steps": int(step_record.scheduled.remaining_manual_steps),
                    "altitude_m": float(step_record.safety_state.altitude_m),
                    "speed_mps": float(step_record.safety_state.speed_mps),
                    "roll_deg": float(step_record.roll_deg),
                    "nz_g": float(step_record.nz_g),
                    "remaining_missiles": int(step_record.safety_state.remaining_missiles),
                    "hidden_state_norm": float(step_record.hidden_state_norm),
                    "enemy_source": enemy.source_label,
                    "enemy_tactical_id": enemy_tactical_id,
                    "reward": np.asarray(rewards).reshape(-1).astype(float).tolist(),
                    "done": np.asarray(dones).reshape(-1).astype(bool).tolist(),
                }
                if manual_decision is not None:
                    log_payload["manual_decision"] = decision_to_log(manual_decision)
                write_log(log_file, log_payload)

                if should_print_status(
                    step=int(env.current_step),
                    status_interval=args.status_interval,
                    verbose_steps=args.verbose_steps,
                    had_instruction=manual_decision is not None,
                    safety_overridden=step_record.safety.overridden,
                ):
                    maneuver_label = (
                        f"{step_record.scheduled.maneuver_action_id}:{ACTION_BY_ID[step_record.scheduled.maneuver_action_id].chinese_name}"
                        if step_record.scheduled.maneuver_action_id is not None
                        else "HRL子目标"
                    )
                    print(
                        f"[step {env.current_step:04d}] src={step_record.scheduled.source} "
                        f"maneuver={maneuver_label} roe={step_record.scheduled.weapon_roe}({weapon_roe_chinese_name(step_record.scheduled.weapon_roe)}) "
                        f"g_safe=[dh={g_safe[0]:+.2f}, dpsi={np.rad2deg(g_safe[1]):+.1f}°, dv={g_safe[2]:+.2f}] "
                        f"shoot={step_record.safety.shoot_cmd} h={step_record.safety_state.altitude_m:.0f}m u={step_record.safety_state.speed_mps:.0f}m/s"
                        + (f" [SAFE: {step_record.safety.reason}]" if step_record.safety.overridden else "")
                    )

                if args.step_sleep > 0:
                    time.sleep(args.step_sleep)
    finally:
        env.close()

    print("demo finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
