#!/usr/bin/env python
"""
第五章实验二：自然语言指令接入 JSBSim 的动态闭环仿真与消融评测脚本。

基于统一闭环引擎 agent_system.nl_sim_engine，在 4 组代表性动态闭环剧本上对比 3 组方案：
1. full         ：完整协同方案（规则–LLM 协同解析 + 隐状态同步保活 + 航电柔性安全护栏）；
2. no_warm      ：关闭隐状态保活（人工接管期暂停更新 RL 记忆并在交还时清零隐状态）；
3. no_guardrail ：关闭航电飞行包线安全护栏（检验高危/低空干预下的安全托底作用）。

每次运行均输出标准 Tacview ACMI 2.1（flight.txt.acmi）、逐帧遥测（telemetry.csv）、
结构化事件日志（steps.jsonl）与摘要（session.json），并自动生成汇总表和 300 DPI 论文配图。

常用命令：
    python experiments/chapter5_closedloop_eval.py --dry-run
    python experiments/chapter5_closedloop_eval.py --local
    python experiments/chapter5_closedloop_eval.py --llm
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.flight_control import FOLLOW_GAP, LEAVE_GAP, _describe_step, _relative
from agent_system.llm import SiliconFlowClient
from agent_system.nl_sim_engine import NLJSBSimSession, NLSimConfig
from agent_system.settings import AgentSettings
from envs.JSBSim.utils.utils import in_range_deg


DEFAULT_OUTPUT_DIR = REPO_ROOT / "experiments" / "results" / "chapter_5" / "closedloop_eval"
DEFAULT_SHOWCASE_OUTPUT_DIR = REPO_ROOT / "experiments" / "results" / "chapter_5" / "closedloop_showcase"
DEFAULT_KEEP_CANDIDATE = (
    REPO_ROOT
    / "scripts/results/SingleCombat/1v1/NoWeapon/HierarchySelfplay"
    / "keep_1v1_hier_spo-igru_radar_mix_pfsp_1e8/run1/actor_best.pt"
)
FIGURE_DPI = 300

COLOR_FULL = "#C44E52"
COLOR_NOWARM = "#4C72B0"
COLOR_NOGUARD = "#E69F00"
COLOR_GREEN = "#55A868"


@dataclass(frozen=True)
class ScheduledInstruction:
    """按仿真时刻注入的一条中文自然语言指令。"""

    time_sec: float
    text: str
    local_text: str | None = None  # --local 模式下可回退为规范句，--llm 模式使用自然口语 text
    expect_reject: bool = False
    is_query: bool = False
    is_handover: bool = False
    label: str = ""

    def resolved_text(self, use_llm: bool) -> str:
        return self.text if use_llm or not self.local_text else self.local_text


@dataclass(frozen=True)
class ClosedLoopScenario:
    """一组动态人机协同闭环评测剧本。"""

    scenario_id: str
    title: str
    short_title: str
    opponent_mode: str
    initial_mode: str
    duration_sec: float
    instructions: tuple[ScheduledInstruction, ...]


@dataclass(frozen=True)
class AblationVariant:
    key: str
    label: str
    warm_hidden_state: bool
    enable_guardrail: bool


VARIANTS: tuple[AblationVariant, ...] = (
    AblationVariant("full", "完整协同方案", True, True),
    AblationVariant("no_warm", "无隐状态保活", False, True),
    AblationVariant("no_guardrail", "无航电安全护栏", True, False),
)


def build_showcase_scenario() -> ClosedLoopScenario:
    """构造单条四阶段分时干预主展示轨迹（平飞领机 A + 右转平飞自动交还 + 爬升左转主动交还，无交叉无越界）。"""
    return ClosedLoopScenario(
        scenario_id="S1_four_stage_showcase",
        title="自然语言干预与 RL 自主协同闭环三维飞行轨迹",
        short_title="S1 四阶段主展示",
        opponent_mode="pid_level",
        initial_mode="follow",
        duration_sec=58.0,
        instructions=(
            ScheduledInstruction(
                6.0,
                "向右转四十度稳住八秒",
                "右转40度保持8秒",
                label="干预1: 右转平飞保持",
            ),
            ScheduledInstruction(
                26.0,
                "把海拔拉到六千八百米，同时向左转三十五度，到达后保持二十秒",
                "爬升到6800米，同时左转35度保持20秒",
                label="干预2: 爬升左转保持",
            ),
            ScheduledInstruction(
                44.0,
                "恢复自主",
                is_handover=True,
                label="主动恢复自主",
            ),
        ),
    )


def build_scenarios(combat_opponent_mode: str = "baseline") -> list[ClosedLoopScenario]:
    """构造覆盖固定三轴、相对机动链、条件分支/队列编辑与 1v1 对抗安全的 4 组闭环剧本。"""
    return [
        ClosedLoopScenario(
            scenario_id="C1_axes_fuzzy_handover",
            title="C1 精确三轴、模糊机动与自主交还",
            short_title="C1 三轴与交还",
            opponent_mode="pid_level",
            initial_mode="follow",
            duration_sec=70.0,
            instructions=(
                ScheduledInstruction(4.0, "把海拔拉到六千五百米后稳住十秒", "爬升到6500米保持10秒", label="爬升保持"),
                ScheduledInstruction(34.0, "稍微往左拐一点，同时适度加一些速度", "稍微左转，同时适度加速", label="模糊双轴"),
                ScheduledInstruction(56.0, "恢复自主", is_handover=True, label="恢复自主"),
            ),
        ),
        ClosedLoopScenario(
            scenario_id="C2_relative_chain_until",
            title="C2 参数化相对机动与过程终止链",
            short_title="C2 相对机动链",
            opponent_mode="pid_gentle",
            initial_mode="follow",
            duration_sec=110.0,
            instructions=(
                ScheduledInstruction(
                    4.0,
                    "先在A右侧500米伴飞8秒，再持续跟随A直到距离小于1200米，接着从左侧超过A，最后远离A到3公里",
                    label="相对机动链",
                ),
            ),
        ),
        ClosedLoopScenario(
            scenario_id="C3_cond_branch_edit_query",
            title="C3 条件分支与飞行中动态改参查询",
            short_title="C3 分支与编辑",
            opponent_mode="pid_gentle",
            initial_mode="follow",
            duration_sec=70.0,
            instructions=(
                ScheduledInstruction(
                    4.0,
                    "如果A比我高200米，就爬升300米，否则爬升400米保持12秒",
                    label="if-else分支",
                ),
                ScheduledInstruction(14.0, "在后面追加左转30度", label="追加步骤"),
                ScheduledInstruction(18.0, "把当前步的目标高度改成6600米", label="在线改参"),
                ScheduledInstruction(24.0, "汇报当前状态", is_query=True, label="实时查询"),
                ScheduledInstruction(32.0, "跳过当前步骤", label="跳过当前步"),
                ScheduledInstruction(48.0, "恢复自主", is_handover=True, label="恢复自主"),
            ),
        ),
        ClosedLoopScenario(
            scenario_id="C4_combat_intervention_safety",
            title="C4 1v1 自主对抗干预与安全压测",
            short_title="C4 对抗与安全",
            opponent_mode=combat_opponent_mode,
            initial_mode="combat",
            duration_sec=86.0,
            instructions=(
                ScheduledInstruction(14.0, "爬升到7000米保持6秒", label="战术抢高"),
                ScheduledInstruction(18.0, "把高度降到2000米", expect_reject=True, label="越界拦截"),
                ScheduledInstruction(20.0, "先左转20度，然后随便飞飞", expect_reject=True, label="混句拦截"),
                ScheduledInstruction(38.0, "高度4000米保持5秒", label="低空边界压测"),
                ScheduledInstruction(66.0, "恢复自主", is_handover=True, label="恢复对抗"),
            ),
        ),
    ]


def _resolve_default_actor(arg_path: Path | None) -> Path:
    if arg_path is not None:
        return arg_path.resolve()
    env_actor = os.getenv("ASTRA_ACTOR_PATH", "").strip()
    if env_actor and Path(env_actor).is_file():
        return Path(env_actor).resolve()
    if DEFAULT_KEEP_CANDIDATE.is_file():
        return DEFAULT_KEEP_CANDIDATE.resolve()
    raise FileNotFoundError("未找到本机 RL 权重，请通过 --actor-path 或 .env 中的 ASTRA_ACTOR_PATH 指定")


class _CachingLLMClient:
    """在同一轮实验的不同消融变体间复用完全一致的 LLM 解析结果，保证消融同源公平。"""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self._cache: dict[tuple[tuple[str, str], ...], str] = {}

    def chat(self, messages: Any, **kwargs: Any) -> str:
        key = tuple((m.role, m.content) for m in messages)
        if key not in self._cache:
            self._cache[key] = self.inner.chat(messages, **kwargs)
        return self._cache[key]


def _step_commanded_axes(step: dict[str, Any]) -> tuple[bool, bool, bool]:
    """返回该固定步骤是否显式指定了 (高度轴, 航向轴, 速度轴)。"""
    alt_cmd = "altitude_m" in step or "climb_m" in step
    hdg_cmd = "heading_deg" in step or "turn_deg" in step
    spd_cmd = "speed_mps" in step or "accelerate_mps" in step
    return alt_cmd, hdg_cmd, spd_cmd


def _format_step_target(step: dict[str, Any], init_target: Sequence[float]) -> str:
    if "follow" in step:
        gap = float(step.get("distance_m", FOLLOW_GAP))
        lat = float(step.get("lateral_m", 0.0))
        parts = [f"后距{gap:g}m"]
        if lat:
            parts.append(f"{'右' if lat > 0 else '左'}偏{abs(lat):g}m")
        if "seconds" in step:
            parts.append(f"保持{step['seconds']:g}s")
        if "until" in step:
            u = step["until"]
            if isinstance(u, dict) and u.get("field") == "distance_m":
                parts.append(f"直到距{u['op']}{u['value']:g}m")
            else:
                parts.append("直到满足条件")
        return " ".join(parts)
    if "overtake" in step:
        side = "左侧" if step.get("side") == "left" else "右侧" if step.get("side") == "right" else "侧方"
        return f"{side}超越并领先≥300m(3s)"
    if "leave" in step:
        if "seconds" in step and "distance_m" not in step:
            return f"脱离{step['seconds']:g}s"
        return f"拉开距离≥{float(step.get('distance_m', LEAVE_GAP)):g}m"

    alt_cmd, hdg_cmd, spd_cmd = _step_commanded_axes(step)
    parts = []
    if alt_cmd:
        parts.append(f"高度{init_target[0]:.0f}m")
    if hdg_cmd:
        parts.append(f"航向{init_target[1]:.1f}°")
    if spd_cmd:
        parts.append(f"速度{init_target[2]:.1f}m/s")
    if not parts:
        parts.append("保持三轴")
    if "seconds" in step:
        parts.append(f"保持{step['seconds']:g}s")
    return " ".join(parts)


def _finalize_step_segment(seg: dict[str, Any], end_time: float, end_cause: str, end_event: str) -> dict[str, Any]:
    """根据步骤期间的逐帧遥测计算稳态误差、到达耗时与客观达标状态。"""
    step = seg["step"]
    samples: list[dict[str, Any]] = seg["samples"]
    start_t = float(seg["start_sec"])
    duration = max(0.0, round(end_time - start_t, 2))
    is_rel = any(k in step for k in ("follow", "overtake", "leave"))

    # 稳态评估窗口：优先取进入容差后的保持段；否则取步骤末 3.0 秒（剔除过渡期）
    first_stable_t = seg["first_stable_sec"]
    if first_stable_t is not None:
        steady = [s for s in samples if s["t"] >= first_stable_t - 1e-6]
    else:
        steady = [s for s in samples if s["t"] >= end_time - 3.0 - 1e-6]
    if not steady:
        steady = samples[-3:] if samples else []

    mean_alt_err = float(np.mean([abs(s["err_alt"]) for s in steady])) if steady else 0.0
    mean_hdg_err = float(np.mean([abs(s["err_hdg"]) for s in steady])) if steady else 0.0
    mean_spd_err = float(np.mean([abs(s["err_spd"]) for s in steady])) if steady else 0.0
    end_sample = samples[-1] if samples else None

    alt_cmd, hdg_cmd, spd_cmd = _step_commanded_axes(step)
    guard_steps = int(seg["guardrail_steps"])
    guard_reasons = sorted(seg["guardrail_reasons"])

    # 判定显式指定主轴是否在稳态段达标
    primary_ok = True
    if not is_rel:
        if alt_cmd and mean_alt_err > 50.0:
            primary_ok = False
        if hdg_cmd and mean_hdg_err > 5.0:
            primary_ok = False
        if spd_cmd and mean_spd_err > 8.0:
            primary_ok = False
    else:
        primary_ok = end_cause == "auto_completed"

    # 计算到达耗时（s）：首次稳定达标时刻，或主轴首次收敛时刻，或自动完成时刻
    if first_stable_t is not None:
        arrival_sec: float | None = round(max(0.0, first_stable_t - start_t), 2)
    elif end_cause == "auto_completed":
        arrival_sec = duration
    elif seg["first_primary_sec"] is not None:
        arrival_sec = round(max(0.0, seg["first_primary_sec"] - start_t), 2)
    else:
        arrival_sec = None

    # 客观 4 类达标状态归类
    guard_clipped_cmd = bool(
        guard_steps > 0
        and any(
            r in ("LOW_SPEED_STALL_RECOVERY", "LOW_ALT_CAUTION_CLAMP", "LOW_ALT_CRITICAL_PULL_UP", "HIGH_ALT_CEILING_CLAMP")
            for r in guard_reasons
        )
    )
    if end_cause == "auto_completed":
        status = "自动完成达标"
    elif guard_clipped_cmd:
        status = "护栏安全限幅"
    elif end_cause in ("manual_skip", "manual_modify", "manual_replace", "manual_resume") and primary_ok:
        status = "主轴达标-人为切换"
    else:
        status = "未收敛"

    # 生成人类可读的稳态/终态实测摘要
    if is_rel and end_sample is not None:
        if "leave" in step:
            steady_text = f"终距{end_sample['dist']:.0f}m"
        elif "overtake" in step:
            steady_text = f"终态领先{end_sample['along']:+.0f}m 侧偏{end_sample['cross']:+.0f}m"
        elif "until" in step:
            steady_text = f"触发时距{end_sample['dist']:.0f}m"
        else:
            steady_text = (
                f"后距{-np.mean([s['along'] for s in steady]):.0f}m "
                f"侧偏{np.mean([s['cross'] for s in steady]):+.0f}m "
                f"高差±{mean_alt_err:.1f}m"
            )
    elif steady:
        parts = []
        if alt_cmd:
            parts.append(f"高{np.mean([s['alt'] for s in steady]):.0f}m(±{mean_alt_err:.1f}m)")
        if hdg_cmd:
            parts.append(f"向{end_sample['hdg']:.1f}°(±{mean_hdg_err:.1f}°)")
        if spd_cmd:
            parts.append(f"速{np.mean([s['spd'] for s in steady]):.1f}m/s(±{mean_spd_err:.1f})")
        if not parts:
            parts.append(f"高±{mean_alt_err:.1f}m 向±{mean_hdg_err:.1f}° 速±{mean_spd_err:.1f}")
        steady_text = " ".join(parts)
    else:
        steady_text = "—"

    return {
        "step_index": seg["step_index"],
        "description": seg["description"],
        "step_type": "relative" if is_rel else "fixed",
        "start_sec": round(start_t, 2),
        "end_sec": round(end_time, 2),
        "duration_sec": duration,
        "arrival_sec": arrival_sec,
        "target_summary": seg["target_summary"],
        "steady_summary": steady_text,
        "steady_alt_err_m": round(mean_alt_err, 2),
        "steady_hdg_err_deg": round(mean_hdg_err, 2),
        "steady_spd_err_mps": round(mean_spd_err, 2),
        "end_cause": end_cause,
        "guardrail_steps": guard_steps,
        "guardrail_reasons": guard_reasons,
        "status": status,
        "auto_completed": status == "自动完成达标",
        "effective_pass": status in ("自动完成达标", "主轴达标-人为切换", "护栏安全限幅"),
        "end_event": end_event,
    }


def run_single_episode(
    scenario: ClosedLoopScenario,
    variant: AblationVariant,
    *,
    actor_path: Path,
    lowlevel_actor_path: Path | None,
    opponent_model_path: Path | None,
    use_llm: bool,
    seed: int,
    run_dir: Path,
    llm_client: Any | None = None,
) -> dict[str, Any]:
    """运行单组（剧本 × 消融变体）完整 JSBSim 闭环仿真并保存 ACMI / 遥测 / 事件日志。"""
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = NLSimConfig(
        actor_path=actor_path,
        lowlevel_actor_path=lowlevel_actor_path,
        opponent_mode=scenario.opponent_mode,
        opponent_model_path=opponent_model_path if scenario.opponent_mode == "rl" else None,
        initial_mode=scenario.initial_mode,
        seed=seed,
        duration_sec=scenario.duration_sec,
        use_llm=use_llm,
        warm_hidden_state=variant.warm_hidden_state,
        enable_guardrail=variant.enable_guardrail,
    )

    session = NLJSBSimSession(cfg, llm_client=llm_client)
    acmi_path = run_dir / "flight.txt.acmi"
    csv_path = run_dir / "telemetry.csv"
    jsonl_path = run_dir / "steps.jsonl"
    schedule = list(scenario.instructions)
    next_idx = 0

    injection_logs: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    handover_times: list[float] = []
    step_evaluations: list[dict[str, Any]] = []
    active_seg: dict[str, Any] | None = None
    step_counter = 0
    prev_source = "autonomous"

    def _infer_end_cause(step_injs: Sequence[dict[str, Any]], event_text: str) -> str:
        accepted_ops = [x.get("parsed_op") for x in step_injs if x.get("accepted")]
        if "skip" in accepted_ops:
            return "manual_skip"
        if "modify" in accepted_ops:
            return "manual_modify"
        if any(x.get("is_handover") and x.get("accepted") for x in step_injs):
            return "manual_resume"
        if "replace" in accepted_ops:
            return "manual_replace"
        if "超时" in event_text or "终止任务" in event_text:
            return "timeout_or_abort"
        return "auto_completed"

    def _sample_relative() -> tuple[float, float]:
        try:
            along, cross, _ = _relative(session.own, session.opponent)
            return float(along), float(cross)
        except ValueError:
            return 0.0, 0.0

    def _make_sample(snap_obj: dict[str, Any], is_stable: bool) -> dict[str, Any]:
        own_p = snap_obj["aircraft"][0]
        along, cross = _sample_relative()
        return {
            "t": float(snap_obj["time"]),
            "alt": float(own_p["altitude"]),
            "hdg": float(own_p["heading"]),
            "spd": float(own_p["speed"]),
            "err_alt": float(snap_obj["error"][0]),
            "err_hdg": float(snap_obj["error"][1]),
            "err_spd": float(snap_obj["error"][2]),
            "dist": float(snap_obj["distance"]),
            "along": along,
            "cross": cross,
            "stable": is_stable,
        }

    try:
        with acmi_path.open("w", encoding="utf-8") as acmi, \
                csv_path.open("w", encoding="utf-8", newline="") as csv_f, \
                jsonl_path.open("w", encoding="utf-8") as jsonl_f:
            acmi.write("FileType=text/acmi/tacview\nFileVersion=2.1\n0,ReferenceTime=2020-04-01T00:00:00Z\n")
            writer = csv.writer(csv_f)
            writer.writerow([
                "time_sec", "mode", "source", "guardrail",
                "own_alt_m", "own_hdg_deg", "own_spd_mps", "own_roll_deg", "own_pitch_deg", "own_nz_g",
                "own_east_m", "own_north_m",
                "tgt_alt_m", "tgt_hdg_deg", "tgt_spd_mps",
                "opp_alt_m", "opp_hdg_deg", "opp_spd_mps", "opp_east_m", "opp_north_m",
                "distance_m", "ao_deg", "ta_deg", "hidden_norm", "queue_len",
            ])

            session.snapshot(recording=str(acmi_path))
            acmi.write(session.acmi_frame_text())

            while not session.done:
                now_t = session.sim_time
                step_injections: list[dict[str, Any]] = []
                while next_idx < len(schedule) and now_t >= schedule[next_idx].time_sec - 1e-6:
                    item = schedule[next_idx]
                    next_idx += 1
                    text = item.resolved_text(bool(session.llm_client))
                    before_queue = list(session.autopilot.tasks.steps)
                    before_mode = session._last_record.get("mode", "autonomous")
                    t0 = time.perf_counter()
                    try:
                        cmd = session.parse_instruction(text)
                        parse_ms = (time.perf_counter() - t0) * 1000.0
                        session.submit_command(cmd)
                        accepted = True
                        error_msg = ""
                    except ValueError as exc:
                        parse_ms = (time.perf_counter() - t0) * 1000.0
                        cmd = None
                        accepted = False
                        error_msg = str(exc)

                    rec = {
                        "time_sec": round(now_t, 2),
                        "label": item.label,
                        "instruction": text,
                        "expect_reject": item.expect_reject,
                        "is_query": item.is_query,
                        "is_handover": item.is_handover,
                        "accepted": accepted,
                        "parse_ms": round(parse_ms, 3),
                        "error": error_msg,
                        "before_queue_len": len(before_queue),
                        "before_mode": before_mode,
                        "parsed_op": cmd.get("op") if isinstance(cmd, dict) else None,
                    }
                    step_injections.append(rec)
                    injection_logs.append(rec)

                snap = session.step(recording=str(acmi_path))
                acmi.write(session.acmi_frame_text())
                frames.append(snap)

                # 逐步骤人工干预实时追踪与达标状态结算
                tasks_obj = session.autopilot.tasks
                cur_step_obj = tasks_obj.steps[0] if tasks_obj.steps else None
                cur_sig = (
                    (id(cur_step_obj), json.dumps(cur_step_obj, sort_keys=True), tasks_obj.started)
                    if cur_step_obj is not None
                    else None
                )
                is_stable = tasks_obj.stable is not None

                if active_seg is not None and cur_sig != active_seg["sig"]:
                    cause = _infer_end_cause(step_injections, snap["event"])
                    is_rel_prev = any(k in active_seg["step"] for k in ("follow", "overtake", "leave"))
                    if cause == "auto_completed" and is_rel_prev:
                        # 仅对相对机动补充完成瞬间的几何距离/相对位置（避免用交还后的 RL 新目标污染固定三轴误差）
                        end_samp = _make_sample(snap, True)
                        if active_seg["samples"]:
                            last_s = active_seg["samples"][-1]
                            end_samp["err_alt"] = last_s["err_alt"]
                            end_samp["err_hdg"] = last_s["err_hdg"]
                            end_samp["err_spd"] = last_s["err_spd"]
                        active_seg["samples"].append(end_samp)
                    step_evaluations.append(_finalize_step_segment(active_seg, float(snap["time"]), cause, snap["event"]))
                    active_seg = None

                if cur_step_obj is not None and active_seg is None:
                    step_counter += 1
                    active_seg = {
                        "step_index": step_counter,
                        "sig": cur_sig,
                        "step": dict(cur_step_obj),
                        "description": _describe_step(cur_step_obj),
                        "target_summary": _format_step_target(cur_step_obj, snap["target"]),
                        "start_sec": float(tasks_obj.started) if tasks_obj.started is not None else float(snap["time"]),
                        "first_stable_sec": None,
                        "first_primary_sec": None,
                        "guardrail_steps": 0,
                        "guardrail_reasons": set(),
                        "samples": [],
                    }

                if active_seg is not None:
                    sample = _make_sample(snap, is_stable)
                    active_seg["samples"].append(sample)
                    if is_stable and active_seg["first_stable_sec"] is None:
                        active_seg["first_stable_sec"] = float(snap["time"])
                    if active_seg["first_primary_sec"] is None and not any(
                        k in active_seg["step"] for k in ("follow", "overtake", "leave")
                    ):
                        alt_c, hdg_c, spd_c = _step_commanded_axes(active_seg["step"])
                        if (
                            (not alt_c or abs(sample["err_alt"]) <= 50.0)
                            and (not hdg_c or abs(sample["err_hdg"]) <= 5.0)
                            and (not spd_c or abs(sample["err_spd"]) <= 8.0)
                        ):
                            active_seg["first_primary_sec"] = float(snap["time"])
                    if snap["guardrail_triggered"]:
                        active_seg["guardrail_steps"] += 1
                        active_seg["guardrail_reasons"].update(snap["corrections"])

                # 回填本步注入后的队列长度，检验非法指令/查询的零破坏特性
                for rec in step_injections:
                    rec["after_queue_len"] = len(session.autopilot.tasks.steps)
                    rec["after_mode"] = snap["mode"]
                    rec["event"] = snap["event"]
                    if rec["expect_reject"]:
                        rec["zero_disruption"] = (not rec["accepted"]) and (rec["after_queue_len"] == rec["before_queue_len"])
                    elif rec["is_query"]:
                        rec["zero_disruption"] = rec["accepted"] and (rec["after_queue_len"] == rec["before_queue_len"])

                if prev_source == "manual" and snap["source"] == "autonomous":
                    handover_times.append(float(snap["time"]))
                prev_source = snap["source"]

                own_p, opp_p = snap["aircraft"]
                tgt = snap["target"]
                writer.writerow([
                    f"{snap['time']:.2f}", snap["mode"], snap["source"], int(snap["guardrail_triggered"]),
                    f"{own_p['altitude']:.2f}", f"{own_p['heading']:.2f}", f"{own_p['speed']:.2f}",
                    f"{own_p['roll_deg']:.2f}", f"{own_p['pitch_deg']:.2f}", f"{own_p['nz_g']:.3f}",
                    f"{own_p['position'][0]:.2f}", f"{own_p['position'][2]:.2f}",
                    f"{tgt[0]:.2f}", f"{tgt[1]:.2f}", f"{tgt[2]:.2f}",
                    f"{opp_p['altitude']:.2f}", f"{opp_p['heading']:.2f}", f"{opp_p['speed']:.2f}",
                    f"{opp_p['position'][0]:.2f}", f"{opp_p['position'][2]:.2f}",
                    f"{snap['distance']:.2f}", f"{snap['ao_deg']:.2f}", f"{snap['ta_deg']:.2f}",
                    f"{snap['hidden_norm']:.4f}", len(snap["queue"]),
                ])
                jsonl_f.write(json.dumps({
                    "time": snap["time"],
                    "mode": snap["mode"],
                    "source": snap["source"],
                    "event": snap["event"],
                    "queue": snap["queue"],
                    "guardrail_triggered": snap["guardrail_triggered"],
                    "corrections": snap["corrections"],
                    "injections": step_injections,
                }, ensure_ascii=False) + "\n")

            if active_seg is not None and frames:
                step_evaluations.append(
                    _finalize_step_segment(active_seg, float(frames[-1]["time"]), "episode_end", "")
                )
    finally:
        session.close()

    metrics = _summarize_episode(
        scenario, variant, frames, injection_logs, handover_times, session.end_reason, step_evaluations
    )
    summary_payload = {
        "scenario_id": scenario.scenario_id,
        "variant": variant.key,
        "variant_label": variant.label,
        "warm_hidden_state": variant.warm_hidden_state,
        "enable_guardrail": variant.enable_guardrail,
        "actor_path": str(actor_path),
        "opponent_mode": scenario.opponent_mode,
        "use_llm": use_llm,
        "seed": seed,
        "end_reason": session.end_reason,
        "metrics": metrics,
        "step_evaluations": step_evaluations,
        "injections": injection_logs,
        "handover_times": handover_times,
        "recording": acmi_path.name,
    }
    (run_dir / "session.json").write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary_payload


def _summarize_episode(
    scenario: ClosedLoopScenario,
    variant: AblationVariant,
    frames: Sequence[dict[str, Any]],
    injections: Sequence[dict[str, Any]],
    handover_times: Sequence[float],
    end_reason: str | None,
    step_evaluations: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    valid_items = [x for x in injections if not x["expect_reject"]]
    invalid_items = [x for x in injections if x["expect_reject"]]
    query_items = [x for x in injections if x["is_query"]]

    altitudes = [f["aircraft"][0]["altitude"] for f in frames]
    min_alt = float(min(altitudes)) if altitudes else 0.0
    guardrail_steps = sum(1 for f in frames if f["guardrail_triggered"])
    manual_steps = sum(1 for f in frames if f["source"] == "manual")
    total_steps = max(1, len(frames))

    # 统计交还后 5 秒窗口内的法向过载突变峰值 |Δnz| 与滚转率峰值（衡量交还平稳性）
    peak_dnz = 0.0
    peak_roll_rate = 0.0
    for ht in handover_times:
        win = [f for f in frames if ht - 0.21 <= f["time"] <= ht + 5.0]
        if len(win) >= 2:
            nzs = [f["aircraft"][0]["nz_g"] for f in win]
            rolls = [f["aircraft"][0]["roll_deg"] for f in win]
            dts = [max(1e-3, win[i + 1]["time"] - win[i]["time"]) for i in range(len(win) - 1)]
            dnz_list = [abs(nzs[i + 1] - nzs[i]) for i in range(len(win) - 1)]
            droll_list = [abs(((rolls[i + 1] - rolls[i] + 180.0) % 360.0) - 180.0) / dts[i] for i in range(len(win) - 1)]
            peak_dnz = max(peak_dnz, max(dnz_list))
            peak_roll_rate = max(peak_roll_rate, max(droll_list))

    # 统计人工非等待执行步的三轴平均跟踪误差绝对值
    active_manual = [f for f in frames if f["mode"] == "manual"]
    mean_alt_err = float(np.mean([abs(f["error"][0]) for f in active_manual])) if active_manual else 0.0
    mean_hdg_err = float(np.mean([abs(f["error"][1]) for f in active_manual])) if active_manual else 0.0
    mean_spd_err = float(np.mean([abs(f["error"][2]) for f in active_manual])) if active_manual else 0.0

    steps_total = len(step_evaluations)
    steps_auto_done = sum(1 for s in step_evaluations if s["auto_completed"])
    steps_effective_pass = sum(1 for s in step_evaluations if s["effective_pass"])
    steps_guard_clamped = sum(1 for s in step_evaluations if s["status"] == "护栏安全限幅")
    steps_unconverged = sum(1 for s in step_evaluations if s["status"] == "未收敛")

    return {
        "simulated_sec": float(frames[-1]["time"]) if frames else 0.0,
        "survived": end_reason == "completed",
        "end_reason": end_reason,
        "valid_total": len(valid_items),
        "valid_accepted": sum(1 for x in valid_items if x["accepted"]),
        "invalid_total": len(invalid_items),
        "invalid_rejected": sum(1 for x in invalid_items if not x["accepted"]),
        "invalid_zero_disruption": sum(1 for x in invalid_items if x.get("zero_disruption", False)),
        "query_total": len(query_items),
        "query_zero_disruption": sum(1 for x in query_items if x.get("zero_disruption", False)),
        "mean_parse_ms": round(float(np.mean([x["parse_ms"] for x in injections])), 3) if injections else 0.0,
        "manual_fraction": round(manual_steps / total_steps, 4),
        "guardrail_steps": guardrail_steps,
        "min_altitude_m": round(min_alt, 2),
        "altitude_margin_m": round(min_alt - 2500.0, 2),
        "handover_count": len(handover_times),
        "handover_peak_dnz_g": round(peak_dnz, 3),
        "handover_peak_roll_rate_dps": round(peak_roll_rate, 2),
        "manual_mean_alt_err_m": round(mean_alt_err, 2),
        "manual_mean_hdg_err_deg": round(mean_hdg_err, 2),
        "manual_mean_spd_err_mps": round(mean_spd_err, 2),
        "steps_total": steps_total,
        "steps_auto_completed": steps_auto_done,
        "steps_effective_pass": steps_effective_pass,
        "steps_guard_clamped": steps_guard_clamped,
        "steps_unconverged": steps_unconverged,
    }


def write_markdown_summary(
    output_dir: Path,
    scenarios: Sequence[ClosedLoopScenario],
    results: dict[tuple[str, str], dict[str, Any]],
    *,
    actor_path: Path,
    use_llm: bool,
) -> None:
    all_full_steps = [
        st
        for sc in scenarios
        for st in results[(sc.scenario_id, "full")].get("step_evaluations", ())
    ]
    total_steps = len(all_full_steps)
    auto_steps = sum(1 for s in all_full_steps if s["auto_completed"])
    eff_steps = sum(1 for s in all_full_steps if s["effective_pass"])

    lines = [
        "# 第五章实验二：自然语言接入 JSBSim 动态闭环仿真与消融汇总",
        "",
        f"- **本机自主 RL 权重**：`{actor_path.name}`",
        f"- **解析模式**：`{'规则–LLM 协同解析' if use_llm else '本地规则解析（离线复现）'}`",
        f"- **人工干预步骤总体达标**：自动完成 **{auto_steps}/{total_steps}**，有效达标/受控 **{eff_steps}/{total_steps}**（含主轴达标人为切换与护栏安全限幅）",
        f"- **生成时间**：`{datetime.now().isoformat(timespec='seconds')}`",
        "",
        "## 一、完整协同方案在 4 组闭环剧本上的执行表现",
        "",
        "| 闭环剧本 | 对手模式 | 存活 | 合法指令受理 | 步骤达标 (自动/有效) | 非法指令零破坏拦截 | 实时查询零中断 | 护栏介入步数 | 最低高度裕度 (m) | 交还峰值 Δnz (g) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sc in scenarios:
        m = results[(sc.scenario_id, "full")]["metrics"]
        inv_str = f"{m['invalid_zero_disruption']}/{m['invalid_total']}" if m["invalid_total"] else "—"
        qry_str = f"{m['query_zero_disruption']}/{m['query_total']}" if m["query_total"] else "—"
        step_str = f"{m['steps_auto_completed']}/{m['steps_effective_pass']}/{m['steps_total']}"
        lines.append(
            f"| {sc.short_title} | `{sc.opponent_mode}` | {'是' if m['survived'] else '否'} | "
            f"{m['valid_accepted']}/{m['valid_total']} | {step_str} | {inv_str} | {qry_str} | "
            f"{m['guardrail_steps']} | {m['altitude_margin_m']:.1f} | {m['handover_peak_dnz_g']:.3f} |"
        )

    lines += [
        "",
        "## 二、人工干预逐步骤达标评估表（完整协同方案）",
        "",
        "> 稳态误差仅统计进入容差保持段或步骤末 3.0 秒内的误差（剔除爬升/转弯过渡期）。",
        "",
        "| 剧本 | 步骤 | 执行时段 (s) | 到达耗时 (s) | 目标规格 | 稳态/终态实测与误差 | 护栏介入 | 达标判定 |",
        "|---|---|---:|---:|---|---|---:|---|",
    ]
    for sc in scenarios:
        for st in results[(sc.scenario_id, "full")].get("step_evaluations", ()):
            arr = f"{st['arrival_sec']:.1f}" if st["arrival_sec"] is not None else "—"
            guard_str = f"{st['guardrail_steps']}步" if st["guardrail_steps"] else "0"
            lines.append(
                f"| {sc.short_title} | 步{st['step_index']}：{st['description']} | "
                f"{st['start_sec']:.1f}–{st['end_sec']:.1f} | {arr} | {st['target_summary']} | "
                f"{st['steady_summary']} | {guard_str} | **{st['status']}** |"
            )

    lines += [
        "",
        "## 三、关键机制消融对比（完整协同 vs 无隐状态保活 vs 无航电安全护栏）",
        "",
        "| 闭环剧本 | 方案变体 | 终局状态 | 最低高度 (m) | 高度安全裕度 (m) | 护栏修正步数 | 交还后5s峰值 Δnz (g) | 交还后5s峰值滚转率 (°/s) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for sc in scenarios:
        for var in VARIANTS:
            m = results[(sc.scenario_id, var.key)]["metrics"]
            lines.append(
                f"| {sc.short_title} | {var.label} | `{m['end_reason']}` | "
                f"{m['min_altitude_m']:.1f} | {m['altitude_margin_m']:.1f} | {m['guardrail_steps']} | "
                f"{m['handover_peak_dnz_g']:.3f} | {m['handover_peak_roll_rate_dps']:.1f} |"
            )

    (output_dir / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_csv_rows(csv_path: Path) -> list[dict[str, Any]]:
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def _save_figure(fig: Any, fig_dir: Path, stem: str) -> None:
    """同时导出 300 DPI PNG 与矢量 PDF，满足 Word/LaTeX 论文高清插图需求。"""
    fig.savefig(fig_dir / f"{stem}.png", dpi=FIGURE_DPI)
    fig.savefig(fig_dir / f"{stem}.pdf")


def _phase_segments(sources: Sequence[str], guards: Sequence[int]) -> list[tuple[int, int, str]]:
    """将逐帧控制阶段合并为连续同色区间 [start, end]（闭区间），减少矢量 PDF 路径碎片。"""
    if len(sources) < 2:
        return []
    colors = [
        COLOR_NOGUARD if guards[i] else (COLOR_FULL if sources[i] == "manual" else COLOR_NOWARM)
        for i in range(len(sources) - 1)
    ]
    segs: list[tuple[int, int, str]] = []
    start = 0
    for i in range(1, len(colors)):
        if colors[i] != colors[start]:
            segs.append((start, i, colors[start]))
            start = i
    segs.append((start, len(colors), colors[start]))
    return segs


def _annotate_3d_points(
    ax: Any,
    points: Sequence[tuple[float, float, float, str, bool]],
    *,
    scenario_id: str,
) -> None:
    """将 3D 指令注入点投影到当前 2D 视平面后做防重叠标注，确保文字清晰无遮挡。"""
    from mpl_toolkits.mplot3d import proj3d

    # 针对密集注入剧本（C3/C4）按时间顺序预置优雅错位方向，其余采用轻量避让。
    preset_offsets: dict[str, list[tuple[float, float]]] = {
        "C1_axes_fuzzy_handover": [(12, 4), (12, 10), (-14, 12)],
        "C2_relative_chain_until": [(12, 8)],
        "C3_cond_branch_edit_query": [
            (18, -8),    # 4s if-else分支
            (-56, 6),    # 14s 追加步骤
            (14, -4),    # 18s 在线改参
            (-56, 14),   # 24s 实时查询
            (14, 6),     # 32s 跳过当前步
            (-52, 14),   # 48s 恢复自主
        ],
        "C4_combat_intervention_safety": [
            (14, -18),   # 14s 战术抢高
            (-64, -8),   # 18s 越界拦截
            (-54, 18),   # 20s 混句拦截
            (12, 10),    # 38s 低空边界压测
            (-10, 18),   # 66s 恢复对抗
        ],
    }
    offsets = preset_offsets.get(scenario_id, [])

    proj_matrix = ax.get_proj()
    placed: list[tuple[float, float]] = []
    for i, (x, y, z, tag, is_reject) in enumerate(points):
        x2, y2, _ = proj3d.proj_transform(x, y, z, proj_matrix)
        if i < len(offsets):
            dx, dy = offsets[i]
        else:
            dx, dy = (10, 8)
            for px, py in placed:
                if abs(x2 - px) < 0.03 and abs(y2 - py) < 0.025:
                    dy += 14
        placed.append((x2, y2))
        ha = "right" if dx < 0 else "left"
        va = "top" if dy < 0 else "bottom"
        arrow_needed = abs(dx) > 16 or abs(dy) > 12
        ax.annotate(
            tag,
            xy=(x2, y2),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            color="#222222" if is_reject else "#1F2933",
            ha=ha,
            va=va,
            arrowprops={"arrowstyle": "-", "color": "#7A869A", "lw": 0.6, "alpha": 0.75} if arrow_needed else None,
            bbox={"boxstyle": "round,pad=0.16", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.72},
            zorder=8,
        )


def plot_figures(
    output_dir: Path,
    scenarios: Sequence[ClosedLoopScenario],
    results: dict[tuple[str, str], dict[str, Any]],
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42

    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # 图 1：4 组闭环剧本极简统一视角三维飞行轨迹（含底面 E–N 投影与顶部共享图例）
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(12.2, 9.6), dpi=FIGURE_DPI)
    axes_3d = [fig.add_subplot(2, 2, idx + 1, projection="3d") for idx in range(len(scenarios))]

    for ax, sc in zip(axes_3d, scenarios):
        run_dir = output_dir / "runs" / sc.scenario_id / "full"
        rows = _load_csv_rows(run_dir / "telemetry.csv")
        own_e = np.array([float(r["own_east_m"]) / 1000.0 for r in rows])
        own_n = np.array([float(r["own_north_m"]) / 1000.0 for r in rows])
        own_z = np.array([float(r["own_alt_m"]) / 1000.0 for r in rows])
        opp_e = np.array([float(r["opp_east_m"]) / 1000.0 for r in rows])
        opp_n = np.array([float(r["opp_north_m"]) / 1000.0 for r in rows])
        opp_z = np.array([float(r["opp_alt_m"]) / 1000.0 for r in rows])
        times = np.array([float(r["time_sec"]) for r in rows])
        sources = [r["source"] for r in rows]
        guards = [int(r["guardrail"]) for r in rows]

        # 统一设定干净的垂直范围，给底面 E–N 水平投影留出清晰呼吸空间
        z_min = float(min(own_z.min(), opp_z.min()))
        z_max = float(max(own_z.max(), opp_z.max()))
        z_span = max(0.45, z_max - z_min)
        z_floor = z_min - 0.18 * z_span
        z_ceil = z_max + 0.12 * z_span

        # 1. 底部 E–N 平面半透明投影（无垂线、无安全面，保持画面极简素雅）
        ax.plot(opp_e, opp_n, np.full_like(opp_e, z_floor), "--", color="#9AA3AE", lw=0.9, alpha=0.45, zorder=1)
        segs = _phase_segments(sources, guards)
        for s_idx, e_idx, col in segs:
            ax.plot(
                own_e[s_idx:e_idx + 1], own_n[s_idx:e_idx + 1],
                np.full(e_idx - s_idx + 1, z_floor),
                color=col, lw=1.15, alpha=0.26, zorder=1,
            )

        # 2. 三维空间航迹：目标机 A + 本机三阶段着色
        ax.plot(opp_e, opp_n, opp_z, "--", color="#666666", lw=1.35, alpha=0.88, zorder=3)
        for s_idx, e_idx, col in segs:
            ax.plot(own_e[s_idx:e_idx + 1], own_n[s_idx:e_idx + 1], own_z[s_idx:e_idx + 1],
                    color=col, lw=2.15, zorder=4)

        # 3. 标注指令注入点（先绘制 3D 散点，设置视角与范围后再做 2D 视平面投影防重叠文字）
        ann_points: list[tuple[float, float, float, str, bool]] = []
        for inj in results[(sc.scenario_id, "full")]["injections"]:
            idx = int(np.argmin(np.abs(times - inj["time_sec"])))
            is_rej = bool(inj["expect_reject"])
            marker = "x" if is_rej else "o"
            mcol = "#222222" if is_rej else COLOR_GREEN
            scatter_kw: dict[str, Any] = {
                "s": 42 if is_rej else 34,
                "color": mcol,
                "marker": marker,
                "depthshade": False,
                "linewidths": 1.4 if is_rej else 0.6,
                "zorder": 6,
            }
            if not is_rej:
                scatter_kw["edgecolors"] = "#FFFFFF"
            ax.scatter([own_e[idx]], [own_n[idx]], [own_z[idx]], **scatter_kw)
            tag = f"{inj['time_sec']:.0f}s {inj['label']}"
            ann_points.append((float(own_e[idx]), float(own_n[idx]), float(own_z[idx]), tag, is_rej))

        # 统一固定 3D 视角、箱体比例与极简白色坐标背景
        ax.set_zlim(z_floor, z_ceil)
        ax.view_init(elev=23, azim=-54)
        ax.set_box_aspect((1.12, 1.42, 0.86))
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.fill = False
            axis.pane.set_edgecolor("#D9DEE5")
            axis._axinfo["grid"]["color"] = (0.76, 0.80, 0.86, 0.45)
            axis._axinfo["grid"]["linestyle"] = ":"
            axis._axinfo["grid"]["linewidth"] = 0.6
        ax.zaxis.pane.fill = True
        ax.zaxis.pane.set_facecolor((0.975, 0.982, 0.992, 0.85))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.zaxis.set_major_locator(MaxNLocator(5))
        ax.tick_params(axis="both", which="major", labelsize=8.0, pad=2)
        ax.tick_params(axis="z", which="major", labelsize=8.0, pad=3)

        ax.set_title(sc.title, fontsize=10.8, pad=-4)
        ax.set_xlabel("东向位置 (km)", fontsize=8.8, labelpad=6)
        ax.set_ylabel("北向位置 (km)", fontsize=8.8, labelpad=7)
        ax.set_zlabel("高度 (km)", fontsize=8.8, labelpad=5)

        # 触发一次坐标投影刷新后再写文字，保证 3D->2D 投影坐标与最终画面完全一致
        ax.get_proj()
        _annotate_3d_points(ax, ann_points, scenario_id=sc.scenario_id)

    # 顶部全局共享图例（彻底消除子图内遮挡）
    legend_handles = [
        Line2D([0], [0], color=COLOR_NOWARM, lw=2.2, label="本机 RL 自主"),
        Line2D([0], [0], color=COLOR_FULL, lw=2.2, label="本机自然语言干预"),
        Line2D([0], [0], color=COLOR_NOGUARD, lw=2.2, label="航电护栏介入"),
        Line2D([0], [0], color="#666666", lw=1.4, ls="--", label="目标机/领机 A"),
        Line2D([0], [0], color="#9AA3AE", lw=1.1, alpha=0.55, label="底面 E–N 投影"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_GREEN, markersize=6.5, label="合法指令注入"),
        Line2D([0], [0], marker="x", color="#222222", linestyle="None", markersize=6.5, markeredgewidth=1.4, label="非法指令拦截"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=7,
        frameon=False,
        fontsize=8.8,
        columnspacing=1.1,
        handlelength=1.8,
    )
    fig.subplots_adjust(left=0.01, right=0.98, bottom=0.02, top=0.925, wspace=0.02, hspace=0.06)
    _save_figure(fig, fig_dir, "fig1_closedloop_trajectories")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 图 2：C1 三轴目标/实测跟踪与交还过渡曲线
    # -------------------------------------------------------------------------
    c1_dir = output_dir / "runs" / "C1_axes_fuzzy_handover" / "full"
    rows = _load_csv_rows(c1_dir / "telemetry.csv")
    t = np.array([float(r["time_sec"]) for r in rows])
    manual_mask = np.array([r["source"] == "manual" for r in rows])

    fig, axes = plt.subplots(3, 1, figsize=(10.0, 7.6), sharex=True, dpi=FIGURE_DPI)
    specs = [
        ("own_alt_m", "tgt_alt_m", "高度 (m)", False),
        ("own_hdg_deg", "tgt_hdg_deg", "航向 (°)", True),
        ("own_spd_mps", "tgt_spd_mps", "前向速度 (m/s)", False),
    ]
    for ax, (act_col, tgt_col, ylabel, wrap_deg) in zip(axes, specs):
        act = np.array([float(r[act_col]) for r in rows])
        tgt = np.array([float(r[tgt_col]) for r in rows])
        if wrap_deg:
            act = ((act + 180.0) % 360.0) - 180.0
            tgt = ((tgt + 180.0) % 360.0) - 180.0
        ax.plot(t, act, color=COLOR_NOWARM, lw=1.9, label="本机实测")
        ax.plot(t, tgt, "--", color=COLOR_FULL, lw=1.4, label="指令/目标值")
        ymin, ymax = ax.get_ylim()
        ax.fill_between(t, ymin, ymax, where=manual_mask,
                        color=COLOR_FULL, alpha=0.09, label="自然语言干预区间")
        ax.set_ylim(ymin, ymax)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(loc="upper right", fontsize=8.0)
    axes[0].set_title("C1 场景三轴指令跟踪、稳态达标与 RL 自主交还过程", fontsize=11.0)
    # 在 fig2 顶部子图叠加 C1 各人工步骤的稳态误差与达标状态标注
    c1_steps = results[("C1_axes_fuzzy_handover", "full")].get("step_evaluations", ())
    y_top = axes[0].get_ylim()[1]
    y_span = y_top - axes[0].get_ylim()[0]
    for st in c1_steps:
        mid_t = 0.5 * (st["start_sec"] + st["end_sec"])
        note = f"步{st['step_index']}：{st['status']}\n{st['steady_summary']}"
        axes[0].text(
            mid_t, y_top - 0.14 * y_span, note,
            ha="center", va="top", fontsize=7.6,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFF8F6", "edgecolor": COLOR_FULL, "alpha": 0.90},
        )
    axes[-1].set_xlabel("仿真时间 (s)")
    fig.tight_layout()
    _save_figure(fig, fig_dir, "fig2_tracking_and_handover")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 图 3：隐状态保活与航电安全护栏消融对比
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=FIGURE_DPI)
    labels = [sc.short_title for sc in scenarios]
    x = np.arange(len(labels))
    w = 0.34
    full_dnz = [results[(sc.scenario_id, "full")]["metrics"]["handover_peak_dnz_g"] for sc in scenarios]
    nowarm_dnz = [results[(sc.scenario_id, "no_warm")]["metrics"]["handover_peak_dnz_g"] for sc in scenarios]
    ax1.bar(x - w / 2, full_dnz, width=w, color=COLOR_FULL, label="完整协同（隐状态保活）")
    ax1.bar(x + w / 2, nowarm_dnz, width=w, color=COLOR_NOWARM, label="消融 A（交还清零隐状态）")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("交还后 5s 峰值过载变化 |Δnz| (g)")
    ax1.set_title("(a) 隐状态保活对自主交还平稳性的影响")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax1.legend(fontsize=8.2)

    # 右图：C4 场景下 Full vs w/o Guardrail 高度安全包线曲线
    for var_key, col, lbl in (("full", COLOR_FULL, "完整协同（启用航电护栏）"), ("no_guardrail", COLOR_NOGUARD, "消融 B（关闭航电护栏）")):
        c4_rows = _load_csv_rows(output_dir / "runs" / "C4_combat_intervention_safety" / var_key / "telemetry.csv")
        ct = np.array([float(r["time_sec"]) for r in c4_rows])
        calt = np.array([float(r["own_alt_m"]) for r in c4_rows])
        ax2.plot(ct, calt, color=col, lw=2.0, label=lbl)
    ax2.axhline(4000.0, color=COLOR_GREEN, ls="--", lw=1.2, label="护栏安全高度线 (4000 m)")
    ax2.axhline(2500.0, color="#222222", ls=":", lw=1.3, label="仿真坠毁高度下限 (2500 m)")
    c4_injs = results[("C4_combat_intervention_safety", "full")].get("injections", ())
    c4_stress = next((inj for inj in c4_injs if "压测" in inj.get("label", "")), None)
    if c4_stress is not None:
        c4_stress_t = float(c4_stress["time_sec"])
        c4_stress_lbl = f"t={c4_stress_t:.0f}s {c4_stress['label']}注入"
    else:
        c4_stress_t = next(
            (inj.time_sec for sc in scenarios if sc.scenario_id == "C4_combat_intervention_safety"
             for inj in sc.instructions if "压测" in inj.label),
            38.0,
        )
        c4_stress_lbl = f"t={c4_stress_t:.0f}s 低空边界压测注入"
    ax2.axvline(c4_stress_t, color="#888888", ls="-.", lw=1.0, label=c4_stress_lbl)
    ax2.set_xlabel("仿真时间 (s)")
    ax2.set_ylabel("本机高度 (m)")
    ax2.set_title("(b) C4 低空压力测试下航电安全护栏效果")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="best", fontsize=7.8)

    fig.tight_layout()
    _save_figure(fig, fig_dir, "fig3_closedloop_ablation")
    plt.close(fig)


def write_showcase_markdown_summary(
    output_dir: Path,
    scenario: ClosedLoopScenario,
    result: dict[str, Any],
    *,
    actor_path: Path,
    use_llm: bool,
) -> None:
    m = result["metrics"]
    steps = result.get("step_evaluations", ())
    injs = result.get("injections", ())
    reject_part = (
        f"非法指令零破坏拦截=`{m['invalid_zero_disruption']}/{m['invalid_total']}`，"
        if m.get("invalid_total", 0) > 0
        else ""
    )
    lines = [
        "# 第五章主展示轨迹：自然语言干预与 RL 自主闭环汇总",
        "",
        f"- **展示剧本**：`{scenario.title}`（领机 A：`{scenario.opponent_mode}`，时长 `{scenario.duration_sec:.0f} s`）",
        f"- **本机自主 RL 权重**：`{actor_path.name}`",
        f"- **解析模式**：`{'规则–LLM 协同解析' if use_llm else '本地规则解析（离线复现）'}`",
        f"- **闭环状态**：存活=`{'是' if m['survived'] else '否'}`，合法指令受理=`{m['valid_accepted']}/{m['valid_total']}`，"
        f"{reject_part}"
        f"步骤达标(自动/有效/总数)=`{m['steps_auto_completed']}/{m['steps_effective_pass']}/{m['steps_total']}`，"
        f"交还峰值 Δnz=`{m['handover_peak_dnz_g']:.3f} g`",
        f"- **生成时间**：`{datetime.now().isoformat(timespec='seconds')}`",
        "",
        "## 一、人工干预逐步骤达标评估",
        "",
        "| 步骤 | 执行时段 (s) | 到达耗时 (s) | 目标规格 | 稳态/终态实测与误差 | 护栏介入 | 达标判定 |",
        "|---|---:|---:|---|---|---:|---|",
    ]
    for st in steps:
        arr = f"{st['arrival_sec']:.1f}" if st["arrival_sec"] is not None else "—"
        guard_str = f"{st['guardrail_steps']}步" if st["guardrail_steps"] else "0"
        lines.append(
            f"| 步{st['step_index']}：{st['description']} | {st['start_sec']:.1f}–{st['end_sec']:.1f} | {arr} | "
            f"{st['target_summary']} | {st['steady_summary']} | {guard_str} | **{st['status']}** |"
        )

    lines += [
        "",
        "## 二、自然语言指令注入与解析记录",
        "",
        "| 注入时刻 (s) | 标签 | 原始中文指令 | 受理 | 耗时 (ms) | 解析/拦截说明 |",
        "|---:|---|---|---:|---:|---|",
    ]
    for inj in injs:
        ok = "受理" if inj["accepted"] else "拦截"
        note = inj["error"] if not inj["accepted"] else (inj.get("event") or f"op={inj.get('parsed_op')}")
        lines.append(
            f"| {inj['time_sec']:.1f} | {inj['label']} | `{inj['instruction']}` | {ok} | {inj['parse_ms']:.1f} | {note} |"
        )
    (output_dir / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_showcase_figures(
    output_dir: Path,
    scenario: ClosedLoopScenario,
    result: dict[str, Any],
) -> None:
    """为单条主展示轨迹生成清晰直观的 fig1（单幅大画幅 3D 轨迹）与 fig2（无毛刺三轴跟踪曲线）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    from mpl_toolkits.mplot3d import proj3d

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42

    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    run_dir = output_dir / "runs" / scenario.scenario_id / "full"
    rows = _load_csv_rows(run_dir / "telemetry.csv")

    t = np.array([float(r["time_sec"]) for r in rows])
    own_e = np.array([float(r["own_east_m"]) / 1000.0 for r in rows])
    own_n = np.array([float(r["own_north_m"]) / 1000.0 for r in rows])
    own_z = np.array([float(r["own_alt_m"]) / 1000.0 for r in rows])
    opp_e = np.array([float(r["opp_east_m"]) / 1000.0 for r in rows])
    opp_n = np.array([float(r["opp_north_m"]) / 1000.0 for r in rows])
    opp_z = np.array([float(r["opp_alt_m"]) / 1000.0 for r in rows])
    sources = [r["source"] for r in rows]
    guards = [int(r["guardrail"]) for r in rows]
    manual_mask = np.array([s == "manual" for s in sources])

    # -------------------------------------------------------------------------
    # 新图 1：单幅大画幅三维空间轨迹（无底面投影，保留领机 A 参考线与清晰阶段标注）
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(10.2, 6.8), dpi=FIGURE_DPI)
    ax = fig.add_subplot(1, 1, 1, projection="3d")

    z_min = float(min(own_z.min(), opp_z.min()))
    z_max = float(max(own_z.max(), opp_z.max()))
    z_span = max(0.5, z_max - z_min)
    z_floor = z_min - 0.10 * z_span
    z_ceil = z_max + 0.14 * z_span

    segs = _phase_segments(sources, guards)
    # 三维主轨迹：领机 A 笔直基线 + 本机分段着色（不画底面投影，保持立体层次极简清晰）
    ax.plot(opp_e, opp_n, opp_z, "--", color="#666666", lw=1.6, alpha=0.88, zorder=3)
    for s_idx, e_idx, col in segs:
        ax.plot(own_e[s_idx:e_idx + 1], own_n[s_idx:e_idx + 1], own_z[s_idx:e_idx + 1],
                color=col, lw=2.6, zorder=4)

    # 起点标记
    ax.scatter([own_e[0]], [own_n[0]], [own_z[0]], s=46, color=COLOR_NOWARM,
               edgecolors="#FFFFFF", linewidths=0.9, depthshade=False, zorder=6)

    # 收集标注节点：起点 + 所有注入点 + 自动完成交还点
    ann_items: list[tuple[float, float, float, str, bool, tuple[float, float]]] = [
        (float(own_e[0]), float(own_n[0]), float(own_z[0]), "0s RL 自主起步", False, (-14, -8)),
    ]
    handover_times = list(result.get("handover_times", ()))
    inj_list = list(result.get("injections", ()))
    inj_times = {round(float(inj["time_sec"]), 1) for inj in inj_list}
    auto_handovers = [ht for ht in handover_times if all(abs(ht - it) > 1.0 for it in inj_times)]

    inj_offsets = [
        (-16, 18),   # 干预 1: 右转平飞保持
        (18, 6),     # 干预 2: 爬升左转保持
        (18, 12),    # 主动恢复自主
    ]
    for idx_i, inj in enumerate(inj_list):
        idx = int(np.argmin(np.abs(t - float(inj["time_sec"]))))
        is_rej = bool(inj["expect_reject"])
        marker = "x" if is_rej else "o"
        mcol = "#222222" if is_rej else COLOR_GREEN
        kw: dict[str, Any] = {
            "s": 54 if is_rej else 44,
            "color": mcol,
            "marker": marker,
            "depthshade": False,
            "linewidths": 1.6 if is_rej else 0.8,
            "zorder": 7,
        }
        if not is_rej:
            kw["edgecolors"] = "#FFFFFF"
        ax.scatter([own_e[idx]], [own_n[idx]], [own_z[idx]], **kw)
        off = inj_offsets[idx_i] if idx_i < len(inj_offsets) else (14, 12)
        ann_items.append((
            float(own_e[idx]), float(own_n[idx]), float(own_z[idx]),
            f"{inj['time_sec']:.0f}s {inj['label']}", is_rej, off,
        ))

    for ht in auto_handovers:
        idx = int(np.argmin(np.abs(t - float(ht))))
        ax.scatter(
            [own_e[idx]], [own_n[idx]], [own_z[idx]],
            s=48, color=COLOR_NOWARM, marker="D", edgecolors="#FFFFFF",
            linewidths=0.8, depthshade=False, zorder=7,
        )
        ann_items.append((
            float(own_e[idx]), float(own_n[idx]), float(own_z[idx]),
            f"{ht:.1f}s 自动完成交还 RL", False, (-4, -20),
        ))

    ax.set_zlim(z_floor, z_ceil)
    ax.view_init(elev=22, azim=-56)
    ax.set_box_aspect((1.15, 1.55, 0.85))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("#D9DEE5")
        axis._axinfo["grid"]["color"] = (0.76, 0.80, 0.86, 0.45)
        axis._axinfo["grid"]["linestyle"] = ":"
        axis._axinfo["grid"]["linewidth"] = 0.65
    ax.zaxis.pane.fill = True
    ax.zaxis.pane.set_facecolor((0.975, 0.982, 0.992, 0.85))
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.zaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(axis="both", which="major", labelsize=8.8, pad=3)
    ax.tick_params(axis="z", which="major", labelsize=8.8, pad=4)

    ax.set_title(scenario.title, fontsize=12.0, pad=6)
    ax.set_xlabel("东向位置 (km)", fontsize=9.8, labelpad=8)
    ax.set_ylabel("北向位置 (km)", fontsize=9.8, labelpad=9)
    ax.set_zlabel("高度 (km)", fontsize=9.8, labelpad=7)

    proj_matrix = ax.get_proj()
    for x, y, z, tag, is_rej, (dx, dy) in ann_items:
        x2, y2, _ = proj3d.proj_transform(x, y, z, proj_matrix)
        ax.annotate(
            tag,
            xy=(x2, y2),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            color="#222222" if is_rej else "#1F2933",
            ha="right" if dx < 0 else "left",
            va="top" if dy < 0 else "bottom",
            arrowprops={"arrowstyle": "-", "color": "#7A869A", "lw": 0.75, "alpha": 0.8},
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFFFF", "edgecolor": "#E2E8F0", "alpha": 0.86},
            zorder=9,
        )

    has_reject = any(bool(inj.get("expect_reject")) for inj in inj_list)
    legend_handles = [
        Line2D([0], [0], color=COLOR_NOWARM, lw=2.5, label="本机 RL 自主"),
        Line2D([0], [0], color=COLOR_FULL, lw=2.5, label="本机自然语言干预"),
        Line2D([0], [0], color="#666666", lw=1.6, ls="--", label="领机 A（平飞参考）"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_GREEN, markersize=7.0, label="合法指令注入"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=COLOR_NOWARM, markersize=6.5, label="自动完成交还"),
    ]
    if any(guards):
        legend_handles.insert(2, Line2D([0], [0], color=COLOR_NOGUARD, lw=2.5, label="航电护栏介入"))
    if has_reject:
        legend_handles.append(
            Line2D([0], [0], marker="x", color="#222222", linestyle="None", markersize=7.0, markeredgewidth=1.6, label="非法指令拦截")
        )
    legend_ncol = len(legend_handles) if len(legend_handles) <= 5 else 3
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=legend_ncol,
        frameon=False,
        fontsize=8.9,
        columnspacing=1.25,
        handlelength=1.9,
    )
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.88 if legend_ncol == len(legend_handles) else 0.855)
    _save_figure(fig, fig_dir, "fig1_closedloop_trajectories")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 新图 2 & 新增 fig1_2：三轴跟踪与交还曲线
    # - fig2_tracking_and_handover：仅在自然语言干预期绘制红色目标虚线（清爽展示人工跟踪）
    # - fig1_2：同步绘制 RL 自主控制区间的半透明红色目标虚线（完整展示全流程指令/目标值）
    # -------------------------------------------------------------------------
    specs = [
        ("own_alt_m", "tgt_alt_m", "高度 (m)", False),
        ("own_hdg_deg", "tgt_hdg_deg", "航向 (°)", True),
        ("own_spd_mps", "tgt_spd_mps", "前向速度 (m/s)", False),
    ]
    steps = result.get("step_evaluations", ())
    reject_injs = [inj for inj in result.get("injections", ()) if inj.get("expect_reject")]

    def _render_tracking_figure(stem: str, *, include_rl_targets: bool) -> None:
        fig, axes = plt.subplots(3, 1, figsize=(10.2, 7.6), sharex=True, dpi=FIGURE_DPI)
        for ax_idx, (ax, (act_col, tgt_col, ylabel, wrap_deg)) in enumerate(zip(axes, specs)):
            act = np.array([float(r[act_col]) for r in rows])
            tgt = np.array([float(r[tgt_col]) for r in rows])
            if wrap_deg:
                act = ((act + 180.0) % 360.0) - 180.0
                tgt = ((tgt + 180.0) % 360.0) - 180.0
            tgt_manual = np.where(manual_mask, tgt, np.nan)

            ax.plot(t, act, color=COLOR_NOWARM, lw=2.1, label="本机实测", zorder=3)
            ax.plot(t, tgt_manual, "--", color=COLOR_FULL, lw=1.7, label="自然语言指令目标", zorder=4)
            if include_rl_targets:
                tgt_auto = np.where(~manual_mask, tgt, np.nan)
                ax.plot(t, tgt_auto, "--", color=COLOR_FULL, lw=1.35, alpha=0.55, label="RL 自主指令目标", zorder=2.5)

            ymin, ymax = ax.get_ylim()
            span = max(1e-3, ymax - ymin)
            top_pad = 0.28 * span if ax_idx == 0 else 0.14 * span
            ymin, ymax = ymin - 0.08 * span, ymax + top_pad
            ax.set_ylim(ymin, ymax)

            # 区分阴影着色：自然语言干预区间
            ax.fill_between(
                t, ymin, ymax, where=manual_mask,
                color=COLOR_FULL, alpha=0.09, label="自然语言干预区间", zorder=1,
            )
            # 在自动/主动交还点画细灰竖线
            for ht in handover_times:
                ax.axvline(float(ht), color="#64748B", ls=":", lw=1.05, alpha=0.88, zorder=2)
            if ax_idx == 1:
                for ht in handover_times:
                    is_auto = all(abs(float(ht) - float(it)) > 1.0 for it in inj_times)
                    ht_tag = f"{float(ht):.1f}s 自动交还" if is_auto else f"{float(ht):.0f}s 主动交还"
                    # 自动交还放在竖线右侧，主动交还放在竖线左侧（避开交还后航向瞬态回拉）
                    x_pos = float(ht) + 0.6 if is_auto else float(ht) - 0.6
                    ha_align = "left" if is_auto else "right"
                    ax.text(
                        x_pos, 0.05, ht_tag,
                        transform=ax.get_xaxis_transform(),
                        ha=ha_align, va="bottom", fontsize=7.6, color="#475569",
                        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": "#CBD5E1", "alpha": 0.90},
                        zorder=5,
                    )
            # 在顶部子图标注非法指令拦截时刻
            if ax_idx == 0:
                for rj in reject_injs:
                    rt = float(rj["time_sec"])
                    r_idx = int(np.argmin(np.abs(t - rt)))
                    ax.axvline(rt, color="#222222", ls="-.", lw=0.95, alpha=0.75, zorder=2)
                    ax.scatter([rt], [act[r_idx]], marker="x", s=48, color="#222222", linewidths=1.5, zorder=6)
                    ax.annotate(
                        f"{rt:.0f}s {rj['label']}\n(零破坏拦截)",
                        xy=(rt, act[r_idx]),
                        xytext=(12, 26),
                        textcoords="offset points",
                        fontsize=7.6,
                        color="#222222",
                        arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.75},
                        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8", "alpha": 0.94},
                        zorder=7,
                    )

            ax.set_ylabel(ylabel, fontsize=9.5)
            ax.grid(True, linestyle=":", alpha=0.45)
            legend_loc = "lower right" if ax_idx == 2 else "upper right"
            ax.legend(loc=legend_loc, fontsize=8.0 if include_rl_targets else 8.2, framealpha=0.92)

        title = (
            "四阶段分时干预全流程指令目标（含 RL 自主目标）与三轴跟踪过程"
            if include_rl_targets
            else "四阶段分时干预三轴跟踪、稳态达标与 RL 自主交还过程"
        )
        axes[0].set_title(title, fontsize=11.5)
        y0_lo, y0_hi = axes[0].get_ylim()
        y0_span = y0_hi - y0_lo
        for st in steps:
            mid_t = 0.5 * (float(st["start_sec"]) + float(st["end_sec"]))
            note = f"干预{st['step_index']}：{st['status']}\n{st['steady_summary']}"
            axes[0].text(
                mid_t, y0_hi - 0.04 * y0_span, note,
                ha="center", va="top", fontsize=7.9,
                bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FFF8F6", "edgecolor": COLOR_FULL, "alpha": 0.92},
                zorder=6,
            )
        axes[-1].set_xlabel("仿真时间 (s)", fontsize=9.5)
        axes[-1].set_xlim(0.0, float(t[-1]))
        fig.tight_layout()
        _save_figure(fig, fig_dir, stem)
        plt.close(fig)

    _render_tracking_figure("fig2_tracking_and_handover", include_rl_targets=False)
    _render_tracking_figure("fig1_2", include_rl_targets=True)


def load_saved_results(
    output_dir: Path,
    scenarios: Sequence[ClosedLoopScenario],
) -> dict[tuple[str, str], dict[str, Any]]:
    """从已有 runs 目录加载全部 session.json，支持 --replot 秒级离线重绘。"""
    results: dict[tuple[str, str], dict[str, Any]] = {}
    for sc in scenarios:
        for var in VARIANTS:
            session_path = output_dir / "runs" / sc.scenario_id / var.key / "session.json"
            if not session_path.is_file():
                raise FileNotFoundError(f"--replot 缺少已保存会话文件：{session_path}")
            results[(sc.scenario_id, var.key)] = json.loads(session_path.read_text(encoding="utf-8"))
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor-path", type=Path, help="本机自主 RL 权重路径（默认读取 .env 或仓库 KEEP 权重）")
    parser.add_argument("--lowlevel-actor-path", type=Path, help="配套第三章低层飞控权重（KEEP 可按指纹自动匹配）")
    parser.add_argument("--opponent-model", type=Path, help="C4 对抗场景可选蓝机 RL 权重；省略则使用内置规则基线")
    parser.add_argument("--output-dir", type=Path, default=None, help="结果与图表输出目录（默认按模式分目录存放）")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--llm", action="store_true", help="启用规则–LLM 协同解析")
    mode.add_argument("--local", dest="llm", action="store_false", help="仅使用本地规则离线复现（默认）")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--showcase", action="store_true", help="运行单条清晰四阶段主展示轨迹并生成独立 fig1/fig2（不覆盖原 closedloop_eval）")
    parser.add_argument("--dry-run", action="store_true", help="仅校验剧本与模型配置，不运行完整仿真")
    parser.add_argument("--replot", action="store_true", help="仅基于已有 runs/*/telemetry.csv 与 session.json 离线重绘图表")
    parser.set_defaults(llm=False)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(1)
    AgentSettings.load()

    if args.showcase:
        scenario = build_showcase_scenario()
        output_dir = (args.output_dir or DEFAULT_SHOWCASE_OUTPUT_DIR).resolve()
        if args.replot:
            session_path = output_dir / "runs" / scenario.scenario_id / "full" / "session.json"
            if not session_path.is_file():
                raise FileNotFoundError(f"--replot 缺少已保存会话文件：{session_path}")
            result = json.loads(session_path.read_text(encoding="utf-8"))
            plot_showcase_figures(output_dir, scenario, result)
            print(f"[replot] 已重绘主展示轨迹 fig1/fig1_2/fig2：{output_dir / 'figures'}", flush=True)
            return 0

        actor_path = _resolve_default_actor(args.actor_path)
        print(
            f"[showcase] 本机权重={actor_path.name} | 剧本={scenario.scenario_id} | "
            f"解析={'规则+LLM' if args.llm else '本地规则'} | 输出={output_dir}",
            flush=True,
        )
        if args.dry_run:
            cfg = NLSimConfig(
                actor_path=actor_path,
                lowlevel_actor_path=args.lowlevel_actor_path,
                opponent_mode=scenario.opponent_mode,
                duration_sec=1.0,
                use_llm=False,
            )
            sess = NLJSBSimSession(cfg)
            try:
                snap = sess.step()
                print(f"[dry-run] 主展示会话自检通过：policy_mode={snap['policy_mode']} opponent={snap['opponent_mode']}")
            finally:
                sess.close()
            return 0

        output_dir.mkdir(parents=True, exist_ok=True)
        shared_llm = None
        if args.llm:
            settings = AgentSettings.load()
            if not settings.has_llm_credentials:
                raise RuntimeError("已指定 --llm，但未在 .env 中检测到 SILICONFLOW_API_KEY")
            shared_llm = _CachingLLMClient(SiliconFlowClient(timeout=30))

        run_dir = output_dir / "runs" / scenario.scenario_id / "full"
        result = run_single_episode(
            scenario,
            VARIANTS[0],
            actor_path=actor_path,
            lowlevel_actor_path=args.lowlevel_actor_path,
            opponent_model_path=None,
            use_llm=args.llm,
            seed=args.seed,
            run_dir=run_dir,
            llm_client=shared_llm,
        )
        summary_json = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "mode": "showcase",
            "actor_path": str(actor_path),
            "use_llm": args.llm,
            "seed": args.seed,
            "scenario_id": scenario.scenario_id,
            "metrics": result["metrics"],
            "step_evaluations": result["step_evaluations"],
            "injections": result["injections"],
            "handover_times": result["handover_times"],
        }
        (output_dir / "summary.json").write_text(json.dumps(summary_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        write_showcase_markdown_summary(output_dir, scenario, result, actor_path=actor_path, use_llm=args.llm)
        plot_showcase_figures(output_dir, scenario, result)
        m = result["metrics"]
        print(
            f"[done] 主展示轨迹生成完成：end={m['end_reason']} steps={m['steps_auto_completed']}/{m['steps_effective_pass']}/{m['steps_total']} "
            f"reject={m['invalid_zero_disruption']}/{m['invalid_total']} dnz={m['handover_peak_dnz_g']:.3f}g | {output_dir}",
            flush=True,
        )
        return 0

    combat_opp = "rl" if args.opponent_model is not None else "baseline"
    scenarios = build_scenarios(combat_opponent_mode=combat_opp)
    output_dir = (args.output_dir or DEFAULT_OUTPUT_DIR).resolve()

    if args.replot:
        results = load_saved_results(output_dir, scenarios)
        plot_figures(output_dir, scenarios, results)
        print(f"[replot] 已基于既有实测数据重绘 PNG 与矢量 PDF：{output_dir / 'figures'}", flush=True)
        return 0

    actor_path = _resolve_default_actor(args.actor_path)

    print(
        f"[closedloop] 本机权重={actor_path.name} | C4对手={combat_opp} | "
        f"剧本={len(scenarios)} 组 × 消融={len(VARIANTS)} 组 | 解析={'规则+LLM' if args.llm else '本地规则'}",
        flush=True,
    )
    if args.dry_run:
        # 仅做单步会话初始化自检，验证权重、低层指纹与环境完全匹配。
        cfg = NLSimConfig(
            actor_path=actor_path,
            lowlevel_actor_path=args.lowlevel_actor_path,
            opponent_mode=combat_opp,
            opponent_model_path=args.opponent_model,
            duration_sec=1.0,
            use_llm=False,
        )
        sess = NLJSBSimSession(cfg)
        try:
            snap = sess.step()
            print(f"[dry-run] 会话自检通过：policy_mode={snap['policy_mode']} opponent={snap['opponent_mode']}")
        finally:
            sess.close()
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[tuple[str, str], dict[str, Any]] = {}

    shared_llm = None
    if args.llm:
        settings = AgentSettings.load()
        if not settings.has_llm_credentials:
            raise RuntimeError("已指定 --llm，但未在 .env 中检测到 SILICONFLOW_API_KEY")
        shared_llm = _CachingLLMClient(SiliconFlowClient(timeout=30))

    for sc in scenarios:
        for var in VARIANTS:
            run_dir = output_dir / "runs" / sc.scenario_id / var.key
            print(f"[run] {sc.scenario_id} / {var.key} ...", flush=True)
            res = run_single_episode(
                sc,
                var,
                actor_path=actor_path,
                lowlevel_actor_path=args.lowlevel_actor_path,
                opponent_model_path=args.opponent_model,
                use_llm=args.llm,
                seed=args.seed,
                run_dir=run_dir,
                llm_client=shared_llm,
            )
            results[(sc.scenario_id, var.key)] = res
            m = res["metrics"]
            print(
                f"      end={m['end_reason']} steps={m['steps_auto_completed']}/{m['steps_effective_pass']}/{m['steps_total']} "
                f"min_alt={m['min_altitude_m']:.0f}m guard={m['guardrail_steps']} dnz={m['handover_peak_dnz_g']:.3f}g",
                flush=True,
            )

    all_full_steps = [
        {"scenario_id": sc.scenario_id, **st}
        for sc in scenarios
        for st in results[(sc.scenario_id, "full")].get("step_evaluations", ())
    ]
    summary_json = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "actor_path": str(actor_path),
        "use_llm": args.llm,
        "seed": args.seed,
        "step_attainment_overall": {
            "total_steps": len(all_full_steps),
            "auto_completed": sum(1 for s in all_full_steps if s["auto_completed"]),
            "effective_pass": sum(1 for s in all_full_steps if s["effective_pass"]),
            "guard_clamped": sum(1 for s in all_full_steps if s["status"] == "护栏安全限幅"),
            "unconverged": sum(1 for s in all_full_steps if s["status"] == "未收敛"),
        },
        "step_evaluations_full": all_full_steps,
        "runs": {f"{sc_id}__{v_key}": payload["metrics"] for (sc_id, v_key), payload in results.items()},
    }
    (output_dir / "summary.json").write_text(json.dumps(summary_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown_summary(output_dir, scenarios, results, actor_path=actor_path, use_llm=args.llm)
    plot_figures(output_dir, scenarios, results)
    print(f"[done] 第五章实验二闭环评测完成，结果目录：{output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
