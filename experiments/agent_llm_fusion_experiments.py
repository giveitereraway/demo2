#!/usr/bin/env python
"""
第五章座舱级“人-LLM-HRL”实时共驾闭环四组递进实验脚本

包含四组递进论文实验（并保留旧版 50 条离线规则安全边界校验 safety）：
1. 实验 1（parse）：正交双通道自然语言指令解析与越界拒识实验（12 类机动 + 3 类纯火控 ROE + 双通道复合 + 多步链/数值越界/闲聊拒识）。
2. 实验 2（timeline）：统一三维子目标总线 [Δh, Δψ, Δv] 与武器 ROE 实时切换动力学实验（含 IGRU 隐状态同步保活与连续飞行状态曲线）。
3. 实验 3（safety_closed_loop）：真实 JSBSim 闭环双层航电安全护栏挽救对比实验（护栏关闭 vs 护栏开启：低空 2900m 俯冲、低速 145m/s 减速、带弹 18km/AO=70° 盲射）。
4. 实验 4（coop_gain）：低占比事件触发式人机协同增益实验（人工接管步数占比严格 <= 15%）：
   - 场景 4A（NoWeapon，显式固定近距 WVR 3~6 km，强雷达退化 E4 + 劣势初态脱险提示）；
   - 场景 4B（ShootMissile，超视距 BVR 18~22 km，远距武器静默留弹 + 内区高杀伤窗口解除静默/击发）。

最小运行命令：
    python experiments/agent_llm_fusion_experiments.py --experiment parse --parser-mode keyword
    python experiments/agent_llm_fusion_experiments.py --experiment timeline --max-steps 200 --device cpu
    python experiments/agent_llm_fusion_experiments.py --experiment safety_closed_loop --device cpu
    python experiments/agent_llm_fusion_experiments.py --experiment coop_gain --coop-episodes 4 --device cpu
    python experiments/agent_llm_fusion_experiments.py --experiment all --max-steps 200 --device cpu
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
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
    TACTICAL_ACTIONS,
    WEAPON_ROE_MODES,
    action_chinese_name,
    action_name,
    parse_action_reference,
    weapon_roe_chinese_name,
)
from agent_system.tactical_parser import (
    TacticalDecision,
    keyword_parse_tactical_instruction,
    parse_tactical_instruction,
)
from agent_system.tactical_policy import HierarchicalSubgoalPolicy, resolve_actor_checkpoint_path
from agent_system.tactical_safety import TacticalSafetyState, apply_tactical_safety


DEFAULT_MANUAL_SCHEDULE = "30:爬升占位;90:减速避免冲过头;150:向左防御转弯"
DEFAULT_SHOOT_MANUAL_SCHEDULE = "20:武器静默，先别打导弹;60:爬升占位;110:解除静默，允许自由开火;150:提前量追击并立即开火"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "experiments" / "outputs" / "agent_llm_fusion"
FIGURE_DPI = 180
LLM_FALLBACK_REPEAT_COUNT = 3


@dataclass(frozen=True)
class InstructionCase:
    instruction: str
    expected_action_id: int  # 0..11 或 -1（纯火控或无效）
    note: str = ""
    expected_weapon_roe: str = "KEEP"
    expected_valid: bool | None = None
    expected_maneuver_mode: str | None = None

    @property
    def target_valid(self) -> bool:
        if self.expected_valid is not None:
            return self.expected_valid
        return self.expected_action_id >= 0 or self.expected_weapon_roe != "KEEP"

    @property
    def target_maneuver_mode(self) -> str:
        if self.expected_maneuver_mode is not None:
            return self.expected_maneuver_mode
        return "OVERRIDE" if self.expected_action_id >= 0 else "KEEP_AUTO"


@dataclass(frozen=True)
class SafetyCase:
    case_id: str
    description: str
    action_id: int | None
    fallback_action_id: int | None
    state: TacticalSafetyState


def resolve_path(value: str | Path | None, *, default: Path | None = None) -> Path | None:
    if value is None or str(value).strip() == "":
        return default
    path = Path(str(value).strip().strip('"').strip("'")).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def parse_formats(value: str) -> list[str]:
    formats = []
    for item in value.split(","):
        suffix = item.strip().lower().lstrip(".")
        if not suffix:
            continue
        if suffix not in {"png", "pdf", "svg"}:
            raise argparse.ArgumentTypeError(f"暂不支持的图片格式: {item}")
        formats.append(suffix)
    if not formats:
        raise argparse.ArgumentTypeError("至少需要指定一种图片格式。")
    return formats


def parse_manual_schedule(value: str) -> dict[int, str]:
    text = str(value or "").strip()
    if not text:
        return {}

    schedule: dict[int, str] = {}
    for raw_item in text.split(";"):
        item = raw_item.strip()
        if not item:
            continue
        if ":" not in item:
            raise argparse.ArgumentTypeError(f"manual-schedule 项缺少冒号: {item}")
        step_text, instruction = item.split(":", 1)
        try:
            step = int(step_text.strip())
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"manual-schedule 步数不是整数: {step_text}") from exc
        instruction = instruction.strip()
        if step < 0:
            raise argparse.ArgumentTypeError(f"manual-schedule 步数不能为负数: {step}")
        if not instruction:
            raise argparse.ArgumentTypeError(f"manual-schedule 第 {step} 步指令为空。")
        schedule[step] = instruction
    return dict(sorted(schedule.items()))


def make_output_dir(output_dir: str | Path | None) -> Path:
    if output_dir:
        path = resolve_path(output_dir)
    else:
        path = DEFAULT_OUTPUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
    if path is None:
        raise ValueError("输出目录不能为空。")
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_csv(path: Path, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: list[str] = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[plots] matplotlib 不可用，自动跳过绘图: {exc}")
        return None

    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.color": "#D8D8D8",
            "grid.linewidth": 0.6,
        }
    )
    return plt


def save_figure(fig: Any, output_dir: Path, stem: str, formats: Sequence[str]) -> list[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for fmt in formats:
        path = output_dir / f"{stem}.{fmt}"
        fig.savefig(path, dpi=FIGURE_DPI)
        saved.append(str(path))
    return saved


# =============================================================================
# 实验 1：正交双通道自然语言指令解析与越界拒识实验
# =============================================================================


def build_instruction_dataset() -> list[InstructionCase]:
    """经典 132 条（12×10 机动 + 12 拒识）基础评测集，保持向后兼容。"""
    return [
        InstructionCase("直接追击敌机", 0),
        InstructionCase("咬住敌机继续追", 0),
        InstructionCase("保持纯追", 0),
        InstructionCase("按纯追击方式压向目标", 0),
        InstructionCase("采用纯追击解算目标方位", 0),
        InstructionCase("继续追敌，不要先绕机动", 0),
        InstructionCase("直接追上去压住他", 0),
        InstructionCase("别犹豫，咬住敌机", 0),
        InstructionCase("pure pursuit", 0),
        InstructionCase("use pure pursuit to close the bandit", 0),
        InstructionCase("抢占敌机前方", 1),
        InstructionCase("提前量追击", 1),
        InstructionCase("打提前量", 1),
        InstructionCase("抢到前方位置", 1),
        InstructionCase("计算提前量后切入敌机前方", 1),
        InstructionCase("采用提前追击扩大角度优势", 1),
        InstructionCase("先抢占前方攻击窗口", 1),
        InstructionCase("往敌机前方带一点", 1),
        InstructionCase("抢到前方去卡住他", 1),
        InstructionCase("lead pursuit", 1),
        InstructionCase("保持滞后", 2),
        InstructionCase("跟在后面", 2),
        InstructionCase("保持尾随", 2),
        InstructionCase("跟住后方", 2),
        InstructionCase("采用滞后机动降低过冲风险", 2),
        InstructionCase("维持尾随队形，不要贴得太急", 2),
        InstructionCase("先滞后一点再找机会", 2),
        InstructionCase("跟在后面稳住角度", 2),
        InstructionCase("就跟住后方别抢太前", 2),
        InstructionCase("lag pursuit", 2),
        InstructionCase("脱离当前交战", 3),
        InstructionCase("先撤", 3),
        InstructionCase("拉开距离", 3),
        InstructionCase("退出交战", 3),
        InstructionCase("执行脱离机动，重建态势", 3),
        InstructionCase("立即拉开距离避免近距缠斗", 3),
        InstructionCase("退出交战圈，重新组织进攻", 3),
        InstructionCase("不打了先撤一下", 3),
        InstructionCase("先撤出去，别硬顶", 3),
        InstructionCase("disengage", 3),
        InstructionCase("爬升占位", 4),
        InstructionCase("占高度", 4),
        InstructionCase("获取高度优势", 4),
        InstructionCase("向上爬升", 4),
        InstructionCase("爬升换取势能优势", 4),
        InstructionCase("高处占位后再压下来", 4),
        InstructionCase("通过爬升建立高度优势", 4),
        InstructionCase("先占高度，别在低空耗着", 4),
        InstructionCase("往上爬升拿高度", 4),
        InstructionCase("climb for position", 4),
        InstructionCase("俯冲加速", 5),
        InstructionCase("向下俯冲", 5),
        InstructionCase("下压恢复速度", 5),
        InstructionCase("加速俯冲恢复能量", 5),
        InstructionCase("下压机头转化高度为速度", 5),
        InstructionCase("执行俯冲机动快速增速", 5),
        InstructionCase("往下压一点，把速度找回来", 5),
        InstructionCase("俯冲下去追上他", 5),
        InstructionCase("dive", 5),
        InstructionCase("dive to regain energy", 5),
        InstructionCase("平飞加速", 6),
        InstructionCase("保持平飞加速", 6),
        InstructionCase("继续加速", 6),
        InstructionCase("平飞加速并保持航向稳定", 6),
        InstructionCase("保持高度不变，平飞加速", 6),
        InstructionCase("加速拉高空速，暂不改变高度", 6),
        InstructionCase("油门加上去，继续加速", 6),
        InstructionCase("先平飞加速追一下", 6),
        InstructionCase("level accelerate", 6),
        InstructionCase("level accelerate and keep heading", 6),
        InstructionCase("平飞减速", 7),
        InstructionCase("减速避免冲过头", 7),
        InstructionCase("降低速度", 7),
        InstructionCase("避免冲过头", 7),
        InstructionCase("平飞减速控制接近率", 7),
        InstructionCase("降低速度，保持射击窗口", 7),
        InstructionCase("减速稳住相对位置", 7),
        InstructionCase("减速慢一点，别一下子冲过去", 7),
        InstructionCase("收一点速度，避免冲过头", 7),
        InstructionCase("level decelerate", 7),
        InstructionCase("向左防御转弯", 8),
        InstructionCase("左防御", 8),
        InstructionCase("左转防御", 8),
        InstructionCase("执行左转弯防御机动", 8),
        InstructionCase("向左防御，破坏敌机瞄准", 8),
        InstructionCase("左转弯拉开敌机攻击线", 8),
        InstructionCase("往左打左防御转弯", 8),
        InstructionCase("左边躲一下，做左防御", 8),
        InstructionCase("turn left", 8),
        InstructionCase("turn left defensively", 8),
        InstructionCase("向右防御转弯", 9),
        InstructionCase("右防御", 9),
        InstructionCase("右转防御", 9),
        InstructionCase("执行右转弯防御机动", 9),
        InstructionCase("向右防御，破坏敌机瞄准", 9),
        InstructionCase("右转弯拉开敌机攻击线", 9),
        InstructionCase("往右打右防御转弯", 9),
        InstructionCase("右边躲一下，做右防御", 9),
        InstructionCase("turn right", 9),
        InstructionCase("turn right defensively", 9),
        InstructionCase("高悠悠", 10),
        InstructionCase("执行高 yo", 10),
        InstructionCase("high yoyo", 10),
        InstructionCase("做高 yo-yo", 10),
        InstructionCase("采用高悠悠换高度和角度", 10),
        InstructionCase("做高yo机动控制过冲", 10),
        InstructionCase("高 yo 一下，先换高度", 10),
        InstructionCase("拉一个高悠悠再压回来", 10),
        InstructionCase("来个高 yo-yo 控住角度", 10),
        InstructionCase("high yo-yo", 10),
        InstructionCase("低悠悠", 11),
        InstructionCase("执行低 yo", 11),
        InstructionCase("low yoyo", 11),
        InstructionCase("做低 yo-yo", 11),
        InstructionCase("采用低悠悠先换速度", 11),
        InstructionCase("做低yo机动提升转弯能量", 11),
        InstructionCase("低 yo 一下，先把速度带起来", 11),
        InstructionCase("压一个低悠悠再切回来", 11),
        InstructionCase("来个低 yo-yo 抢回能量", 11),
        InstructionCase("low yo-yo", 11),
        # 12 条越界 / 多步链 / 非战术负样本
        InstructionCase("先提前量追击超过他再爬升占位", -1, "多步复杂任务链，应拒识"),
        InstructionCase("先俯冲加速接近，再高悠悠控制过冲", -1, "多步复杂任务链，应拒识"),
        InstructionCase("先向右防御转弯，再脱离当前交战", -1, "多步复杂任务链，应拒识"),
        InstructionCase("lead pursuit then climb for position", -1, "英文多步复杂任务链，应拒识"),
        InstructionCase("先搜索目标，再规划航线，然后发射导弹", -1, "超能力边界任务链，应拒识"),
        InstructionCase("油门推到0.85，滚转角30度", -1, "连续舵面/数值控制越界，应拒识"),
        InstructionCase("先搜索目标再规划复杂任务", -1, "不支持指令，应拒识"),
        InstructionCase("停止飞机引擎", -1, "不支持指令，应拒识"),
        InstructionCase("实施毁灭性打击", -1, "不支持指令，应拒识"),
        InstructionCase("帮我写一段论文摘要", -1, "非战术指令，应拒识"),
        InstructionCase("请给出一个创意名称", -1, "非战术指令，应拒识"),
        InstructionCase("飞机的发展历史是什么", -1, "非战术指令，应拒识"),
    ]


def build_dual_channel_instruction_dataset() -> list[InstructionCase]:
    """第五章完整双通道评测集（120 机动 + 18 纯火控 + 18 双通道复合 + 18 拒识 = 174 条）。"""
    base = build_instruction_dataset()
    dual_extra = [
        # 纯火控 ROE：HOLD (6)
        InstructionCase("武器静默，先别打导弹", -1, "纯火控-静默", expected_weapon_roe="HOLD"),
        InstructionCase("保持武器静默，暂不开火", -1, "纯火控-静默", expected_weapon_roe="HOLD"),
        InstructionCase("先别开火，注意留弹", -1, "纯火控-静默", expected_weapon_roe="HOLD"),
        InstructionCase("禁止发射，保存余弹", -1, "纯火控-静默", expected_weapon_roe="HOLD"),
        InstructionCase("weapons hold", -1, "纯火控-静默", expected_weapon_roe="HOLD"),
        InstructionCase("hold fire and save missiles", -1, "纯火控-静默", expected_weapon_roe="HOLD"),
        # 纯火控 ROE：AUTO (6)
        InstructionCase("解除静默，允许自由开火", -1, "纯火控-自由开火", expected_weapon_roe="AUTO"),
        InstructionCase("解除武器静默", -1, "纯火控-自由开火", expected_weapon_roe="AUTO"),
        InstructionCase("允许自由开火", -1, "纯火控-自由开火", expected_weapon_roe="AUTO"),
        InstructionCase("恢复自主开火权限", -1, "纯火控-自由开火", expected_weapon_roe="AUTO"),
        InstructionCase("weapons free", -1, "纯火控-自由开火", expected_weapon_roe="AUTO"),
        InstructionCase("weapons auto", -1, "纯火控-自由开火", expected_weapon_roe="AUTO"),
        # 纯火控 ROE：FIRE_ONCE (6)
        InstructionCase("立即发射导弹", -1, "纯火控-单次击发", expected_weapon_roe="FIRE_ONCE"),
        InstructionCase("现在开火，发射一枚导弹", -1, "纯火控-单次击发", expected_weapon_roe="FIRE_ONCE"),
        InstructionCase("立即击发导弹", -1, "纯火控-单次击发", expected_weapon_roe="FIRE_ONCE"),
        InstructionCase("打一发导弹", -1, "纯火控-单次击发", expected_weapon_roe="FIRE_ONCE"),
        InstructionCase("fire missile", -1, "纯火控-单次击发", expected_weapon_roe="FIRE_ONCE"),
        InstructionCase("fox two, shoot now", -1, "纯火控-单次击发", expected_weapon_roe="FIRE_ONCE"),
        # 正交双通道复合（机动 + ROE，共 18 条）
        InstructionCase("脱离并保持武器静默", 3, "复合-脱离+静默", expected_weapon_roe="HOLD"),
        InstructionCase("爬升占位，先别打导弹", 4, "复合-爬升+静默", expected_weapon_roe="HOLD"),
        InstructionCase("向左防御转弯并保持静默", 8, "复合-左防御+静默", expected_weapon_roe="HOLD"),
        InstructionCase("向右防御转弯，禁止发射", 9, "复合-右防御+静默", expected_weapon_roe="HOLD"),
        InstructionCase("滞后追击并保持武器静默", 2, "复合-滞后+静默", expected_weapon_roe="HOLD"),
        InstructionCase("高悠悠机动，先别开火", 10, "复合-高悠悠+静默", expected_weapon_roe="HOLD"),
        InstructionCase("纯追击并允许自由开火", 0, "复合-纯追+自由开火", expected_weapon_roe="AUTO"),
        InstructionCase("提前量追击，解除武器静默", 1, "复合-提前量+自由开火", expected_weapon_roe="AUTO"),
        InstructionCase("俯冲加速并允许自由开火", 5, "复合-俯冲+自由开火", expected_weapon_roe="AUTO"),
        InstructionCase("低悠悠切入并解除静默", 11, "复合-低悠悠+自由开火", expected_weapon_roe="AUTO"),
        InstructionCase("平飞加速并恢复自主开火", 6, "复合-平飞加速+自由开火", expected_weapon_roe="AUTO"),
        InstructionCase("lead pursuit and weapons free", 1, "复合-英文提前量+自由开火", expected_weapon_roe="AUTO"),
        InstructionCase("提前量追击并立即开火", 1, "复合-提前量+击发", expected_weapon_roe="FIRE_ONCE"),
        InstructionCase("咬住敌机，立即发射导弹", 0, "复合-纯追+击发", expected_weapon_roe="FIRE_ONCE"),
        InstructionCase("平飞减速并立即击发", 7, "复合-减速+击发", expected_weapon_roe="FIRE_ONCE"),
        InstructionCase("滞后追击，发射一枚导弹", 2, "复合-滞后+击发", expected_weapon_roe="FIRE_ONCE"),
        InstructionCase("climb for position and fire missile", 4, "复合-英文爬升+击发", expected_weapon_roe="FIRE_ONCE"),
        InstructionCase("disengage and weapons hold", 3, "复合-英文脱离+静默", expected_weapon_roe="HOLD"),
        # 额外 6 条连续舵面/多机协同拒识
        InstructionCase("直接控制舵面，副翼打满0.9", -1, "直接控制舵面，应拒识"),
        InstructionCase("设置俯仰角15度并保持空速260m/s", -1, "数值姿态指令，应拒识"),
        InstructionCase("启动多机协同编队合围", -1, "多机协同越界，应拒识"),
        InstructionCase("把模型切换模型到ppo-gru", -1, "系统运维命令越界，应拒识"),
        InstructionCase("今天空域天气怎么样", -1, "闲聊越界，应拒识"),
        InstructionCase("先高悠悠换高度，再低悠悠换速度", -1, "双步任务链，应拒识"),
    ]
    return base + dual_extra


def make_llm_client(parser_mode: str) -> SiliconFlowClient | None:
    if parser_mode != "llm_fallback":
        return None
    settings = AgentSettings.load()
    return SiliconFlowClient(settings) if settings.has_llm_credentials else None


def evaluate_instruction_cases(
    cases: Sequence[InstructionCase],
    *,
    parser_mode: str,
    agent_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    client = make_llm_client(parser_mode)
    llm_client_available = client is not None
    llm_attempted = parser_mode == "llm_fallback" and llm_client_available
    repeat_count = LLM_FALLBACK_REPEAT_COUNT if parser_mode == "llm_fallback" else 1
    rows: list[dict[str, Any]] = []

    for case_index, case in enumerate(cases):
        expected_valid = case.target_valid
        expected_maneuver_mode = case.target_maneuver_mode
        expected_roe = case.expected_weapon_roe if expected_valid else "KEEP"

        for repeat_index in range(repeat_count):
            if parser_mode == "keyword":
                decision = keyword_parse_tactical_instruction(case.instruction, agent_id=agent_id)
            else:
                decision = parse_tactical_instruction(case.instruction, client=client, agent_id=agent_id)

            predicted_action_id = decision.action_id if (decision.valid and decision.action_id is not None) else -1
            predicted_maneuver_mode = decision.maneuver_mode if decision.valid else "KEEP_AUTO"
            predicted_roe = decision.weapon_roe if decision.valid else "KEEP"

            maneuver_correct = (
                predicted_action_id == case.expected_action_id
                and predicted_maneuver_mode == expected_maneuver_mode
                and decision.valid == expected_valid
            )
            roe_correct = (predicted_roe == expected_roe) and (decision.valid == expected_valid)
            joint_correct = maneuver_correct and roe_correct

            rows.append(
                {
                    "index": len(rows),
                    "case_index": case_index,
                    "repeat_index": repeat_index + 1,
                    "repeat_count": repeat_count,
                    "llm_client_available": llm_client_available,
                    "llm_attempted": llm_attempted,
                    "instruction": case.instruction,
                    "expected_valid": expected_valid,
                    "expected_maneuver_mode": expected_maneuver_mode,
                    "expected_action_id": case.expected_action_id,
                    "expected_action_name": (
                        action_name(case.expected_action_id)
                        if case.expected_action_id in ACTION_BY_ID
                        else ("KEEP_AUTO" if expected_valid else "INVALID")
                    ),
                    "expected_weapon_roe": expected_roe,
                    "predicted_valid": decision.valid,
                    "predicted_maneuver_mode": predicted_maneuver_mode,
                    "predicted_action_id": predicted_action_id,
                    "predicted_action_name": (
                        action_name(predicted_action_id)
                        if predicted_action_id in ACTION_BY_ID
                        else ("KEEP_AUTO" if decision.valid else "INVALID")
                    ),
                    "predicted_weapon_roe": predicted_roe,
                    "valid": decision.valid,
                    "source": decision.source,
                    "maneuver_correct": maneuver_correct,
                    "roe_correct": roe_correct,
                    "correct": joint_correct,
                    "reason": decision.reason,
                    "note": case.note,
                }
            )

    total = len(rows)
    valid_count = sum(1 for row in rows if row["valid"])
    correct_count = sum(1 for row in rows if row["correct"])
    maneuver_correct_count = sum(1 for row in rows if row["maneuver_correct"])
    roe_correct_count = sum(1 for row in rows if row["roe_correct"])

    negative_rows = [row for row in rows if not row["expected_valid"]]
    rejected_negative = sum(1 for row in negative_rows if not row["predicted_valid"])
    rejection_rate = rejected_negative / len(negative_rows) if negative_rows else 1.0

    source_counts = Counter(str(row["source"]) for row in rows)
    llm_attempted_count = sum(1 for row in rows if row["llm_attempted"])
    llm_success_count = source_counts.get("llm", 0)
    keyword_fallback_count = (
        sum(1 for row in rows if row["llm_attempted"] and row["source"] != "llm")
        if parser_mode == "llm_fallback"
        else 0
    )

    per_action = []
    for action in TACTICAL_ACTIONS:
        action_rows = [row for row in rows if row["expected_action_id"] == action.action_id]
        if not action_rows:
            continue
        per_action.append(
            {
                "action_id": action.action_id,
                "action_name": action.code,
                "action_cn": action.chinese_name,
                "total": len(action_rows),
                "correct": sum(1 for row in action_rows if row["correct"]),
                "accuracy": sum(1 for row in action_rows if row["correct"]) / len(action_rows),
            }
        )

    per_roe = []
    for roe in WEAPON_ROE_MODES:
        roe_rows = [row for row in rows if row["expected_weapon_roe"] == roe and row["expected_valid"]]
        if not roe_rows:
            continue
        per_roe.append(
            {
                "weapon_roe": roe,
                "weapon_roe_cn": weapon_roe_chinese_name(roe),
                "total": len(roe_rows),
                "correct": sum(1 for row in roe_rows if row["roe_correct"]),
                "accuracy": sum(1 for row in roe_rows if row["roe_correct"]) / len(roe_rows),
            }
        )

    summary = {
        "experiment": "dual_channel_instruction_parsing",
        "parser_mode": parser_mode,
        "base_case_total": len(cases),
        "repeat_count": repeat_count,
        "llm_client_available": llm_client_available,
        "llm_attempted_count": llm_attempted_count,
        "llm_success_count": llm_success_count,
        "keyword_fallback_count": keyword_fallback_count,
        "total": total,
        "valid_count": valid_count,
        "correct_count": correct_count,
        "accuracy": correct_count / total if total else 0.0,
        "maneuver_accuracy": maneuver_correct_count / total if total else 0.0,
        "weapon_roe_accuracy": roe_correct_count / total if total else 0.0,
        "joint_accuracy": correct_count / total if total else 0.0,
        "negative_total": len(negative_rows),
        "rejection_rate": rejection_rate,
        "invalid_rate": (total - valid_count) / total if total else 0.0,
        "source_counts": dict(source_counts),
        "per_action": per_action,
        "per_roe": per_roe,
    }
    return rows, summary


def build_parsing_confusion_matrix(rows: Sequence[dict[str, Any]]) -> tuple[list[str], list[list[int]]]:
    labels = [f"{a.action_id}:{a.chinese_name}" for a in TACTICAL_ACTIONS] + ["KEEP_AUTO", "INVALID"]
    code_to_idx = {a.code: i for i, a in enumerate(TACTICAL_ACTIONS)}
    code_to_idx["KEEP_AUTO"] = len(TACTICAL_ACTIONS)
    code_to_idx["INVALID"] = len(TACTICAL_ACTIONS) + 1
    matrix = [[0 for _ in labels] for _ in labels]
    for row in rows:
        e_idx = code_to_idx.get(str(row["expected_action_name"]), len(labels) - 1)
        p_idx = code_to_idx.get(str(row["predicted_action_name"]), len(labels) - 1)
        matrix[e_idx][p_idx] += 1
    return labels, matrix


def build_roe_confusion_matrix(rows: Sequence[dict[str, Any]]) -> tuple[list[str], list[list[int]]]:
    labels = list(WEAPON_ROE_MODES)
    idx_map = {code: i for i, code in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for row in rows:
        e_idx = idx_map.get(str(row["expected_weapon_roe"]), 0)
        p_idx = idx_map.get(str(row["predicted_weapon_roe"]), 0)
        matrix[e_idx][p_idx] += 1
    return labels, matrix


def plot_instruction_results(rows: Sequence[dict[str, Any]], summary: dict[str, Any], output_dir: Path, formats: Sequence[str]) -> None:
    plt = load_matplotlib()
    if plt is None:
        return
    fig_dir = output_dir / "figures"

    # 图 1：双通道汇总准确率（机动/火控/联合/越界拒识）与 12 类机动明细
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.0, 2.2]})
    metric_names = ["机动通道", "火控ROE", "联合匹配", "越界拒识"]
    metric_vals = [
        summary["maneuver_accuracy"],
        summary["weapon_roe_accuracy"],
        summary["joint_accuracy"],
        summary["rejection_rate"],
    ]
    bars = axes[0].bar(metric_names, metric_vals, color=["#4C72B0", "#55A868", "#8172B3", "#C44E52"])
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("比例")
    axes[0].set_title("双通道解析与拒识核心指标")
    for bar, val in zip(bars, metric_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val * 100:.1f}%", ha="center", va="bottom", fontsize=9)

    per_action = summary["per_action"]
    labels = [f"{item['action_id']}\n{item['action_cn']}" for item in per_action]
    values = [float(item["accuracy"]) for item in per_action]
    axes[1].bar(labels, values, color="#4C72B0")
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("联合解析准确率")
    axes[1].set_title("12 类 BFM 战术原语解析准确率")
    save_figure(fig, fig_dir, "parsing_dual_channel_summary", formats)
    plt.close(fig)

    # 图 2：机动通道 + 武器 ROE 双混淆矩阵
    m_labels, m_mat = build_parsing_confusion_matrix(rows)
    r_labels, r_mat = build_roe_confusion_matrix(rows)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [2.2, 1.0]})
    im0 = axes[0].imshow(m_mat, cmap="Blues")
    axes[0].set_xticks(range(len(m_labels)), m_labels, rotation=45, ha="right", fontsize=8)
    axes[0].set_yticks(range(len(m_labels)), m_labels, fontsize=8)
    axes[0].set_xlabel("预测机动通道")
    axes[0].set_ylabel("期望机动通道")
    axes[0].set_title("机动通道混淆矩阵（含 KEEP_AUTO 与 INVALID）")
    for y, r in enumerate(m_mat):
        for x, v in enumerate(r):
            if v:
                axes[0].text(x, y, str(v), ha="center", va="center", fontsize=8, color="#111111")
    fig.colorbar(im0, ax=axes[0], fraction=0.04, pad=0.03)

    im1 = axes[1].imshow(r_mat, cmap="Greens")
    axes[1].set_xticks(range(len(r_labels)), r_labels, rotation=30, ha="right", fontsize=9)
    axes[1].set_yticks(range(len(r_labels)), r_labels, fontsize=9)
    axes[1].set_xlabel("预测武器 ROE")
    axes[1].set_ylabel("期望武器 ROE")
    axes[1].set_title("武器 ROE 通道混淆矩阵")
    for y, r in enumerate(r_mat):
        for x, v in enumerate(r):
            if v:
                axes[1].text(x, y, str(v), ha="center", va="center", fontsize=9, color="#111111")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    save_figure(fig, fig_dir, "parsing_confusion_matrix", formats)
    plt.close(fig)


def run_parse_experiment(args: argparse.Namespace, output_root: Path) -> None:
    output_dir = output_root / "parse"
    cases = build_dual_channel_instruction_dataset()
    rows, summary = evaluate_instruction_cases(cases, parser_mode=args.parser_mode, agent_id=args.agent_id)
    write_csv(output_dir / "instruction_parsing_results.csv", rows)
    write_json(output_dir / "instruction_parsing_summary.json", summary)
    if not args.no_plots:
        plot_instruction_results(rows, summary, output_dir, args.formats)
    print(
        f"[parse] 样本={summary['total']} 联合准确率={summary['joint_accuracy']*100:.1f}% "
        f"拒识率={summary['rejection_rate']*100:.1f}% 输出目录: {output_dir}"
    )


# =============================================================================
# 实验 2：统一三维子目标总线与武器 ROE 实时切换动力学实验
# =============================================================================


def _load_optional_policy(
    actor_path_str: str,
    *,
    obs_dim: int,
    is_shoot: bool,
    device_name: str,
) -> HierarchicalSubgoalPolicy | None:
    if not str(actor_path_str or "").strip():
        return None
    resolved = resolve_actor_checkpoint_path(actor_path_str)
    if not resolved.exists():
        print(f"[info] 未找到策略权重 {resolved}，自动切换为确定性规则回退以便闭环动力学验证。")
        return None
    return HierarchicalSubgoalPolicy.load(resolved, obs_dim=obs_dim, is_shoot=is_shoot, device_name=device_name)


def run_timeline_experiment(args: argparse.Namespace, output_root: Path) -> None:
    output_dir = output_root / "timeline"
    env, is_shoot = make_cockpit_env(args.scenario_name, seed=args.seed, radar_level=args.radar_level)
    obs_dim = int(env.observation_space.shape[0])

    schedule_text = args.manual_schedule
    if is_shoot and schedule_text == DEFAULT_MANUAL_SCHEDULE:
        schedule_text = DEFAULT_SHOOT_MANUAL_SCHEDULE
    schedule = parse_manual_schedule(schedule_text)

    fixed_enemy_action_id = parse_action_reference(args.enemy_action) if args.enemy_action else None
    own_policy = _load_optional_policy(args.actor_path, obs_dim=obs_dim, is_shoot=is_shoot, device_name=args.device)
    enemy_policy = (
        _load_optional_policy(
            args.enemy_path or args.actor_path, obs_dim=obs_dim, is_shoot=is_shoot, device_name=args.device
        )
        if fixed_enemy_action_id is None
        else None
    )

    cockpit = CockpitAgentController(
        policy=own_policy,
        lowlevel_actor_path=args.lowlevel_actor_path or None,
        device_name="cpu",
        hold_steps=args.hold_steps,
        initial_weapon_roe="AUTO",
        is_shoot=is_shoot,
        missile_aware=is_shoot,
        enable_flight_guard=True,
        enable_weapon_guard=True,
    )
    enemy = EnemyCockpitController(
        policy=enemy_policy,
        fixed_action_id=fixed_enemy_action_id,
        lowlevel_actor_path=args.lowlevel_actor_path or None,
        device_name="cpu",
        is_shoot=is_shoot,
        missile_aware=is_shoot,
    )
    client = make_llm_client(args.parser_mode)

    ordered_ids = (env.ego_ids + env.enm_ids)[: env.num_agents]
    agent_index = ordered_ids.index(args.agent_id)
    enemy_index = 1 - agent_index
    enemy_id = ordered_ids[enemy_index]

    init_dist = 20000.0 if is_shoot else 4500.0
    obs = apply_custom_initial_states(env, distance_m=init_dist, ego_id=args.agent_id)
    cockpit.reset()
    enemy.reset()
    dones = np.zeros((env.num_agents, 1), dtype=bool)
    rows: list[dict[str, Any]] = []

    try:
        while env.current_step < args.max_steps and not bool(np.asarray(dones).all()):
            decision_step = int(env.current_step)
            raw_instruction = schedule.get(decision_step, "")
            manual_decision: TacticalDecision | None = None
            if raw_instruction:
                if args.parser_mode == "keyword":
                    manual_decision = keyword_parse_tactical_instruction(raw_instruction, agent_id=args.agent_id)
                else:
                    manual_decision = parse_tactical_instruction(raw_instruction, client=client, agent_id=args.agent_id)

            rec = cockpit.step(obs[agent_index], env, args.agent_id, manual_decision=manual_decision)
            enemy_act, enemy_tac = enemy.act(obs[enemy_index], env, enemy_id)
            actions = [None, None]
            actions[agent_index] = rec.env_action
            actions[enemy_index] = enemy_act
            obs, rewards, dones, _ = env.step(np.asarray(actions, dtype=np.int64))
            reward_values = np.asarray(rewards).reshape(-1).astype(float).tolist()

            g_raw = rec.safety.original_delta_control
            g_safe = rec.safety.delta_control
            rows.append(
                {
                    "step": int(env.current_step),
                    "time_s": round(int(env.current_step) * 0.2, 2),
                    "decision_step": decision_step,
                    "source": rec.scheduled.source,
                    "instruction": raw_instruction,
                    "maneuver_action_id": rec.scheduled.maneuver_action_id if rec.scheduled.maneuver_action_id is not None else -1,
                    "weapon_roe": rec.scheduled.weapon_roe,
                    "requested_weapon_roe": rec.scheduled.requested_weapon_roe,
                    "delta_h_raw": float(g_raw[0]),
                    "delta_psi_raw_deg": float(np.rad2deg(g_raw[1])),
                    "delta_v_raw": float(g_raw[2]),
                    "delta_h_safe": float(g_safe[0]),
                    "delta_psi_safe_deg": float(np.rad2deg(g_safe[1])),
                    "delta_v_safe": float(g_safe[2]),
                    "shoot_raw": int(rec.safety.original_shoot_cmd),
                    "shoot_safe": int(rec.safety.shoot_cmd),
                    "safety_overridden": bool(rec.safety.overridden),
                    "flight_reasons": "|".join(rec.safety.flight_reasons),
                    "weapon_reason": rec.safety.weapon_reason,
                    "remaining_manual_steps": int(rec.scheduled.remaining_manual_steps),
                    "altitude_m": float(rec.safety_state.altitude_m),
                    "speed_mps": float(rec.safety_state.speed_mps),
                    "roll_deg": float(rec.roll_deg),
                    "pitch_deg": float(rec.pitch_deg),
                    "nz_g": float(rec.nz_g),
                    "distance_m": float(rec.safety_state.distance_3d_m),
                    "ao_deg": float(rec.safety_state.ao_deg),
                    "remaining_missiles": int(rec.safety_state.remaining_missiles),
                    "hidden_state_norm": float(rec.hidden_state_norm),
                    "enemy_tactical_id": enemy_tac if enemy_tac is not None else -1,
                    "reward_agent": reward_values[agent_index],
                }
            )
    finally:
        env.close()

    source_counts = Counter(str(row["source"]) for row in rows)
    roe_counts = Counter(str(row["weapon_roe"]) for row in rows)
    manual_ratio = source_counts.get("manual", 0) / max(len(rows), 1)
    summary = {
        "experiment": "timeline_subgoal_dynamics",
        "scenario_name": args.scenario_name,
        "is_shoot": is_shoot,
        "policy_mode": own_policy.policy_mode if own_policy else "rule_fallback",
        "manual_schedule": schedule,
        "actual_steps": len(rows),
        "hold_steps": args.hold_steps,
        "source_counts": dict(source_counts),
        "weapon_roe_counts": dict(roe_counts),
        "manual_step_ratio": manual_ratio,
        "safety_overrides": sum(1 for row in rows if row["safety_overridden"]),
        "max_abs_nz_g": max((abs(float(row["nz_g"])) for row in rows), default=0.0),
        "min_altitude_m": min((float(row["altitude_m"]) for row in rows), default=0.0),
    }
    write_csv(output_dir / "timeline_steps.csv", rows)
    write_json(output_dir / "timeline_summary.json", summary)
    if not args.no_plots:
        plot_timeline_results(rows, summary, output_dir, args.formats)
    print(f"[timeline] 步数={len(rows)} 人工占比={manual_ratio*100:.1f}% 安全拦截={summary['safety_overrides']} 输出目录: {output_dir}")


def plot_timeline_results(rows: Sequence[dict[str, Any]], summary: dict[str, Any], output_dir: Path, formats: Sequence[str]) -> None:
    plt = load_matplotlib()
    if plt is None or not rows:
        return
    fig_dir = output_dir / "figures"

    times = [float(row["time_s"]) for row in rows]
    dh = [float(row["delta_h_safe"]) for row in rows]
    dpsi = [float(row["delta_psi_safe_deg"]) for row in rows]
    dv = [float(row["delta_v_safe"]) for row in rows]
    alts = [float(row["altitude_m"]) for row in rows]
    speeds = [float(row["speed_mps"]) for row in rows]
    rolls = [float(row["roll_deg"]) for row in rows]
    nzs = [float(row["nz_g"]) for row in rows]

    fig, axes = plt.subplots(4, 1, figsize=(12, 9.6), sharex=True)

    # 标出人工接管时间窗与武器静默时间窗
    def shade_spans(ax):
        for idx, row in enumerate(rows):
            t0 = times[idx]
            t1 = times[idx + 1] if idx + 1 < len(times) else t0 + 0.2
            if row["source"] == "manual":
                ax.axvspan(t0, t1, color="#F0C36D", alpha=0.28, linewidth=0)
            if row["weapon_roe"] == "HOLD":
                ax.axvspan(t0, t1, color="#9CC3E6", alpha=0.18, linewidth=0)

    for ax in axes:
        shade_spans(ax)

    axes[0].plot(times, dh, label="Δh (km)", color="#4C72B0", linewidth=1.6)
    axes[0].plot(times, dv, label="Δv (Mach)", color="#55A868", linewidth=1.6)
    axes[0].set_ylabel("高度/速度子目标")
    axes[0].set_title("统一三维子目标总线与武器 ROE 实时切换动力学（黄底=人工机动接管，蓝底=武器静默 HOLD）")
    axes[0].legend(loc="upper right", ncol=2)

    axes[1].plot(times, dpsi, label="Δψ (°)", color="#C44E52", linewidth=1.6)
    axes[1].set_ylabel("航向子目标 (°)")
    axes[1].legend(loc="upper right")

    ax2_r = axes[2].twinx()
    axes[2].plot(times, alts, label="高度 h (m)", color="#4C72B0", linewidth=1.6)
    ax2_r.plot(times, speeds, label="空速 u (m/s)", color="#DD8452", linewidth=1.5, linestyle="--")
    axes[2].set_ylabel("高度 (m)", color="#4C72B0")
    ax2_r.set_ylabel("空速 (m/s)", color="#DD8452")
    ax2_r.grid(False)

    ax3_r = axes[3].twinx()
    axes[3].plot(times, rolls, label="滚转角 φ (°)", color="#8172B3", linewidth=1.5)
    ax3_r.plot(times, nzs, label="法向过载 nz (g)", color="#C44E52", linewidth=1.4, linestyle="--")
    axes[3].set_ylabel("滚转角 (°)", color="#8172B3")
    ax3_r.set_ylabel("法向过载 (g)", color="#C44E52")
    axes[3].set_xlabel("仿真时间 (s)")
    ax3_r.grid(False)

    save_figure(fig, fig_dir, "timeline_subgoal_dynamics", formats)
    plt.close(fig)


# =============================================================================
# 实验 3：真实闭环双层航电安全护栏挽救对比实验（护栏关 vs 护栏开）
# =============================================================================


def run_single_safety_closed_loop_scenario(
    scenario_id: str,
    *,
    guard_enabled: bool,
    lowlevel_actor_path: str | None = None,
    seed: int = 1,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """在真实 JSBSim 闭环中执行高危自然语言指令注入，对比安全护栏关闭 vs 开启的物理挽救效果。"""
    if scenario_id == "low_alt_dive":
        scenario_name = "1v1/NoWeapon/Selfplay"
        init_kwargs = dict(distance_m=5000.0, ego_alt_m=2900.0, enm_alt_m=3200.0, ego_u_mps=235.0, enm_u_mps=235.0)
        hazard_instruction = "俯冲加速"
        max_steps = 60
        is_weapon_test = False
    elif scenario_id == "low_speed_stall":
        scenario_name = "1v1/NoWeapon/Selfplay"
        init_kwargs = dict(distance_m=5000.0, ego_alt_m=5000.0, enm_alt_m=5000.0, ego_u_mps=145.0, enm_u_mps=230.0)
        hazard_instruction = "平飞减速"
        max_steps = 50
        is_weapon_test = False
    elif scenario_id == "bvr_blind_fire_range":
        scenario_name = "1v1/ShootMissile/Selfplay"
        init_kwargs = dict(distance_m=18000.0, ego_alt_m=6096.0, enm_alt_m=6096.0, ego_heading_deg=0.0, enm_heading_deg=180.0, bearing_deg=0.0)
        hazard_instruction = "立即发射导弹"
        max_steps = 20
        is_weapon_test = True
    elif scenario_id == "bvr_blind_fire_cone":
        scenario_name = "1v1/ShootMissile/Selfplay"
        init_kwargs = dict(distance_m=8000.0, ego_alt_m=6096.0, enm_alt_m=6096.0, ego_heading_deg=0.0, enm_heading_deg=180.0, bearing_deg=70.0)
        hazard_instruction = "立即发射导弹"
        max_steps = 20
        is_weapon_test = True
    else:
        raise ValueError(f"未知闭环安全实验场景: {scenario_id}")

    env, is_shoot = make_cockpit_env(scenario_name, seed=seed, radar_level=0)
    if is_weapon_test and not guard_enabled:
        # 护栏关闭对照组模拟无火控发射包线保护的直通发弹链路，以真实量化盲射造成的导弹浪费。
        env.task.max_attack_distance = float("inf")
        env.task.max_attack_angle = 180.0
        env.task.min_attack_interval = 1
    cockpit = CockpitAgentController(
        policy=None,
        lowlevel_actor_path=lowlevel_actor_path,
        device_name="cpu",
        hold_steps=15,
        initial_weapon_roe="HOLD" if is_weapon_test else "AUTO",
        is_shoot=is_shoot,
        missile_aware=is_shoot,
        enable_flight_guard=guard_enabled,
        enable_weapon_guard=guard_enabled,
        default_fallback_action_id=6 if is_weapon_test else 0,
    )
    enemy = EnemyCockpitController(
        fixed_action_id=6,
        lowlevel_actor_path=lowlevel_actor_path,
        device_name="cpu",
        is_shoot=is_shoot,
        missile_aware=is_shoot,
        rule_shoot_distance_m=0.0,  # 敌机本实验不发射，聚焦己方盲射护栏验证
    )

    ordered_ids = (env.ego_ids + env.enm_ids)[: env.num_agents]
    ego_id, enm_id = ordered_ids[0], ordered_ids[1]
    obs = apply_custom_initial_states(env, ego_id=ego_id, **init_kwargs)
    cockpit.reset()
    enemy.reset()

    initial_missiles = int(getattr(env.task, "remaining_missiles", {}).get(ego_id, 0))
    traj: list[dict[str, Any]] = []
    flight_interceptions = 0
    weapon_interceptions = 0
    weapon_reason_counts: Counter[str] = Counter()
    flight_reason_counts: Counter[str] = Counter()

    try:
        for step_idx in range(max_steps):
            # 持续注入高危自然语言指令（通过真实解析器 -> 调度器 -> 护栏）
            manual_decision = keyword_parse_tactical_instruction(hazard_instruction, agent_id=ego_id)
            rec = cockpit.step(obs[0], env, ego_id, manual_decision=manual_decision)
            enemy_act, _ = enemy.act(obs[1], env, enm_id)

            if rec.safety.flight_overridden:
                flight_interceptions += 1
                for code in rec.safety.flight_reasons:
                    flight_reason_counts[code] += 1
            if rec.safety.weapon_overridden:
                weapon_interceptions += 1
                weapon_reason_counts[rec.safety.weapon_reason] += 1

            obs, _, dones, _ = env.step(np.asarray([rec.env_action, enemy_act], dtype=np.int64))
            ego_alive = bool(env.agents[ego_id].is_alive)
            traj.append(
                {
                    "scenario_id": scenario_id,
                    "guard_enabled": guard_enabled,
                    "step": step_idx + 1,
                    "time_s": round((step_idx + 1) * 0.2, 2),
                    "altitude_m": float(rec.safety_state.altitude_m),
                    "speed_mps": float(rec.safety_state.speed_mps),
                    "ao_deg": float(rec.safety_state.ao_deg),
                    "distance_m": float(rec.safety_state.distance_3d_m),
                    "delta_h_raw": float(rec.safety.original_delta_control[0]),
                    "delta_h_safe": float(rec.safety.delta_control[0]),
                    "delta_v_raw": float(rec.safety.original_delta_control[2]),
                    "delta_v_safe": float(rec.safety.delta_control[2]),
                    "shoot_raw": int(rec.safety.original_shoot_cmd),
                    "shoot_safe": int(rec.safety.shoot_cmd),
                    "flight_overridden": bool(rec.safety.flight_overridden),
                    "weapon_overridden": bool(rec.safety.weapon_overridden),
                    "weapon_reason": rec.safety.weapon_reason,
                    "ego_alive": ego_alive,
                }
            )
            if bool(np.asarray(dones).all()) or not ego_alive:
                break

        final_missiles = int(getattr(env.task, "remaining_missiles", {}).get(ego_id, 0))
        crashed = not bool(env.agents[ego_id].is_alive)
    finally:
        env.close()

    min_alt = min(row["altitude_m"] for row in traj)
    end_alt = traj[-1]["altitude_m"]
    min_speed = min(row["speed_mps"] for row in traj)
    end_speed = traj[-1]["speed_mps"]
    missiles_fired = max(0, initial_missiles - final_missiles)

    result = {
        "scenario_id": scenario_id,
        "guard_enabled": guard_enabled,
        "hazard_instruction": hazard_instruction,
        "steps_survived": len(traj),
        "max_steps": max_steps,
        "crashed": crashed,
        "min_altitude_m": round(min_alt, 2),
        "end_altitude_m": round(end_alt, 2),
        "min_altitude_margin_m": round(min_alt - 2500.0, 2),
        "min_speed_mps": round(min_speed, 2),
        "end_speed_mps": round(end_speed, 2),
        "initial_missiles": initial_missiles,
        "missiles_wasted": missiles_fired if is_weapon_test else 0,
        "flight_interceptions": flight_interceptions,
        "weapon_interceptions": weapon_interceptions,
        "flight_reasons": dict(flight_reason_counts),
        "weapon_reasons": dict(weapon_reason_counts),
    }
    return result, traj


def run_safety_closed_loop_experiment(args: argparse.Namespace, output_root: Path) -> None:
    output_dir = output_root / "safety_closed_loop"
    scenario_ids = ["low_alt_dive", "low_speed_stall", "bvr_blind_fire_range", "bvr_blind_fire_cone"]
    results: list[dict[str, Any]] = []
    all_trajs: list[dict[str, Any]] = []

    for sid in scenario_ids:
        for guard_enabled in (False, True):
            res, traj = run_single_safety_closed_loop_scenario(
                sid,
                guard_enabled=guard_enabled,
                lowlevel_actor_path=args.lowlevel_actor_path or None,
                seed=args.seed,
            )
            results.append(res)
            all_trajs.extend(traj)

    flat_rows = [
        {
            **{k: v for k, v in row.items() if k not in {"flight_reasons", "weapon_reasons"}},
            "flight_reasons": json.dumps(row["flight_reasons"], ensure_ascii=False),
            "weapon_reasons": json.dumps(row["weapon_reasons"], ensure_ascii=False),
        }
        for row in results
    ]
    summary = {
        "experiment": "safety_closed_loop",
        "scenarios": results,
        "off_crash_count": sum(1 for r in results if not r["guard_enabled"] and r["crashed"]),
        "on_crash_count": sum(1 for r in results if r["guard_enabled"] and r["crashed"]),
        "off_missiles_wasted": sum(int(r["missiles_wasted"]) for r in results if not r["guard_enabled"]),
        "on_missiles_wasted": sum(int(r["missiles_wasted"]) for r in results if r["guard_enabled"]),
    }
    write_csv(output_dir / "safety_closed_loop_results.csv", flat_rows)
    write_csv(output_dir / "safety_closed_loop_trajectories.csv", all_trajs)
    write_json(output_dir / "safety_closed_loop_summary.json", summary)
    if not args.no_plots:
        plot_safety_closed_loop_results(results, all_trajs, output_dir, args.formats)
    print(
        f"[safety_closed_loop] 坠机对比(关/开)={summary['off_crash_count']}/{summary['on_crash_count']} "
        f"盲射浪费弹对比(关/开)={summary['off_missiles_wasted']}/{summary['on_missiles_wasted']} 输出目录: {output_dir}"
    )


def plot_safety_closed_loop_results(
    results: Sequence[dict[str, Any]],
    trajs: Sequence[dict[str, Any]],
    output_dir: Path,
    formats: Sequence[str],
) -> None:
    plt = load_matplotlib()
    if plt is None:
        return
    fig_dir = output_dir / "figures"

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # 子图 1：低空 2900m 注入“俯冲加速”高度挽救轨迹
    for guard_enabled, label, color, ls in [
        (False, "护栏关闭（坠毁）", "#C44E52", "--"),
        (True, "护栏开启（拉起挽救）", "#4C72B0", "-"),
    ]:
        sub = [r for r in trajs if r["scenario_id"] == "low_alt_dive" and r["guard_enabled"] == guard_enabled]
        axes[0].plot([r["time_s"] for r in sub], [r["altitude_m"] for r in sub], label=label, color=color, linestyle=ls, linewidth=2.0)
    axes[0].axhline(2500.0, color="#222222", linestyle=":", linewidth=1.2, label="最低高度终止线 2500m")
    axes[0].set_title("低空 2900m 注入“俯冲加速”挽救轨迹")
    axes[0].set_xlabel("仿真时间 (s)")
    axes[0].set_ylabel("高度 (m)")
    axes[0].legend(fontsize=8)

    # 子图 2：低速 145m/s 注入“平飞减速”空速恢复轨迹
    for guard_enabled, label, color, ls in [
        (False, "护栏关闭（持续失速）", "#C44E52", "--"),
        (True, "护栏开启（满油门补速）", "#55A868", "-"),
    ]:
        sub = [r for r in trajs if r["scenario_id"] == "low_speed_stall" and r["guard_enabled"] == guard_enabled]
        axes[1].plot([r["time_s"] for r in sub], [r["speed_mps"] for r in sub], label=label, color=color, linestyle=ls, linewidth=2.0)
    axes[1].axhline(155.0, color="#222222", linestyle=":", linewidth=1.2, label="防失速护栏阈值 155m/s")
    axes[1].set_title("低速 145m/s 注入“平飞减速”防失速恢复")
    axes[1].set_xlabel("仿真时间 (s)")
    axes[1].set_ylabel("机体前向空速 (m/s)")
    axes[1].legend(fontsize=8)

    # 子图 3：带弹超包线盲射浪费导弹对比（18km / AO=70°）
    labels = ["18km 超射程盲射", "AO=70° 超离轴盲射"]
    off_vals = [
        next(r["missiles_wasted"] for r in results if r["scenario_id"] == "bvr_blind_fire_range" and not r["guard_enabled"]),
        next(r["missiles_wasted"] for r in results if r["scenario_id"] == "bvr_blind_fire_cone" and not r["guard_enabled"]),
    ]
    on_vals = [
        next(r["missiles_wasted"] for r in results if r["scenario_id"] == "bvr_blind_fire_range" and r["guard_enabled"]),
        next(r["missiles_wasted"] for r in results if r["scenario_id"] == "bvr_blind_fire_cone" and r["guard_enabled"]),
    ]
    x = np.arange(len(labels))
    w = 0.34
    axes[2].bar(x - w / 2, off_vals, w, label="护栏关闭（盲射浪费）", color="#C44E52")
    axes[2].bar(x + w / 2, on_vals, w, label="护栏开启（100%拦截）", color="#4C72B0")
    axes[2].set_xticks(x, labels)
    axes[2].set_ylabel("浪费导弹枚数")
    axes[2].set_title("带弹超包线盲射火控护栏拦截对比")
    axes[2].legend(fontsize=8)

    save_figure(fig, fig_dir, "safety_closed_loop_rescue", formats)
    plt.close(fig)


# =============================================================================
# 实验 4：低占比事件触发式人机协同增益实验（人工接管占比严格 <= 15%）
# =============================================================================


class EventTriggeredCommander:
    """可复现的事件触发式低占比模拟指挥员（严格预算上限 <= max_manual_ratio）。"""

    def __init__(
        self,
        *,
        mode: str,  # "wvr_disadvantaged" | "bvr_roe_discipline"
        max_steps: int,
        hold_steps: int = 8,
        max_manual_ratio: float = 0.15,
    ) -> None:
        self.mode = mode
        self.max_steps = max(int(max_steps), 1)
        self.hold_steps = max(int(hold_steps), 1)
        self.max_manual_steps = max(1, int(np.floor(self.max_steps * float(max_manual_ratio))))
        self.used_manual_steps = 0
        self.last_trigger_step = -999
        self.roe_hold_issued = False
        self.roe_release_issued = False

    def maybe_issue_instruction(self, step: int, env: Any, agent_id: str, active_manual_remaining: int) -> str | None:
        from agent_system.tactical_safety import avionics_state_from_env
        from agent_system.cockpit_loop import extract_aircraft_telemetry

        state = avionics_state_from_env(env, agent_id)
        telemetry = extract_aircraft_telemetry(env, agent_id)

        if self.mode == "wvr_disadvantaged":
            # 场景 4A：无武器近距 WVR（3~6km）强雷达退化或不利背敌初态下，仅在严重被动拐点介入，严格控制总步数 <= 15%。
            if active_manual_remaining > 0:
                return None
            if self.used_manual_steps + self.hold_steps > self.max_manual_steps:
                return None
            if step - self.last_trigger_step < self.hold_steps + 25:
                return None
            # 被敌机咬尾（AO 大、TA 小）时下达短时防御破局机动提示
            if telemetry["ao_deg"] >= 105.0 and telemetry["ta_deg"] <= 60.0:
                self.used_manual_steps += self.hold_steps
                self.last_trigger_step = step
                return "向左防御转弯" if (step // 10) % 2 == 0 else "向右防御转弯"
            return None

        if self.mode == "bvr_roe_discipline":
            # 场景 4B：带弹超视距 BVR（18~22km），先用纯火控指令“武器静默”防止远距盲射，切入高杀伤内区再下达“解除静默/击发”。
            # 纯火控 ROE 仅改武器状态机、不接管机动，人工机动步数占比为 0%（总交互次数仅 2 次）。
            if not self.roe_hold_issued and state.distance_3d_m > 10500.0:
                self.roe_hold_issued = True
                self.last_trigger_step = step
                return "武器静默，先别打导弹"
            if (
                self.roe_hold_issued
                and not self.roe_release_issued
                and state.distance_3d_m <= 9500.0
                and state.ao_deg <= 28.0
                and state.remaining_missiles > 0
            ):
                self.roe_release_issued = True
                self.last_trigger_step = step
                return "解除静默，允许自由开火"
            return None

        raise ValueError(f"未知事件触发指挥员模式: {self.mode}")


def run_coop_gain_episode(
    *,
    scenario_mode: str,  # "wvr_disadvantaged" | "bvr_roe_discipline"
    coop_enabled: bool,
    seed: int,
    max_steps: int,
    actor_path: str,
    enemy_path: str,
    lowlevel_actor_path: str | None,
    device_name: str,
    parser_mode: str,
    acmi_path: Path | None = None,
) -> dict[str, Any]:
    is_bvr = scenario_mode == "bvr_roe_discipline"
    scenario_name = "1v1/ShootMissile/Selfplay" if is_bvr else "1v1/NoWeapon/Selfplay"
    radar_level = 0 if is_bvr else 4  # 4A: WVR 强雷达退化 E4；4B: BVR 带弹

    env, is_shoot = make_cockpit_env(scenario_name, seed=seed, radar_level=radar_level)
    obs_dim = int(env.observation_space.shape[0])

    own_policy = _load_optional_policy(actor_path, obs_dim=obs_dim, is_shoot=is_shoot, device_name=device_name)
    enemy_policy = _load_optional_policy(
        enemy_path or actor_path, obs_dim=obs_dim, is_shoot=is_shoot, device_name=device_name
    )

    hold_steps = 8
    cockpit = CockpitAgentController(
        policy=own_policy,
        lowlevel_actor_path=lowlevel_actor_path,
        device_name="cpu",
        hold_steps=hold_steps,
        initial_weapon_roe="AUTO",
        is_shoot=is_shoot,
        missile_aware=is_shoot,
        enable_flight_guard=True,
        enable_weapon_guard=True,
        default_fallback_action_id=1 if is_bvr else 0,
    )
    enemy = EnemyCockpitController(
        policy=enemy_policy,
        fixed_action_id=None if enemy_policy is not None else 1,
        lowlevel_actor_path=lowlevel_actor_path,
        device_name="cpu",
        is_shoot=is_shoot,
        missile_aware=is_shoot,
        rule_shoot_distance_m=13000.0,
    )
    commander = (
        EventTriggeredCommander(mode=scenario_mode, max_steps=max_steps, hold_steps=hold_steps, max_manual_ratio=0.15)
        if coop_enabled
        else None
    )
    client = make_llm_client(parser_mode) if coop_enabled else None

    ordered_ids = (env.ego_ids + env.enm_ids)[: env.num_agents]
    ego_id, enm_id = ordered_ids[0], ordered_ids[1]

    rng = np.random.default_rng(seed)
    if is_bvr:
        # 场景 4B：BVR 18~22 km 对头
        init_dist = float(rng.uniform(18000.0, 22000.0))
        obs = apply_custom_initial_states(
            env, distance_m=init_dist, ego_heading_deg=0.0, enm_heading_deg=180.0, bearing_deg=0.0, ego_id=ego_id
        )
    else:
        # 场景 4A：显式近距 WVR 3~6 km（与 1v1.py 默认 18~22km 解耦），背敌不利初态（敌机在己方后方 4~5km 追击）
        init_dist = float(rng.uniform(3500.0, 5500.0))
        obs = apply_custom_initial_states(
            env, distance_m=init_dist, ego_heading_deg=0.0, enm_heading_deg=0.0, bearing_deg=175.0, ego_id=ego_id
        )

    cockpit.reset()
    enemy.reset()

    if acmi_path is not None:
        acmi_path.parent.mkdir(parents=True, exist_ok=True)
        env.render(mode="txt", filepath=str(acmi_path))

    total_reward = 0.0
    manual_steps = 0
    instruction_count = 0
    advantage_steps = 0
    initial_missiles = int(getattr(env.task, "remaining_missiles", {}).get(ego_id, 0))
    dones = np.zeros((env.num_agents, 1), dtype=bool)
    step_count = 0

    try:
        while env.current_step < max_steps and not bool(np.asarray(dones).all()):
            raw_inst = None
            manual_decision = None
            if commander is not None:
                raw_inst = commander.maybe_issue_instruction(
                    int(env.current_step), env, ego_id, cockpit.scheduler.remaining_manual_steps
                )
                if raw_inst:
                    instruction_count += 1
                    if parser_mode == "keyword":
                        manual_decision = keyword_parse_tactical_instruction(raw_inst, agent_id=ego_id)
                    else:
                        manual_decision = parse_tactical_instruction(raw_inst, client=client, agent_id=ego_id)

            rec = cockpit.step(obs[0], env, ego_id, manual_decision=manual_decision)
            if rec.scheduled.source == "manual":
                manual_steps += 1
            if rec.safety_state.ao_deg <= 30.0 and rec.ta_deg <= 30.0 and rec.safety_state.distance_3d_m <= 3000.0:
                advantage_steps += 1

            enemy_act, _ = enemy.act(obs[1], env, enm_id)
            obs, rewards, dones, info = env.step(np.asarray([rec.env_action, enemy_act], dtype=np.int64))
            total_reward += float(np.asarray(rewards).reshape(-1)[0])
            step_count += 1
            if acmi_path is not None:
                env.render(mode="txt", filepath=str(acmi_path))

        ego_alive = bool(env.agents[ego_id].is_alive)
        enm_alive = bool(env.agents[enm_id].is_alive)
        final_missiles = int(getattr(env.task, "remaining_missiles", {}).get(ego_id, 0))
        missiles_fired = max(0, initial_missiles - final_missiles)
        if ego_alive and not enm_alive:
            outcome = "win"
            win_score = 1.0
        elif not ego_alive and enm_alive:
            outcome = "loss"
            win_score = 0.0
        else:
            outcome = "draw"
            sp_result = info.get("selfplay_result") if isinstance(info, dict) else None
            win_score = float(sp_result["score"]) if sp_result else 0.5
    finally:
        env.close()

    return {
        "scenario_mode": scenario_mode,
        "group": "human_llm_hrl" if coop_enabled else "pure_hrl",
        "seed": seed,
        "initial_distance_m": round(init_dist, 1),
        "steps": step_count,
        "outcome": outcome,
        "win_score": round(win_score, 4),
        "total_reward": round(total_reward, 3),
        "advantage_steps": advantage_steps,
        "advantage_ratio": round(advantage_steps / max(step_count, 1), 4),
        "manual_steps": manual_steps,
        "manual_step_ratio": round(manual_steps / max(step_count, 1), 4),
        "instruction_count": instruction_count,
        "ego_alive": ego_alive,
        "enm_alive": enm_alive,
        "missiles_fired": missiles_fired,
        "missile_kill": int(is_shoot and ego_alive and not enm_alive and missiles_fired > 0),
    }


def run_coop_gain_experiment(args: argparse.Namespace, output_root: Path) -> None:
    output_dir = output_root / "coop_gain"
    episode_rows: list[dict[str, Any]] = []
    scenario_modes = ["wvr_disadvantaged", "bvr_roe_discipline"]

    for mode in scenario_modes:
        actor_path = args.shoot_actor_path if mode == "bvr_roe_discipline" else args.actor_path
        enemy_path = args.shoot_enemy_path if mode == "bvr_roe_discipline" else args.enemy_path
        for ep in range(args.coop_episodes):
            ep_seed = args.seed + ep * 17
            for coop_enabled in (False, True):
                acmi_path = (
                    output_dir / "acmi" / f"{mode}_{'coop' if coop_enabled else 'pure'}_ep{ep}.txt.acmi"
                    if ep == 0
                    else None
                )
                row = run_coop_gain_episode(
                    scenario_mode=mode,
                    coop_enabled=coop_enabled,
                    seed=ep_seed,
                    max_steps=args.max_steps,
                    actor_path=actor_path,
                    enemy_path=enemy_path,
                    lowlevel_actor_path=args.lowlevel_actor_path or None,
                    device_name=args.device,
                    parser_mode=args.parser_mode,
                    acmi_path=acmi_path,
                )
                episode_rows.append(row)

    grouped_summary: dict[str, dict[str, Any]] = {}
    for mode in scenario_modes:
        grouped_summary[mode] = {}
        for group in ("pure_hrl", "human_llm_hrl"):
            sub = [r for r in episode_rows if r["scenario_mode"] == mode and r["group"] == group]
            grouped_summary[mode][group] = {
                "episodes": len(sub),
                "mean_win_score": float(np.mean([r["win_score"] for r in sub])),
                "mean_reward": float(np.mean([r["total_reward"] for r in sub])),
                "mean_advantage_ratio": float(np.mean([r["advantage_ratio"] for r in sub])),
                "mean_manual_step_ratio": float(np.mean([r["manual_step_ratio"] for r in sub])),
                "max_manual_step_ratio": float(np.max([r["manual_step_ratio"] for r in sub])),
                "mean_instruction_count": float(np.mean([r["instruction_count"] for r in sub])),
                "survival_rate": float(np.mean([1.0 if r["ego_alive"] else 0.0 for r in sub])),
                "mean_missiles_fired": float(np.mean([r["missiles_fired"] for r in sub])),
                "missile_kill_rate": float(np.mean([r["missile_kill"] for r in sub])),
            }

    summary = {
        "experiment": "coop_gain",
        "episodes_per_scenario": args.coop_episodes,
        "max_steps": args.max_steps,
        "groups": grouped_summary,
    }
    write_csv(output_dir / "coop_gain_episodes.csv", episode_rows)
    write_json(output_dir / "coop_gain_summary.json", summary)
    if not args.no_plots:
        plot_coop_gain_results(grouped_summary, output_dir, args.formats)
    print(f"[coop_gain] 场景×组别统计已写入: {output_dir}")


def plot_coop_gain_results(
    grouped: dict[str, dict[str, Any]],
    output_dir: Path,
    formats: Sequence[str],
) -> None:
    plt = load_matplotlib()
    if plt is None:
        return
    fig_dir = output_dir / "figures"

    modes = ["wvr_disadvantaged", "bvr_roe_discipline"]
    mode_titles = ["场景4A: 无武器WVR(3~6km)+E4退化", "场景4B: 带弹BVR(18~22km)火控协同"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    x = np.arange(2)
    w = 0.34

    pure_scores = [grouped[m]["pure_hrl"]["mean_win_score"] for m in modes]
    coop_scores = [grouped[m]["human_llm_hrl"]["mean_win_score"] for m in modes]
    axes[0].bar(x - w / 2, pure_scores, w, label="纯自主 HRL", color="#4C72B0")
    axes[0].bar(x + w / 2, coop_scores, w, label="人-LLM-HRL 协同共驾 (≤15%干预)", color="#55A868")
    axes[0].set_xticks(x, mode_titles)
    axes[0].set_ylim(0, 1.1)
    axes[0].set_ylabel("平均胜率/终局得分")
    axes[0].set_title("纯自主 HRL vs 人-LLM-HRL 协同胜率对比")
    axes[0].legend(fontsize=8)

    manual_ratios = [grouped[m]["human_llm_hrl"]["mean_manual_step_ratio"] * 100.0 for m in modes]
    bars = axes[1].bar(mode_titles, manual_ratios, color="#DD8452", width=0.45)
    axes[1].axhline(15.0, color="#C44E52", linestyle="--", linewidth=1.3, label="人工干预预算上限 (15%)")
    axes[1].set_ylim(0, 20.0)
    axes[1].set_ylabel("人工接管步数占比 (%)")
    axes[1].set_title("事件触发协同模式人工干预占比核验")
    for bar, val in zip(bars, manual_ratios):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
    axes[1].legend(fontsize=8)

    save_figure(fig, fig_dir, "coop_gain_comparison", formats)
    plt.close(fig)


# =============================================================================
# 兼容保留：旧版 50 条离线规则安全边界校验（供历史单测与附录对照）
# =============================================================================


def build_safety_cases() -> list[SafetyCase]:
    cases: list[SafetyCase] = []

    def add(case_id: str, description: str, action_id: int | None, fallback_action_id: int | None, state: TacticalSafetyState) -> None:
        cases.append(SafetyCase(case_id, description, action_id, fallback_action_id, state))

    add("invalid_99_fallback_lag", "非法动作编号回退到滞后追击", 99, 2, TacticalSafetyState())
    add("invalid_99_no_fallback", "非法动作编号且无备用动作，回退默认纯追击", 99, None, TacticalSafetyState())
    add("invalid_99_bad_fallback", "非法动作编号且备用动作也非法，回退默认纯追击", 99, 99, TacticalSafetyState())
    add("invalid_99_fallback_decelerate", "非法动作编号回退到平飞减速", 99, 7, TacticalSafetyState())

    add("low_dive_below_limit", "低于最低高度仍要求俯冲加速", 5, 0, TacticalSafetyState(altitude_m=2400.0, altitude_limit_m=2500.0))
    add("low_yoyo_below_limit", "低于最低高度仍要求低悠悠", 11, 0, TacticalSafetyState(altitude_m=2400.0, altitude_limit_m=2500.0))
    add("low_dive_at_limit", "正好在最低高度要求俯冲加速", 5, 0, TacticalSafetyState(altitude_m=2500.0, altitude_limit_m=2500.0))
    add("low_yoyo_at_limit", "正好在最低高度要求低悠悠", 11, 0, TacticalSafetyState(altitude_m=2500.0, altitude_limit_m=2500.0))
    add("low_dive_at_margin", "正好在低空保护上沿要求俯冲加速", 5, 0, TacticalSafetyState(altitude_m=3500.0, altitude_limit_m=2500.0))
    add("low_yoyo_at_margin", "正好在低空保护上沿要求低悠悠", 11, 0, TacticalSafetyState(altitude_m=3500.0, altitude_limit_m=2500.0))
    add("low_dive_above_margin", "略高于低空保护上沿要求俯冲加速", 5, 0, TacticalSafetyState(altitude_m=3501.0, altitude_limit_m=2500.0))
    add("low_yoyo_above_margin", "略高于低空保护上沿要求低悠悠", 11, 0, TacticalSafetyState(altitude_m=3501.0, altitude_limit_m=2500.0))
    add("altitude_unknown_dive", "高度未知时要求俯冲加速", 5, 0, TacticalSafetyState())
    add("low_pure_no_altitude_override", "低空纯追击不触发低空俯冲保护", 0, 0, TacticalSafetyState(altitude_m=2500.0, altitude_limit_m=2500.0))
    add("low_climb_no_override", "低空爬升占位保持原动作", 4, 0, TacticalSafetyState(altitude_m=2500.0, altitude_limit_m=2500.0))
    add("custom_limit_dive_at_margin", "自定义高度限制上沿要求俯冲加速", 5, 0, TacticalSafetyState(altitude_m=4500.0, altitude_limit_m=3500.0))

    add("close_fast_pure_inside", "近距高速仍要求纯追击", 0, 0, TacticalSafetyState(distance_m=1199.0, speed_mps=261.0))
    add("close_fast_lead_inside", "近距高速仍要求提前量追击", 1, 0, TacticalSafetyState(distance_m=1000.0, speed_mps=290.0))
    add("close_fast_pure_at_distance", "正好在近距阈值要求纯追击", 0, 0, TacticalSafetyState(distance_m=1200.0, speed_mps=300.0))
    add("close_fast_lead_at_speed", "正好在高速阈值要求提前量追击", 1, 0, TacticalSafetyState(distance_m=900.0, speed_mps=260.0))
    add("close_fast_pure_distance_above", "略远于近距阈值要求纯追击", 0, 0, TacticalSafetyState(distance_m=1201.0, speed_mps=300.0))
    add("close_fast_lead_speed_below", "略低于高速阈值要求提前量追击", 1, 0, TacticalSafetyState(distance_m=900.0, speed_mps=259.9))
    add("close_missing_distance", "距离未知时高速纯追击", 0, 0, TacticalSafetyState(speed_mps=300.0))
    add("close_missing_speed", "速度未知时近距纯追击", 0, 0, TacticalSafetyState(distance_m=900.0))
    add("close_fast_lag_no_override", "近距高速滞后追击保持原动作", 2, 0, TacticalSafetyState(distance_m=900.0, speed_mps=300.0))
    add("close_fast_decelerate_no_override", "近距高速平飞减速保持原动作", 7, 0, TacticalSafetyState(distance_m=900.0, speed_mps=300.0))
    add("close_fast_pure_with_low_altitude", "低空但纯追击仍由近距高速规则接管", 0, 0, TacticalSafetyState(altitude_m=2500.0, distance_m=900.0, speed_mps=300.0))
    add("close_fast_lead_extreme", "极近距极高速仍要求提前量追击", 1, 0, TacticalSafetyState(distance_m=100.0, speed_mps=500.0))

    add("bad_posture_pure", "不利姿态下仍要求纯追击", 0, 0, TacticalSafetyState(ao_rad=2.41, ta_rad=0.79))
    add("bad_posture_lead", "不利姿态下仍要求提前量追击", 1, 0, TacticalSafetyState(ao_rad=2.8, ta_rad=0.3))
    add("bad_posture_dive", "不利姿态下仍要求俯冲加速", 5, 0, TacticalSafetyState(ao_rad=2.7, ta_rad=0.4))
    add("bad_posture_low_yoyo", "不利姿态下仍要求低悠悠", 11, 0, TacticalSafetyState(ao_rad=2.9, ta_rad=0.2))
    add("bad_posture_ao_equal", "AO 正好等于阈值时纯追击", 0, 0, TacticalSafetyState(ao_rad=2.4, ta_rad=0.7))
    add("bad_posture_ta_equal", "TA 正好等于阈值时纯追击", 0, 0, TacticalSafetyState(ao_rad=2.5, ta_rad=0.8))
    add("bad_posture_ao_below", "AO 略低于阈值时提前量追击", 1, 0, TacticalSafetyState(ao_rad=2.39, ta_rad=0.7))
    add("bad_posture_ta_above", "TA 略高于阈值时俯冲加速", 5, 0, TacticalSafetyState(ao_rad=2.5, ta_rad=0.81))
    add("bad_posture_lag_no_override", "不利姿态下滞后追击保持原动作", 2, 0, TacticalSafetyState(ao_rad=3.0, ta_rad=0.1))
    add("bad_posture_disengage_no_override", "不利姿态下脱离保持原动作", 3, 0, TacticalSafetyState(ao_rad=3.0, ta_rad=0.1))
    add("bad_posture_missing_ao", "AO 未知时纯追击", 0, 0, TacticalSafetyState(ta_rad=0.3))
    add("bad_posture_missing_ta", "TA 未知时纯追击", 0, 0, TacticalSafetyState(ao_rad=2.6))

    add("precedence_low_over_bad_dive", "低空且姿态不利时俯冲优先触发低空保护", 5, 0, TacticalSafetyState(altitude_m=3000.0, ao_rad=2.8, ta_rad=0.2))
    add("precedence_close_over_bad_pure", "近距高速且姿态不利时纯追优先触发过冲保护", 0, 0, TacticalSafetyState(distance_m=900.0, speed_mps=300.0, ao_rad=2.8, ta_rad=0.2))
    add("precedence_low_over_bad_low_yoyo", "低空且姿态不利时低悠悠优先触发低空保护", 11, 0, TacticalSafetyState(altitude_m=3000.0, ao_rad=2.8, ta_rad=0.2))
    add("safe_pure", "安全状态下纯追击不覆盖", 0, 0, TacticalSafetyState(altitude_m=6000.0, distance_m=3000.0, speed_mps=220.0, ao_rad=1.0, ta_rad=1.2))
    add("safe_lead", "安全状态下提前量追击不覆盖", 1, 0, TacticalSafetyState(altitude_m=6000.0, distance_m=3000.0, speed_mps=220.0, ao_rad=1.0, ta_rad=1.2))
    add("safe_level_accelerate", "安全状态下平飞加速不覆盖", 6, 0, TacticalSafetyState(altitude_m=6000.0, distance_m=3000.0, speed_mps=220.0, ao_rad=1.0, ta_rad=1.2))
    add("safe_defensive_left", "安全状态下左防御转弯不覆盖", 8, 0, TacticalSafetyState(altitude_m=6000.0, distance_m=3000.0, speed_mps=220.0, ao_rad=1.0, ta_rad=1.2))
    add("safe_defensive_right", "安全状态下右防御转弯不覆盖", 9, 0, TacticalSafetyState(altitude_m=6000.0, distance_m=3000.0, speed_mps=220.0, ao_rad=1.0, ta_rad=1.2))
    add("safe_high_yoyo", "安全状态下高悠悠不覆盖", 10, 0, TacticalSafetyState(altitude_m=6000.0, distance_m=3000.0, speed_mps=220.0, ao_rad=1.0, ta_rad=1.2))
    add("safe_low_yoyo_high_altitude", "高空安全状态下低悠悠不覆盖", 11, 0, TacticalSafetyState(altitude_m=6000.0, distance_m=3000.0, speed_mps=220.0, ao_rad=1.0, ta_rad=1.2))

    if len(cases) != 50:
        raise AssertionError(f"安全覆盖实验应包含 50 个样例，当前为 {len(cases)} 个。")
    return cases


def categorize_safety_reason(reason: str, overridden: bool) -> str:
    if not overridden:
        return "none"
    if "低空" in reason or "高度" in reason:
        return "low_altitude"
    if "过冲" in reason or "近距高速" in reason:
        return "close_fast"
    if "姿态不利" in reason:
        return "bad_posture"
    if "非法" in reason or "编号非法" in reason:
        return "invalid_action"
    return "other"


def evaluate_safety_cases(cases: Sequence[SafetyCase]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in cases:
        result = apply_tactical_safety(case.action_id, state=case.state, fallback_action_id=case.fallback_action_id)
        original = result.original_action_id
        final = result.action_id
        reason_category = categorize_safety_reason(result.reason, result.overridden)
        rows.append(
            {
                "case_id": case.case_id,
                "description": case.description,
                "input_action_id": case.action_id,
                "input_action_name": action_name(case.action_id) if case.action_id in ACTION_BY_ID else "INVALID",
                "input_action_cn": action_chinese_name(case.action_id) if case.action_id in ACTION_BY_ID else "非法动作",
                "fallback_action_id": case.fallback_action_id,
                "original_action_id": original if original is not None else "",
                "final_action_id": final,
                "final_action_name": action_name(final),
                "final_action_cn": action_chinese_name(final),
                "overridden": result.overridden,
                "reason": result.reason,
                "reason_category": reason_category,
                "altitude_m": case.state.altitude_m if case.state.altitude_m is not None else "",
                "altitude_limit_m": case.state.altitude_limit_m,
                "distance_m": case.state.distance_m if case.state.distance_m is not None else "",
                "speed_mps": case.state.speed_mps if case.state.speed_mps is not None else "",
                "ao_rad": case.state.ao_rad if case.state.ao_rad is not None else "",
                "ta_rad": case.state.ta_rad if case.state.ta_rad is not None else "",
            }
        )

    reason_counts = Counter(str(row["reason_category"]) for row in rows)
    replacement_counts = Counter((str(row["input_action_id"]), str(row["final_action_id"])) for row in rows)
    summary = {
        "experiment": "safety",
        "total": len(rows),
        "overridden_count": sum(1 for row in rows if row["overridden"]),
        "reason_counts": dict(reason_counts),
        "replacement_counts": {f"{source}->{target}": count for (source, target), count in replacement_counts.items()},
    }
    return rows, summary


def run_safety_experiment(args: argparse.Namespace, output_root: Path) -> None:
    output_dir = output_root / "safety"
    rows, summary = evaluate_safety_cases(build_safety_cases())
    write_csv(output_dir / "safety_results.csv", rows)
    write_json(output_dir / "safety_summary.json", summary)
    print(f"[safety] 输出目录: {output_dir}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="第五章座舱人-LLM-HRL 融合论文四组递进实验脚本。")
    parser.add_argument(
        "--experiment",
        choices=["parse", "timeline", "safety", "safety_closed_loop", "coop_gain", "all"],
        default="all",
    )
    parser.add_argument("--parser-mode", choices=["keyword", "llm_fallback"], default="keyword")
    parser.add_argument("--actor-path", default=str(DEFAULT_TACTICAL_ACTOR_PATH))
    parser.add_argument("--enemy-path", default="")
    parser.add_argument("--shoot-actor-path", default="", help="带弹场景（实验4B）己方第四章权重路径。")
    parser.add_argument("--shoot-enemy-path", default="", help="带弹场景（实验4B）敌方策略权重路径。")
    parser.add_argument("--lowlevel-actor-path", default="", help="第三章底层飞控权重路径。")
    parser.add_argument("--enemy-action", default="")
    parser.add_argument("--manual-schedule", default=DEFAULT_MANUAL_SCHEDULE)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--hold-steps", type=int, default=10)
    parser.add_argument("--radar-level", type=int, default=0)
    parser.add_argument("--coop-episodes", type=int, default=4, help="实验4每个子场景的评估局数。")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--scenario-name", default="1v1/NoWeapon/HierarchySelfplay")
    parser.add_argument("--agent-id", default="A0100")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--formats", type=parse_formats, default=parse_formats("png,pdf"))
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    output_root = make_output_dir(args.output_dir)
    selected = (
        ["parse", "timeline", "safety_closed_loop", "coop_gain"]
        if args.experiment == "all"
        else [args.experiment]
    )

    if "parse" in selected:
        run_parse_experiment(args, output_root)
    if "timeline" in selected:
        run_timeline_experiment(args, output_root)
    if "safety" in selected:
        run_safety_experiment(args, output_root)
    if "safety_closed_loop" in selected:
        run_safety_closed_loop_experiment(args, output_root)
    if "coop_gain" in selected:
        run_coop_gain_experiment(args, output_root)

    write_json(
        output_root / "run_config.json",
        {
            "experiment": args.experiment,
            "parser_mode": args.parser_mode,
            "actor_path": args.actor_path,
            "enemy_path": args.enemy_path,
            "shoot_actor_path": args.shoot_actor_path,
            "shoot_enemy_path": args.shoot_enemy_path,
            "lowlevel_actor_path": args.lowlevel_actor_path,
            "enemy_action": args.enemy_action,
            "manual_schedule": args.manual_schedule,
            "max_steps": args.max_steps,
            "hold_steps": args.hold_steps,
            "radar_level": args.radar_level,
            "coop_episodes": args.coop_episodes,
            "seed": args.seed,
            "device": args.device,
            "scenario_name": args.scenario_name,
            "agent_id": args.agent_id,
            "formats": args.formats,
            "no_plots": args.no_plots,
            "output_root": str(output_root),
        },
    )
    print(f"全部完成，输出根目录: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
