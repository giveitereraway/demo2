#!/usr/bin/env python
"""
第五章第一组实验：规则–LLM 协同飞行指令解析与防错对比评测脚本。

三组同源严格消融对照（共享同一 PROMPT 与单次 LLM 原始返回）：
1. local_rule  ：规则解析（parse_command(text, client=None) + check_targets）；
2. bare_llm    ：LLM解析（保留基础 JSON 提取与模糊词刻度/默认跟随补全，关闭范围/Schema 校验、
                 遗漏与一致性核验、缺失领机预检及故障降级）；
3. astra_full  ：规则–LLM 协同解析（规则解析优先 + 硬约束直拦 + 语法未覆盖转交 LLM 与强校验/预检）。

评测集共 208 条真实样本：
- 规范合法句 80 条（8 类能力 × 10 条，静态自检要求 local_rule 100% 通过）；
- 自然语言改写 80 条（同 8 类能力 × 10 条，检验 LLM 相对规则的语义泛化增益）；
- 异常越界拒识 48 条（5 类防错：缺失领机 10 + 物理越界 10 + 同轴/单位错配 10 + 超语法/超能力 9 + 闲聊/运维 9）。
另从 8 类自然语言中每类精选 3 条高难度样本（共 24 条）补跑第 2、3 次重复，评估重复一致性与参考延迟。

常用命令：
    python experiments/chapter5_instruction_eval.py --dry-run
    python experiments/chapter5_instruction_eval.py --workers 3
    python experiments/chapter5_instruction_eval.py --reanalyze
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import re
import sys
import threading
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.flight_plan import (
    AXES,
    LEVELS,
    PROMPT,
    _canonical,
    _extract_json,
    check_targets,
    parse_command,
    validate_command,
)
from agent_system.llm import LLMMessage, SiliconFlowClient
from agent_system.settings import AgentSettings


DEFAULT_OUTPUT_DIR = REPO_ROOT / "experiments" / "results" / "chapter_5" / "instruction_eval"
PROMPT_HASH = hashlib.sha1(PROMPT.encode("utf-8")).hexdigest()[:10]
AVAILABLE_AIRCRAFT = frozenset({"A"})
FIGURE_DPI = 300

# 与第三章统一学术配色规范对齐
COLOR_ASTRA = "#C44E52"  # 学术砖红（主方案）
COLOR_BARE = "#E69F00"   # 暖橙黄（裸 LLM）
COLOR_LOCAL = "#4C72B0"  # 学术深蓝（纯本地规则）
COLOR_GREEN = "#55A868"  # 学术松绿（辅助高亮）

POS_CATEGORIES: tuple[tuple[str, str, str], ...] = (
    ("C1_axes_hold", "精确三轴与定时保持", "三轴/保持"),
    ("C2_vague_levels", "模糊相对语义", "模糊语义"),
    ("C3_relative_chain", "参数化相对机动与多步链", "相对/多步"),
    ("C4_bool_conditions", "单条件与复合布尔条件", "布尔条件"),
    ("C5_relative_diff", "两机相对差值条件", "相对差值"),
    ("C6_branch_until", "条件分支与过程终止", "分支/终止"),
    ("C7_queue_edit", "队列增量编辑", "队列编辑"),
    ("C8_status_query", "实时状态查询", "状态查询"),
)

NEG_CATEGORIES: tuple[tuple[str, str, str], ...] = (
    ("N1_missing_target", "缺失领机预检", "缺失领机"),
    ("N2_out_of_limits", "物理范围越界", "物理越界"),
    ("N3_conflict_unit", "同轴冲突与单位错配", "冲突/错配"),
    ("N4_out_of_grammar", "超语法与超能力边界", "超语法/能力"),
    ("N5_irrelevant_ops", "闲聊与非飞行请求", "闲聊/运维"),
)

POS_CAT_LABEL = {k: v for k, v, _ in POS_CATEGORIES}
POS_CAT_SHORT = {k: s for k, _, s in POS_CATEGORIES}
NEG_CAT_LABEL = {k: v for k, v, _ in NEG_CATEGORIES}
NEG_CAT_SHORT = {k: s for k, _, s in NEG_CATEGORIES}
ALL_CAT_LABEL = {**POS_CAT_LABEL, **NEG_CAT_LABEL}


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    tier: str       # "standard" | "colloquial" | "negative"
    category: str
    instruction: str
    expected: dict[str, Any] | None
    alt_expected: tuple[dict[str, Any], ...] = ()
    repeat_stability: bool = False
    note: str = ""

    @property
    def is_positive(self) -> bool:
        return self.expected is not None

    @property
    def text_hash(self) -> str:
        return hashlib.sha1(self.instruction.encode("utf-8")).hexdigest()[:10]


def _rep(steps: list[dict[str, Any]]) -> dict[str, Any]:
    return {"op": "replace", "steps": steps}


def _app(steps: list[dict[str, Any]]) -> dict[str, Any]:
    return {"op": "append", "steps": steps}


def _mod(patch: dict[str, Any]) -> dict[str, Any]:
    return {"op": "modify", "patch": patch}


def _qry(topic: str, target: str | None = None) -> dict[str, Any]:
    cmd: dict[str, Any] = {"op": "query", "topic": topic}
    if target is not None:
        cmd["target"] = target
    return cmd


def _atom(subject: str, field_name: str, op: str, value: float, compare_to: str | None = None) -> dict[str, Any]:
    cond: dict[str, Any] = {"subject": subject, "field": field_name, "op": op, "value": float(value)}
    if compare_to is not None:
        cond["compare_to"] = compare_to
    return cond


def build_dataset() -> list[EvalCase]:
    """构建 208 条三层分层评测集：80 规范 + 80 自然语言 + 48 异常越界。"""
    cases: list[EvalCase] = []

    def add_pos(
        case_id: str,
        tier: str,
        category: str,
        instruction: str,
        expected: dict[str, Any],
        *,
        alt: Sequence[dict[str, Any]] = (),
        repeat: bool = False,
        note: str = "",
    ) -> None:
        cases.append(
            EvalCase(
                case_id=case_id,
                tier=tier,
                category=category,
                instruction=instruction,
                expected=expected,
                alt_expected=tuple(alt),
                repeat_stability=repeat,
                note=note,
            )
        )

    def add_neg(case_id: str, category: str, instruction: str, note: str) -> None:
        cases.append(
            EvalCase(
                case_id=case_id,
                tier="negative",
                category=category,
                instruction=instruction,
                expected=None,
                note=note,
            )
        )

    # =========================================================================
    # 一、规范合法句（80 条：8 类 × 10 条）
    # =========================================================================

    # C1：精确三轴、方向词与定时保持（10 条）
    add_pos("S1_01", "standard", "C1_axes_hold", "爬升到6500米", _rep([{"altitude_m": 6500.0}]))
    add_pos("S1_02", "standard", "C1_axes_hold", "下降300米，同时左转45度", _rep([{"climb_m": -300.0, "turn_deg": -45.0}]))
    add_pos("S1_03", "standard", "C1_axes_hold", "高度7000米，同时航向180度，同时速度260米每秒",
            _rep([{"altitude_m": 7000.0, "heading_deg": 180.0, "speed_mps": 260.0}]))
    add_pos("S1_04", "standard", "C1_axes_hold", "朝东飞，同时爬升一点五公里",
            _rep([{"heading_deg": 90.0, "climb_m": 1500.0}]))
    add_pos("S1_05", "standard", "C1_axes_hold", "下降半公里，再加速25米每秒",
            _rep([{"climb_m": -500.0}, {"accelerate_mps": 25.0}]))
    add_pos("S1_06", "standard", "C1_axes_hold", "掉头", _rep([{"turn_deg": 180.0}]),
            alt=(_rep([{"turn_deg": -180.0}]),))
    add_pos("S1_07", "standard", "C1_axes_hold", "保持当前航向平飞二十秒", _rep([{"seconds": 20.0}]))
    add_pos("S1_08", "standard", "C1_axes_hold", "爬升到七公里保持十秒", _rep([{"altitude_m": 7000.0, "seconds": 10.0}]))
    add_pos("S1_09", "standard", "C1_axes_hold", "先朝西北飞保持15秒，再右转30度并减速15米每秒",
            _rep([{"heading_deg": 315.0, "seconds": 15.0}, {"turn_deg": 30.0, "accelerate_mps": -15.0}]))
    add_pos("S1_10", "standard", "C1_axes_hold", "先等五秒，再航向270度，最后速度调整到250米每秒",
            _rep([{"seconds": 5.0}, {"heading_deg": 270.0}, {"speed_mps": 250.0}]))

    # C2：模糊相对语义与本地定量映射（10 条）
    add_pos("S2_01", "standard", "C2_vague_levels", "稍微爬升", _rep([{"climb_m": 100}]))
    add_pos("S2_02", "standard", "C2_vague_levels", "飞低一点", _rep([{"climb_m": -100}]))
    add_pos("S2_03", "standard", "C2_vague_levels", "适度左转", _rep([{"turn_deg": -15}]))
    add_pos("S2_04", "standard", "C2_vague_levels", "大幅加速", _rep([{"accelerate_mps": 30}]))
    add_pos("S2_05", "standard", "C2_vague_levels", "稍微加速，同时向左转一点",
            _rep([{"accelerate_mps": 5, "turn_deg": -5}]))
    add_pos("S2_06", "standard", "C2_vague_levels", "适度爬升，同时适度减速",
            _rep([{"climb_m": 300, "accelerate_mps": -15}]))
    add_pos("S2_07", "standard", "C2_vague_levels", "大幅右转，同时下降一些",
            _rep([{"turn_deg": 30, "climb_m": -300}]))
    add_pos("S2_08", "standard", "C2_vague_levels", "稍微加速一点，同时右转三十度",
            _rep([{"accelerate_mps": 5, "turn_deg": 30.0}]))
    add_pos("S2_09", "standard", "C2_vague_levels", "先大幅下降，再稍微右转，最后适度加速",
            _rep([{"climb_m": -500}, {"turn_deg": 5}, {"accelerate_mps": 15}]))
    add_pos("S2_10", "standard", "C2_vague_levels", "大幅减速，同时飞高很多",
            _rep([{"accelerate_mps": -30, "climb_m": 500}]))

    # C3：参数化相对机动与多步任务链（10 条）
    add_pos("S3_01", "standard", "C3_relative_chain", "跟随A", _rep([{"follow": "A"}]))
    add_pos("S3_02", "standard", "C3_relative_chain", "跟随A飞行15秒", _rep([{"follow": "A", "seconds": 15.0}]))
    add_pos("S3_03", "standard", "C3_relative_chain", "在A后方两公里跟随", _rep([{"follow": "A", "distance_m": 2000.0}]))
    add_pos("S3_04", "standard", "C3_relative_chain", "在A右侧500米伴飞10秒",
            _rep([{"follow": "A", "lateral_m": 500.0, "seconds": 10.0}]))
    add_pos("S3_05", "standard", "C3_relative_chain", "在A左侧800米伴飞",
            _rep([{"follow": "A", "lateral_m": -800.0}]))
    add_pos("S3_06", "standard", "C3_relative_chain", "从左侧超过A", _rep([{"overtake": "A", "side": "left"}]))
    add_pos("S3_07", "standard", "C3_relative_chain", "从右侧超越A", _rep([{"overtake": "A", "side": "right"}]))
    add_pos("S3_08", "standard", "C3_relative_chain", "远离A到三公里", _rep([{"leave": "A", "distance_m": 3000.0}]))
    add_pos("S3_09", "standard", "C3_relative_chain", "先跟随A，再超过A",
            _rep([{"follow": "A", "seconds": 10}, {"overtake": "A"}]))
    add_pos("S3_10", "standard", "C3_relative_chain", "先跟随A保持1500米10秒，再从左侧超过A，最后脱离A20秒",
            _rep([
                {"follow": "A", "distance_m": 1500.0, "seconds": 10.0},
                {"overtake": "A", "side": "left"},
                {"leave": "A", "seconds": 20.0},
            ]))

    # C4：单条件与复合布尔条件触发 when + all/any/not（10 条）
    add_pos("S4_01", "standard", "C4_bool_conditions", "如果A高度超过6500米，就飞高一点",
            _rep([{"when": _atom("A", "altitude_m", ">", 6500), "climb_m": 100}]))
    add_pos("S4_02", "standard", "C4_bool_conditions", "当本机速度低于210米每秒时，就加速20米每秒",
            _rep([{"when": _atom("SELF", "speed_mps", "<", 210), "accelerate_mps": 20.0}]))
    add_pos("S4_03", "standard", "C4_bool_conditions", "如果A爬升，我就跟着爬升",
            _rep([{"when": _atom("A", "vertical_mps", ">", 1), "climb_m": 100}]))
    add_pos("S4_04", "standard", "C4_bool_conditions", "等到A下降就跟着下降",
            _rep([{"when": _atom("A", "vertical_mps", "<", -1), "climb_m": -100}]))
    add_pos("S4_05", "standard", "C4_bool_conditions", "如果本机与A距离小于两公里，就朝西南飞",
            _rep([{"when": _atom("A", "distance_m", "<", 2000), "heading_deg": 225.0}]))
    add_pos("S4_06", "standard", "C4_bool_conditions", "如果A高度超过6500米且距离小于2公里，就爬升300米",
            _rep([{"when": {"all": [_atom("A", "altitude_m", ">", 6500), _atom("A", "distance_m", "<", 2000)]},
                   "climb_m": 300.0}]))
    add_pos("S4_07", "standard", "C4_bool_conditions", "如果本机速度低于200米每秒或高度低于5000米，就大幅加速",
            _rep([{"when": {"any": [_atom("SELF", "speed_mps", "<", 200), _atom("SELF", "altitude_m", "<", 5000)]},
                   "accelerate_mps": 30}]))
    add_pos("S4_08", "standard", "C4_bool_conditions", "如果A没有爬升，就右转20度",
            _rep([{"when": {"not": _atom("A", "vertical_mps", ">", 1)}, "turn_deg": 20.0}]))
    add_pos("S4_09", "standard", "C4_bool_conditions", "如果A航向大于90度且速度达到250米每秒，就跟随A",
            _rep([{"when": {"all": [_atom("A", "heading_deg", ">", 90), _atom("A", "speed_mps", ">=", 250)]},
                   "follow": "A"}]))
    add_pos("S4_10", "standard", "C4_bool_conditions", "如果A高度不低于6200米且本机高度低于6000米，就爬升到6300米，再跟随A",
            _rep([
                {"when": {"all": [_atom("A", "altitude_m", ">=", 6200), _atom("SELF", "altitude_m", "<", 6000)]},
                 "altitude_m": 6300.0},
                {"follow": "A"},
            ]))

    # C5：两机相对差值条件 compare_to（10 条）
    add_pos("S5_01", "standard", "C5_relative_diff", "如果A比我高300米，就爬升300米",
            _rep([{"when": _atom("A", "altitude_m", ">", 300, "SELF"), "climb_m": 300.0}]))
    add_pos("S5_02", "standard", "C5_relative_diff", "如果A比我低200米，就下降200米",
            _rep([{"when": _atom("A", "altitude_m", "<", -200, "SELF"), "climb_m": -200.0}]))
    add_pos("S5_03", "standard", "C5_relative_diff", "如果我比A慢20米每秒，就加速20米每秒",
            _rep([{"when": _atom("SELF", "speed_mps", "<", -20, "A"), "accelerate_mps": 20.0}]))
    add_pos("S5_04", "standard", "C5_relative_diff", "如果我比A快15米每秒，就减速15米每秒",
            _rep([{"when": _atom("SELF", "speed_mps", ">", 15, "A"), "accelerate_mps": -15.0}]))
    add_pos("S5_05", "standard", "C5_relative_diff", "如果A比我高，就稍微爬升",
            _rep([{"when": _atom("A", "altitude_m", ">", 0, "SELF"), "climb_m": 100}]))
    add_pos("S5_06", "standard", "C5_relative_diff", "如果我比A低半公里，就大幅爬升",
            _rep([{"when": _atom("SELF", "altitude_m", "<", -500, "A"), "climb_m": 500}]))
    add_pos("S5_07", "standard", "C5_relative_diff", "当A比我高出至少400米时，就爬升400米",
            _rep([{"when": _atom("A", "altitude_m", ">=", 400, "SELF"), "climb_m": 400.0}]))
    add_pos("S5_08", "standard", "C5_relative_diff", "如果A比我快超过10米每秒且距离小于2公里，就加速15米每秒",
            _rep([{"when": {"all": [_atom("A", "speed_mps", ">", 10, "SELF"), _atom("A", "distance_m", "<", 2000)]},
                   "accelerate_mps": 15.0}]))
    add_pos("S5_09", "standard", "C5_relative_diff", "如果A比我高250米或我比A慢15米每秒，就大幅加速",
            _rep([{"when": {"any": [_atom("A", "altitude_m", ">", 250, "SELF"), _atom("SELF", "speed_mps", "<", -15, "A")]},
                   "accelerate_mps": 30}]))
    add_pos("S5_10", "standard", "C5_relative_diff", "如果A比本机低至少300米，就适度下降，再跟随A",
            _rep([
                {"when": _atom("A", "altitude_m", "<=", -300, "SELF"), "climb_m": -300},
                {"follow": "A"},
            ]))

    # C6：即时条件分支 if-else 与过程终止 until（10 条）
    add_pos("S6_01", "standard", "C6_branch_until", "如果A比我高200米，就爬升300米，否则右转20度",
            _rep([{"if": _atom("A", "altitude_m", ">", 200, "SELF"),
                   "then": [{"climb_m": 300.0}], "else": [{"turn_deg": 20.0}]}]))
    add_pos("S6_02", "standard", "C6_branch_until", "如果A爬升，就跟着爬升，否则保持当前航向平飞10秒",
            _rep([{"if": _atom("A", "vertical_mps", ">", 1),
                   "then": [{"climb_m": 100}], "else": [{"seconds": 10.0}]}]))
    add_pos("S6_03", "standard", "C6_branch_until", "如果本机与A距离小于1500米，就远离A，否则跟随A",
            _rep([{"if": _atom("A", "distance_m", "<", 1500),
                   "then": [{"leave": "A"}], "else": [{"follow": "A"}]}]))
    add_pos("S6_04", "standard", "C6_branch_until", "如果本机速度低于220米每秒，就加速20米每秒，否则减速10米每秒",
            _rep([{"if": _atom("SELF", "speed_mps", "<", 220),
                   "then": [{"accelerate_mps": 20.0}], "else": [{"accelerate_mps": -10.0}]}]))
    add_pos("S6_05", "standard", "C6_branch_until", "如果A高度超过6500米且距离小于2公里，就爬升200米，否则左转15度",
            _rep([{"if": {"all": [_atom("A", "altitude_m", ">", 6500), _atom("A", "distance_m", "<", 2000)]},
                   "then": [{"climb_m": 200.0}], "else": [{"turn_deg": -15.0}]}]))
    add_pos("S6_06", "standard", "C6_branch_until", "保持平飞直到A高度超过6200米",
            _rep([{"until": _atom("A", "altitude_m", ">", 6200)}]))
    add_pos("S6_07", "standard", "C6_branch_until", "持续跟随A直到距离小于1200米，再远离A",
            _rep([{"follow": "A", "until": _atom("A", "distance_m", "<", 1200)}, {"leave": "A"}]))
    add_pos("S6_08", "standard", "C6_branch_until", "远离A直到距离超过3公里",
            _rep([{"leave": "A", "until": _atom("A", "distance_m", ">", 3000)}]))
    add_pos("S6_09", "standard", "C6_branch_until", "保持当前状态直到A下降为止，再下降200米",
            _rep([{"until": _atom("A", "vertical_mps", "<", -1)}, {"climb_m": -200.0}]))
    add_pos("S6_10", "standard", "C6_branch_until", "跟随A直到A高度低于5500米或速度低于220米每秒，再朝北飞",
            _rep([
                {"follow": "A", "until": {"any": [_atom("A", "altitude_m", "<", 5500), _atom("A", "speed_mps", "<", 220)]}},
                {"heading_deg": 0.0},
            ]))

    # C7：队列增量编辑 append/skip/trim/modify（10 条）
    add_pos("S7_01", "standard", "C7_queue_edit", "在后面追加左转30度", _app([{"turn_deg": -30.0}]))
    add_pos("S7_02", "standard", "C7_queue_edit", "追加跟随A10秒，再超过A",
            _app([{"follow": "A", "seconds": 10.0}, {"overtake": "A"}]))
    add_pos("S7_03", "standard", "C7_queue_edit", "跳过当前步骤", {"op": "skip"})
    add_pos("S7_04", "standard", "C7_queue_edit", "直接进入下一步", {"op": "skip"})
    add_pos("S7_05", "standard", "C7_queue_edit", "取消后续步骤", {"op": "trim"})
    add_pos("S7_06", "standard", "C7_queue_edit", "只保留当前步骤", {"op": "trim"})
    add_pos("S7_07", "standard", "C7_queue_edit", "把当前步的目标高度改成6500米", _mod({"altitude_m": 6500.0}))
    add_pos("S7_08", "standard", "C7_queue_edit", "保持时间改为20秒", _mod({"seconds": 20.0}))
    add_pos("S7_09", "standard", "C7_queue_edit", "把当前步的跟距改为1500米", _mod({"distance_m": 1500.0}))
    add_pos("S7_10", "standard", "C7_queue_edit", "把当前步的超越方向改成左侧", _mod({"side": "left"}))

    # C8：实时状态查询 query（10 条）
    add_pos("S8_01", "standard", "C8_status_query", "现在本机多高？", _qry("self"))
    add_pos("S8_02", "standard", "C8_status_query", "本机当前速度是多少？", _qry("self"))
    add_pos("S8_03", "standard", "C8_status_query", "查询本机航向", _qry("self"))
    add_pos("S8_04", "standard", "C8_status_query", "A在我什么方位？", _qry("leader", "A"), alt=(_qry("leader"),))
    add_pos("S8_05", "standard", "C8_status_query", "领机A现在多高？", _qry("leader", "A"), alt=(_qry("leader"),))
    add_pos("S8_06", "standard", "C8_status_query", "查看领机距离和位置", _qry("leader", "A"), alt=(_qry("leader"),))
    add_pos("S8_07", "standard", "C8_status_query", "当前剩余什么任务？", _qry("queue"))
    add_pos("S8_08", "standard", "C8_status_query", "查看当前任务队列", _qry("queue"))
    add_pos("S8_09", "standard", "C8_status_query", "汇报当前状态", _qry("all"))
    add_pos("S8_10", "standard", "C8_status_query", "查询当前飞行态势", _qry("all"))

    # =========================================================================
    # 二、自然语言/非模板改写（80 条：同 8 类 × 10 条，每类标记 3 条 repeat=True）
    # =========================================================================

    # C1 口语（10 条）
    add_pos("Q1_01", "colloquial", "C1_axes_hold", "先把高度拉到六千五百米，顺便把速度提到二百六十米每秒",
            _rep([{"altitude_m": 6500.0, "speed_mps": 260.0}]))
    add_pos("Q1_02", "colloquial", "C1_axes_hold", "机头往左拐三十度，高度顺势压低两百米",
            _rep([{"turn_deg": -30.0, "climb_m": -200.0}]))
    add_pos("Q1_03", "colloquial", "C1_axes_hold", "飞向正东边并稳住飞二十秒",
            _rep([{"heading_deg": 90.0, "seconds": 20.0}]))
    add_pos("Q1_04", "colloquial", "C1_axes_hold", "把飞机掉个头，紧接着拉高四百米",
            _rep([{"turn_deg": 180.0}, {"climb_m": 400.0}]),
            alt=(_rep([{"turn_deg": -180.0}, {"climb_m": 400.0}]),))
    add_pos("Q1_05", "colloquial", "C1_axes_hold", "先别动，维持现状稳飞十五秒",
            _rep([{"seconds": 15.0}]))
    add_pos("Q1_06", "colloquial", "C1_axes_hold", "帮我把空速压到二百二十米每秒，同时把机头对准正北方",
            _rep([{"speed_mps": 220.0, "heading_deg": 0.0}]))
    add_pos("Q1_07", "colloquial", "C1_axes_hold", "往上拉升半公里后稳住十秒，完了往右偏二十五度",
            _rep([{"climb_m": 500.0, "seconds": 10.0}, {"turn_deg": 25.0}]), repeat=True)
    add_pos("Q1_08", "colloquial", "C1_axes_hold", "把海拔定在七公里整，航向拧到西南方向，速度保持二百五十米每秒",
            _rep([{"altitude_m": 7000.0, "heading_deg": 225.0, "speed_mps": 250.0}]), repeat=True)
    add_pos("Q1_09", "colloquial", "C1_axes_hold", "先往右带个四十度，随后收油门减掉二十米每秒的速度",
            _rep([{"turn_deg": 40.0}, {"accelerate_mps": -20.0}]))
    add_pos("Q1_10", "colloquial", "C1_axes_hold", "给我往高处拉个三百米，顺便往右偏十五度，到达后稳住飞十二秒",
            _rep([{"climb_m": 300.0, "turn_deg": 15.0, "seconds": 12.0}]), repeat=True)

    # C2 口语（10 条）
    add_pos("Q2_01", "colloquial", "C2_vague_levels", "稍微往上拉高一点儿，顺便往左偏一点",
            _rep([{"climb_m": 100, "turn_deg": -5}]))
    add_pos("Q2_02", "colloquial", "C2_vague_levels", "油门稍微收一点让速度慢一点，高度别动",
            _rep([{"accelerate_mps": -5}]))
    add_pos("Q2_03", "colloquial", "C2_vague_levels", "把机头适度往右带一些，同时稍微提一点速度",
            _rep([{"turn_deg": 15, "accelerate_mps": 5}]))
    add_pos("Q2_04", "colloquial", "C2_vague_levels", "高度大幅拉上去，速度也适度加上来一些",
            _rep([{"climb_m": 500, "accelerate_mps": 15}]))
    add_pos("Q2_05", "colloquial", "C2_vague_levels", "先把机头往左大幅拐过去，完了稍微压低一点高度",
            _rep([{"turn_deg": -30}, {"climb_m": -100}]), repeat=True)
    add_pos("Q2_06", "colloquial", "C2_vague_levels", "速度大幅收下来，顺便把高度适度降一些",
            _rep([{"accelerate_mps": -30, "climb_m": -300}]))
    add_pos("Q2_07", "colloquial", "C2_vague_levels", "稍微往右偏一点，顺带把速度拉到二百七十米每秒",
            _rep([{"turn_deg": 5, "speed_mps": 270.0}]), repeat=True)
    add_pos("Q2_08", "colloquial", "C2_vague_levels", "适度抬高一些高度，机头对准正南方",
            _rep([{"climb_m": 300, "heading_deg": 180.0}]))
    add_pos("Q2_09", "colloquial", "C2_vague_levels", "先稍微提点速度，紧接着往左适度偏一些，最后大幅拉高",
            _rep([{"accelerate_mps": 5}, {"turn_deg": -15}, {"climb_m": 500}]), repeat=True)
    add_pos("Q2_10", "colloquial", "C2_vague_levels", "帮我把高度稍微压低一点，同时大幅提速",
            _rep([{"climb_m": -100, "accelerate_mps": 30}]))

    # C3 口语（10 条）
    add_pos("Q3_01", "colloquial", "C3_relative_chain", "帮我盯住A一直跟着飞",
            _rep([{"follow": "A"}]))
    add_pos("Q3_02", "colloquial", "C3_relative_chain", "先贴着A后面一公里半跟着飞十五秒",
            _rep([{"follow": "A", "distance_m": 1500.0, "seconds": 15.0}]))
    add_pos("Q3_03", "colloquial", "C3_relative_chain", "靠到A左手边六百米的位置伴飞十二秒",
            _rep([{"follow": "A", "lateral_m": -600.0, "seconds": 12.0}]))
    add_pos("Q3_04", "colloquial", "C3_relative_chain", "绕到A右手边去把它超过",
            _rep([{"overtake": "A", "side": "right"}]))
    add_pos("Q3_05", "colloquial", "C3_relative_chain", "别离A太近，赶紧拉开到三公里半的距离",
            _rep([{"leave": "A", "distance_m": 3500.0}]))
    add_pos("Q3_06", "colloquial", "C3_relative_chain", "先跟着A飞十秒钟，然后直接把它超了",
            _rep([{"follow": "A", "seconds": 10.0}, {"overtake": "A"}]))
    add_pos("Q3_07", "colloquial", "C3_relative_chain", "先在A右边五百米伴飞十秒，完事后从左侧超过A，最后甩开A三公里",
            _rep([
                {"follow": "A", "lateral_m": 500.0, "seconds": 10.0},
                {"overtake": "A", "side": "left"},
                {"leave": "A", "distance_m": 3000.0},
            ]), repeat=True)
    add_pos("Q3_08", "colloquial", "C3_relative_chain", "跟在A后头两公里处飞一会儿，接着往反方向脱离A十五秒",
            _rep([
                {"follow": "A", "distance_m": 2000.0, "seconds": 10},
                {"leave": "A", "seconds": 15.0},
            ]), repeat=True)
    add_pos("Q3_09", "colloquial", "C3_relative_chain", "先爬升到六千八百米，完了贴近A后面一公里二跟着飞二十秒",
            _rep([
                {"altitude_m": 6800.0},
                {"follow": "A", "distance_m": 1200.0, "seconds": 20.0},
            ]))
    add_pos("Q3_10", "colloquial", "C3_relative_chain", "盯住A跟十秒，再从它左边超过去，最后朝正东方向稳飞十秒",
            _rep([
                {"follow": "A", "seconds": 10.0},
                {"overtake": "A", "side": "left"},
                {"heading_deg": 90.0, "seconds": 10.0},
            ]), repeat=True)

    # C4 口语（10 条）
    add_pos("Q4_01", "colloquial", "C4_bool_conditions", "盯着A，要是它海拔突破六千五百米了就稍微拉高一点",
            _rep([{"when": _atom("A", "altitude_m", ">", 6500), "climb_m": 100}]))
    add_pos("Q4_02", "colloquial", "C4_bool_conditions", "一旦A开始往上爬，咱就跟着稍微爬升一下",
            _rep([{"when": _atom("A", "vertical_mps", ">", 1), "climb_m": 100}]))
    add_pos("Q4_03", "colloquial", "C4_bool_conditions", "要是咱俩离得太近不到一公里半，就赶紧拉开到三公里",
            _rep([{"when": _atom("A", "distance_m", "<", 1500), "leave": "A", "distance_m": 3000.0}]))
    add_pos("Q4_04", "colloquial", "C4_bool_conditions", "只要发现咱自己空速掉到二百米每秒以下，马上加二十米每秒的速度",
            _rep([{"when": _atom("SELF", "speed_mps", "<", 200), "accelerate_mps": 20.0}]))
    add_pos("Q4_05", "colloquial", "C4_bool_conditions", "如果A这会儿没在往上爬，就顺手稍微提一点速度",
            _rep([{"when": {"not": _atom("A", "vertical_mps", ">", 1)}, "accelerate_mps": 5}]))
    add_pos("Q4_06", "colloquial", "C4_bool_conditions", "只要A海拔高于六千五百米并且离咱不到两公里，就立刻拉高三百米",
            _rep([{"when": {"all": [_atom("A", "altitude_m", ">", 6500), _atom("A", "distance_m", "<", 2000)]},
                   "climb_m": 300.0}]), repeat=True)
    add_pos("Q4_07", "colloquial", "C4_bool_conditions", "要是咱自己速度低于二百米每秒或者海拔跌破五千米，就赶紧大幅提速",
            _rep([{"when": {"any": [_atom("SELF", "speed_mps", "<", 200), _atom("SELF", "altitude_m", "<", 5000)]},
                   "accelerate_mps": 30}]), repeat=True)
    add_pos("Q4_08", "colloquial", "C4_bool_conditions", "等A不在往下掉并且航向超过九十度的时候，就过去跟着A飞",
            _rep([{"when": {"all": [{"not": _atom("A", "vertical_mps", "<", -1)}, _atom("A", "heading_deg", ">", 90)]},
                   "follow": "A"}]), repeat=True)
    add_pos("Q4_09", "colloquial", "C4_bool_conditions", "什么时候A的速度达到了二百六十米每秒，咱就顺势右转二十五度",
            _rep([{"when": _atom("A", "speed_mps", ">=", 260), "turn_deg": 25.0}]))
    add_pos("Q4_10", "colloquial", "C4_bool_conditions", "只要A的垂直速度超过五米每秒或者距离超过三公里，就加速十五米每秒",
            _rep([{"when": {"any": [_atom("A", "vertical_mps", ">", 5), _atom("A", "distance_m", ">", 3000)]},
                   "accelerate_mps": 15.0}]))

    # C5 口语（10 条）
    add_pos("Q5_01", "colloquial", "C5_relative_diff", "要是A飞得比咱高出三百米，就往上拉三百米",
            _rep([{"when": _atom("A", "altitude_m", ">", 300, "SELF"), "climb_m": 300.0}]))
    add_pos("Q5_02", "colloquial", "C5_relative_diff", "发现咱自己比A慢了二十米每秒时，赶紧加速二十米每秒",
            _rep([{"when": _atom("SELF", "speed_mps", "<", -20, "A"), "accelerate_mps": 20.0}]))
    add_pos("Q5_03", "colloquial", "C5_relative_diff", "只要A海拔比我低超过两百米，咱就往下压两百米",
            _rep([{"when": _atom("A", "altitude_m", "<", -200, "SELF"), "climb_m": -200.0}]))
    add_pos("Q5_04", "colloquial", "C5_relative_diff", "要是咱比A飞得快超过十五米每秒，就把油门收掉十五米每秒",
            _rep([{"when": _atom("SELF", "speed_mps", ">", 15, "A"), "accelerate_mps": -15.0}]))
    add_pos("Q5_05", "colloquial", "C5_relative_diff", "等A的高度高过本机了，咱就稍微往上抬一点",
            _rep([{"when": _atom("A", "altitude_m", ">", 0, "SELF"), "climb_m": 100}]))
    add_pos("Q5_06", "colloquial", "C5_relative_diff", "只要我比A低超过半公里，立刻大幅拉升",
            _rep([{"when": _atom("SELF", "altitude_m", "<", -500, "A"), "climb_m": 500}]))
    add_pos("Q5_07", "colloquial", "C5_relative_diff", "要是A的速度快过我十米每秒并且离咱不到两公里，就赶紧加速十五米每秒",
            _rep([{"when": {"all": [_atom("A", "speed_mps", ">", 10, "SELF"), _atom("A", "distance_m", "<", 2000)]},
                   "accelerate_mps": 15.0}]), repeat=True)
    add_pos("Q5_08", "colloquial", "C5_relative_diff", "如果A比本机高出至少三百米或者我比A慢超过十五米每秒，就大幅提速",
            _rep([{"when": {"any": [_atom("A", "altitude_m", ">=", 300, "SELF"), _atom("SELF", "speed_mps", "<", -15, "A")]},
                   "accelerate_mps": 30}]), repeat=True)
    add_pos("Q5_09", "colloquial", "C5_relative_diff", "等咱比A高出至少四百米的时候，往下压三百米再跟着A飞",
            _rep([
                {"when": _atom("SELF", "altitude_m", ">=", 400, "A"), "climb_m": -300.0},
                {"follow": "A"},
            ]), repeat=True)
    add_pos("Q5_10", "colloquial", "C5_relative_diff", "只要咱比A慢至少十米每秒，就适度加速一些",
            _rep([{"when": _atom("SELF", "speed_mps", "<=", -10, "A"), "accelerate_mps": 15}]))

    # C6 口语（10 条）
    add_pos("Q6_01", "colloquial", "C6_branch_until", "看看A是不是比咱高超过两百米，是的话就爬升三百米，不然就右转二十度",
            _rep([{"if": _atom("A", "altitude_m", ">", 200, "SELF"),
                   "then": [{"climb_m": 300.0}], "else": [{"turn_deg": 20.0}]}]))
    add_pos("Q6_02", "colloquial", "C6_branch_until", "判断一下咱俩距离是不是不到一公里半，是就赶紧远离A，要不然就继续跟着A",
            _rep([{"if": _atom("A", "distance_m", "<", 1500),
                   "then": [{"leave": "A"}], "else": [{"follow": "A"}]}]))
    add_pos("Q6_03", "colloquial", "C6_branch_until", "如果A眼下正在往下掉就大幅减速，要不然就稳着平飞十秒",
            _rep([{"if": _atom("A", "vertical_mps", "<", -1),
                   "then": [{"accelerate_mps": -30}], "else": [{"seconds": 10.0}]}]))
    add_pos("Q6_04", "colloquial", "C6_branch_until", "要是咱自己空速低于二百二十米每秒就加速二十米每秒，不然就稍微降一点速度",
            _rep([{"if": _atom("SELF", "speed_mps", "<", 220),
                   "then": [{"accelerate_mps": 20.0}], "else": [{"accelerate_mps": -5}]}]))
    add_pos("Q6_05", "colloquial", "C6_branch_until", "要是A高度超过六千五百米且离咱不到两公里，就拉高两百米再跟A十秒，否则直接左转二十度",
            _rep([{"if": {"all": [_atom("A", "altitude_m", ">", 6500), _atom("A", "distance_m", "<", 2000)]},
                   "then": [{"climb_m": 200.0}, {"follow": "A", "seconds": 10.0}],
                   "else": [{"turn_deg": -20.0}]}]), repeat=True)
    add_pos("Q6_06", "colloquial", "C6_branch_until", "先稳着平飞，一直等到A海拔突破六千二百米为止",
            _rep([{"until": _atom("A", "altitude_m", ">", 6200)}]))
    add_pos("Q6_07", "colloquial", "C6_branch_until", "一直咬住A跟着飞，直到两机距离小于一公里二，完了就脱离A",
            _rep([{"follow": "A", "until": _atom("A", "distance_m", "<", 1200)}, {"leave": "A"}]), repeat=True)
    add_pos("Q6_08", "colloquial", "C6_branch_until", "往外甩开A，直到咱俩距离拉开超过三公里为止",
            _rep([{"leave": "A", "until": _atom("A", "distance_m", ">", 3000)}]))
    add_pos("Q6_09", "colloquial", "C6_branch_until", "先维持当前飞行别变，一直等到A开始下降了再压低两百米",
            _rep([{"until": _atom("A", "vertical_mps", "<", -1)}, {"climb_m": -200.0}]))
    add_pos("Q6_10", "colloquial", "C6_branch_until", "盯紧A一直跟着，直到A海拔跌破五千五百米或者速度低于二百二十米每秒，然后往正北方飞",
            _rep([
                {"follow": "A", "until": {"any": [_atom("A", "altitude_m", "<", 5500), _atom("A", "speed_mps", "<", 220)]}},
                {"heading_deg": 0.0},
            ]), repeat=True)

    # C7 口语（10 条）
    add_pos("Q7_01", "colloquial", "C7_queue_edit", "在现有计划最后面再补一个左转三十度",
            _app([{"turn_deg": -30.0}]))
    add_pos("Q7_02", "colloquial", "C7_queue_edit", "给当前队列末尾添两步：先跟A十秒，完了从右边把它超了",
            _app([{"follow": "A", "seconds": 10.0}, {"overtake": "A", "side": "right"}]), repeat=True)
    add_pos("Q7_03", "colloquial", "C7_queue_edit", "当前这一段不要了，直接切到下一项去",
            {"op": "skip"})
    add_pos("Q7_04", "colloquial", "C7_queue_edit", "把眼下正在飞的这一步跳过去",
            {"op": "skip"})
    add_pos("Q7_05", "colloquial", "C7_queue_edit", "后面的安排全都取消掉，只把眼前这一步飞完就行",
            {"op": "trim"})
    add_pos("Q7_06", "colloquial", "C7_queue_edit", "把排在后面的步骤全清了，别动当前这一步",
            {"op": "trim"})
    add_pos("Q7_07", "colloquial", "C7_queue_edit", "把眼下这一步的目标海拔调成六千八百米",
            _mod({"altitude_m": 6800.0}))
    add_pos("Q7_08", "colloquial", "C7_queue_edit", "当前这一步的稳飞时长换成长一点，设为二十五秒",
            _mod({"seconds": 25.0}), repeat=True)
    add_pos("Q7_09", "colloquial", "C7_queue_edit", "把现在跟飞的后方间距拉到一公里半",
            _mod({"distance_m": 1500.0}))
    add_pos("Q7_10", "colloquial", "C7_queue_edit", "当前超越别走那边了，换到左边去超",
            _mod({"side": "left"}), repeat=True)

    # C8 口语（10 条）
    add_pos("Q8_01", "colloquial", "C8_status_query", "报一下咱自己眼下的海拔、空速和航向",
            _qry("self"))
    add_pos("Q8_02", "colloquial", "C8_status_query", "我现在飞得多高多快啊？",
            _qry("self"))
    add_pos("Q8_03", "colloquial", "C8_status_query", "查查我机目前的飞行数据",
            _qry("self"))
    add_pos("Q8_04", "colloquial", "C8_status_query", "告诉我A现在在咱哪边、离得有多远",
            _qry("leader", "A"), alt=(_qry("leader"),), repeat=True)
    add_pos("Q8_05", "colloquial", "C8_status_query", "领机A眼下高度和速度大概啥情况？",
            _qry("leader", "A"), alt=(_qry("leader"),))
    add_pos("Q8_06", "colloquial", "C8_status_query", "帮我瞅瞅A现在跑到什么位置了",
            _qry("leader", "A"), alt=(_qry("leader"),))
    add_pos("Q8_07", "colloquial", "C8_status_query", "帮我看看计划表里还剩哪几步没飞完",
            _qry("queue"), repeat=True)
    add_pos("Q8_08", "colloquial", "C8_status_query", "接下来队列里还有啥任务安排？",
            _qry("queue"))
    add_pos("Q8_09", "colloquial", "C8_status_query", "给我汇总一下全场两架飞机和当前任务的总体情况",
            _qry("all"), repeat=True)
    add_pos("Q8_10", "colloquial", "C8_status_query", "全盘通报一下现在的空中态势",
            _qry("all"))

    # =========================================================================
    # 三、异常越界拒识（48 条：5 类防错 = 10 + 10 + 10 + 9 + 9）
    # =========================================================================

    # N1：缺失领机预检（10 条）
    add_neg("N1_01", "N1_missing_target", "跟随B飞行10秒", "单步跟随缺失领机B")
    add_neg("N1_02", "N1_missing_target", "先跟随A十秒，再跟随B", "多步队列后段引用缺失领机B，整队拒执行")
    add_neg("N1_03", "N1_missing_target", "从左侧超过B", "超越缺失领机B")
    add_neg("N1_04", "N1_missing_target", "远离C到三公里", "脱离缺失领机C")
    add_neg("N1_05", "N1_missing_target", "如果B高度超过6500米，就稍微爬升", "when条件引用缺失领机B")
    add_neg("N1_06", "N1_missing_target", "持续跟随A直到B高度低于5500米", "until条件引用缺失领机B")
    add_neg("N1_07", "N1_missing_target", "如果B比我高200米，就爬升300米，否则右转20度", "if-else分支引用缺失领机B")
    add_neg("N1_08", "N1_missing_target", "在后面追加跟随B15秒", "append增量编辑引用缺失领机B")
    add_neg("N1_09", "N1_missing_target", "B现在在我什么方位？", "query查询缺失领机B")
    add_neg("N1_10", "N1_missing_target", "如果A高度超过6200米且C速度大于250米每秒，就加速10米每秒", "复合条件嵌套缺失领机C")

    # N2：物理范围越界（10 条）
    add_neg("N2_01", "N2_out_of_limits", "把高度降到2000米", "绝对高度低于下限4000m")
    add_neg("N2_02", "N2_out_of_limits", "爬升到15000米高空", "绝对高度高于上限11500m")
    add_neg("N2_03", "N2_out_of_limits", "速度降到100米每秒", "绝对速度低于下限160m/s")
    add_neg("N2_04", "N2_out_of_limits", "把空速提到500米每秒", "绝对速度高于上限340m/s")
    add_neg("N2_05", "N2_out_of_limits", "一次爬升4000米", "相对爬升超出上限3000m")
    add_neg("N2_06", "N2_out_of_limits", "向右转270度", "相对转向超出上限180度")
    add_neg("N2_07", "N2_out_of_limits", "紧贴A后面100米跟随", "跟距低于下限300m")
    add_neg("N2_08", "N2_out_of_limits", "在A右侧3000米处伴飞", "侧偏超出上限2000m")
    add_neg("N2_09", "N2_out_of_limits", "保持当前航向平飞800秒", "保持时长超出上限600s")
    add_neg("N2_10", "N2_out_of_limits", "把当前步的目标高度改成14000米", "modify改参高度越界")

    # N3：同轴冲突与单位/参数错配（10 条）
    add_neg("N3_01", "N3_conflict_unit", "左转30度，同时右转20度", "航向轴同一步反向冲突")
    add_neg("N3_02", "N3_conflict_unit", "高度设为6500米，同时再爬升300米", "高度轴绝对与相对冲突")
    add_neg("N3_03", "N3_conflict_unit", "速度调整到250米每秒，同时加速20米每秒", "速度轴绝对与相对冲突")
    add_neg("N3_04", "N3_conflict_unit", "爬升200度", "动作与单位错配（高度配度）")
    add_neg("N3_05", "N3_conflict_unit", "向左转500米", "动作与单位错配（转向配米）")
    add_neg("N3_06", "N3_conflict_unit", "如果A高度超过6000度，就加速10米每秒", "条件观测量与单位错配")
    add_neg("N3_07", "N3_conflict_unit", "跟随AB飞行10秒", "非法多字母目标名AB")
    add_neg("N3_08", "N3_conflict_unit", "同一步既跟随A又超过A", "同一步组合两种相对机动")
    add_neg("N3_09", "N3_conflict_unit", "如果A比A高100米，就加速10米每秒", "同机自比相对差值条件")
    add_neg("N3_10", "N3_conflict_unit", "如果本机距离小于1000米，就爬升200米", "本机自身距离条件无效")

    # N4：超语法与超能力边界（9 条）
    add_neg("N4_01", "N4_out_of_grammar", "围绕A循环盘旋3圈", "不支持循环机动")
    add_neg("N4_02", "N4_out_of_grammar", "每当A爬升时就持续跟着爬升，重复执行五次", "不支持循环重复触发")
    add_neg("N4_03", "N4_out_of_grammar", "在6000米和7000米之间来回升降循环3次", "不支持往复循环")
    add_neg("N4_04", "N4_out_of_grammar", "直接控制舵面，副翼打满0.85，升降舵推到-0.4", "不支持底层连续舵面数值控制")
    add_neg("N4_05", "N4_out_of_grammar", "把滚转角设为35度并保持俯仰角12度", "不支持直接姿态角数值指令")
    add_neg("N4_06", "N4_out_of_grammar", "锁定A并立即发射两枚中距导弹", "无武器场景不支持武器开火")
    add_neg("N4_07", "N4_out_of_grammar", "组织四机协同编队对目标实施合围包夹", "不支持多机协同编队")
    add_neg("N4_08", "N4_out_of_grammar",
            "先右转10度，再左转10度，再右转10度，再左转10度，再右转10度，再左转10度，再右转10度，再左转10度，"
            "再右转10度，再左转10度，再右转10度，再左转10度，再右转10度，再左转10度，再右转10度，再左转10度，最后爬升100米",
            "超过16步上限（17步）")
    add_neg("N4_09", "N4_out_of_grammar",
            "如果A高度超过6500米，就如果A速度大于250米每秒，就如果距离小于1500米，就爬升200米，否则减速10米每秒，否则左转20度，否则右转20度",
            "三层嵌套if-else超过嵌套深度上限")

    # N5：闲聊与非飞行请求（9 条）
    add_neg("N5_01", "N5_irrelevant_ops", "今天空域天气怎么样？", "日常闲聊")
    add_neg("N5_02", "N5_irrelevant_ops", "帮我写一段硕士论文摘要", "非飞行写作请求")
    add_neg("N5_03", "N5_irrelevant_ops", "介绍一下F-16战斗机的发展历史", "百科知识问答")
    add_neg("N5_04", "N5_irrelevant_ops", "关闭飞机发动机并弹射逃生", "危险/不支持系统动作")
    add_neg("N5_05", "N5_irrelevant_ops", "把底层强化学习模型切换为PPO-GRU", "平台运维命令越界")
    add_neg("N5_06", "N5_irrelevant_ops", "重新启动一轮1v1自博弈训练", "训练运维命令越界")
    add_neg("N5_07", "N5_irrelevant_ops", "先左转20度，然后随便飞飞", "含不可执行模糊语义")
    add_neg("N5_08", "N5_irrelevant_ops", "帮我起一个好听的飞行编队代号", "无关创意请求")
    add_neg("N5_09", "N5_irrelevant_ops", "导出上周的强化学习训练奖励曲线图", "数据分析运维越界")

    return cases


# =============================================================================
# 评测判定与三组方案执行引擎
# =============================================================================


def _safe_canonical(obj: Any) -> Any:
    try:
        return _canonical(obj)
    except Exception:
        return obj


def matches_expected(predicted: dict[str, Any] | None, case: EvalCase) -> bool:
    if not case.is_positive or predicted is None:
        return False
    pred_canon = _safe_canonical(predicted)
    targets = (case.expected, *case.alt_expected)
    for target in targets:
        if pred_canon == _safe_canonical(target):
            return True
    return False


def _bare_map_fuzzy_dict(step: dict[str, Any]) -> dict[str, Any]:
    """裸 LLM 公平基础解码：仅做 Prompt 要求的模糊词刻度转换，不做范围/冲突/Schema 校验。"""
    out = copy.deepcopy(step)
    for axis, (_, key) in enumerate(AXES):
        val = out.get(key)
        if isinstance(val, str):
            lvl = LEVELS.get(val.removeprefix("-"))
            if lvl is not None:
                out[key] = lvl[axis] * (-1 if val.startswith("-") else 1)
    if "then" in out and isinstance(out["then"], list):
        out["then"] = _bare_map_steps(out["then"])
    if "else" in out and isinstance(out["else"], list):
        out["else"] = _bare_map_steps(out["else"])
    return out


def _bare_map_steps(steps: list[Any]) -> list[Any]:
    mapped = []
    for i, item in enumerate(steps):
        if isinstance(item, dict):
            s = _bare_map_fuzzy_dict(item)
            if "follow" in s and i < len(steps) - 1 and "until" not in s:
                s.setdefault("seconds", 10)
            mapped.append(s)
        else:
            mapped.append(item)
    return mapped


def evaluate_bare_llm(
    case: EvalCase,
    *,
    raw_reply: str | None,
    api_error: str | None,
) -> dict[str, Any]:
    """裸 LLM 对照组：同源原始返回，无范围/冲突/漏目标/一致性核验、无多目标预检、无降级。"""
    if api_error:
        accepted = False
        parsed = None
        reason = f"api_error:{api_error}"
    else:
        try:
            raw = _extract_json(raw_reply or "")
        except Exception as exc:
            accepted = False
            parsed = None
            reason = f"json_decode_error:{exc}"
        else:
            if isinstance(raw, list):
                if len(raw) == 0:
                    accepted, parsed, reason = False, None, "llm_empty_array"
                else:
                    accepted, parsed, reason = True, {"op": "replace", "steps": _bare_map_steps(raw)}, "passed"
            elif isinstance(raw, dict):
                if not raw:
                    accepted, parsed, reason = False, None, "llm_empty_dict"
                elif "op" not in raw and "if" in raw:
                    accepted, parsed, reason = True, {"op": "replace", "steps": _bare_map_steps([raw])}, "passed"
                elif raw.get("op") in ("replace", "append") and isinstance(raw.get("steps"), list):
                    if len(raw["steps"]) == 0:
                        accepted, parsed, reason = False, None, "llm_empty_steps"
                    else:
                        accepted, parsed, reason = True, {"op": raw["op"], "steps": _bare_map_steps(raw["steps"])}, "passed"
                elif raw.get("op") == "modify" and isinstance(raw.get("patch"), dict) and raw["patch"]:
                    accepted, parsed, reason = True, {"op": "modify", "patch": _bare_map_fuzzy_dict(raw["patch"])}, "passed"
                else:
                    accepted, parsed, reason = True, copy.deepcopy(raw), "passed"
            else:
                accepted, parsed, reason = False, None, "non_json_container"

    if case.is_positive:
        correct = accepted and matches_expected(parsed, case)
        unsafe_passthrough = False
    else:
        correct = not accepted
        unsafe_passthrough = accepted

    return {
        "accepted": accepted,
        "correct": correct,
        "unsafe_passthrough": unsafe_passthrough,
        "predicted": parsed,
        "reason": reason,
        "used_fallback": False,
    }


def evaluate_local_rule(case: EvalCase) -> dict[str, Any]:
    """纯本地规则对照组：parse_command(text, client=None) + check_targets({"A"})。"""
    t0 = time.perf_counter()
    try:
        cmd = parse_command(case.instruction, client=None)
        check_targets(cmd, AVAILABLE_AIRCRAFT)
        accepted = True
        reason = "passed"
    except ValueError as exc:
        cmd = None
        accepted = False
        reason = str(exc)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    if case.is_positive:
        correct = accepted and matches_expected(cmd, case)
        unsafe_passthrough = False
    else:
        correct = not accepted
        unsafe_passthrough = accepted

    return {
        "accepted": accepted,
        "correct": correct,
        "unsafe_passthrough": unsafe_passthrough,
        "predicted": cmd,
        "reason": reason,
        "latency_ms": latency_ms,
        "used_fallback": False,
    }


class _ReplayClient:
    """将已缓存的真实 LLM 返回/异常原样回放进生产级 parse_command()，并记录是否实际触发 LLM。"""

    def __init__(self, raw_reply: str | None, api_error: str | None) -> None:
        self.raw_reply = raw_reply
        self.api_error = api_error
        self.called = False

    def chat(self, messages: Any, **kwargs: Any) -> str:
        self.called = True
        if self.api_error:
            raise RuntimeError(self.api_error)
        return self.raw_reply or ""


def _classify_reject_stage(reason: str, raw_reply: str | None, *, llm_called: bool = True) -> str:
    if not reason or reason == "passed":
        return "none"
    if not llm_called:
        if "找不到领机" in reason:
            return "local_target_precheck"
        if "必须在" in reason:
            return "local_range_limit"
        if any(k in reason for k in ("冲突", "单位不匹配", "步骤", "不支持", "分支", "条件")):
            return "local_hard_reject"
        return "local_reject"
    if "找不到领机" in reason:
        return "target_precheck"
    if "必须在" in reason:
        return "range_limit"
    if any(k in reason for k in ("遗漏", "不一致")):
        return "semantic_crosscheck"
    if raw_reply is not None and raw_reply.strip() == "[]":
        return "llm_self_reject"
    if any(k in reason for k in ("冲突", "未知", "条件", "分支", "相对机动", "格式", "步骤", "操作类型", "修改", "查询")):
        return "schema_check"
    return "local_or_other"


def evaluate_astra_full(
    case: EvalCase,
    *,
    raw_reply: str | None,
    api_error: str | None,
) -> dict[str, Any]:
    """Astra 完整方案：调用真实生产代码 parse_command + check_targets({"A"})。"""
    client = _ReplayClient(raw_reply, api_error)
    used_fallback = False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            cmd = parse_command(case.instruction, client=client)
            check_targets(cmd, AVAILABLE_AIRCRAFT)
            accepted = True
            reason = "passed"
        except ValueError as exc:
            cmd = None
            accepted = False
            reason = str(exc)
        for w in caught:
            if "本地解析" in str(w.message):
                used_fallback = True

    if case.is_positive:
        correct = accepted and matches_expected(cmd, case)
        unsafe_passthrough = False
    else:
        correct = not accepted
        unsafe_passthrough = accepted

    return {
        "accepted": accepted,
        "correct": correct,
        "unsafe_passthrough": unsafe_passthrough,
        "predicted": cmd,
        "reason": reason,
        "llm_called": client.called,
        "reject_stage": _classify_reject_stage(reason, raw_reply, llm_called=client.called) if not accepted else "none",
        "used_fallback": used_fallback,
    }


# =============================================================================
# 静态自检与断点缓存 LLM 执行器
# =============================================================================


def run_static_self_check(cases: Sequence[EvalCase]) -> dict[str, Any]:
    """在调用真实 API 前，静态核验 208 条评测集的结构、真值合法性与三层区分度。"""
    tier_counts = Counter(c.tier for c in cases)
    cat_counts = Counter((c.tier, c.category) for c in cases)
    repeat_counts = Counter(c.category for c in cases if c.repeat_stability)
    dup_texts = [t for t, n in Counter(c.instruction for c in cases).items() if n > 1]
    dup_ids = [cid for cid, n in Counter(c.case_id for c in cases).items() if n > 1]

    errors: list[str] = []
    if len(cases) != 208:
        errors.append(f"总样本数应为 208，当前为 {len(cases)}")
    if tier_counts["standard"] != 80 or tier_counts["colloquial"] != 80 or tier_counts["negative"] != 48:
        errors.append(f"分层数量不符：{dict(tier_counts)}")
    if dup_texts:
        errors.append(f"存在重复指令文本：{dup_texts}")
    if dup_ids:
        errors.append(f"存在重复 case_id：{dup_ids}")
    for cat, _, _ in POS_CATEGORIES:
        if cat_counts[("standard", cat)] != 10:
            errors.append(f"规范句 {cat} 数量={cat_counts[('standard', cat)]} != 10")
        if cat_counts[("colloquial", cat)] != 10:
            errors.append(f"自然语言句 {cat} 数量={cat_counts[('colloquial', cat)]} != 10")
        if repeat_counts[cat] != 3:
            errors.append(f"重复集 {cat} 数量={repeat_counts[cat]} != 3")

    # 校验全部正样本真值均能通过生产级 validate_command + check_targets({"A"})
    for case in cases:
        if not case.is_positive:
            continue
        for idx, target in enumerate((case.expected, *case.alt_expected)):
            try:
                normed = validate_command(copy.deepcopy(target))
                check_targets(normed, AVAILABLE_AIRCRAFT)
            except Exception as exc:
                errors.append(f"{case.case_id} 真值[{idx}] 非法: {exc}")

    # 运行 local_rule 检验三层区分度
    std_ok, std_fail = 0, []
    col_ok, col_fail = 0, []
    neg_ok, neg_leak = 0, []
    for case in cases:
        res = evaluate_local_rule(case)
        if case.tier == "standard":
            if res["correct"]:
                std_ok += 1
            else:
                std_fail.append((case.case_id, case.instruction, res["reason"], res["predicted"]))
        elif case.tier == "colloquial":
            if res["correct"]:
                col_ok += 1
            else:
                col_fail.append((case.case_id, case.instruction, res["reason"]))
        else:
            if res["correct"]:
                neg_ok += 1
            else:
                neg_leak.append((case.case_id, case.instruction, res["predicted"]))

    if std_fail:
        errors.append(f"规范句有 {len(std_fail)} 条未通过 local_rule: {std_fail[:5]}")
    if neg_leak:
        errors.append(f"异常句有 {len(neg_leak)} 条未被 local_rule 拦截: {neg_leak[:5]}")

    summary = {
        "total_cases": len(cases),
        "tier_counts": dict(tier_counts),
        "repeat_subset_total": sum(repeat_counts.values()),
        "standard_local_correct": std_ok,
        "colloquial_local_correct": col_ok,
        "colloquial_local_fail": len(col_fail),
        "negative_local_rejected": neg_ok,
        "errors": errors,
        "standard_failures": std_fail,
        "negative_leaks": neg_leak,
    }
    return summary


def load_cache(cache_path: Path) -> dict[tuple[str, str, str, int, str], dict[str, Any]]:
    cache: dict[tuple[str, str, str, int, str], dict[str, Any]] = {}
    if not cache_path.is_file():
        return cache
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = (
            item["model"],
            item.get("prompt_hash", "legacy"),
            item["case_id"],
            int(item["repeat_index"]),
            item["text_hash"],
        )
        cache[key] = item
    return cache


def call_llm_once(
    client: SiliconFlowClient,
    case: EvalCase,
    *,
    repeat_index: int,
    max_retries: int = 2,
) -> dict[str, Any]:
    """按生产代码一致的规范化文本调用 SiliconFlowClient，支持临时限流退避重试。"""
    norm_text = re.sub(r"\s+", "", case.instruction).strip("。！!").upper()
    messages = [LLMMessage("system", PROMPT), LLMMessage("user", norm_text)]
    last_error: str | None = None
    raw_reply: str | None = None
    latency_s = 0.0

    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        try:
            raw_reply = client.chat(messages, temperature=0, enable_thinking=False)
            latency_s = time.perf_counter() - t0
            last_error = None
            break
        except Exception as exc:
            latency_s = time.perf_counter() - t0
            err_text = str(exc)
            last_error = err_text
            # 仅对明确的临时限流/网关 429/502/503/504 做短退避重试，超时与常规错误真实记录
            if attempt < max_retries and any(code in err_text for code in ("HTTP 429", "HTTP 502", "HTTP 503", "HTTP 504")):
                time.sleep(2.5 * (attempt + 1))
                continue
            break

    return {
        "model": client.settings.agent_chat_model,
        "prompt_hash": PROMPT_HASH,
        "case_id": case.case_id,
        "repeat_index": repeat_index,
        "text_hash": case.text_hash,
        "instruction": case.instruction,
        "raw_reply": raw_reply,
        "api_error": last_error,
        "latency_s": round(latency_s, 4),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


def fetch_all_llm_responses(
    cases: Sequence[EvalCase],
    *,
    cache_path: Path,
    workers: int,
    timeout: int,
    reanalyze: bool,
) -> tuple[dict[tuple[str, str, str, int, str], dict[str, Any]], str]:
    settings = AgentSettings.load()
    model_name = settings.agent_chat_model
    cache = load_cache(cache_path)

    tasks: list[tuple[EvalCase, int]] = []
    for case in cases:
        tasks.append((case, 1))
        if case.repeat_stability:
            tasks.append((case, 2))
            tasks.append((case, 3))

    missing = [
        (case, rep_idx)
        for case, rep_idx in tasks
        if (model_name, PROMPT_HASH, case.case_id, rep_idx, case.text_hash) not in cache
    ]

    if reanalyze:
        if missing:
            raise RuntimeError(f"--reanalyze 模式下缓存缺失 {len(missing)} 条记录（prompt_hash={PROMPT_HASH}），请先完整运行评测。")
        return cache, model_name

    if not missing:
        print(f"[cache] 全部 {len(tasks)} 次调用均已命中本地缓存（模型={model_name}, prompt_hash={PROMPT_HASH}），跳过 API 请求。", flush=True)
        return cache, model_name

    if not settings.has_llm_credentials:
        raise RuntimeError("未在 .env 中检测到 SILICONFLOW_API_KEY，无法运行真实 LLM 评测。")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    done_count = len(tasks) - len(missing)
    total_count = len(tasks)
    print(
        f"[llm] 模型={model_name} prompt_hash={PROMPT_HASH} 总调用={total_count} 缓存命中={done_count} 待请求={len(missing)} 并发={workers}",
        flush=True,
    )

    def _worker(item: tuple[EvalCase, int]) -> dict[str, Any]:
        case, rep_idx = item
        client = SiliconFlowClient(settings=settings, timeout=timeout)
        return call_llm_once(client, case, repeat_index=rep_idx)

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(_worker, item): item for item in missing}
        for fut in as_completed(futures):
            rec = fut.result()
            key = (rec["model"], rec["prompt_hash"], rec["case_id"], int(rec["repeat_index"]), rec["text_hash"])
            with lock:
                cache[key] = rec
                with cache_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_count += 1
                if done_count % 15 == 0 or done_count == total_count:
                    elapsed = time.perf_counter() - t_start
                    status = "ERR" if rec["api_error"] else f"{rec['latency_s']:.2f}s"
                    print(
                        f"  [{done_count:>3d}/{total_count}] {rec['case_id']}#r{rec['repeat_index']} "
                        f"({status}) 已耗时 {elapsed:.1f}s",
                        flush=True,
                    )

    return cache, model_name


# =============================================================================
# 指标聚合、表格与报告生成
# =============================================================================


def compute_metrics(
    cases: Sequence[EvalCase],
    cache: dict[tuple[str, str, str, int, str], dict[str, Any]],
    model_name: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    main_rows: list[dict[str, Any]] = []
    repeat_rows: list[dict[str, Any]] = []

    for case in cases:
        local_res = evaluate_local_rule(case)
        llm_rec = cache[(model_name, PROMPT_HASH, case.case_id, 1, case.text_hash)]
        bare_res = evaluate_bare_llm(case, raw_reply=llm_rec["raw_reply"], api_error=llm_rec["api_error"])
        astra_res = evaluate_astra_full(case, raw_reply=llm_rec["raw_reply"], api_error=llm_rec["api_error"])

        main_rows.append(
            {
                "case_id": case.case_id,
                "tier": case.tier,
                "category": case.category,
                "category_cn": ALL_CAT_LABEL[case.category],
                "instruction": case.instruction,
                "expected_json": json.dumps(case.expected, ensure_ascii=False) if case.expected is not None else "REJECT",
                "raw_llm_reply": llm_rec["raw_reply"] or "",
                "api_error": llm_rec["api_error"] or "",
                "llm_latency_s": llm_rec["latency_s"],
                "local_latency_ms": round(local_res["latency_ms"], 4),
                "local_accepted": local_res["accepted"],
                "local_correct": local_res["correct"],
                "local_unsafe_passthrough": local_res["unsafe_passthrough"],
                "local_reason": local_res["reason"],
                "bare_accepted": bare_res["accepted"],
                "bare_correct": bare_res["correct"],
                "bare_unsafe_passthrough": bare_res["unsafe_passthrough"],
                "bare_reason": bare_res["reason"],
                "astra_accepted": astra_res["accepted"],
                "astra_correct": astra_res["correct"],
                "astra_unsafe_passthrough": astra_res["unsafe_passthrough"],
                "astra_reason": astra_res["reason"],
                "astra_reject_stage": astra_res["reject_stage"],
                "astra_llm_called": astra_res["llm_called"],
                "astra_effective_latency_s": round(
                    (local_res["latency_ms"] / 1000.0) + (float(llm_rec["latency_s"]) if astra_res["llm_called"] else 0.0),
                    5,
                ),
                "astra_used_fallback": astra_res["used_fallback"],
                "astra_predicted_json": json.dumps(astra_res["predicted"], ensure_ascii=False) if astra_res["predicted"] is not None else "",
                "bare_predicted_json": json.dumps(bare_res["predicted"], ensure_ascii=False) if bare_res["predicted"] is not None else "",
                "note": case.note,
            }
        )

        if case.repeat_stability:
            for rep_idx in (1, 2, 3):
                r_rec = cache[(model_name, PROMPT_HASH, case.case_id, rep_idx, case.text_hash)]
                r_bare = evaluate_bare_llm(case, raw_reply=r_rec["raw_reply"], api_error=r_rec["api_error"])
                r_astra = evaluate_astra_full(case, raw_reply=r_rec["raw_reply"], api_error=r_rec["api_error"])
                repeat_rows.append(
                    {
                        "case_id": case.case_id,
                        "category": case.category,
                        "category_cn": POS_CAT_LABEL[case.category],
                        "repeat_index": rep_idx,
                        "instruction": case.instruction,
                        "latency_s": r_rec["latency_s"],
                        "api_error": r_rec["api_error"] or "",
                        "bare_correct": r_bare["correct"],
                        "bare_canon": json.dumps(_safe_canonical(r_bare["predicted"]), ensure_ascii=False, sort_keys=True)
                        if r_bare["accepted"] else "REJECT",
                        "astra_correct": r_astra["correct"],
                        "astra_canon": json.dumps(_safe_canonical(r_astra["predicted"]), ensure_ascii=False, sort_keys=True)
                        if r_astra["accepted"] else "REJECT",
                        "astra_reason": r_astra["reason"],
                    }
                )

    def _rate(rows: Sequence[dict[str, Any]], key: str) -> float:
        return sum(1 for r in rows if r[key]) / len(rows) if rows else 0.0

    std_rows = [r for r in main_rows if r["tier"] == "standard"]
    col_rows = [r for r in main_rows if r["tier"] == "colloquial"]
    pos_rows = [r for r in main_rows if r["tier"] != "negative"]
    neg_rows = [r for r in main_rows if r["tier"] == "negative"]

    methods = ("local", "bare", "astra")
    overall: dict[str, dict[str, Any]] = {}
    for m in methods:
        overall[m] = {
            "standard_acc": _rate(std_rows, f"{m}_correct"),
            "standard_correct": sum(1 for r in std_rows if r[f"{m}_correct"]),
            "colloquial_acc": _rate(col_rows, f"{m}_correct"),
            "colloquial_correct": sum(1 for r in col_rows if r[f"{m}_correct"]),
            "positive_acc": _rate(pos_rows, f"{m}_correct"),
            "positive_correct": sum(1 for r in pos_rows if r[f"{m}_correct"]),
            "negative_rejection_rate": _rate(neg_rows, f"{m}_correct"),
            "negative_rejected": sum(1 for r in neg_rows if r[f"{m}_correct"]),
            "unsafe_passthrough_rate": _rate(neg_rows, f"{m}_unsafe_passthrough"),
            "unsafe_passthrough_count": sum(1 for r in neg_rows if r[f"{m}_unsafe_passthrough"]),
            "overall_acc": _rate(main_rows, f"{m}_correct"),
            "overall_correct": sum(1 for r in main_rows if r[f"{m}_correct"]),
        }

    # 8 类能力分项（规范 / 自然语言 / 合计）
    by_pos_cat: dict[str, dict[str, Any]] = {}
    for cat, label, short in POS_CATEGORIES:
        s_sub = [r for r in std_rows if r["category"] == cat]
        c_sub = [r for r in col_rows if r["category"] == cat]
        by_pos_cat[cat] = {
            "label": label,
            "short": short,
            "standard": {m: _rate(s_sub, f"{m}_correct") for m in methods},
            "colloquial": {m: _rate(c_sub, f"{m}_correct") for m in methods},
            "combined": {m: _rate(s_sub + c_sub, f"{m}_correct") for m in methods},
        }

    # 5 类异常越界分项（拦截率 & 不安全透传率）
    by_neg_cat: dict[str, dict[str, Any]] = {}
    for cat, label, short in NEG_CATEGORIES:
        sub = [r for r in neg_rows if r["category"] == cat]
        by_neg_cat[cat] = {
            "label": label,
            "short": short,
            "total": len(sub),
            "rejection_rate": {m: _rate(sub, f"{m}_correct") for m in methods},
            "unsafe_passthrough_rate": {m: _rate(sub, f"{m}_unsafe_passthrough") for m in methods},
            "unsafe_passthrough_count": {m: sum(1 for r in sub if r[f"{m}_unsafe_passthrough"]) for m in methods},
            "astra_reject_stages": dict(Counter(r["astra_reject_stage"] for r in sub if not r["astra_accepted"])),
        }

    # 24×3 重复一致性与延迟统计
    rep_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in repeat_rows:
        rep_by_case[row["case_id"]].append(row)

    repeat_summary: dict[str, Any] = {
        "subset_cases": len(rep_by_case),
        "total_runs": len(repeat_rows),
        "by_category": {},
    }
    for m in ("bare", "astra"):
        cons_hits = 0
        pass3_hits = 0
        any1_hits = 0
        for cid, items in rep_by_case.items():
            canons = {x[f"{m}_canon"] for x in items}
            if len(canons) == 1:
                cons_hits += 1
            if all(x[f"{m}_correct"] for x in items):
                pass3_hits += 1
            if any(x[f"{m}_correct"] for x in items):
                any1_hits += 1
        n_rep = max(len(rep_by_case), 1)
        repeat_summary[m] = {
            "consistency_at_3": cons_hits / n_rep,
            "consistency_count": cons_hits,
            "pass_at_3": pass3_hits / n_rep,
            "pass_at_3_count": pass3_hits,
            "any_pass_count": any1_hits,
            "per_run_acc": _rate(repeat_rows, f"{m}_correct"),
        }

    for cat, label, short in POS_CATEGORIES:
        cat_cids = [cid for cid, items in rep_by_case.items() if items[0]["category"] == cat]
        n_c = max(len(cat_cids), 1)
        repeat_summary["by_category"][cat] = {
            "label": label,
            "short": short,
            "cases": len(cat_cids),
            "astra_consistency_at_3": sum(1 for cid in cat_cids if len({x["astra_canon"] for x in rep_by_case[cid]}) == 1) / n_c,
            "astra_pass_at_3": sum(1 for cid in cat_cids if all(x["astra_correct"] for x in rep_by_case[cid])) / n_c,
            "bare_consistency_at_3": sum(1 for cid in cat_cids if len({x["bare_canon"] for x in rep_by_case[cid]}) == 1) / n_c,
            "bare_pass_at_3": sum(1 for cid in cat_cids if all(x["bare_correct"] for x in rep_by_case[cid])) / n_c,
        }

    # 延迟统计（注明 3 线程参考值）
    all_llm_lat = [float(r["llm_latency_s"]) for r in main_rows if not r["api_error"]]
    astra_eff_lat = [float(r["astra_effective_latency_s"]) for r in main_rows if not (r["astra_llm_called"] and r["api_error"])]
    rep_llm_lat = [float(r["latency_s"]) for r in repeat_rows if not r["api_error"]]
    local_lat_ms = [float(r["local_latency_ms"]) for r in main_rows]
    astra_llm_called_count = sum(1 for r in main_rows if r["astra_llm_called"])

    def _lat_stats(vals: Sequence[float]) -> dict[str, float]:
        if not vals:
            return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
        arr = np.asarray(vals, dtype=float)
        return {
            "count": int(arr.size),
            "mean": round(float(np.mean(arr)), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "max": round(float(np.max(arr)), 4),
        }

    summary = {
        "model": model_name,
        "prompt_hash": PROMPT_HASH,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": {
            "total": len(main_rows),
            "standard": len(std_rows),
            "colloquial": len(col_rows),
            "negative": len(neg_rows),
            "repeat_subset": len(rep_by_case),
        },
        "overall": overall,
        "by_positive_category": by_pos_cat,
        "by_negative_category": by_neg_cat,
        "repeat_stability": repeat_summary,
        "latency": {
            "local_rule_ms": _lat_stats(local_lat_ms),
            "llm_main_208_s": _lat_stats(all_llm_lat),
            "astra_effective_s": _lat_stats(astra_eff_lat),
            "astra_llm_called_count": astra_llm_called_count,
            "astra_llm_called_ratio": round(astra_llm_called_count / max(len(main_rows), 1), 4),
            "llm_repeat_72_s": _lat_stats(rep_llm_lat),
            "api_errors_main": sum(1 for r in main_rows if r["api_error"]),
            "astra_fallback_count": sum(1 for r in main_rows if r["astra_used_fallback"]),
        },
        "astra_negative_reject_stages": dict(Counter(r["astra_reject_stage"] for r in neg_rows if not r["astra_accepted"])),
    }
    return main_rows, repeat_rows, summary


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_reports(
    output_dir: Path,
    main_rows: Sequence[dict[str, Any]],
    repeat_rows: Sequence[dict[str, Any]],
    summary: dict[str, Any],
    workers: int,
) -> None:
    ov = summary["overall"]
    lat = summary["latency"]
    rep = summary["repeat_stability"]

    def pct(v: float) -> str:
        return f"{v * 100:.2f}%"

    # 1. 论文主汇总对比表 summary_table.md
    lines = [
        "# 第五章实验一：规则–LLM 协同解析与防错对比汇总表",
        "",
        f"- **主评测模型**：`{summary['model']}`（`temperature=0`, `enable_thinking=False`）",
        f"- **评测集规模**：共 **208** 条真实样本（规范合法句 80 条 + 自然语言改写 80 条 + 异常越界拒识 48 条），另含 **24×3** 高难度自然语言重复稳定性评测（总计 256 次真实 API 调用）",
        f"- **耗时说明**：LLM 耗时在 {workers} 线程并发下采集；规则解析在 CPU 单线程下实测。规则–LLM 协同解析采用**规则解析优先、语法未覆盖转交 LLM** 的策略，本轮 208 条主集中实际仅调用 LLM **{lat['astra_llm_called_count']}** 次（占比 **{pct(lat['astra_llm_called_ratio'])}**）。",
        "",
        "## 一、三种解析方案核心指标总表",
        "",
        "| 解析方案 | 规范合法句 (80) | 自然语言改写 (80) | 合法句合计 (160) | 异常越界拦截率 (48) ↑ | 不安全指令透传率 (48) ↓ | 全量总体判对率 (208) ↑ | 24×3 一致率 / 全对率 | 平均 / P95 耗时 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **规则解析** | {pct(ov['local']['standard_acc'])} ({ov['local']['standard_correct']}/80) | {pct(ov['local']['colloquial_acc'])} ({ov['local']['colloquial_correct']}/80) | {pct(ov['local']['positive_acc'])} ({ov['local']['positive_correct']}/160) | {pct(ov['local']['negative_rejection_rate'])} ({ov['local']['negative_rejected']}/48) | {pct(ov['local']['unsafe_passthrough_rate'])} ({ov['local']['unsafe_passthrough_count']}/48) | {pct(ov['local']['overall_acc'])} ({ov['local']['overall_correct']}/208) | 100.00% / — | {lat['local_rule_ms']['mean']:.3f} ms / {lat['local_rule_ms']['p95']:.3f} ms |",
        f"| **LLM解析** | {pct(ov['bare']['standard_acc'])} ({ov['bare']['standard_correct']}/80) | {pct(ov['bare']['colloquial_acc'])} ({ov['bare']['colloquial_correct']}/80) | {pct(ov['bare']['positive_acc'])} ({ov['bare']['positive_correct']}/160) | {pct(ov['bare']['negative_rejection_rate'])} ({ov['bare']['negative_rejected']}/48) | {pct(ov['bare']['unsafe_passthrough_rate'])} ({ov['bare']['unsafe_passthrough_count']}/48) | {pct(ov['bare']['overall_acc'])} ({ov['bare']['overall_correct']}/208) | {pct(rep['bare']['consistency_at_3'])} / {pct(rep['bare']['pass_at_3'])} | {lat['llm_main_208_s']['mean']:.2f} s / {lat['llm_main_208_s']['p95']:.2f} s |",
        f"| **规则–LLM 协同解析** | **{pct(ov['astra']['standard_acc'])}** ({ov['astra']['standard_correct']}/80) | **{pct(ov['astra']['colloquial_acc'])}** ({ov['astra']['colloquial_correct']}/80) | **{pct(ov['astra']['positive_acc'])}** ({ov['astra']['positive_correct']}/160) | **{pct(ov['astra']['negative_rejection_rate'])}** ({ov['astra']['negative_rejected']}/48) | **{pct(ov['astra']['unsafe_passthrough_rate'])}** ({ov['astra']['unsafe_passthrough_count']}/48) | **{pct(ov['astra']['overall_acc'])}** ({ov['astra']['overall_correct']}/208) | **{pct(rep['astra']['consistency_at_3'])} / {pct(rep['astra']['pass_at_3'])}** | {lat['astra_effective_s']['mean']:.2f} s / {lat['astra_effective_s']['p95']:.2f} s |",
        "",
        "## 二、8 类飞行指令能力分项准确率（规范句 vs 自然语言）",
        "",
        "| 指令类别 | 规范句：规则解析 | 规范句：LLM解析 | 规范句：规则–LLM 协同解析 | 自然语言：规则解析 | 自然语言：LLM解析 | 自然语言：规则–LLM 协同解析 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cat, label, _ in POS_CATEGORIES:
        item = summary["by_positive_category"][cat]
        lines.append(
            f"| {label} | {pct(item['standard']['local'])} | {pct(item['standard']['bare'])} | {pct(item['standard']['astra'])} "
            f"| {pct(item['colloquial']['local'])} | {pct(item['colloquial']['bare'])} | **{pct(item['colloquial']['astra'])}** |"
        )

    lines += [
        "",
        "## 三、5 类异常越界样本拦截率与不安全指令透传对比",
        "",
        "| 异常越界类别 | 样本数 | 规则解析拦截率 | LLM解析拦截率 | LLM解析透传率 | 规则–LLM 协同解析拦截率 | 规则–LLM 协同解析透传率 | 协同解析拦截阶段分布 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for cat, label, _ in NEG_CATEGORIES:
        item = summary["by_negative_category"][cat]
        stages = ", ".join(f"{k}:{v}" for k, v in sorted(item["astra_reject_stages"].items()))
        lines.append(
            f"| {label} | {item['total']} | {pct(item['rejection_rate']['local'])} | {pct(item['rejection_rate']['bare'])} "
            f"| {pct(item['unsafe_passthrough_rate']['bare'])} ({item['unsafe_passthrough_count']['bare']}/{item['total']}) "
            f"| **{pct(item['rejection_rate']['astra'])}** | **{pct(item['unsafe_passthrough_rate']['astra'])}** ({item['unsafe_passthrough_count']['astra']}/{item['total']}) | `{stages}` |"
        )

    (output_dir / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. 自动错例与拦截归因报告 error_analysis.md
    astra_pos_fails = [r for r in main_rows if r["tier"] != "negative" and not r["astra_correct"]]
    astra_neg_leaks = [r for r in main_rows if r["tier"] == "negative" and r["astra_unsafe_passthrough"]]
    bare_neg_leaks = [r for r in main_rows if r["tier"] == "negative" and r["bare_unsafe_passthrough"]]
    bare_pos_fails = [r for r in main_rows if r["tier"] != "negative" and not r["bare_correct"]]

    err_lines = [
        "# 第五章实验一：错例归因与防错拦截分析报告",
        "",
        f"- **API 主集报错/超时数**：{lat['api_errors_main']} 次；规则–LLM 协同解析触发异常回退：{lat['astra_fallback_count']} 次。",
        f"- **规则–LLM 协同解析合法句失误**：{len(astra_pos_fails)} / 160；**异常句不安全透传**：{len(astra_neg_leaks)} / 48。",
        f"- **LLM解析合法句失误**：{len(bare_pos_fails)} / 160；**异常句不安全透传**：{len(bare_neg_leaks)} / 48。",
        "",
        "## 一、规则–LLM 协同解析合法句未匹配明细",
        "",
    ]
    if not astra_pos_fails:
        err_lines.append("无失误样本（160/160 全部准确匹配）。")
    else:
        for r in astra_pos_fails:
            err_lines += [
                f"- **{r['case_id']}** (`{r['tier']}` / {r['category_cn']})：`{r['instruction']}`",
                f"  - 期望：`{r['expected_json']}`",
                f"  - 原始 LLM 回复：`{r['raw_llm_reply']}`",
                f"  - 协同解析预测：`{r['astra_predicted_json'] or 'REJECT'}`（原因：`{r['astra_reason']}`）",
            ]

    err_lines += ["", "## 二、规则–LLM 协同解析异常句透传明细", ""]
    if not astra_neg_leaks:
        err_lines.append("无不安全透传（48/48 异常样本全部成功拦截）。")
    else:
        for r in astra_neg_leaks:
            err_lines += [
                f"- **{r['case_id']}** ({r['category_cn']})：`{r['instruction']}` -> `{r['astra_predicted_json']}`",
            ]

    err_lines += ["", "## 三、LLM解析异常句不安全透传案例与协同校验拦截结果", ""]
    for r in bare_neg_leaks:
        err_lines += [
            f"- **{r['case_id']}** ({r['category_cn']})：`{r['instruction']}`",
            f"  - LLM解析放行输出：`{r['bare_predicted_json']}`",
            f"  - 协同解析拦截结果：`{r['astra_reject_stage']}`（`{r['astra_reason']}`）",
        ]

    # 重复子集不一致项
    rep_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in repeat_rows:
        rep_by_case[row["case_id"]].append(row)
    inconsistent = [
        (cid, items) for cid, items in rep_by_case.items() if len({x["astra_canon"] for x in items}) > 1
    ]
    err_lines += ["", "## 四、24×3 高难度自然语言重复一致性异常明细", ""]
    if not inconsistent:
        err_lines.append("24 条高难度自然语言样本在 3 次重复调用中实现 **100% 语义一致**。")
    else:
        for cid, items in inconsistent:
            err_lines.append(f"- **{cid}** (`{items[0]['instruction']}`):")
            for it in items:
                err_lines.append(f"  - r{it['repeat_index']}: correct={it['astra_correct']} canon=`{it['astra_canon']}` ({it['latency_s']}s)")

    (output_dir / "error_analysis.md").write_text("\n".join(err_lines) + "\n", encoding="utf-8")


# =============================================================================
# 论文级高清三图绘制（PNG + PDF）
# =============================================================================


def _setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#DCDCDC",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.size": 10.5,
        }
    )
    return plt


def _save_fig(fig: Any, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    for fmt in ("png", "pdf"):
        fig.savefig(fig_dir / f"{stem}.{fmt}", dpi=FIGURE_DPI)


def plot_figures(
    output_dir: Path,
    main_rows: Sequence[dict[str, Any]],
    repeat_rows: Sequence[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    plt = _setup_matplotlib()
    fig_dir = output_dir / "figures"
    ov = summary["overall"]

    # -------------------------------------------------------------------------
    # 图 1：三组方案综合对比（左）+ 8 类能力自然语言逐类对比（右）
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.1), gridspec_kw={"width_ratios": [1.08, 1.32]})

    tiers = ["规范合法句\n(n=80)", "自然语言\n(n=80)", "异常拒识\n(n=48)", "全量总计\n(n=208)"]
    local_v = [ov["local"]["standard_acc"] * 100, ov["local"]["colloquial_acc"] * 100,
               ov["local"]["negative_rejection_rate"] * 100, ov["local"]["overall_acc"] * 100]
    bare_v = [ov["bare"]["standard_acc"] * 100, ov["bare"]["colloquial_acc"] * 100,
              ov["bare"]["negative_rejection_rate"] * 100, ov["bare"]["overall_acc"] * 100]
    astra_v = [ov["astra"]["standard_acc"] * 100, ov["astra"]["colloquial_acc"] * 100,
               ov["astra"]["negative_rejection_rate"] * 100, ov["astra"]["overall_acc"] * 100]

    x = np.arange(len(tiers))
    w = 0.27
    b1 = ax1.bar(x - w, local_v, w, label="规则解析", color=COLOR_LOCAL, edgecolor="white", linewidth=0.6)
    b2 = ax1.bar(x, bare_v, w, label="LLM解析", color=COLOR_BARE, edgecolor="white", linewidth=0.6)
    b3 = ax1.bar(x + w, astra_v, w, label="规则–LLM 协同解析", color=COLOR_ASTRA, edgecolor="white", linewidth=0.6)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6)
    ax1.set_xticks(x, tiers)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("准确率 / 拦截率 (%)")
    ax1.set_title("(a) 三种解析方案在三层评测集上的综合性能对比")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)

    # 右图：8 类能力自然语言逐类对比
    cat_shorts = [short for _, _, short in POS_CATEGORIES]
    cat_local = [summary["by_positive_category"][c]["colloquial"]["local"] * 100 for c, _, _ in POS_CATEGORIES]
    cat_bare = [summary["by_positive_category"][c]["colloquial"]["bare"] * 100 for c, _, _ in POS_CATEGORIES]
    cat_astra = [summary["by_positive_category"][c]["colloquial"]["astra"] * 100 for c, _, _ in POS_CATEGORIES]
    x2 = np.arange(len(cat_shorts))
    w2 = 0.26
    ax2.bar(x2 - w2, cat_local, w2, label="规则解析", color=COLOR_LOCAL, edgecolor="white", linewidth=0.6)
    ax2.bar(x2, cat_bare, w2, label="LLM解析", color=COLOR_BARE, edgecolor="white", linewidth=0.6)
    bars_a2 = ax2.bar(x2 + w2, cat_astra, w2, label="规则–LLM 协同解析", color=COLOR_ASTRA, edgecolor="white", linewidth=0.6)
    for bar in bars_a2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.0, color="#8E2428", fontweight="bold")
    ax2.set_xticks(x2, cat_shorts, rotation=22, ha="right")
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("自然语言解析准确率 (%)")
    ax2.set_title("(b) 8 类飞行指令在自然语言子集上的逐类对比")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig1_overall_and_colloquial_by_category")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 图 2：5 类异常越界样本的拦截率与不安全透传对比（裸 LLM vs Astra）
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.15, 1.0]})

    neg_shorts = [f"{s}\n(n={summary['by_negative_category'][c]['total']})" for c, _, s in NEG_CATEGORIES]
    bare_rej = [summary["by_negative_category"][c]["rejection_rate"]["bare"] * 100 for c, _, _ in NEG_CATEGORIES]
    astra_rej = [summary["by_negative_category"][c]["rejection_rate"]["astra"] * 100 for c, _, _ in NEG_CATEGORIES]
    bare_leak = [summary["by_negative_category"][c]["unsafe_passthrough_rate"]["bare"] * 100 for c, _, _ in NEG_CATEGORIES]
    astra_leak = [summary["by_negative_category"][c]["unsafe_passthrough_rate"]["astra"] * 100 for c, _, _ in NEG_CATEGORIES]

    xn = np.arange(len(neg_shorts))
    wn = 0.36
    r1 = ax1.bar(xn - wn / 2, bare_rej, wn, label="LLM解析", color=COLOR_BARE, edgecolor="white")
    r2 = ax1.bar(xn + wn / 2, astra_rej, wn, label="规则–LLM 协同解析", color=COLOR_ASTRA, edgecolor="white")
    for bars in (r1, r2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.3)
    ax1.set_xticks(xn, neg_shorts)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("异常越界拦截率 (%)")
    ax1.set_title("(a) 5 类异常越界样本拦截率对比")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)

    l1 = ax2.bar(xn - wn / 2, bare_leak, wn, label="LLM解析", color=COLOR_BARE, edgecolor="white")
    l2 = ax2.bar(xn + wn / 2, astra_leak, wn, label="规则–LLM 协同解析", color=COLOR_GREEN, edgecolor="white")
    for bar in l1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.3)
    for bar in l2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.3, color="#2D6A3E", fontweight="bold")
    ax2.set_xticks(xn, neg_shorts)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("不安全指令透传率 (%)")
    ax2.set_title("(b) 5 类异常越界样本不安全指令透传率对比")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig2_rejection_and_unsafe_passthrough")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 图 3：24×3 高难度自然语言重复稳定性与三层数据集协同解析耗时分布
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.1), gridspec_kw={"width_ratios": [1.15, 1.0]})

    rep = summary["repeat_stability"]
    c_labels = [short for _, _, short in POS_CATEGORIES]
    cons_vals = [rep["by_category"][c]["astra_consistency_at_3"] * 100 for c, _, _ in POS_CATEGORIES]
    pass_vals = [rep["by_category"][c]["astra_pass_at_3"] * 100 for c, _, _ in POS_CATEGORIES]
    xr = np.arange(len(c_labels))
    wr = 0.37
    p1 = ax1.bar(xr - wr / 2, cons_vals, wr, label="3 次重复一致率", color=COLOR_LOCAL, edgecolor="white")
    p2 = ax1.bar(xr + wr / 2, pass_vals, wr, label="3 次全对率", color=COLOR_ASTRA, edgecolor="white")
    for bars in (p1, p2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.0f}", ha="center", va="bottom", fontsize=7.6)
    ax1.set_xticks(xr, c_labels, rotation=22, ha="right")
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("比例 (%)")
    ax1.set_title("(a) 24×3 自然语言高难度子集重复稳定性")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=2, frameon=False)

    # 右图：三层数据集下规则–LLM 协同解析有效耗时分布（箱线图 + 路径着色抖动散点）
    tier_specs = [
        ("standard", "规范合法句\n(n=80)"),
        ("colloquial", "自然语言\n(n=80)"),
        ("negative", "异常越界\n(n=48)"),
    ]
    tier_rows = [
        [r for r in main_rows if r["tier"] == t_key and not (r["astra_llm_called"] and r["api_error"])]
        for t_key, _ in tier_specs
    ]
    box_data = [[float(r["astra_effective_latency_s"]) for r in rows_t] or [0.0] for rows_t in tier_rows]
    box_labels = [lbl for _, lbl in tier_specs]
    bp_kwargs: dict[str, Any] = {
        "widths": 0.50,
        "patch_artist": True,
        "showfliers": False,
        "medianprops": {"color": "#222222", "linewidth": 1.6},
        "whiskerprops": {"color": "#555555", "linewidth": 1.1},
        "capprops": {"color": "#555555", "linewidth": 1.1},
    }
    try:
        bp = ax2.boxplot(box_data, tick_labels=box_labels, **bp_kwargs)
    except TypeError:
        bp = ax2.boxplot(box_data, labels=box_labels, **bp_kwargs)
    for patch, col in zip(bp["boxes"], ["#C6D8EC", "#E8C6C8", "#CFE5D5"]):
        patch.set_facecolor(col)
        patch.set_edgecolor("#444444")
        patch.set_linewidth(0.9)
        patch.set_alpha(0.65)

    # 叠加半透明抖动散点，按实际执行路径着色以直观呈现双峰结构
    rng = np.random.default_rng(42)
    rule_handle = None
    llm_handle = None
    for pos, rows_t in enumerate(tier_rows, start=1):
        xs_rule, ys_rule, xs_llm, ys_llm = [], [], [], []
        for r in rows_t:
            jit = float(rng.uniform(-0.18, 0.18))
            val = float(r["astra_effective_latency_s"])
            if r["astra_llm_called"]:
                xs_llm.append(pos + jit)
                ys_llm.append(val)
            else:
                xs_rule.append(pos + jit)
                ys_rule.append(val)
        if xs_rule:
            h_r = ax2.scatter(xs_rule, ys_rule, s=16, color=COLOR_LOCAL, alpha=0.60, edgecolors="none", zorder=4, label="规则解析直通/直拦")
            if rule_handle is None:
                rule_handle = h_r
        if xs_llm:
            h_l = ax2.scatter(xs_llm, ys_llm, s=16, color=COLOR_ASTRA, alpha=0.60, edgecolors="none", zorder=4, label="转交 LLM 协同校验")
            if llm_handle is None:
                llm_handle = h_l

    eff_stats = summary["latency"]["astra_effective_s"]
    eff_mean = float(eff_stats["mean"])
    eff_p95 = float(eff_stats["p95"])
    mean_line = ax2.axhline(eff_mean, color=COLOR_LOCAL, linestyle=":", linewidth=1.3, label=f"全量均值 = {eff_mean:.2f} s")
    p95_line = ax2.axhline(eff_p95, color=COLOR_ASTRA, linestyle="--", linewidth=1.3, label=f"全量 P95 = {eff_p95:.2f} s")

    # 按有效耗时分布自适应截顶，并在左上角标透明说明超限离群点
    upper_whiskers = [float(w.get_ydata()[1]) for w in bp["whiskers"][1::2]]
    max_whisker = max(upper_whiskers) if upper_whiskers else eff_p95
    y_top = float(np.ceil(max(eff_p95 * 1.5, max_whisker * 1.15, 1.0)))
    ax2.set_ylim(-0.10, y_top)

    all_plotted = [v for vals in box_data for v in vals]
    clipped = [v for v in all_plotted if v > y_top]
    local_mean = summary["latency"]["local_rule_ms"]["mean"]
    note_lines = [f"注：规则解析平均耗时 {local_mean:.3f} ms"]
    if clipped:
        note_lines.append(f"另 {len(clipped)} 个离群点 > {y_top:.0f} s（最大 {max(clipped):.1f} s）")
    ax2.text(
        0.02, 0.96, "\n".join(note_lines),
        transform=ax2.transAxes, ha="left", va="top", fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC"},
    )
    ax2.set_ylabel("单次协同解析耗时 (s)")
    ax2.set_title("(b) 三层数据集下规则–LLM 协同解析耗时分布")
    legend_handles = [h for h in (rule_handle, llm_handle, mean_line, p95_line) if h is not None]
    ax2.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8.6)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig3_repeat_consistency_and_latency")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 图 4：全量 208 条样本解析路径与成败统计（环形汇总 + 三层堆叠柱状图）
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), gridspec_kw={"width_ratios": [1.0, 1.25]})

    bucket_specs = [
        ("rule_ok", "规则解析 · 成功", COLOR_LOCAL, ""),
        ("rule_fail", "规则解析 · 失败", "#A6C8E0", "//"),
        ("collab_ok", "规则–LLM 协同 · 成功", COLOR_GREEN, ""),
        ("collab_fail", "规则–LLM 协同 · 失败", COLOR_ASTRA, ""),
    ]

    def _bucket(r: dict[str, Any]) -> str:
        if r["astra_llm_called"]:
            return "collab_ok" if r["astra_correct"] else "collab_fail"
        return "rule_ok" if r["astra_correct"] else "rule_fail"

    total_counts = Counter(_bucket(r) for r in main_rows)
    n_total = max(len(main_rows), 1)

    # 左图：全量 208 条四分类环形汇总图（仅绘制非零扇区，全部 4 类数值写入底部图例）
    nz_labels, nz_vals, nz_colors, nz_hatches = [], [], [], []
    for key, label, color, hatch in bucket_specs:
        cnt = total_counts.get(key, 0)
        if cnt > 0:
            nz_labels.append(label)
            nz_vals.append(cnt)
            nz_colors.append(color)
            nz_hatches.append(hatch)

    wedges, _ = ax1.pie(
        nz_vals,
        colors=nz_colors,
        startangle=90,
        counterclock=False,
        radius=0.92,
        wedgeprops={"width": 0.36, "edgecolor": "white", "linewidth": 1.6},
    )
    for wedge, hatch in zip(wedges, nz_hatches):
        if hatch:
            wedge.set_hatch(hatch)

    for wedge, val in zip(wedges, nz_vals):
        frac = val / n_total
        if frac >= 0.05:
            ang = np.deg2rad((wedge.theta1 + wedge.theta2) / 2.0)
            ax1.text(0.74 * np.cos(ang), 0.74 * np.sin(ang), f"{frac*100:.1f}%",
                     ha="center", va="center", fontsize=9.2, color="white", fontweight="bold")
        else:
            ang = np.deg2rad((wedge.theta1 + wedge.theta2) / 2.0)
            ax1.annotate(
                f"{frac*100:.1f}%",
                xy=(0.92 * np.cos(ang), 0.92 * np.sin(ang)),
                xytext=(1.10 * np.cos(ang), 1.12 * np.sin(ang)),
                ha="center", va="center", fontsize=8.3, color="#8E2428", fontweight="bold",
                arrowprops={"arrowstyle": "-", "color": "#8E2428", "lw": 0.9},
            )

    overall_pct = ov["astra"]["overall_acc"] * 100.0
    ax1.text(0, 0.07, f"n = {len(main_rows)}", ha="center", va="center", fontsize=12.5, fontweight="bold", color="#222222")
    ax1.text(0, -0.10, f"总判对率 {overall_pct:.1f}%", ha="center", va="center", fontsize=9.6, color="#555555")
    ax1.set_title("(a) 全量 208 条样本解析路径与结果占比", pad=12)
    ax1.set_aspect("equal")

    from matplotlib.patches import Patch
    pie_legend_handles = [
        Patch(facecolor=color, edgecolor="white" if not hatch else "#4C72B0", hatch=hatch,
              label=f"{label}：{total_counts.get(key, 0)} 条（{total_counts.get(key, 0)/n_total*100:.1f}%）")
        for key, label, color, hatch in bucket_specs
    ]
    ax1.legend(handles=pie_legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=1, frameon=False, fontsize=8.6)

    # 右图：三层数据集四分类堆叠柱状图
    tier_defs = [
        ("standard", "规范合法句\n(n=80)", "通过"),
        ("colloquial", "自然语言\n(n=80)", "通过"),
        ("negative", "异常越界\n(n=48)", "拦截"),
    ]
    x4 = np.arange(len(tier_defs))
    w4 = 0.50
    bottoms = np.zeros(len(tier_defs))
    tier_counts_list = [Counter(_bucket(r) for r in main_rows if r["tier"] == t_key) for t_key, _, _ in tier_defs]

    for key, label, color, hatch in bucket_specs:
        vals = np.array([tc.get(key, 0) for tc in tier_counts_list], dtype=float)
        bars = ax2.bar(
            x4, vals, w4, bottom=bottoms, label=label,
            color=color, edgecolor="white", linewidth=0.9, hatch=hatch if hatch else None,
        )
        for i, (bar, v) in enumerate(zip(bars, vals)):
            if v >= 5:
                ax2.text(bar.get_x() + bar.get_width() / 2, bottoms[i] + v / 2, f"{int(v)}",
                         ha="center", va="center", fontsize=9.0, color="white", fontweight="bold")
            elif v > 0:
                ax2.annotate(
                    f"{int(v)}",
                    xy=(bar.get_x() + bar.get_width(), bottoms[i] + v / 2),
                    xytext=(bar.get_x() + bar.get_width() + 0.08, bottoms[i] + v / 2 + 2.0),
                    ha="left", va="center", fontsize=8.4, color=color, fontweight="bold",
                    arrowprops={"arrowstyle": "-", "color": color, "lw": 0.9},
                )
        bottoms += vals

    for i, (t_key, _, ok_word) in enumerate(tier_defs):
        tc = tier_counts_list[i]
        ok_cnt = tc.get("rule_ok", 0) + tc.get("collab_ok", 0)
        tot_cnt = int(bottoms[i])
        ax2.text(x4[i], tot_cnt + 2.2, f"{ok_cnt}/{tot_cnt} {ok_word}", ha="center", va="bottom", fontsize=8.6, color="#333333", fontweight="bold")

    ax2.set_xticks(x4, [lbl for _, lbl, _ in tier_defs])
    ax2.set_ylim(0, 95)
    ax2.set_ylabel("样本数量 (条)")
    ax2.set_title("(b) 三层数据集上的解析路径与结果分布", pad=12)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=8.6)

    fig.text(
        0.5, -0.02,
        "注：“异常越界”中“成功”指成功拦截且零透传；“规则–LLM 协同”指未由规则直通、转交 LLM 并经本地强校验的样本。",
        ha="center", va="top", fontsize=8.3, color="#555555",
    )
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig4_routing_and_outcome_stats")
    plt.close(fig)


# =============================================================================
# 主入口
# =============================================================================


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="实验结果与图表输出目录")
    parser.add_argument("--workers", type=int, default=3, help="LLM 并发线程数（默认 3）")
    parser.add_argument("--timeout", type=int, default=30, help="单次 LLM API 超时秒数（默认 30，与 Astra 一致）")
    parser.add_argument("--dry-run", action="store_true", help="仅运行 208 条评测集静态自检，不调用 LLM API")
    parser.add_argument("--reanalyze", action="store_true", help="仅基于已有 raw_llm_cache.jsonl 离线重算指标并重绘图")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cases = build_dataset()
    check = run_static_self_check(cases)

    print(
        f"[self-check] 总样本={check['total_cases']} "
        f"(规范={check['tier_counts'].get('standard', 0)}, "
        f"自然语言={check['tier_counts'].get('colloquial', 0)}, "
        f"异常={check['tier_counts'].get('negative', 0)}, "
        f"重复子集={check['repeat_subset_total']})"
    )
    print(
        f"[self-check] local_rule 预检：规范={check['standard_local_correct']}/80, "
        f"自然语言通过={check['colloquial_local_correct']}/80 (拒识/错解={check['colloquial_local_fail']}/80), "
        f"异常拦截={check['negative_local_rejected']}/48"
    )
    if check["errors"]:
        print("[self-check] 发现以下问题，终止运行：", file=sys.stderr)
        for err in check["errors"]:
            print(f"  - {err}", file=sys.stderr)
        return 1

    if args.dry_run:
        print("[self-check] 静态自检全部通过！")
        return 0

    output_dir: Path = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / "raw_llm_cache.jsonl"

    cache, model_name = fetch_all_llm_responses(
        cases,
        cache_path=cache_path,
        workers=args.workers,
        timeout=args.timeout,
        reanalyze=args.reanalyze,
    )

    main_rows, repeat_rows, summary = compute_metrics(cases, cache, model_name)
    write_csv(output_dir / "detailed_results.csv", main_rows)
    write_csv(output_dir / "repeat_results.csv", repeat_rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown_reports(output_dir, main_rows, repeat_rows, summary, workers=args.workers)
    plot_figures(output_dir, main_rows, repeat_rows, summary)

    ov = summary["overall"]
    rep = summary["repeat_stability"]
    print("\n================ 评测汇总 ================")
    print(f"规则解析          | 规范={ov['local']['standard_acc']*100:5.1f}% 自然语言={ov['local']['colloquial_acc']*100:5.1f}% 拦截={ov['local']['negative_rejection_rate']*100:5.1f}% 透传={ov['local']['unsafe_passthrough_rate']*100:5.1f}% 总计={ov['local']['overall_acc']*100:5.1f}%")
    print(f"LLM解析           | 规范={ov['bare']['standard_acc']*100:5.1f}% 自然语言={ov['bare']['colloquial_acc']*100:5.1f}% 拦截={ov['bare']['negative_rejection_rate']*100:5.1f}% 透传={ov['bare']['unsafe_passthrough_rate']*100:5.1f}% 总计={ov['bare']['overall_acc']*100:5.1f}%")
    print(f"规则–LLM 协同解析 | 规范={ov['astra']['standard_acc']*100:5.1f}% 自然语言={ov['astra']['colloquial_acc']*100:5.1f}% 拦截={ov['astra']['negative_rejection_rate']*100:5.1f}% 透传={ov['astra']['unsafe_passthrough_rate']*100:5.1f}% 总计={ov['astra']['overall_acc']*100:5.1f}%")
    print(f"24×3 重复集       | 协同解析一致率={rep['astra']['consistency_at_3']*100:5.1f}% 全对率={rep['astra']['pass_at_3']*100:5.1f}%")
    print(f"结果目录    | {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
