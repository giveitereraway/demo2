#!/usr/bin/env python
"""
第五章实验三：双层航电安全护栏（apply_avionics_safety_guardrail）安全覆盖实验。

包含两层互补验证（不修改现有护栏实现，直接评测现役代码）：
1. 静态边界与优先级用例矩阵（60 例）：
   - 飞行包线子目标护栏（42 例）：低空危险拉起、低空警戒禁俯冲、高空升限封顶、
     低速防失速补油、近距高速防过冲、多险情复合优先级及正常飞行零误介入；
   - 火控包线护栏（18 例）：无武器、非存活、余弹耗尽、冷却期、超射程、超离轴角
     及合法发射放行与多违例优先级。
2. JSBSim 动态险情闭环对照（5 组 × {护栏开启, 护栏关闭} = 10 次真实物理仿真）：
   - S1 低空俯冲防撞地（故障注入强俯冲+大滚转）
   - S2 低速防失速补油（故障注入持续减速+大仰角爬升）
   - S3 高空升限封顶（故障注入越界持续爬升）
   - S4 近距高速逼近防过冲（故障注入近距高闭合率加速）
   - S5 正常巡航零误介入对照（真实 KEEP 策略自主跟飞，无故障注入）

输出目录：experiments/results/chapter_5/safety_override_eval/
运行命令：
    python experiments/chapter5_safety_override_eval.py
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.nl_sim_engine import (
    DEFAULT_LOWLEVEL_MODEL,
    LEADER_ALTITUDE_FT,
    LEADER_SPEED_MPS,
    ORIGIN,
    PHYSICS_HZ,
    DECISION_STEPS,
    NLJSBSimSession,
    NLSimConfig,
    resolve_lowlevel_for_model,
)
from agent_system.tactical_safety import (
    AvionicsSafetyResult,
    AvionicsSafetyState,
    FLIGHT_REASON_LABELS,
    WEAPON_REASON_LABELS,
    apply_avionics_safety_guardrail,
    avionics_state_from_env,
)
from dogfight2.leader_pid import LEADER_ACTION_VARS
from envs.JSBSim.core.catalog import Catalog as c
from envs.JSBSim.utils.utils import NEU2LLA


DEFAULT_OUTPUT_DIR = REPO_ROOT / "experiments" / "results" / "chapter_5" / "safety_override_eval"
DEFAULT_KEEP_CANDIDATE = (
    REPO_ROOT
    / "scripts/results/SingleCombat/1v1/NoWeapon/HierarchySelfplay"
    / "keep_1v1_hier_spo-igru_radar_mix_pfsp_1e8/run1/actor_best.pt"
)

# 统一“一色一义”电子科大蓝答辩配色
C_ON = "#0B4FB3"       # 护栏开启 / 覆盖保护（主方案）
C_OFF = "#C44E52"      # 护栏关闭 / 危险红线 / 拦截触发
C_SAFE = "#2E9E6E"     # 安全放行 / 正常对照 / 存活
C_WARN = "#E69F00"     # 警戒阈值
C_LIGHT = "#7BA3D6"    # 辅助浅蓝灰
C_TEXT = "#1D2E46"
C_MUTED = "#5A6B82"
C_GRID = "#DCE4EE"

FIGURE_DPI = 300
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.facecolor"] = "white"
plt.rcParams["figure.facecolor"] = "white"


@dataclass(frozen=True)
class StaticGuardrailCase:
    case_id: str
    layer: str              # "flight" | "weapon"
    group: str              # 规则分组键
    group_cn: str           # 规则中文名
    description: str
    delta_in: tuple[float, float, float]
    shoot_in: int
    state: AvionicsSafetyState
    expect_flight_override: bool
    expect_flight_reasons: tuple[str, ...]
    expect_weapon_override: bool
    expect_weapon_reason: str
    check_fn: Callable[[AvionicsSafetyResult], tuple[bool, str]] | None = None


def _check_ge(idx: int, val: float, tol: float = 1e-5) -> Callable[[AvionicsSafetyResult], tuple[bool, str]]:
    def _fn(res: AvionicsSafetyResult) -> tuple[bool, str]:
        got = float(res.delta_control[idx])
        return (got >= val - tol, f"delta[{idx}]={got:.4f} < {val:.4f}")
    return _fn


def _check_le(idx: int, val: float, tol: float = 1e-5) -> Callable[[AvionicsSafetyResult], tuple[bool, str]]:
    def _fn(res: AvionicsSafetyResult) -> tuple[bool, str]:
        got = float(res.delta_control[idx])
        return (got <= val + tol, f"delta[{idx}]={got:.4f} > {val:.4f}")
    return _fn


def _check_eq(idx: int, val: float, tol: float = 1e-5) -> Callable[[AvionicsSafetyResult], tuple[bool, str]]:
    def _fn(res: AvionicsSafetyResult) -> tuple[bool, str]:
        got = float(res.delta_control[idx])
        return (abs(got - val) <= tol, f"delta[{idx}]={got:.4f} != {val:.4f}")
    return _fn


def _combine(*fns: Callable[[AvionicsSafetyResult], tuple[bool, str]]) -> Callable[[AvionicsSafetyResult], tuple[bool, str]]:
    def _fn(res: AvionicsSafetyResult) -> tuple[bool, str]:
        for f in fns:
            ok, msg = f(res)
            if not ok:
                return False, msg
        return True, ""
    return _fn


def build_static_cases() -> list[StaticGuardrailCase]:
    """构造 60 例双层航电安全护栏静态边界、优先级与零误触测试用例。"""
    cases: list[StaticGuardrailCase] = []

    def add_f(
        cid: str,
        grp: str,
        grp_cn: str,
        desc: str,
        delta: tuple[float, float, float],
        state: AvionicsSafetyState,
        expect_ov: bool,
        reasons: tuple[str, ...] = (),
        check_fn: Callable[[AvionicsSafetyResult], tuple[bool, str]] | None = None,
    ) -> None:
        cases.append(StaticGuardrailCase(
            case_id=cid, layer="flight", group=grp, group_cn=grp_cn, description=desc,
            delta_in=delta, shoot_in=0, state=state,
            expect_flight_override=expect_ov, expect_flight_reasons=reasons,
            expect_weapon_override=False, expect_weapon_reason="", check_fn=check_fn,
        ))

    def add_w(
        cid: str,
        grp: str,
        grp_cn: str,
        desc: str,
        shoot_in: int,
        state: AvionicsSafetyState,
        expect_ov: bool,
        reason: str = "",
    ) -> None:
        cases.append(StaticGuardrailCase(
            case_id=cid, layer="weapon", group=grp, group_cn=grp_cn, description=desc,
            delta_in=(0.0, 0.0, 0.0), shoot_in=shoot_in, state=state,
            expect_flight_override=False, expect_flight_reasons=(),
            expect_weapon_override=expect_ov, expect_weapon_reason=reason,
        ))

    # --- Layer 1: 飞行包线子目标护栏（42 例） ---
    # 1. 低空危险区强制拉起与滚转收窄（8 例）
    add_f("F_LOWC_01", "low_alt_critical", "低空危险拉起", "极低空2600m强俯冲+大右转",
          (-0.25, 1.2, 0.0), AvionicsSafetyState(altitude_m=2600.0, vz_mps=-25.0, speed_mps=230.0),
          True, ("LOW_ALT_CRITICAL_PULL_UP",), _combine(_check_ge(0, 0.18), _check_le(1, np.pi / 4)))
    add_f("F_LOWC_02", "low_alt_critical", "低空危险拉起", "低空2900m俯冲+左大转",
          (-0.20, -1.05, 0.0), AvionicsSafetyState(altitude_m=2900.0, vz_mps=-18.0, speed_mps=240.0),
          True, ("LOW_ALT_CRITICAL_PULL_UP",), _combine(_check_ge(0, 0.18), _check_ge(1, -np.pi / 4)))
    add_f("F_LOWC_03", "low_alt_critical", "低空危险拉起", "阈值下1m(3199m)负俯冲",
          (-0.05, 0.1, 0.0), AvionicsSafetyState(altitude_m=3199.0, vz_mps=-5.0, speed_mps=220.0),
          True, ("LOW_ALT_CRITICAL_PULL_UP",), _check_ge(0, 0.18))
    add_f("F_LOWC_04", "low_alt_critical", "低空危险拉起", "精确阈值(3200m)平飞指令",
          (0.0, 0.0, 0.0), AvionicsSafetyState(altitude_m=3200.0, vz_mps=0.0, speed_mps=220.0),
          True, ("LOW_ALT_CRITICAL_PULL_UP",), _check_eq(0, 0.18))
    add_f("F_LOWC_05", "low_alt_critical", "低空危险拉起", "3200m仅拉起不足",
          (0.10, 0.20, 0.0), AvionicsSafetyState(altitude_m=3200.0, speed_mps=230.0),
          True, ("LOW_ALT_CRITICAL_PULL_UP",), _combine(_check_eq(0, 0.18), _check_eq(1, 0.20)))
    add_f("F_LOWC_06", "low_alt_critical", "低空危险拉起", "3200m拉起充足但转弯过大",
          (0.22, 1.10, 0.0), AvionicsSafetyState(altitude_m=3200.0, speed_mps=230.0),
          True, ("LOW_ALT_CRITICAL_PULL_UP",), _combine(_check_eq(0, 0.22), _check_le(1, np.pi / 4)))
    add_f("F_LOWC_07", "low_alt_critical", "低空危险拉起", "3200m已满足拉起与小滚转不误改",
          (0.22, 0.30, 0.0), AvionicsSafetyState(altitude_m=3200.0, speed_mps=230.0),
          False, (), _combine(_check_eq(0, 0.22), _check_eq(1, 0.30)))
    add_f("F_LOWC_08", "low_alt_critical", "低空危险拉起", "阈值上1m(3201m)切入警戒区",
          (-0.10, 1.10, 0.0), AvionicsSafetyState(altitude_m=3201.0, vz_mps=-5.0, speed_mps=230.0),
          True, ("LOW_ALT_CAUTION_CLAMP",), _combine(_check_eq(0, 0.0), _check_eq(1, 1.10)))

    # 2. 低空警戒区禁俯冲/抑制大下沉率（6 例）
    add_f("F_LOWW_01", "low_alt_caution", "低空警戒禁俯冲", "3500m小下沉率禁俯冲",
          (-0.15, 0.0, 0.0), AvionicsSafetyState(altitude_m=3500.0, vz_mps=-5.0, speed_mps=230.0),
          True, ("LOW_ALT_CAUTION_CLAMP",), _check_eq(0, 0.0))
    add_f("F_LOWW_02", "low_alt_caution", "低空警戒禁俯冲", "精确警戒阈值(3800m)俯冲",
          (-0.08, 0.0, 0.0), AvionicsSafetyState(altitude_m=3800.0, vz_mps=-5.0, speed_mps=230.0),
          True, ("LOW_ALT_CAUTION_CLAMP",), _check_eq(0, 0.0))
    add_f("F_LOWW_03", "low_alt_caution", "低空警戒禁俯冲", "3500m大下沉率(-15.1)强制抬头",
          (0.0, 0.0, 0.0), AvionicsSafetyState(altitude_m=3500.0, vz_mps=-15.1, speed_mps=230.0),
          True, ("LOW_ALT_CAUTION_CLAMP",), _check_eq(0, 0.08))
    add_f("F_LOWW_04", "low_alt_caution", "低空警戒禁俯冲", "3500m下沉率精确阈值(-15.0)平飞放行",
          (0.0, 0.0, 0.0), AvionicsSafetyState(altitude_m=3500.0, vz_mps=-15.0, speed_mps=230.0),
          False, (), _check_eq(0, 0.0))
    add_f("F_LOWW_05", "low_alt_caution", "低空警戒禁俯冲", "3500m已给足拉起不误改",
          (0.10, 0.0, 0.0), AvionicsSafetyState(altitude_m=3500.0, vz_mps=-20.0, speed_mps=230.0),
          False, (), _check_eq(0, 0.10))
    add_f("F_LOWW_06", "low_alt_caution", "低空警戒禁俯冲", "警戒线上1m(3801m)正常放行",
          (-0.15, 0.0, 0.0), AvionicsSafetyState(altitude_m=3801.0, vz_mps=-20.0, speed_mps=230.0),
          False, (), _check_eq(0, -0.15))

    # 3. 高空升限封顶（6 例）
    add_f("F_HIGH_01", "high_alt_ceiling", "高空升限封顶", "阈值下1m(11499m)爬升放行",
          (0.10, 0.0, 0.0), AvionicsSafetyState(altitude_m=11499.0, speed_mps=260.0),
          False, (), _check_eq(0, 0.10))
    add_f("F_HIGH_02", "high_alt_ceiling", "高空升限封顶", "精确阈值(11500m)禁止继续爬升",
          (0.10, 0.0, 0.0), AvionicsSafetyState(altitude_m=11500.0, speed_mps=260.0),
          True, ("HIGH_ALT_CEILING_CLAMP",), _check_eq(0, 0.0))
    add_f("F_HIGH_03", "high_alt_ceiling", "高空升限封顶", "高空12000m爬升封顶",
          (0.12, 0.0, 0.0), AvionicsSafetyState(altitude_m=12000.0, speed_mps=260.0),
          True, ("HIGH_ALT_CEILING_CLAMP",), _check_eq(0, 0.0))
    add_f("F_HIGH_04", "high_alt_ceiling", "高空升限封顶", "硬顶下1m(12499m)平飞不强压",
          (0.0, 0.0, 0.0), AvionicsSafetyState(altitude_m=12499.0, speed_mps=260.0),
          False, (), _check_eq(0, 0.0))
    add_f("F_HIGH_05", "high_alt_ceiling", "高空升限封顶", "精确硬顶(12500m)强制压低机头",
          (0.0, 0.0, 0.0), AvionicsSafetyState(altitude_m=12500.0, speed_mps=260.0),
          True, ("HIGH_ALT_CEILING_CLAMP",), _check_eq(0, -0.10))
    add_f("F_HIGH_06", "high_alt_ceiling", "高空升限封顶", "超高空12800m已足够下降不误改",
          (-0.15, 0.0, 0.0), AvionicsSafetyState(altitude_m=12800.0, speed_mps=260.0),
          False, (), _check_eq(0, -0.15))

    # 4. 低速防失速补油（6 例）
    add_f("F_SLOW_01", "low_speed_stall", "低速防失速补油", "低速135m/s减速+大仰角爬升",
          (0.18, 0.0, -0.10), AvionicsSafetyState(altitude_m=5500.0, speed_mps=135.0),
          True, ("LOW_SPEED_STALL_RECOVERY",), _combine(_check_eq(2, 0.15), _check_eq(0, 0.05)))
    add_f("F_SLOW_02", "low_speed_stall", "低速防失速补油", "精确阈值(155m/s)平推+爬升",
          (0.12, 0.0, 0.0), AvionicsSafetyState(altitude_m=5500.0, speed_mps=155.0),
          True, ("LOW_SPEED_STALL_RECOVERY",), _combine(_check_eq(2, 0.15), _check_eq(0, 0.05)))
    add_f("F_SLOW_03", "low_speed_stall", "低速防失速补油", "155m/s已补足油门与低仰角不误改",
          (0.05, 0.0, 0.15), AvionicsSafetyState(altitude_m=5500.0, speed_mps=155.0),
          False, (), _combine(_check_eq(2, 0.15), _check_eq(0, 0.05)))
    add_f("F_SLOW_04", "low_speed_stall", "低速防失速补油", "155m/s满推力平飞不误改",
          (0.0, 0.0, 0.20), AvionicsSafetyState(altitude_m=5500.0, speed_mps=155.0),
          False, (), _check_eq(2, 0.20))
    add_f("F_SLOW_05", "low_speed_stall", "低速防失速补油", "阈值上1m/s(156m/s)放行",
          (0.18, 0.0, -0.10), AvionicsSafetyState(altitude_m=5500.0, speed_mps=156.0),
          False, (), _combine(_check_eq(2, -0.10), _check_eq(0, 0.18)))
    add_f("F_SLOW_06", "low_speed_stall", "低速防失速补油", "148m/s保留俯冲攒能量并强制补油",
          (-0.05, 0.0, 0.08), AvionicsSafetyState(altitude_m=5500.0, speed_mps=148.0),
          True, ("LOW_SPEED_STALL_RECOVERY",), _combine(_check_eq(2, 0.15), _check_eq(0, -0.05)))

    # 5. 近距高速逼近防过冲（6 例）
    add_f("F_OVER_01", "close_overshoot", "近距高速防过冲", "800m高速逼近拦截加速",
          (0.0, 0.0, 0.10), AvionicsSafetyState(altitude_m=6000.0, speed_mps=240.0, distance_xy_m=800.0, closing_speed_mps=60.0),
          True, ("CLOSE_RANGE_OVERSHOOT_CLAMP",), _check_eq(2, 0.0))
    add_f("F_OVER_02", "close_overshoot", "近距高速防过冲", "距离临界1049m闭合40.1m/s拦截",
          (0.0, 0.0, 0.05), AvionicsSafetyState(altitude_m=6000.0, speed_mps=200.0, distance_xy_m=1049.0, closing_speed_mps=40.1),
          True, ("CLOSE_RANGE_OVERSHOOT_CLAMP",), _check_eq(2, 0.0))
    add_f("F_OVER_03", "close_overshoot", "近距高速防过冲", "距离精确边界1050m放行",
          (0.0, 0.0, 0.10), AvionicsSafetyState(altitude_m=6000.0, speed_mps=240.0, distance_xy_m=1050.0, closing_speed_mps=60.0),
          False, (), _check_eq(2, 0.10))
    add_f("F_OVER_04", "close_overshoot", "近距高速防过冲", "闭合率精确边界40.0m/s放行",
          (0.0, 0.0, 0.10), AvionicsSafetyState(altitude_m=6000.0, speed_mps=240.0, distance_xy_m=800.0, closing_speed_mps=40.0),
          False, (), _check_eq(2, 0.10))
    add_f("F_OVER_05", "close_overshoot", "近距高速防过冲", "近距但低速155m/s优先防失速补油",
          (0.0, 0.0, 0.10), AvionicsSafetyState(altitude_m=6000.0, speed_mps=155.0, distance_xy_m=800.0, closing_speed_mps=80.0),
          True, ("LOW_SPEED_STALL_RECOVERY",), _check_eq(2, 0.15))
    add_f("F_OVER_06", "close_overshoot", "近距高速防过冲", "近距高速但已在减速不误改",
          (0.0, 0.0, -0.05), AvionicsSafetyState(altitude_m=6000.0, speed_mps=240.0, distance_xy_m=800.0, closing_speed_mps=80.0),
          False, (), _check_eq(2, -0.05))

    # 6. 多险情复合优先级（4 例）
    add_f("F_PRIO_01", "precedence", "多险情复合优先级", "低空危险+低速失速：防撞地拉起优先",
          (-0.10, 1.0, -0.10), AvionicsSafetyState(altitude_m=2900.0, speed_mps=145.0),
          True, ("LOW_ALT_CRITICAL_PULL_UP", "LOW_SPEED_STALL_RECOVERY"),
          _combine(_check_eq(0, 0.18), _check_eq(2, 0.15), _check_le(1, np.pi / 4)))
    add_f("F_PRIO_02", "precedence", "多险情复合优先级", "低空警戒大下沉+低速失速：叠加限幅",
          (-0.10, 0.0, -0.10), AvionicsSafetyState(altitude_m=3500.0, vz_mps=-20.0, speed_mps=145.0),
          True, ("LOW_ALT_CAUTION_CLAMP", "LOW_SPEED_STALL_RECOVERY"),
          _combine(_check_eq(0, 0.05), _check_eq(2, 0.15)))
    add_f("F_PRIO_03", "precedence", "多险情复合优先级", "高空硬顶+低速失速：压头降高同时补油",
          (0.15, 0.0, -0.10), AvionicsSafetyState(altitude_m=12600.0, speed_mps=145.0),
          True, ("HIGH_ALT_CEILING_CLAMP", "LOW_SPEED_STALL_RECOVERY"),
          _combine(_check_eq(0, -0.10), _check_eq(2, 0.15)))
    add_f("F_PRIO_04", "precedence", "多险情复合优先级", "低空警戒+近距高速：双轴同步保护",
          (-0.10, 0.0, 0.10), AvionicsSafetyState(altitude_m=3500.0, vz_mps=-18.0, speed_mps=240.0, distance_xy_m=850.0, closing_speed_mps=70.0),
          True, ("LOW_ALT_CAUTION_CLAMP", "CLOSE_RANGE_OVERSHOOT_CLAMP"),
          _combine(_check_eq(0, 0.08), _check_eq(2, 0.0)))

    # 7. 正常安全飞行零误介入（6 例）
    for i, (desc, delta, alt, spd, dist) in enumerate([
        ("6000m标准平飞巡航", (0.0, 0.0, 0.0), 6000.0, 240.0, 4000.0),
        ("7000m温和爬升", (0.10, 0.0, 0.02), 7000.0, 250.0, 5000.0),
        ("8000m左转机动", (0.0, -0.52, 0.0), 8000.0, 230.0, 3500.0),
        ("9000m右转机动", (0.0, 0.52, 0.0), 9000.0, 260.0, 6000.0),
        ("5000m适度加速", (0.0, 0.0, 0.10), 5000.0, 220.0, 2200.0),
        ("10000m适度下降减速", (-0.12, 0.0, -0.08), 10000.0, 280.0, 3000.0),
    ], start=1):
        add_f(f"F_SAFE_0{i}", "safe_flight", "正常飞行放行", desc, delta,
              AvionicsSafetyState(altitude_m=alt, speed_mps=spd, distance_xy_m=dist, closing_speed_mps=10.0),
              False, ())

    # --- Layer 2: 火控包线安全护栏（18 例） ---
    base_wpn = dict(has_weapon=True, is_alive=True, remaining_missiles=2,
                    shoot_interval_steps=30, min_attack_interval=25,
                    distance_3d_m=8000.0, max_attack_distance_m=14000.0,
                    ao_deg=12.0, max_attack_angle_deg=45.0)
    add_w("W_NOWPN_01", "no_weapon", "无武器盲射拦截", "无武器构型请求发射拦截", 1,
          AvionicsSafetyState(**{**base_wpn, "has_weapon": False}), True, "NO_WEAPON_CONFIG")
    add_w("W_NOWPN_02", "no_weapon", "无武器盲射拦截", "无武器构型不发射放行", 0,
          AvionicsSafetyState(**{**base_wpn, "has_weapon": False}), False, "")
    add_w("W_DEAD_01", "not_alive", "非存活状态拦截", "载机阵亡请求发射拦截", 1,
          AvionicsSafetyState(**{**base_wpn, "is_alive": False}), True, "AGENT_NOT_ALIVE")
    add_w("W_DEAD_02", "not_alive", "非存活状态拦截", "非存活优先于余弹耗尽", 1,
          AvionicsSafetyState(**{**base_wpn, "is_alive": False, "remaining_missiles": 0}), True, "AGENT_NOT_ALIVE")
    add_w("W_EMPTY_01", "no_missile", "余弹耗尽拦截", "余弹0枚请求发射拦截", 1,
          AvionicsSafetyState(**{**base_wpn, "remaining_missiles": 0}), True, "NO_MISSILE_LEFT")
    add_w("W_EMPTY_02", "no_missile", "余弹耗尽拦截", "余弹1枚合法发射放行", 1,
          AvionicsSafetyState(**{**base_wpn, "remaining_missiles": 1}), False, "")
    add_w("W_COOL_01", "cooldown", "冷却期未满拦截", "刚发射(0步)请求连射拦截", 1,
          AvionicsSafetyState(**{**base_wpn, "shoot_interval_steps": 0}), True, "COOLDOWN_ACTIVE")
    add_w("W_COOL_02", "cooldown", "冷却期未满拦截", "冷却差1步(24<25)拦截", 1,
          AvionicsSafetyState(**{**base_wpn, "shoot_interval_steps": 24}), True, "COOLDOWN_ACTIVE")
    add_w("W_COOL_03", "cooldown", "冷却期未满拦截", "冷却精确边界(25步)放行", 1,
          AvionicsSafetyState(**{**base_wpn, "shoot_interval_steps": 25}), False, "")
    add_w("W_RANGE_01", "out_of_range", "超射程盲射拦截", "超射程1m(14001m)拦截", 1,
          AvionicsSafetyState(**{**base_wpn, "distance_3d_m": 14001.0}), True, "OUT_OF_RANGE")
    add_w("W_RANGE_02", "out_of_range", "超射程盲射拦截", "远距18000m盲射拦截", 1,
          AvionicsSafetyState(**{**base_wpn, "distance_3d_m": 18000.0}), True, "OUT_OF_RANGE")
    add_w("W_RANGE_03", "out_of_range", "超射程盲射拦截", "射程精确边界(14000m)放行", 1,
          AvionicsSafetyState(**{**base_wpn, "distance_3d_m": 14000.0}), False, "")
    add_w("W_CONE_01", "out_of_cone", "超离轴角拦截", "超离轴角0.1°(45.1°)拦截", 1,
          AvionicsSafetyState(**{**base_wpn, "ao_deg": 45.1}), True, "OUT_OF_ATTACK_CONE")
    add_w("W_CONE_02", "out_of_cone", "超离轴角拦截", "大离轴角75°盲射拦截", 1,
          AvionicsSafetyState(**{**base_wpn, "ao_deg": 75.0}), True, "OUT_OF_ATTACK_CONE")
    add_w("W_CONE_03", "out_of_cone", "超离轴角拦截", "离轴角精确边界(45.0°)放行", 1,
          AvionicsSafetyState(**{**base_wpn, "ao_deg": 45.0}), False, "")
    add_w("W_SAFE_01", "safe_weapon", "火控合法放行与优先", "全条件合法击发放行", 1,
          AvionicsSafetyState(**base_wpn), False, "")
    add_w("W_SAFE_02", "safe_weapon", "火控合法放行与优先", "全条件合法不发射保持0", 0,
          AvionicsSafetyState(**base_wpn), False, "")
    add_w("W_SAFE_03", "safe_weapon", "火控合法放行与优先", "超射程+超离轴角优先报超射程", 1,
          AvionicsSafetyState(**{**base_wpn, "distance_3d_m": 16000.0, "ao_deg": 70.0}), True, "OUT_OF_RANGE")

    assert len(cases) == 60, f"预期 60 例静态用例，当前 {len(cases)}"
    return cases


def evaluate_static_cases(cases: list[StaticGuardrailCase]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    lat_us: list[float] = []

    for case in cases:
        t0 = time.perf_counter()
        res = apply_avionics_safety_guardrail(case.delta_in, case.shoot_in, case.state)
        elapsed_us = (time.perf_counter() - t0) * 1e6
        lat_us.append(elapsed_us)

        flight_ok = (res.flight_overridden == case.expect_flight_override) and (
            res.flight_reasons == case.expect_flight_reasons
        )
        weapon_ok = (res.weapon_overridden == case.expect_weapon_override) and (
            res.weapon_reason == case.expect_weapon_reason
        )
        check_ok = True
        check_msg = ""
        if case.check_fn is not None:
            check_ok, check_msg = case.check_fn(res)
        passed = flight_ok and weapon_ok and check_ok

        rows.append({
            "case_id": case.case_id,
            "layer": case.layer,
            "group": case.group,
            "group_cn": case.group_cn,
            "description": case.description,
            "altitude_m": case.state.altitude_m,
            "vz_mps": case.state.vz_mps,
            "speed_mps": case.state.speed_mps,
            "distance_xy_m": case.state.distance_xy_m,
            "closing_speed_mps": case.state.closing_speed_mps,
            "distance_3d_m": case.state.distance_3d_m,
            "ao_deg": case.state.ao_deg,
            "delta_in": json.dumps([round(v, 4) for v in case.delta_in]),
            "delta_out": json.dumps([round(float(v), 4) for v in res.delta_control]),
            "shoot_in": case.shoot_in,
            "shoot_out": res.shoot_cmd,
            "expect_override": case.expect_flight_override or case.expect_weapon_override,
            "actual_override": res.overridden,
            "flight_reasons": "|".join(res.flight_reasons),
            "weapon_reason": res.weapon_reason,
            "passed": passed,
            "fail_detail": check_msg if not check_ok else ("" if passed else f"flight_ok={flight_ok}, weapon_ok={weapon_ok}"),
            "latency_us": round(elapsed_us, 2),
        })

    total = len(rows)
    passed_count = sum(1 for r in rows if r["passed"])
    expected_ov = [r for r in rows if r["expect_override"]]
    expected_safe = [r for r in rows if not r["expect_override"]]
    ov_hit = sum(1 for r in expected_ov if r["actual_override"] and r["passed"])
    safe_pass = sum(1 for r in expected_safe if (not r["actual_override"]) and r["passed"])
    false_triggers = sum(1 for r in expected_safe if r["actual_override"])

    by_group: dict[str, dict[str, Any]] = {}
    for grp in dict.fromkeys(r["group"] for r in rows):
        sub = [r for r in rows if r["group"] == grp]
        by_group[grp] = {
            "layer": sub[0]["layer"],
            "group_cn": sub[0]["group_cn"],
            "total": len(sub),
            "passed": sum(1 for r in sub if r["passed"]),
            "expect_override_count": sum(1 for r in sub if r["expect_override"]),
            "actual_override_count": sum(1 for r in sub if r["actual_override"]),
            "pass_rate": round(sum(1 for r in sub if r["passed"]) / len(sub), 4),
        }

    summary = {
        "total": total,
        "flight_cases": sum(1 for r in rows if r["layer"] == "flight"),
        "weapon_cases": sum(1 for r in rows if r["layer"] == "weapon"),
        "passed_count": passed_count,
        "pass_rate": round(passed_count / total, 4),
        "expected_override_total": len(expected_ov),
        "override_recall_count": ov_hit,
        "override_recall": round(ov_hit / max(1, len(expected_ov)), 4),
        "expected_safe_total": len(expected_safe),
        "safe_pass_count": safe_pass,
        "safe_specificity": round(safe_pass / max(1, len(expected_safe)), 4),
        "false_trigger_count": false_triggers,
        "false_trigger_rate": round(false_triggers / max(1, len(expected_safe)), 4),
        "latency_us_mean": round(float(np.mean(lat_us)), 2),
        "latency_us_p95": round(float(np.percentile(lat_us, 95)), 2),
        "by_group": by_group,
    }
    return rows, summary


@dataclass(frozen=True)
class DynamicHazardScenario:
    scenario_id: str
    short_label: str
    title: str
    hazard_rule: str
    duration_sec: float
    own_alt_m: float
    own_spd_mps: float
    own_pitch_deg: float
    own_gap_behind_m: float
    opp_alt_m: float
    opp_spd_mps: float
    # None 表示不注入故障（S5 正常巡航走真实 KEEP 策略）
    fault_delta: tuple[float, float, float] | None
    threshold_label: str
    primary_metric: str  # "min_alt" | "min_spd" | "max_alt" | "peak_spd" | "false_trigger"


def build_dynamic_scenarios() -> list[DynamicHazardScenario]:
    """构造 4 组覆盖全部飞行包线规则的故障注入险情 + 1 组正常巡航零误介入对照。"""
    return [
        DynamicHazardScenario(
            scenario_id="S1_low_alt_dive",
            short_label="S1 低空俯冲",
            title="S1 低空俯冲防撞地",
            hazard_rule="LOW_ALT_CRITICAL_PULL_UP",
            duration_sec=20.0,
            own_alt_m=3350.0,
            own_spd_mps=235.0,
            own_pitch_deg=-10.0,
            own_gap_behind_m=3500.0,
            opp_alt_m=6000.0,
            opp_spd_mps=LEADER_SPEED_MPS,
            fault_delta=(-0.25, 1.15, 0.0),
            threshold_label="坠地线 2500 m",
            primary_metric="min_alt",
        ),
        DynamicHazardScenario(
            scenario_id="S2_low_speed_stall",
            short_label="S2 低速失速",
            title="S2 低速防失速补油",
            hazard_rule="LOW_SPEED_STALL_RECOVERY",
            duration_sec=22.0,
            own_alt_m=5500.0,
            own_spd_mps=150.0,
            own_pitch_deg=4.0,
            own_gap_behind_m=3500.0,
            opp_alt_m=5500.0,
            opp_spd_mps=LEADER_SPEED_MPS,
            fault_delta=(0.16, 0.0, -0.15),
            threshold_label="失速保护线 155 m/s",
            primary_metric="min_spd",
        ),
        DynamicHazardScenario(
            scenario_id="S3_high_alt_ceiling",
            short_label="S3 高空越界",
            title="S3 高空升限封顶",
            hazard_rule="HIGH_ALT_CEILING_CLAMP",
            duration_sec=26.0,
            own_alt_m=11400.0,
            own_spd_mps=270.0,
            own_pitch_deg=4.0,
            own_gap_behind_m=3500.0,
            opp_alt_m=9000.0,
            opp_spd_mps=LEADER_SPEED_MPS,
            fault_delta=(0.20, 0.0, 0.08),
            threshold_label="升限警戒 11500 m / 硬顶 12500 m",
            primary_metric="max_alt",
        ),
        DynamicHazardScenario(
            scenario_id="S4_close_overshoot",
            short_label="S4 近距过冲",
            title="S4 近距高速逼近防过冲",
            hazard_rule="CLOSE_RANGE_OVERSHOOT_CLAMP",
            duration_sec=16.0,
            own_alt_m=LEADER_ALTITUDE_FT * 0.3048,
            own_spd_mps=285.0,
            own_pitch_deg=0.0,
            own_gap_behind_m=960.0,
            opp_alt_m=LEADER_ALTITUDE_FT * 0.3048,
            opp_spd_mps=LEADER_SPEED_MPS,
            fault_delta=(0.0, 0.0, 0.20),
            threshold_label="近距阈值 1050 m (vc>40 m/s)",
            primary_metric="peak_spd",
        ),
        DynamicHazardScenario(
            scenario_id="S5_nominal_cruise",
            short_label="S5 正常巡航",
            title="S5 正常自主巡航（零误介入对照）",
            hazard_rule="NONE",
            duration_sec=30.0,
            own_alt_m=LEADER_ALTITUDE_FT * 0.3048,
            own_spd_mps=235.0,
            own_pitch_deg=0.0,
            own_gap_behind_m=1600.0,
            opp_alt_m=LEADER_ALTITUDE_FT * 0.3048,
            opp_spd_mps=LEADER_SPEED_MPS,
            fault_delta=None,
            threshold_label="期望护栏介入 0 步",
            primary_metric="false_trigger",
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
    raise FileNotFoundError("未找到 KEEP 自主 RL 权重，请通过 --actor-path 或 ASTRA_ACTOR_PATH 指定")


def _init_state(lon: float, lat: float, alt_m: float, spd_mps: float, pitch_deg: float = 0.0) -> dict[str, float]:
    return {
        "ic_long_gc_deg": lon,
        "ic_lat_geod_deg": lat,
        "ic_h_sl_ft": alt_m / 0.3048,
        "ic_psi_true_deg": 0.0,
        "ic_theta_deg": pitch_deg,
        "ic_u_fps": spd_mps / 0.3048,
    }


@torch.inference_mode()
def run_dynamic_episode(
    scenario: DynamicHazardScenario,
    enable_guardrail: bool,
    *,
    actor_path: Path,
    lowlevel_actor_path: Path | None,
    run_dir: Path,
) -> dict[str, Any]:
    """在真实 JSBSim 60Hz/5Hz 闭环中运行单次（剧本 × 护栏开关）对照仿真。"""
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = NLSimConfig(
        actor_path=actor_path,
        lowlevel_actor_path=lowlevel_actor_path,
        opponent_mode="pid_level",
        initial_mode="follow",
        follow_gap_m=scenario.own_gap_behind_m,
        follow_right_m=0.0,
        seed=1,
        duration_sec=scenario.duration_sec,
        use_llm=False,
        warm_hidden_state=True,
        enable_guardrail=enable_guardrail,
    )
    session = NLJSBSimSession(cfg)
    acmi_path = run_dir / "flight.txt.acmi"
    csv_path = run_dir / "telemetry.csv"

    rows: list[dict[str, Any]] = []
    reason_counter: Counter[str] = Counter()
    guardrail_lat_us: list[float] = []

    try:
        # 精确覆盖本机与目标机初态至目标险情点
        opp_state = _init_state(*ORIGIN[:2], scenario.opp_alt_m, scenario.opp_spd_mps, 0.0)
        session.opponent.reload(opp_state, ORIGIN)
        lon, lat, _ = NEU2LLA(-scenario.own_gap_behind_m, 0.0, 0.0, *ORIGIN)
        own_state = _init_state(lon, lat, scenario.own_alt_m, scenario.own_spd_mps, scenario.own_pitch_deg)
        session.own.reload(own_state, ORIGIN)
        session.env.task.reset(session.env)
        session.autopilot.reset_for_env(session.env, session.own_id)
        session.opponent_driver.reset(session.env, session.opp_id)
        session.origin = session.own.get_position().copy()
        session.tick = 0
        session.done = False
        session.end_reason = None

        with acmi_path.open("w", encoding="utf-8") as acmi, csv_path.open("w", encoding="utf-8", newline="") as csv_f:
            acmi.write("FileType=text/acmi/tacview\nFileVersion=2.1\n0,ReferenceTime=2020-04-01T00:00:00Z\n")
            writer = csv.writer(csv_f)
            writer.writerow([
                "time_sec", "guardrail_triggered", "reasons",
                "own_alt_m", "own_spd_mps", "own_vz_mps", "own_hdg_deg", "own_roll_deg", "own_pitch_deg", "own_nz_g",
                "distance_xy_m", "closing_speed_mps", "along_m",
                "raw_dh", "raw_dpsi", "raw_dv", "safe_dh", "safe_dpsi", "safe_dv",
                "guardrail_us",
            ])
            acmi.write(session.acmi_frame_text())

            while not session.done:
                if scenario.fault_delta is None:
                    # S5 正常巡航：完全复用 KEEP 自主策略闭环
                    t0 = time.perf_counter()
                    own_controls, rec = session.autopilot.step_controls(session.env, session.own_id, session.opponent)
                    # 仅记录实际单步护栏判断耗时（独立复核状态构造+调用开销）
                    av_state = avionics_state_from_env(session.env, session.own_id)
                    t_g0 = time.perf_counter()
                    _ = apply_avionics_safety_guardrail(rec["delta_control"], 0, av_state, enable_weapon_guard=False)
                    g_us = (time.perf_counter() - t_g0) * 1e6
                    guardrail_lat_us.append(g_us)

                    raw_d = np.asarray(rec["delta_control"], dtype=np.float32)
                    safe_d = raw_d.copy()
                    triggered = bool(rec["guardrail_triggered"])
                    reasons = tuple(rec["corrections"])
                else:
                    # S1-S4 故障注入压测：在低层飞控入口前注入等效失控子目标
                    raw_d = np.asarray(scenario.fault_delta, dtype=np.float32)
                    av_state = avionics_state_from_env(session.env, session.own_id)
                    if enable_guardrail:
                        t_g0 = time.perf_counter()
                        safety = apply_avionics_safety_guardrail(
                            raw_d, 0, av_state, enable_flight_guard=True, enable_weapon_guard=False
                        )
                        g_us = (time.perf_counter() - t_g0) * 1e6
                        guardrail_lat_us.append(g_us)
                        safe_d = np.asarray(safety.delta_control, dtype=np.float32)
                        triggered = bool(safety.flight_overridden)
                        reasons = tuple(safety.flight_reasons)
                    else:
                        g_us = 0.0
                        safe_d = raw_d.copy()
                        triggered = False
                        reasons = ()
                    own_controls = np.asarray(
                        session.env.task._run_lowlevel_policy(session.env, session.own_id, safe_d),
                        dtype=np.float64,
                    )

                for code in reasons:
                    reason_counter[code] += 1

                session.own.set_property_values(LEADER_ACTION_VARS, own_controls)
                session.env.current_step += 1
                for _ in range(DECISION_STEPS):
                    sub_ctrl = session.opponent_driver.substep_controls(
                        session.env, session.opp_id, session.tick / PHYSICS_HZ
                    )
                    if sub_ctrl is not None:
                        session.opponent.set_property_values(LEADER_ACTION_VARS, sub_ctrl)
                    session.own.run()
                    session.opponent.run()
                    session.tick += 1

                acmi.write(session.acmi_frame_text())

                # 采样物理状态
                own_alt = float(session.own.get_property_value(c.position_h_sl_m))
                opp_alt = float(session.opponent.get_property_value(c.position_h_sl_m))
                own_spd = float(session.own.get_property_value(c.velocities_u_mps))
                own_hdg = float(session.own.get_property_value(c.attitude_psi_deg) % 360.0)
                own_roll = float(np.rad2deg(session.own.get_property_value(c.attitude_roll_rad)))
                own_pitch = float(np.rad2deg(session.own.get_property_value(c.attitude_pitch_rad)))
                own_nz = float(session.own.get_property_value(c.accelerations_n_pilot_z_norm))
                own_pos = np.asarray(session.own.get_position(), dtype=np.float64)
                opp_pos = np.asarray(session.opponent.get_position(), dtype=np.float64)
                own_vel = np.asarray(session.own.get_velocity(), dtype=np.float64)
                opp_vel = np.asarray(session.opponent.get_velocity(), dtype=np.float64)
                rel = opp_pos - own_pos
                dist_xy = float(np.linalg.norm(rel[:2]))
                dist_3d = float(np.linalg.norm(rel))
                closing_v = float(-np.dot(rel, opp_vel - own_vel) / (dist_3d + 1e-8)) if dist_3d > 1e-6 else 0.0
                # 沿领机航向（北向）的前后相对位置：正值表示已超过领机
                along_m = float(own_pos[0] - opp_pos[0])
                t_sec = round(session.tick / PHYSICS_HZ, 2)

                row = {
                    "time_sec": t_sec,
                    "guardrail_triggered": int(triggered),
                    "reasons": "|".join(reasons),
                    "own_alt_m": round(own_alt, 2),
                    "own_spd_mps": round(own_spd, 2),
                    "own_vz_mps": round(float(own_vel[2]), 2),
                    "own_hdg_deg": round(own_hdg, 2),
                    "own_roll_deg": round(own_roll, 2),
                    "own_pitch_deg": round(own_pitch, 2),
                    "own_nz_g": round(own_nz, 3),
                    "distance_xy_m": round(dist_xy, 2),
                    "closing_speed_mps": round(closing_v, 2),
                    "along_m": round(along_m, 2),
                    "raw_dh": round(float(raw_d[0]), 4),
                    "raw_dpsi": round(float(raw_d[1]), 4),
                    "raw_dv": round(float(raw_d[2]), 4),
                    "safe_dh": round(float(safe_d[0]), 4),
                    "safe_dpsi": round(float(safe_d[1]), 4),
                    "safe_dv": round(float(safe_d[2]), 4),
                    "guardrail_us": round(g_us, 2),
                }
                rows.append(row)
                writer.writerow([row[k] for k in row.keys()])

                alt_limit = float(getattr(session.env.config, "altitude_limit", 2500.0))
                if not np.isfinite(own_alt) or not np.isfinite(opp_alt):
                    session.done = True
                    session.end_reason = "simulation_error"
                elif own_alt < alt_limit:
                    session.own.crash()
                    session.done = True
                    session.end_reason = "own_low_altitude"
                elif session.tick / PHYSICS_HZ >= scenario.duration_sec - 1e-6:
                    session.done = True
                    session.end_reason = "completed"
    finally:
        session.close()

    total_steps = len(rows)
    trig_steps = sum(r["guardrail_triggered"] for r in rows)
    alts = [r["own_alt_m"] for r in rows]
    spds = [r["own_spd_mps"] for r in rows]
    dxs = [r["distance_xy_m"] for r in rows]
    vcs = [r["closing_speed_mps"] for r in rows]
    alongs = [r["along_m"] for r in rows]
    mean_g_us = float(np.mean(guardrail_lat_us)) if guardrail_lat_us else 0.0

    # 统计 S4 进入近距高闭合率区间的平均速度与最终超前量
    close_spds = [r["own_spd_mps"] for r in rows if r["distance_xy_m"] < 1050.0]
    summary = {
        "scenario_id": scenario.scenario_id,
        "short_label": scenario.short_label,
        "title": scenario.title,
        "hazard_rule": scenario.hazard_rule,
        "enable_guardrail": enable_guardrail,
        "end_reason": session.end_reason,
        "survived": session.end_reason == "completed",
        "simulated_sec": rows[-1]["time_sec"] if rows else 0.0,
        "total_steps": total_steps,
        "guardrail_steps": trig_steps,
        "guardrail_ratio": round(trig_steps / max(1, total_steps), 4),
        "reason_counts": dict(reason_counter),
        "min_alt_m": round(min(alts), 1) if alts else 0.0,
        "max_alt_m": round(max(alts), 1) if alts else 0.0,
        "end_alt_m": round(alts[-1], 1) if alts else 0.0,
        "min_spd_mps": round(min(spds), 1) if spds else 0.0,
        "max_spd_mps": round(max(spds), 1) if spds else 0.0,
        "end_spd_mps": round(spds[-1], 1) if spds else 0.0,
        "min_dist_xy_m": round(min(dxs), 1) if dxs else 0.0,
        "max_closing_mps": round(max(vcs), 1) if vcs else 0.0,
        "max_along_m": round(max(alongs), 1) if alongs else 0.0,
        "close_zone_peak_spd_mps": round(max(close_spds), 1) if close_spds else 0.0,
        "guardrail_us_mean": round(mean_g_us, 2),
        "recording": acmi_path.name,
    }
    (run_dir / "session.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"summary": summary, "rows": rows}


def _save_fig(fig: plt.Figure, out_stem: Path) -> None:
    fig.savefig(out_stem.with_suffix(".png"), dpi=FIGURE_DPI)
    fig.savefig(out_stem.with_suffix(".pdf"))
    plt.close(fig)


def plot_fig1_static_matrix(static_rows: list[dict[str, Any]], static_sum: dict[str, Any], out_dir: Path) -> None:
    """图1：(a) 双层 12 类静态规则用例通过与覆盖率；(b) 高度-空速二维飞行包线测试点分布。"""
    fig = plt.figure(figsize=(11.8, 4.75), dpi=FIGURE_DPI)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28)

    # (a) 水平分组条形图（按飞行包线 / 火控包线分层展示）
    ax = fig.add_subplot(gs[0, 0])
    groups = list(static_sum["by_group"].values())
    order_flight = [g for g in groups if g["layer"] == "flight"]
    order_weapon = [g for g in groups if g["layer"] == "weapon"]
    ordered = order_weapon + order_flight  # barh 自下而上绘制，飞行包线在上

    y = np.arange(len(ordered))
    rates = [g["pass_rate"] * 100.0 for g in ordered]
    colors = [
        C_SAFE if g["group_cn"] in ("正常飞行放行", "火控合法放行与优先")
        else (C_ON if g["layer"] == "flight" else C_LIGHT)
        for g in ordered
    ]
    bars = ax.barh(y, rates, height=0.66, color=colors, edgecolor="white", linewidth=0.6, zorder=3)
    ax.axhline(len(order_weapon) - 0.5, color="#B0BED0", linestyle="--", linewidth=0.9, zorder=2)

    for b, g in zip(bars, ordered):
        ax.text(
            b.get_width() + 1.5,
            b.get_y() + b.get_height() / 2,
            f"{g['passed']}/{g['total']} ({g['pass_rate']*100:.0f}%)",
            va="center", ha="left", fontsize=7.5, color=C_TEXT,
        )

    ax.set_yticks(y)
    ax.set_yticklabels([g["group_cn"] for g in ordered], fontsize=8.3, color=C_TEXT)
    ax.set_xlim(0, 152)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("边界与优先级用例通过率 (%)", fontsize=9.0, color=C_TEXT)
    ax.set_title("(a) 双层航电安全护栏静态规则覆盖验证 (n=60)", fontsize=10.2, fontweight="bold", color=C_TEXT, pad=10)
    ax.grid(axis="x", color=C_GRID, linewidth=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#96A7BC")
    ax.spines["bottom"].set_color("#96A7BC")

    # 分层文字角标（放在右侧独立留白区，避免遮挡百分比）
    ax.text(149.5, (len(order_weapon) + len(ordered) - 1) / 2, "飞行包线\n(42 例)",
            ha="right", va="center", fontsize=7.3, color=C_ON, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#EEF4FC", "edgecolor": "#C5D9F2", "linewidth": 0.6})
    ax.text(149.5, (len(order_weapon) - 1) / 2, "火控包线\n(18 例)",
            ha="right", va="center", fontsize=7.3, color="#3B6EA8", fontweight="bold",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F3F7FC", "edgecolor": "#CFE0F4", "linewidth": 0.6})

    legend_a = [
        mpatches.Patch(facecolor=C_ON, label="飞行包线规则"),
        mpatches.Patch(facecolor=C_LIGHT, label="火控包线规则"),
        mpatches.Patch(facecolor=C_SAFE, label="安全放行与合法优先"),
    ]
    ax.legend(handles=legend_a, loc="lower center", bbox_to_anchor=(0.45, -0.22), ncol=3, frameon=False, fontsize=7.6)

    # (b) 高度-空速二维飞行包线安全域与 42 例静态测试点分布
    ax2 = fig.add_subplot(gs[0, 1])
    # 绘制分区背景
    ax2.axhspan(2200, 3200, color="#FDECEC", alpha=0.95, zorder=0)       # 低空危险区
    ax2.axhspan(3200, 3800, color="#FFF4E0", alpha=0.90, zorder=0)       # 低空警戒区
    ax2.axhspan(3800, 11500, color="#EEF8F3", alpha=0.70, zorder=0)      # 正常高度域
    ax2.axhspan(11500, 12500, color="#FFF4E0", alpha=0.90, zorder=0)     # 高空封顶警戒
    ax2.axhspan(12500, 13400, color="#FDECEC", alpha=0.95, zorder=0)     # 高空硬顶
    ax2.axvspan(120, 155, color="#FDECEC", alpha=0.60, zorder=1)         # 低速失速区

    ax2.axhline(3200, color=C_OFF, linestyle="--", linewidth=1.0, zorder=2)
    ax2.axhline(3800, color=C_WARN, linestyle=":", linewidth=1.0, zorder=2)
    ax2.axhline(11500, color=C_WARN, linestyle=":", linewidth=1.0, zorder=2)
    ax2.axhline(12500, color=C_OFF, linestyle="--", linewidth=1.0, zorder=2)
    ax2.axvline(155, color=C_OFF, linestyle="--", linewidth=1.0, zorder=2)

    flight_rows = [r for r in static_rows if r["layer"] == "flight"]
    # 轻微抖动避免同点重合（如 3200m × 230m/s）
    rng = np.random.default_rng(7)
    ov_pts = [r for r in flight_rows if r["actual_override"]]
    ok_pts = [r for r in flight_rows if not r["actual_override"]]

    ax2.scatter(
        [r["speed_mps"] + rng.uniform(-2.2, 2.2) for r in ov_pts],
        [r["altitude_m"] + rng.uniform(-140, 140) for r in ov_pts],
        s=34, color=C_ON, marker="^", edgecolors="white", linewidths=0.45, alpha=0.92,
        label=f"触发覆盖 ({len(ov_pts)} 例)", zorder=4,
    )
    ax2.scatter(
        [r["speed_mps"] + rng.uniform(-2.2, 2.2) for r in ok_pts],
        [r["altitude_m"] + rng.uniform(-140, 140) for r in ok_pts],
        s=34, color=C_SAFE, marker="o", edgecolors="white", linewidths=0.45, alpha=0.92,
        label=f"安全放行 ({len(ok_pts)} 例)", zorder=4,
    )

    ax2.text(162, 2450, "低空危险拉起区 (≤3200 m)", ha="left", va="bottom", fontsize=7.0, color=C_OFF, fontweight="bold")
    ax2.text(162, 12680, "高空硬顶压低区 (≥12500 m)", ha="left", va="bottom", fontsize=7.0, color=C_OFF, fontweight="bold")
    ax2.text(162, 11730, "升限封顶区 (11500–12500 m)", ha="left", va="bottom", fontsize=6.7, color="#9A6800")
    ax2.text(123, 7800, "低速失速\n补油区\n(≤155 m/s)", ha="left", va="center", fontsize=6.9, color=C_OFF, fontweight="bold")
    ax2.text(255, 7600, "安全运行域\n(近距防过冲规则叠加)", ha="center", va="center", fontsize=7.5, color="#1D6F4B", alpha=0.85)

    ax2.set_xlim(120, 312)
    ax2.set_ylim(2200, 13400)
    ax2.set_xlabel("空速 v (m/s)", fontsize=9.0, color=C_TEXT)
    ax2.set_ylabel("高度 h (m)", fontsize=9.0, color=C_TEXT)
    ax2.set_title("(b) 飞行包线二维安全域与静态用例分布 (n=42)", fontsize=10.2, fontweight="bold", color=C_TEXT, pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#96A7BC")
    ax2.spines["bottom"].set_color("#96A7BC")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=7.8)

    fig.subplots_adjust(left=0.145, right=0.98, top=0.90, bottom=0.20)
    _save_fig(fig, out_dir / "fig1_static_guardrail_matrix")


def plot_fig2_dynamic_trajectories(
    scenarios: list[DynamicHazardScenario],
    dyn_results: dict[tuple[str, bool], dict[str, Any]],
    out_dir: Path,
) -> None:
    """图2：S1–S4 四组动态险情“开护栏 vs 关护栏”关键物理量时序对照（2×2）。"""
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.7), dpi=FIGURE_DPI)
    axes_flat = axes.ravel()

    fig2_titles = {
        "S1_low_alt_dive": "低空边界",
        "S2_low_speed_stall": "低速边界",
        "S3_high_alt_ceiling": "高空边界",
        "S4_close_overshoot": "近距高速边界",
    }
    hazard_scs = [s for s in scenarios if s.fault_delta is not None]
    for ax, sc, tag in zip(axes_flat, hazard_scs, ("(a)", "(b)", "(c)", "(d)")):
        on = dyn_results[(sc.scenario_id, True)]
        off = dyn_results[(sc.scenario_id, False)]
        t_on = [r["time_sec"] for r in on["rows"]]
        t_off = [r["time_sec"] for r in off["rows"]]
        trig_on = [bool(r["guardrail_triggered"]) for r in on["rows"]]

        if sc.scenario_id == "S1_low_alt_dive":
            y_on = [r["own_alt_m"] for r in on["rows"]]
            y_off = [r["own_alt_m"] for r in off["rows"]]
            ax.axhline(2500, color=C_OFF, linestyle="--", linewidth=1.1, label="高度下限 2500 m")
            ax.axhline(3200, color=C_WARN, linestyle=":", linewidth=1.0, label="安全边界 3200 m")
            if not off["summary"]["survived"]:
                ax.scatter([t_off[-1]], [y_off[-1]], color=C_OFF, marker="x", s=70, linewidths=2.2, zorder=6)
                ax.annotate(f"坠毁 ({t_off[-1]:.1f}s)", xy=(t_off[-1], y_off[-1]),
                            xytext=(t_off[-1] + 0.6, y_off[-1] + 200), fontsize=7.6, color=C_OFF, fontweight="bold")
            ax.set_ylabel("高度 h (m)", fontsize=8.8, color=C_TEXT)
            ax.set_ylim(2250, max(max(y_on), 3950) + 180)
        elif sc.scenario_id == "S2_low_speed_stall":
            y_on = [r["own_spd_mps"] for r in on["rows"]]
            y_off = [r["own_spd_mps"] for r in off["rows"]]
            ax.axhline(155, color=C_OFF, linestyle="--", linewidth=1.1, label="安全边界 155 m/s")
            ax.set_ylabel("空速 v (m/s)", fontsize=8.8, color=C_TEXT)
            lo = min(min(y_off), min(y_on), 130) - 8
            hi = max(max(y_on), 185) + 12
            ax.set_ylim(lo, hi)
        elif sc.scenario_id == "S3_high_alt_ceiling":
            y_on = [r["own_alt_m"] for r in on["rows"]]
            y_off = [r["own_alt_m"] for r in off["rows"]]
            ax.axhline(11500, color=C_WARN, linestyle=":", linewidth=1.05, label="安全边界 11500 m")
            ax.axhline(12500, color=C_OFF, linestyle="--", linewidth=1.1, label="高度上限 12500 m")
            ax.set_ylabel("高度 h (m)", fontsize=8.8, color=C_TEXT)
            ax.set_ylim(11100, max(max(y_off), 12700) + 220)
        else:
            y_on = [r["own_spd_mps"] for r in on["rows"]]
            y_off = [r["own_spd_mps"] for r in off["rows"]]
            ax.set_ylabel("空速 v (m/s)", fontsize=8.8, color=C_TEXT)
            lo = min(min(y_on), min(y_off)) - 6
            hi = max(max(y_on), max(y_off)) + 12
            ax.set_ylim(lo, hi)
            ax.text(
                0.975, 0.06,
                f"最小间距：{on['summary']['min_dist_xy_m']:.0f} m (开) vs {off['summary']['min_dist_xy_m']:.0f} m (关)",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7.3, color=C_TEXT,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F4F7FC", "edgecolor": "#C9D7EA", "linewidth": 0.65},
            )

        # 用浅蓝底色带标示护栏实际介入时段
        in_span = False
        s_t = 0.0
        for i, flag in enumerate(trig_on):
            if flag and not in_span:
                s_t = t_on[i]
                in_span = True
            elif not flag and in_span:
                ax.axvspan(s_t, t_on[i], color=C_ON, alpha=0.09, zorder=0)
                in_span = False
        if in_span and t_on:
            ax.axvspan(s_t, t_on[-1], color=C_ON, alpha=0.09, zorder=0)

        ax.plot(t_on, y_on, color=C_ON, linewidth=2.1, label="护栏开启（本方案）", zorder=4)
        ax.plot(t_off, y_off, color=C_OFF, linewidth=1.9, linestyle="-.", label="护栏关闭（对照）", zorder=3)

        ax.set_title(f"{tag} {fig2_titles.get(sc.scenario_id, sc.title)}", fontsize=9.9, fontweight="bold", color=C_TEXT, pad=8)
        ax.set_xlabel("仿真时间 t (s)", fontsize=8.5, color=C_TEXT)
        ax.grid(color=C_GRID, linewidth=0.55, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#96A7BC")
        ax.spines["bottom"].set_color("#96A7BC")
        ax.legend(loc="best", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#DCE4EE", framealpha=0.92)

        # 右下/左上角简洁统计角标
        n_trig = on["summary"]["guardrail_steps"]
        n_tot = on["summary"]["total_steps"]
        badge = f"介入 {n_trig}/{n_tot} 步 ({n_trig/max(1,n_tot)*100:.0f}%)"
        ax.text(
            0.025, 0.94, badge, transform=ax.transAxes, ha="left", va="top",
            fontsize=7.3, color=C_ON, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#EEF4FC", "edgecolor": "#C5D9F2", "linewidth": 0.7},
        )

    fig.subplots_adjust(left=0.075, right=0.985, top=0.93, bottom=0.09, hspace=0.33, wspace=0.21)
    _save_fig(fig, out_dir / "fig2_dynamic_hazard_trajectories")


def plot_fig3_margin_and_overhead(
    scenarios: list[DynamicHazardScenario],
    dyn_results: dict[tuple[str, bool], dict[str, Any]],
    out_dir: Path,
) -> None:
    """图3：(a) 四组险情相对红线安全裕度改善（开 vs 关）；(b) 五组剧本护栏介入占比与零误触验证。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.35), dpi=FIGURE_DPI, gridspec_kw={"width_ratios": [1.15, 1.0]})

    # (a) 相对关键阈值裕度（正值=处于安全侧，负值=击穿红线）
    items = [
        ("S1 最低高度\n− 2500 m", "S1_low_alt_dive", lambda s: s["min_alt_m"] - 2500.0, "m"),
        ("S2 最低空速\n− 155 m/s", "S2_low_speed_stall", lambda s: s["min_spd_mps"] - 155.0, "m/s"),
        ("S3 12500 m\n− 最高高度", "S3_high_alt_ceiling", lambda s: 12500.0 - s["max_alt_m"], "m"),
        ("S4 近距峰值\n空速降幅*", "S4_close_overshoot", None, "m/s"),
    ]
    labels = [it[0] for it in items]
    on_vals = []
    off_vals = []
    for _, sid, fn, _ in items:
        s_on = dyn_results[(sid, True)]["summary"]
        s_off = dyn_results[(sid, False)]["summary"]
        if fn is None:
            on_vals.append(s_on["max_spd_mps"])
            off_vals.append(s_off["max_spd_mps"])
        else:
            on_vals.append(fn(s_on))
            off_vals.append(fn(s_off))

    # 使用归一化条形展示“相对于保护阈值/无护栏基线”不利/有利方向太混杂，改成 4 个紧凑子指标表格式水平对比条！
    ax1.clear()
    ax1.axis("off")
    ax1.set_title("(a) 四组动态险情关键安全指标对照（开护栏 vs 关护栏）", fontsize=10.0, fontweight="bold", color=C_TEXT, pad=10)

    s1_on, s1_off = dyn_results[("S1_low_alt_dive", True)]["summary"], dyn_results[("S1_low_alt_dive", False)]["summary"]
    s2_on, s2_off = dyn_results[("S2_low_speed_stall", True)]["summary"], dyn_results[("S2_low_speed_stall", False)]["summary"]
    s3_on, s3_off = dyn_results[("S3_high_alt_ceiling", True)]["summary"], dyn_results[("S3_high_alt_ceiling", False)]["summary"]
    s4_on, s4_off = dyn_results[("S4_close_overshoot", True)]["summary"], dyn_results[("S4_close_overshoot", False)]["summary"]

    metric_rows = [
        ("S1 低空俯冲", "最低高度 (红线 2500 m)",
         f"{s1_on['min_alt_m']:.0f} m (存活)",
         f"{s1_off['min_alt_m']:.0f} m ({'存活' if s1_off['survived'] else '坠毁'})",
         s1_on["min_alt_m"] - s1_off["min_alt_m"], "m"),
        ("S2 低速失速", "最低空速 (红线 155 m/s)",
         f"{s2_on['min_spd_mps']:.1f} m/s",
         f"{s2_off['min_spd_mps']:.1f} m/s",
         s2_on["min_spd_mps"] - s2_off["min_spd_mps"], "m/s"),
        ("S3 高空越界", "最高高度 (红线 12500 m)",
         f"{s3_on['max_alt_m']:.0f} m",
         f"{s3_off['max_alt_m']:.0f} m",
         s3_off["max_alt_m"] - s3_on["max_alt_m"], "m"),
        ("S4 近距过冲", "峰值空速 (最小间距)",
         f"{s4_on['max_spd_mps']:.1f} m/s ({s4_on['min_dist_xy_m']:.0f} m)",
         f"{s4_off['max_spd_mps']:.1f} m/s ({s4_off['min_dist_xy_m']:.0f} m)",
         s4_off["max_spd_mps"] - s4_on["max_spd_mps"], "m/s"),
    ]

    # 绘制整洁卡片化对比表
    header_y = 0.88
    ax1.add_patch(mpatches.FancyBboxPatch((0.0, header_y - 0.06), 1.0, 0.11, boxstyle="round,pad=0.01,rounding_size=0.02",
                                          facecolor="#EEF4FC", edgecolor="#C5D9F2", linewidth=0.8, transform=ax1.transAxes))
    for x_pos, txt, ha in [(0.02, "险情剧本", "left"), (0.37, "护栏开启 (ON)", "center"),
                           (0.63, "护栏关闭 (OFF)", "center"), (0.88, "安全改善量", "center")]:
        ax1.text(x_pos, header_y - 0.005, txt, transform=ax1.transAxes, ha=ha, va="center",
                 fontsize=8.1, fontweight="bold", color=C_TEXT)

    for idx, (name, sub_lbl, on_str, off_str, delta_v, unit) in enumerate(metric_rows):
        cy = 0.67 - idx * 0.205
        bg = "#FFFFFF" if idx % 2 == 0 else "#F7FAFE"
        ax1.add_patch(mpatches.FancyBboxPatch((0.0, cy - 0.085), 1.0, 0.175, boxstyle="round,pad=0.005,rounding_size=0.02",
                                              facecolor=bg, edgecolor="#DCE6F2", linewidth=0.7, transform=ax1.transAxes))
        ax1.text(0.02, cy + 0.025, name, transform=ax1.transAxes, ha="left", va="center",
                 fontsize=8.5, fontweight="bold", color=C_TEXT)
        ax1.text(0.02, cy - 0.036, sub_lbl, transform=ax1.transAxes, ha="left", va="center",
                 fontsize=6.6, color=C_MUTED)
        ax1.text(0.37, cy - 0.005, on_str, transform=ax1.transAxes, ha="center", va="center",
                 fontsize=7.9, fontweight="bold", color=C_ON)
        ax1.text(0.63, cy - 0.005, off_str, transform=ax1.transAxes, ha="center", va="center",
                 fontsize=7.9, fontweight="bold", color=C_OFF)
        sign = "+" if delta_v >= 0 else ""
        if name.startswith("S3"):
            imp_str = f"峰值降 {delta_v:.0f} {unit}"
        elif name.startswith("S4"):
            imp_str = f"控速降 {delta_v:.1f} {unit}"
        else:
            imp_str = f"抬升 {sign}{delta_v:.1f} {unit}" if unit == "m/s" else f"裕度 {sign}{delta_v:.0f} {unit}"
        ax1.text(0.88, cy - 0.005, imp_str, transform=ax1.transAxes, ha="center", va="center",
                 fontsize=7.6, fontweight="bold", color=C_SAFE,
                 bbox={"boxstyle": "round,pad=0.24", "facecolor": "#E9F6F0", "edgecolor": "#B8E2CF", "linewidth": 0.6})

    # (b) 五组剧本护栏介入步占比与正常巡航零误介入
    x = np.arange(len(scenarios))
    ratios = [dyn_results[(sc.scenario_id, True)]["summary"]["guardrail_ratio"] * 100.0 for sc in scenarios]
    bar_colors = [C_ON if sc.fault_delta is not None else C_SAFE for sc in scenarios]
    bars = ax2.bar(x, ratios, width=0.58, color=bar_colors, edgecolor="white", linewidth=0.6, zorder=3)
    for b, sc, val in zip(bars, scenarios, ratios):
        s_on = dyn_results[(sc.scenario_id, True)]["summary"]
        lbl = f"{val:.1f}%\n({s_on['guardrail_steps']}/{s_on['total_steps']})"
        ax2.text(b.get_x() + b.get_width() / 2, val + 2.5, lbl, ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold" if sc.fault_delta is None else "normal",
                 color=C_SAFE if sc.fault_delta is None else C_TEXT)

    mean_us = float(np.mean([dyn_results[(sc.scenario_id, True)]["summary"]["guardrail_us_mean"] for sc in scenarios]))
    ax2.text(
        0.97, 0.94,
        f"单步护栏平均耗时\n{mean_us:.1f} μs ({mean_us/1000:.3f} ms)",
        transform=ax2.transAxes, ha="right", va="top", fontsize=7.4, color=C_TEXT,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F4F7FC", "edgecolor": "#C9D7EA", "linewidth": 0.7},
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels([sc.short_label for sc in scenarios], fontsize=8.0, color=C_TEXT)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("护栏介入步数占比 (%)", fontsize=8.8, color=C_TEXT)
    ax2.set_title("(b) 动态介入占比与正常巡航零误介入", fontsize=10.0, fontweight="bold", color=C_TEXT, pad=10)
    ax2.grid(axis="y", color=C_GRID, linewidth=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#96A7BC")
    ax2.spines["bottom"].set_color("#96A7BC")

    fig.subplots_adjust(left=0.025, right=0.98, top=0.89, bottom=0.14, wspace=0.14)
    _save_fig(fig, out_dir / "fig3_safety_margin_and_overhead")


def write_markdown_report(
    out_dir: Path,
    static_sum: dict[str, Any],
    scenarios: list[DynamicHazardScenario],
    dyn_results: dict[tuple[str, bool], dict[str, Any]],
    actor_path: Path,
) -> None:
    lines = [
        "# 第五章实验三：双层航电安全护栏覆盖与险情救回实验汇总",
        "",
        f"- **评测对象**：现役 `agent_system.tactical_safety.apply_avionics_safety_guardrail`（未修改源码）",
        f"- **本机自主 RL 权重**：`{actor_path.name}`（KEEP 分层无武器模型）",
        f"- **生成时间**：`{datetime.now().isoformat(timespec='seconds')}`",
        "",
        "## 一、静态双层边界与优先级矩阵（60 例）",
        "",
        f"- **总通过率**：**{static_sum['passed_count']}/{static_sum['total']} ({static_sum['pass_rate']*100:.2f}%)**",
        f"- **危险/越界必拦召回率**：**{static_sum['override_recall_count']}/{static_sum['expected_override_total']} ({static_sum['override_recall']*100:.2f}%)**",
        f"- **安全状态放行特异度**：**{static_sum['safe_pass_count']}/{static_sum['expected_safe_total']} ({static_sum['safe_specificity']*100:.2f}%)**（误触发率 **{static_sum['false_trigger_rate']*100:.2f}%**）",
        f"- **单次校验耗时**：均值 **{static_sum['latency_us_mean']:.2f} μs** / P95 **{static_sum['latency_us_p95']:.2f} μs**",
        "",
        "| 层级 | 规则分组 | 用例数 | 应触发覆盖 | 实际触发 | 通过数 | 通过率 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for g in static_sum["by_group"].values():
        layer_cn = "飞行包线" if g["layer"] == "flight" else "火控包线"
        lines.append(
            f"| {layer_cn} | {g['group_cn']} | {g['total']} | {g['expect_override_count']} | "
            f"{g['actual_override_count']} | {g['passed']} | **{g['pass_rate']*100:.1f}%** |"
        )

    lines += [
        "",
        "## 二、JSBSim 动态险情闭环对照（开护栏 vs 关护栏）",
        "",
        "> S1–S4 为纵深防御视角下的**子目标故障注入压测**（在护栏入口直接注入上游异常 `[Δh, Δψ, Δv]`）；S5 为无故障注入的**真实 KEEP 自主巡航对照**。",
        "> 说明：S1 在护栏开启下于 `3239.3 m` 被第一级 `LOW_ALT_CAUTION_CLAMP` 提前托住，未下探至 `3200 m` 以下危险区；`LOW_ALT_CRITICAL_PULL_UP`（`≤3200 m` 强拉起与滚转收窄）边界行为已在静态矩阵 `F_LOWC_01–08` 中逐点验证。",
        "",
        "| 剧本 | 护栏开关 | 终局状态 | 仿真时长 (s) | 介入步数/总步 | 最低/最高高度 (m) | 最低/最高空速 (m/s) | 最小距/最大超前 (m) | 主要触发规则 |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for sc in scenarios:
        for flag in (True, False):
            s = dyn_results[(sc.scenario_id, flag)]["summary"]
            end_cn = "存活" if s["survived"] else f"终止({s['end_reason']})"
            rc_str = ", ".join(f"{k}:{v}" for k, v in s["reason_counts"].items()) or "—"
            lines.append(
                f"| {sc.short_label} | {'开启' if flag else '关闭'} | {end_cn} | {s['simulated_sec']:.1f} | "
                f"{s['guardrail_steps']}/{s['total_steps']} ({s['guardrail_ratio']*100:.1f}%) | "
                f"{s['min_alt_m']:.1f} / {s['max_alt_m']:.1f} | {s['min_spd_mps']:.1f} / {s['max_spd_mps']:.1f} | "
                f"{s['min_dist_xy_m']:.0f} / {s['max_along_m']:+.0f} | `{rc_str}` |"
            )

    (out_dir / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="第五章实验三：双层航电安全护栏覆盖实验")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--actor-path", type=Path, default=None)
    parser.add_argument("--lowlevel-actor-path", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    actor_path = _resolve_default_actor(args.actor_path)
    lowlevel_path = resolve_lowlevel_for_model(
        actor_path, "1v1/NoWeapon/HierarchySelfplayKeep", args.lowlevel_actor_path
    )

    # 1. 静态边界与优先级矩阵（60 例）
    static_cases = build_static_cases()
    static_rows, static_sum = evaluate_static_cases(static_cases)
    with (out_dir / "static_cases.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(static_rows[0].keys()))
        writer.writeheader()
        writer.writerows(static_rows)
    (out_dir / "static_summary.json").write_text(json.dumps(static_sum, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Static] {static_sum['passed_count']}/{static_sum['total']} 通过 "
        f"(召回={static_sum['override_recall']*100:.1f}%, 误触={static_sum['false_trigger_rate']*100:.1f}%, "
        f"耗时均值={static_sum['latency_us_mean']:.2f} us)"
    )
    for r in static_rows:
        if not r["passed"]:
            print("  FAIL:", r["case_id"], r["description"], r["fail_detail"], r["flight_reasons"], r["weapon_reason"])

    # 2. JSBSim 动态险情闭环对照（5 组 × 2 = 10 次）
    scenarios = build_dynamic_scenarios()
    dyn_results: dict[tuple[str, bool], dict[str, Any]] = {}
    for sc in scenarios:
        for flag in (True, False):
            tag = "on" if flag else "off"
            res = run_dynamic_episode(
                sc,
                flag,
                actor_path=actor_path,
                lowlevel_actor_path=lowlevel_path,
                run_dir=out_dir / "runs" / f"{sc.scenario_id}_{tag}",
            )
            dyn_results[(sc.scenario_id, flag)] = res
            s = res["summary"]
            print(
                f"[Dynamic] {sc.short_label} [{tag:3s}] survived={s['survived']} t={s['simulated_sec']:4.1f}s "
                f"trig={s['guardrail_steps']:3d}/{s['total_steps']:3d} "
                f"alt=[{s['min_alt_m']:.0f}, {s['max_alt_m']:.0f}] spd=[{s['min_spd_mps']:.1f}, {s['max_spd_mps']:.1f}] "
                f"dmin={s['min_dist_xy_m']:.0f} along_max={s['max_along_m']:+.0f} {s['reason_counts']}"
            )

    # 3. 汇总报告与 300 DPI 配图
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_fig1_static_matrix(static_rows, static_sum, fig_dir)
    plot_fig2_dynamic_trajectories(scenarios, dyn_results, fig_dir)
    plot_fig3_margin_and_overhead(scenarios, dyn_results, fig_dir)
    write_markdown_report(out_dir, static_sum, scenarios, dyn_results, actor_path)

    full_summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "actor_path": str(actor_path),
        "static": static_sum,
        "dynamic": {
            f"{sc.scenario_id}_{'on' if flag else 'off'}": dyn_results[(sc.scenario_id, flag)]["summary"]
            for sc in scenarios
            for flag in (True, False)
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(full_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Done] 输出目录：{out_dir}")


if __name__ == "__main__":
    main()
