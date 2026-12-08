from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .tactical_actions import ACTION_BY_ID, action_name, coerce_action_id, weapon_roe_chinese_name
from .tactical_parser import TacticalDecision
from .tactical_policy import SubgoalOutput


@dataclass(frozen=True)
class ScheduledTacticalAction:
    action_id: int
    source: str
    reason: str
    remaining_manual_steps: int
    actor_action_id: int | None = None
    manual_action_id: int | None = None


class TacticalActionScheduler:
    """兼容旧版 Discrete(12) 战术原语通道的人工接管与 actor fallback 调度器。"""

    def __init__(self, *, hold_steps: int = 10, default_action_id: int = 0) -> None:
        self.hold_steps = max(int(hold_steps), 1)
        self.default_action_id = default_action_id
        self._manual_decision: TacticalDecision | None = None
        self._remaining_manual_steps = 0

    def clear_manual(self) -> None:
        self._manual_decision = None
        self._remaining_manual_steps = 0

    def update_manual(self, decision: TacticalDecision | None) -> None:
        if decision is None:
            return
        action_id = coerce_action_id(decision.action_id)
        if not decision.valid or action_id is None:
            return
        self._manual_decision = decision
        self._remaining_manual_steps = self.hold_steps

    def select(self, *, actor_action_id: int | None, manual_decision: TacticalDecision | None = None) -> ScheduledTacticalAction:
        self.update_manual(manual_decision)

        if self._manual_decision is not None and self._remaining_manual_steps > 0:
            action_id = int(self._manual_decision.action_id)
            self._remaining_manual_steps -= 1
            return ScheduledTacticalAction(
                action_id=action_id,
                source="manual",
                reason=self._manual_decision.reason or f"人工指令接管为 {action_name(action_id)}。",
                remaining_manual_steps=self._remaining_manual_steps,
                actor_action_id=coerce_action_id(actor_action_id),
                manual_action_id=action_id,
            )

        self.clear_manual()
        actor_action = coerce_action_id(actor_action_id)
        if actor_action is None:
            actor_action = self.default_action_id if self.default_action_id in ACTION_BY_ID else 0
            reason = "actor 输出非法，使用默认战术动作。"
        else:
            reason = "无人工指令，使用 actor fallback 自主动作。"
        return ScheduledTacticalAction(
            action_id=actor_action,
            source="actor_fallback",
            reason=reason,
            remaining_manual_steps=0,
            actor_action_id=actor_action,
            manual_action_id=None,
        )


@dataclass(frozen=True)
class ScheduledSubgoalCommand:
    """统一三维物理子目标总线与武器 ROE 正交调度输出（送入双层航电安全护栏前）。"""

    delta_control: np.ndarray
    shoot_cmd: int
    source: str  # "manual" | "actor_fallback"
    maneuver_action_id: int | None
    weapon_roe: str  # 当前常驻 ROE 状态: "AUTO" | "HOLD"
    requested_weapon_roe: str  # 本步生效的 ROE 动作: "AUTO" | "HOLD" | "FIRE_ONCE"
    reason: str
    remaining_manual_steps: int
    rl_delta_control: np.ndarray
    rl_shoot_intent: int


class SubgoalBusScheduler:
    """第五章双模子目标总线调度器：正交维护机动接管时间窗与武器 ROE 状态机。"""

    def __init__(
        self,
        *,
        hold_steps: int = 10,
        initial_weapon_roe: str = "AUTO",
        missile_aware: bool = False,
    ) -> None:
        from envs.JSBSim.tasks.singlecombat_task import TacticalActionTranslator
        from envs.JSBSim.tasks.singlecombat_with_missle_task import TacticalMissileAwareMixin

        self.hold_steps = max(int(hold_steps), 1)
        self.initial_weapon_roe = "HOLD" if str(initial_weapon_roe).upper() == "HOLD" else "AUTO"
        self.missile_aware = bool(missile_aware)
        self._grounder = TacticalMissileAwareMixin() if self.missile_aware else TacticalActionTranslator()
        self.reset()

    def reset(self) -> None:
        self._manual_decision: TacticalDecision | None = None
        self._remaining_manual_steps = 0
        self._weapon_roe: str = self.initial_weapon_roe

    @property
    def weapon_roe(self) -> str:
        return self._weapon_roe

    @property
    def remaining_manual_steps(self) -> int:
        return self._remaining_manual_steps

    def clear_manual_maneuver(self) -> None:
        self._manual_decision = None
        self._remaining_manual_steps = 0

    def ground_tactical_action(self, env: Any, agent_id: str, action_id: int) -> np.ndarray:
        """将离散战术原语 0..11 接地为未加安全覆写的连续三维子目标 g_LLM = [Δh, Δψ, Δv]。"""
        return self._grounder._tactical_action_to_delta_control(
            env, agent_id, int(action_id), apply_safety=False
        )

    def select(
        self,
        *,
        rl_output: SubgoalOutput,
        env: Any,
        agent_id: str,
        manual_decision: TacticalDecision | None = None,
    ) -> ScheduledSubgoalCommand:
        fire_once_requested = False
        roe_changed_note = ""

        if manual_decision is not None and manual_decision.valid:
            # 1. 机动通道更新（仅 OVERRIDE 且动作有效时接管时间窗；KEEP_AUTO 不打断当前自主态或已有接管）。
            if manual_decision.maneuver_mode == "OVERRIDE":
                action_id = coerce_action_id(manual_decision.action_id)
                if action_id is not None:
                    self._manual_decision = manual_decision
                    self._remaining_manual_steps = self.hold_steps

            # 2. 武器 ROE 通道更新（与机动通道完全正交）。
            if manual_decision.weapon_roe == "HOLD":
                self._weapon_roe = "HOLD"
                roe_changed_note = "武器授权置为 HOLD（武器静默）"
            elif manual_decision.weapon_roe == "AUTO":
                self._weapon_roe = "AUTO"
                roe_changed_note = "武器授权置为 AUTO（自由开火）"
            elif manual_decision.weapon_roe == "FIRE_ONCE":
                fire_once_requested = True
                roe_changed_note = f"触发单次击发请求（完成后回落 {self._weapon_roe}）"

        rl_delta = np.asarray(rl_output.delta_control, dtype=np.float32).reshape(3)
        rl_shoot = int(bool(rl_output.shoot_intent))

        # 机动总线输出：接管期内接地输出 g_LLM，归零后无冲击切回第四章 g_RL。
        if self._manual_decision is not None and self._remaining_manual_steps > 0:
            action_id = int(self._manual_decision.action_id)
            self._remaining_manual_steps -= 1
            delta_control = self.ground_tactical_action(env, agent_id, action_id)
            source = "manual"
            maneuver_action_id: int | None = action_id
            maneuver_note = self._manual_decision.reason or f"人工机动接管为 {action_name(action_id)}"
        else:
            self.clear_manual_maneuver()
            delta_control = rl_delta.copy()
            source = "actor_fallback"
            maneuver_action_id = rl_output.action_id
            maneuver_note = "第四章纯子目标 HRL 自主飞行"

        # 武器火控通道输出：FIRE_ONCE 仅本步生效，常驻 ROE 维持 AUTO 或 HOLD。
        if fire_once_requested:
            shoot_cmd = 1
            requested_weapon_roe = "FIRE_ONCE"
        elif self._weapon_roe == "HOLD":
            shoot_cmd = 0
            requested_weapon_roe = "HOLD"
        else:
            shoot_cmd = rl_shoot
            requested_weapon_roe = "AUTO"

        reason = f"{maneuver_note}；{roe_changed_note}" if roe_changed_note else (
            f"{maneuver_note}（当前ROE={self._weapon_roe}/{weapon_roe_chinese_name(self._weapon_roe)}）"
        )

        return ScheduledSubgoalCommand(
            delta_control=delta_control,
            shoot_cmd=shoot_cmd,
            source=source,
            maneuver_action_id=maneuver_action_id,
            weapon_roe=self._weapon_roe,
            requested_weapon_roe=requested_weapon_roe,
            reason=reason,
            remaining_manual_steps=self._remaining_manual_steps,
            rl_delta_control=rl_delta,
            rl_shoot_intent=rl_shoot,
        )
