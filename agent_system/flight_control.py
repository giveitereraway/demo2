"""双机仿真中的目标管理、条件控制、队列编辑与实时状态播报。所有计时均使用 JSBSim 时间。"""
from __future__ import annotations

import numpy as np

from envs.JSBSim.tasks.keep_targets import measurements
from envs.JSBSim.utils.utils import in_range_deg
from .flight_plan import AXES, FIELDS, LIMITS, REL_KEYS, check_targets, validate_plan
from .tactical_policy import HierarchicalSubgoalPolicy
from .tactical_safety import apply_avionics_safety_guardrail, avionics_state_from_env


FOLLOW_GAP = 1000.0
SIDE_GAP = 450.0
LEAD_GAP = 300.0
LEAVE_GAP = 3000.0
WAIT_TIMEOUT = 90
UNTIL_TIMEOUT = 150


def _read_field(subject: str, field: str, own, leader) -> float:
    sim = own if subject == "SELF" else leader
    if sim is None or not sim.is_alive:
        raise ValueError("条件中的飞机不可用")
    if field == "distance_m":
        actual = float(np.linalg.norm(own.get_position() - sim.get_position()))
    elif field == "vertical_mps":
        actual = float(sim.get_velocity()[2])
    else:
        actual = float(measurements(sim)[("altitude_m", "heading_deg", "speed_mps").index(field)])
    if not np.isfinite(actual):
        raise ValueError("条件观测无效")
    return actual


def _condition_met(condition: dict, own, leader) -> bool:
    if "all" in condition:
        return all(_condition_met(sub, own, leader) for sub in condition["all"])
    if "any" in condition:
        return any(_condition_met(sub, own, leader) for sub in condition["any"])
    if "not" in condition:
        return not _condition_met(condition["not"], own, leader)
    field = condition["field"]
    actual = _read_field(condition["subject"], field, own, leader)
    if "compare_to" in condition:
        ref = _read_field(condition["compare_to"], field, own, leader)
        actual = float(in_range_deg(actual - ref)) if field == "heading_deg" else actual - ref
    value = condition["value"]
    return {">": actual > value, ">=": actual >= value,
            "<": actual < value, "<=": actual <= value}[condition["op"]]


def _condition_text(condition: dict) -> str:
    if "all" in condition:
        return " 且 ".join(_condition_text(sub) for sub in condition["all"])
    if "any" in condition:
        return " 或 ".join(_condition_text(sub) for sub in condition["any"])
    if "not" in condition:
        return f"不满足({_condition_text(condition['not'])})"
    who = "本机" if condition["subject"] == "SELF" else condition["subject"]
    field = next(k for k, v in FIELDS.items() if v == condition["field"])
    unit = "度" if field == "航向" else "米/秒" if "速度" in field else "米"
    if "compare_to" in condition:
        other = "本机" if condition["compare_to"] == "SELF" else condition["compare_to"]
        return f"{who}相对{other}的{field}差 {condition['op']} {condition['value']:g} {unit}"
    return f"{who} 的{field} {condition['op']} {condition['value']:g} {unit}"


def _waiting_text(condition: dict) -> str:
    return f"保持当前状态，等待 {_condition_text(condition)}"


def _describe_step(step: dict) -> str:
    if "if" in step:
        return f"条件分支({_condition_text(step['if'])})"
    if "follow" in step:
        sec = f" {step['seconds']:g}秒" if "seconds" in step else ""
        return f"跟随{step['follow']}{sec}"
    if "overtake" in step:
        side = "左侧" if step.get("side") == "left" else "右侧" if step.get("side") == "right" else ""
        return f"{side}超越{step['overtake']}"
    if "leave" in step:
        return f"远离{step['leave']}"
    axes = []
    labels = (("altitude_m", "高度", "米"), ("climb_m", "爬升", "米"),
              ("heading_deg", "航向", "°"), ("turn_deg", "转向", "°"),
              ("speed_mps", "速度", "m/s"), ("accelerate_mps", "调速", "m/s"))
    for key, label, unit in labels:
        if key in step:
            axes.append(f"{label}{step[key]:g}{unit}")
    base = "、".join(axes) or "保持"
    if "seconds" in step:
        base += f" {step['seconds']:g}秒"
    if "until" in step:
        base += f"(直到{_condition_text(step['until'])})"
    return base


def _bearing_label(front: float, right: float) -> str:
    angle = np.degrees(np.arctan2(right, front))
    names = ("正前方", "右前方", "正右侧", "右后方", "正后方", "左后方", "正左侧", "左前方")
    return names[int((angle + 22.5) % 360 // 45)]


def format_status(own, leader, tasks: "FlightTasks", topic: str = "all", target_name: str = "A") -> str:
    """根据当前仿真遥测与任务队列生成确定性中文状态播报。"""
    parts = []
    alt, hdg, spd = measurements(own)
    vz = float(own.get_velocity()[2])
    if topic in ("self", "all"):
        parts.append(f"本机：高度 {alt:.0f} 米，航向 {hdg:.1f}°，速度 {spd:.1f} 米/秒，垂直速度 {vz:+.1f} 米/秒")
    if topic in ("leader", "all"):
        if target_name != "A" or leader is None or not leader.is_alive:
            parts.append(f"领机 {target_name} 不可用")
        else:
            l_alt, l_hdg, l_spd = measurements(leader)
            dist = float(np.linalg.norm(own.get_position() - leader.get_position()))
            rel = leader.get_position()[:2] - own.get_position()[:2]
            rad = np.radians(hdg)
            front = float(rel[0] * np.cos(rad) + rel[1] * np.sin(rad))
            right = float(-rel[0] * np.sin(rad) + rel[1] * np.cos(rad))
            sector = _bearing_label(front, right) if np.linalg.norm(rel) >= 1.0 else "同位置"
            parts.append(
                f"领机 A：高度 {l_alt:.0f} 米（{l_alt - alt:+.0f} 米），航向 {l_hdg:.1f}°，"
                f"速度 {l_spd:.1f} 米/秒（{l_spd - spd:+.1f} 米/秒），位于本机{sector} {dist:.0f} 米"
            )
    if topic in ("queue", "all"):
        if not tasks.steps:
            parts.append("任务队列：当前处于 KEEP 自主模式，无待执行步骤")
        else:
            state = "等待条件" if tasks.wait_since is not None else "执行中"
            summary = " -> ".join(_describe_step(s) for s in tasks.steps)
            parts.append(f"任务队列（{state}，共 {len(tasks.steps)} 步）：{summary}")
    return "；".join(parts)


def _fixed_goal(step, current):
    goal = current.copy()
    for i, (absolute, relative) in enumerate(AXES):
        if absolute not in step and relative not in step:
            continue
        goal[i] = step.get(absolute, current[i] + step.get(relative, 0))
        if i == 1:
            goal[i] %= 360
        lo, hi = LIMITS[absolute]
        if not lo <= goal[i] <= hi:
            raise ValueError("目标超出飞行指令范围")
    return goal


def _relative(own, leader):
    if leader is None or not leader.is_alive:
        raise ValueError("找不到领机 A")
    velocity = leader.get_velocity()[:2]
    speed = np.linalg.norm(velocity)
    if speed < 1 or not np.isfinite(speed):
        raise ValueError("领机 A 航迹无效")
    north, east = velocity / speed
    offset = own.get_position()[:2] - leader.get_position()[:2]
    along, cross = offset @ (north, east), offset @ (-east, north)
    return along, cross, np.degrees(np.arctan2(east, north))


def _patch_step(step: dict, patch: dict) -> dict:
    if "if" in step:
        raise ValueError("当前步骤为条件分支，暂不支持直接改参")
    updated = step.copy()
    for absolute, relative in AXES:
        if absolute in patch:
            updated.pop(relative, None)
        elif relative in patch:
            updated.pop(absolute, None)
    updated.update(patch)
    rel = updated.keys() & REL_KEYS.keys()
    if rel:
        task = next(iter(rel))
        allowed = REL_KEYS[task] | {"when", "until"}
        if not updated.keys() <= allowed:
            raise ValueError(f"当前 {task} 步骤不支持修改该参数")
    return validate_plan([updated])[0]


class FlightTasks:
    """每步只执行队首。支持计划替换、条件分支、过程终止、队列编辑与状态查询。"""

    def __init__(self):
        self.steps = []
        self.started = None
        self.wait_since = None
        self.side = 0
        self.stable = None
        self.fixed = np.zeros(3)

    def _apply_incoming(self, own, leader, target, incoming) -> tuple[str, bool]:
        """应用新指令，返回 (前置事件文本, 是否立即结束本步并跳过队列推进)。"""
        available = {"A"} if leader is not None and leader.is_alive else set()
        if isinstance(incoming, list):
            incoming = {"op": "replace", "steps": incoming}
        op = incoming["op"]

        if op == "query":
            return format_status(own, leader, self, incoming["topic"], incoming.get("target", "A")), False

        if op == "replace":
            steps = incoming["steps"]
            try:
                check_targets(steps, available)
            except ValueError as exc:
                return f"{exc}，未切换任务", False
            self.steps = list(steps)
            self.started = self.wait_since = None
            return "", False

        if op == "append":
            steps = incoming["steps"]
            try:
                check_targets(steps, available)
            except ValueError as exc:
                return f"{exc}，未追加任务", False
            if len(self.steps) + len(steps) > 16:
                return "追加后超出 16 步上限，未修改队列", False
            was_empty = not self.steps
            self.steps.extend(steps)
            if was_empty:
                self.started = self.wait_since = None
                return "", False
            return f"已在队列末尾追加 {len(steps)} 步，当前共 {len(self.steps)} 步", False

        if op == "skip":
            if not self.steps:
                return "当前处于自主模式，没有可跳过的步骤", True
            self.steps.pop(0)
            self.started = self.stable = self.wait_since = None
            if not self.steps:
                now = own.get_sim_time()
                target.target[:] = measurements(own)
                target.written[:] = now
                return "已跳过最后一步，恢复自主", True
            return "已跳过当前步骤", False

        if op == "trim":
            if len(self.steps) <= 1:
                return "当前没有待取消的后续步骤", False
            removed = len(self.steps) - 1
            del self.steps[1:]
            return f"已取消后续 {removed} 步，仅保留当前步骤", False

        if op == "modify":
            if not self.steps:
                return "当前处于自主模式，没有可修改的步骤", True
            patch = incoming["patch"]
            try:
                updated = _patch_step(self.steps[0], patch)
            except ValueError as exc:
                return f"{exc}，未修改当前步骤", False
            self.steps[0] = updated
            if patch.keys() != {"seconds"}:
                self.started = self.stable = None
                if "side" in patch:
                    self.side = 0
            return f"已修改当前步骤：{_describe_step(updated)}", False

        return "不支持的指令类型", False

    def update(self, own, leader, target, plan=None):
        now = own.get_sim_time()
        current = measurements(own)
        prefix = ""
        explicit_handover = False
        if plan is not None:
            if isinstance(plan, list) and not plan:
                explicit_handover = True
            elif isinstance(plan, dict) and plan.get("op") == "replace" and not plan.get("steps"):
                explicit_handover = True
            prefix, done_early = self._apply_incoming(own, leader, target, plan)
            if done_early:
                return prefix
        if not self.steps and not explicit_handover:
            return prefix

        def _join(msg: str) -> str:
            if prefix and msg:
                return f"{prefix}；{msg}"
            return prefix or msg

        event = "恢复自主"
        branch_note = ""
        try:
            while self.steps:
                step = self.steps[0]
                first = self.started is None
                if first:
                    if self.wait_since is not None and now - self.wait_since >= WAIT_TIMEOUT - 1e-6:
                        raise ValueError("等待条件超时")
                    if "when" in step and not _condition_met(step["when"], own, leader):
                        if self.wait_since is None:
                            self.wait_since = now
                            target.target[:] = current
                            target.written[:] = now
                            return _join(_waiting_text(step["when"]))
                        return prefix
                    self.wait_since = None
                    if "if" in step:
                        hit = _condition_met(step["if"], own, leader)
                        chosen = step["then"] if hit else step["else"]
                        branch_note = "满足条件，执行主分支" if hit else "未满足条件，执行否则分支"
                        self.steps[:1] = [dict(s) for s in chosen]
                        self.started = self.stable = None
                        continue
                    self.started, self.stable, self.side = now, None, 0

                if "until" in step and _condition_met(step["until"], own, leader):
                    self.steps.pop(0)
                    self.started = self.stable = None
                    event = "满足终止条件，恢复自主"
                    continue

                if "follow" in step or "overtake" in step or "leave" in step:
                    if first and "leave" in step:
                        self.fixed = current.copy()
                    goal, reached = self.dynamic_goal(step, own, leader, current)
                    dwell = step.get("seconds", np.inf) if "follow" in step else 3 if "overtake" in step else step.get("seconds", 1)
                    timeout = UNTIL_TIMEOUT if np.isinf(dwell) and "until" in step else 150 + dwell
                else:
                    if first:
                        self.fixed = _fixed_goal(step, current)
                        change = self.fixed - current
                        change[1] = in_range_deg(change[1])
                        self.tolerance = np.where(change == 0, [80, 5, 15],
                                                  np.clip(abs(change) * 0.15, [2, .5, 1], [50, 3, 5]))
                    goal = self.fixed
                    pure_until = not (step.keys() - {"when", "until"})
                    if pure_until:
                        reached, dwell, timeout = False, np.inf, UNTIL_TIMEOUT
                    else:
                        error = goal - current
                        error[1] = in_range_deg(error[1])
                        reached = np.all(np.abs(error) <= self.tolerance)
                        dwell = step.get("seconds", 1)
                        timeout = 90 + dwell

                if not reached:
                    self.stable = None
                elif self.stable is None:
                    self.stable = now
                if self.stable is not None and now - self.stable >= dwell - 1e-6:
                    self.steps.pop(0)
                    self.started = None
                    event = "全部完成，恢复自主"
                    continue
                if now - self.started >= timeout:
                    raise ValueError("步骤超时")
                # 固定指令写入一次。动态目标按实际变化更新各轴的写入时间。
                changed = (goal != target.target) | first
                target.target[:] = goal
                target.written[changed] = now
                if first:
                    until_note = f"，直到 {_condition_text(step['until'])}" if "until" in step else ""
                    if "follow" in step:
                        gap = step.get("distance_m", FOLLOW_GAP)
                        lat = step.get("lateral_m", 0)
                        pos = f"（后距 {gap:g} 米" + (f"，{'右' if lat > 0 else '左'}偏 {abs(lat):g} 米" if lat else "") + "）"
                        if "seconds" not in step:
                            msg = f"持续跟随 {step['follow']}{pos}{until_note or '，直到取消或接收新指令'}"
                        else:
                            msg = f"跟随 {step['follow']}{pos}，稳定保持 {dwell:g} 秒{until_note}"
                    elif "overtake" in step:
                        side = "左侧" if step.get("side") == "left" else "右侧" if step.get("side") == "right" else "侧方"
                        msg = f"从{side}超过 {step['overtake']}{until_note}"
                    elif "leave" in step:
                        if "seconds" in step and "distance_m" not in step:
                            msg = f"远离 {step['leave']}，持续 {dwell:g} 秒{until_note}"
                        else:
                            msg = f"远离 {step['leave']}，拉开至 {step.get('distance_m', LEAVE_GAP):g} 米{until_note}"
                    elif not (step.keys() - {"when", "until"}):
                        msg = f"保持当前状态{until_note}"
                    elif not (step.keys() - {"when", "until", "seconds"}):
                        msg = f"保持当前状态 {dwell:g} 秒{until_note}"
                    else:
                        hold = f"，到达后保持 {dwell:g} 秒" if "seconds" in step else ""
                        msg = f"飞向目标高度 {goal[0]:.0f} 米、航向 {goal[1]:.1f}°、速度 {goal[2]:.1f} 米/秒{hold}{until_note}"
                    if branch_note:
                        msg = f"{branch_note}；{msg}"
                    return _join(msg)
                return prefix
        except ValueError as exc:
            event = f"{exc}，终止任务并恢复自主"
            self.steps.clear()
        # 丢弃接管前与未完成的人工目标，交还后的 KEEP 从此刻开始并解除高度保持锁。
        target.target[:] = current
        target.written[:] = now
        if hasattr(target, "unlock_altitude"):
            target.unlock_altitude(own)
        self.started = self.stable = self.wait_since = None
        return _join(f"{branch_note}；{event}" if branch_note else event)

    def dynamic_goal(self, step, own, leader, current):
        if "leave" in step:
            if leader is None or not leader.is_alive:
                raise ValueError(f"找不到领机 {step['leave']}")
            away = own.get_position()[:2] - leader.get_position()[:2]
            dist = float(np.linalg.norm(away))
            heading = np.degrees(np.arctan2(away[1], away[0])) % 360 if dist >= 1.0 else (current[1] + 180) % 360
            goal = np.array([np.clip(self.fixed[0], 4000, 11500), heading, np.clip(max(current[2], 270.0), 160, 340)])
            if not np.isfinite(goal).all():
                raise ValueError("领机数据无效")
            reached = True if ("seconds" in step and "distance_m" not in step) else dist >= step.get("distance_m", LEAVE_GAP)
            return goal, reached

        along, cross, course = _relative(own, leader)
        altitude, _, speed = measurements(leader)
        aligned = abs(in_range_deg(current[1] - course)) <= 30
        if "follow" in step:
            forward = -float(step.get("distance_m", FOLLOW_GAP))
            lateral = float(step.get("lateral_m", 0.0))
            reached = abs(along - forward) <= 200 and abs(cross - lateral) <= 150
        else:
            if not self.side:
                if not aligned or along >= 0 or abs(cross) > -along:
                    raise ValueError("超越须从同向后方或侧后方开始")
                if "side" in step:
                    self.side = -1 if step["side"] == "left" else 1
                else:
                    self.side = 1 if cross >= 0 else -1
            forward, lateral = LEAD_GAP + 500, self.side * SIDE_GAP
            reached = along >= LEAD_GAP and abs(cross - lateral) <= 200
        # 以领机地速方向建立虚拟目标点。纵向误差调速，侧向误差修正航向。
        turn = np.degrees(np.arctan2(lateral - cross, 1500))
        heading = (course + np.clip(turn, -25, 25)) % 360
        speed = np.clip(speed + 0.05 * (forward - along), 160, 340)
        goal = np.array([altitude, heading, speed])
        if not np.isfinite(goal).all():
            raise ValueError("领机数据无效")
        return goal, reached and aligned and abs(current[0] - altitude) <= 100


class KeepPilot:
    """只接受与当前无武器 KEEP 任务匹配的模型，沿用训练端观测和低层控制。"""

    def __init__(self, path, env):
        self.path = path
        self.policy = HierarchicalSubgoalPolicy.load(path, env=env, device_name="cpu")
        if self.policy.policy_mode != "keep":
            raise ValueError("需要第四章 KEEP 模型")
        self.tasks = FlightTasks()
        self.plan = None
        self.record = {}

    def controls(self, env, uid, leader):
        task, own = env.task, env.agents[uid]
        target = task.targets[uid]
        event = self.tasks.update(own, leader, target, self.plan)
        self.plan = None
        manual = bool(self.tasks.steps)
        high = self.policy.step_hidden_and_predict(task.get_obs(env, uid), env=env, agent_id=uid, manual=manual)
        checked = apply_avionics_safety_guardrail(
            high.delta_control, 0, avionics_state_from_env(env, uid), enable_weapon_guard=False
        )
        controls = task._run_lowlevel_policy(env, uid, checked.delta_control)
        self.record = dict(time=round(own.get_sim_time(), 3), source="manual" if manual else "keep",
                           waiting=self.tasks.wait_since is not None,
                           step=self.tasks.steps[0] if manual else None, event=event,
                           state=measurements(own).tolist(), target=target.target.tolist(),
                           actor=high.raw_action.tolist(), error=checked.delta_control.tolist(),
                           corrections=checked.flight_reasons, controls=controls.tolist())
        return controls
