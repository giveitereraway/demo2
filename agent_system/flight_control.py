"""双机仿真中的目标管理。所有计时均使用 JSBSim 时间。"""
from __future__ import annotations

import numpy as np

from envs.JSBSim.tasks.keep_targets import measurements
from envs.JSBSim.utils.utils import in_range_deg
from .flight_plan import AXES, LIMITS
from .tactical_policy import HierarchicalSubgoalPolicy
from .tactical_safety import apply_avionics_safety_guardrail, avionics_state_from_env


FOLLOW_GAP = 1000.0
SIDE_GAP = 450.0
LEAD_GAP = 300.0


def _fixed_goal(step, current):
    goal = current.copy()
    for i, (absolute, relative) in enumerate(AXES):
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


class FlightTasks:
    """每步只执行队首。空口令列表表示明确交还，None 表示没有新消息。"""

    def __init__(self):
        self.steps = []
        self.started = None
        self.side = 0
        self.stable = None

    def update(self, own, leader, target, plan=None):
        now = own.get_sim_time()
        current = measurements(own)
        if plan is not None:
            self.steps = list(plan)
            self.started = None
        if not self.steps and plan is None:
            return ""
        event = "恢复自主"
        try:
            while self.steps:
                step = self.steps[0]
                first = self.started is None
                if first:
                    self.started, self.stable, self.side = now, None, 0

                if "follow" in step or "overtake" in step:
                    goal, reached = self.dynamic_goal(step, own, leader, current)
                    dwell = step.get("seconds", 3)
                    timeout = 150 + dwell
                else:
                    if first:
                        self.fixed = _fixed_goal(step, current)
                        change = self.fixed - current
                        change[1] = in_range_deg(change[1])
                        self.tolerance = np.where(change == 0, [80, 5, 15],
                                                  np.clip(abs(change) * 0.15, [2, .5, 1], [50, 3, 5]))
                    goal = self.fixed
                    error = goal - current
                    error[1] = in_range_deg(error[1])
                    reached = np.all(np.abs(error) <= self.tolerance)
                    dwell, timeout = 1, 90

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
                    if "follow" in step:
                        return f"跟随 A，稳定保持 {dwell:g} 秒"
                    if "overtake" in step:
                        return "从侧方超过 A"
                    return f"飞向目标高度 {goal[0]:.0f} 米、航向 {goal[1]:.1f}°、速度 {goal[2]:.1f} 米/秒"
                return ""
        except ValueError as exc:
            event = f"{exc}，终止任务并恢复自主"
            self.steps.clear()
        # 丢弃接管前与未完成的人工目标，交还后的 KEEP 从此刻开始。
        target.target[:] = current
        target.written[:] = now
        self.started = self.stable = None
        return event

    def dynamic_goal(self, step, own, leader, current):
        along, cross, course = _relative(own, leader)
        altitude, _, speed = measurements(leader)
        aligned = abs(in_range_deg(current[1] - course)) <= 30
        if "follow" in step:
            forward, lateral = -FOLLOW_GAP, 0.0
            reached = abs(along - forward) <= 200 and abs(cross) <= 150
        else:
            if not self.side:
                if not aligned or along >= 0 or abs(cross) > -along:
                    raise ValueError("超越须从同向后方或侧后方开始")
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
                           step=self.tasks.steps[0] if manual else None, event=event,
                           state=measurements(own).tolist(), target=target.target.tolist(),
                           actor=high.raw_action.tolist(), error=checked.delta_control.tolist(),
                           corrections=checked.flight_reasons, controls=controls.tolist())
        return controls
