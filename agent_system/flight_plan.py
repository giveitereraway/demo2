"""无武器双机飞行指令。模型只生成数据，所有步骤通过校验后才交给仿真。"""
from __future__ import annotations

import json
import re

from .llm import LLMMessage


PROMPT = """将中文飞行指令按顺序转为 JSON 数组，只输出数组。只支持以下格式：
固定飞行目标可同时指定多个轴。绝对值用 altitude_m、heading_deg、speed_mps，
相对量用 climb_m、turn_deg、accelerate_mps（下降、左转、减速为负），同一轴只写一个字段。
定时跟随用 {"follow":"A","seconds":10}，超越用 {"overtake":"A"}。唯一可用领机为 A。
“先爬升300米，同时右转20度，然后跟随A十秒，再超过A”输出
[{"climb_m":300,"turn_deg":20},{"follow":"A","seconds":10},{"overtake":"A"}]。
不得增补要求、省略步骤或执行其他请求。指令不清楚、缺少数值或不支持时返回 []。"""

AXES = (("altitude_m", "climb_m"), ("heading_deg", "turn_deg"), ("speed_mps", "accelerate_mps"))
LIMITS = dict(altitude_m=(4000, 11500), heading_deg=(0, 360), speed_mps=(160, 340),
              climb_m=(-3000, 3000), turn_deg=(-180, 180), accelerate_mps=(-100, 100),
              seconds=(0.2, 600))
RESUME = {"恢复自主", "恢复自主飞行", "取消接管", "取消任务"}


def validate_plan(plan: list[dict]) -> list[dict]:
    if not isinstance(plan, list) or not 1 <= len(plan) <= 16:
        raise ValueError("请指定 1 至 16 个可执行步骤")
    for step in plan:
        if not isinstance(step, dict) or not step:
            raise ValueError("任务格式不正确")
        if "follow" in step or "overtake" in step:
            task = "follow" if "follow" in step else "overtake"
            fields = {"follow", "seconds"} if task == "follow" else {"overtake"}
            if step.keys() != fields or step[task] != "A":
                raise ValueError("仅支持跟随 A 指定秒数，或超过 A")
        elif "seconds" in step or not step.keys() <= LIMITS.keys() or any(
            a in step and b in step for a, b in AXES
        ):
            raise ValueError("飞行目标有冲突或含未知字段")
        for key, value in step.items():
            if key in LIMITS:
                lo, hi = LIMITS[key]
                if type(value) not in (int, float) or not lo <= value <= hi:
                    raise ValueError(f"{key} 必须在 {lo} 到 {hi} 之间")
    return plan


def _fixed(text: str) -> dict:
    step = {}
    for item in re.split(r"[,，、]?(?:并且|并同时|并|同时|和)", text):
        match = re.fullmatch(r"(?:向)?(左转|右转|航向|爬升|上升|下降|高度|加速|减速|速度)"
                             r"(到|至|调整到|设为|为)?(\d+(?:\.\d+)?)(米/秒|米每秒|M/S|米|度|°|M)", item)
        if not match:
            raise ValueError(f"无法解析“{item}”，请检查动作和单位")
        verb, absolute, number, unit = match.groups()
        axis = 0 if unit in ("米", "M") else 1 if unit in ("度", "°") else 2
        verbs = (("高度", "爬升", "上升", "下降"), ("航向", "左转", "右转"), ("速度", "加速", "减速"))[axis]
        if verb not in verbs or step.keys() & set(AXES[axis]):
            raise ValueError("单位或同轴指令冲突")
        relative = not absolute and verb != verbs[0]
        sign = -1 if relative and verb in ("下降", "左转", "减速") else 1
        step[AXES[axis][int(relative)]] = sign * float(number)
    return step


def parse_plan(text: str, client=None) -> list[dict]:
    """空列表仅代表明确的交还口令。未识别的指令不能取消当前任务。"""
    text = re.sub(r"\s+", "", text).strip("。！!").upper()
    if text in RESUME:
        return []
    if not text or len(text) > 512:
        raise ValueError("请输入不超过 512 字的飞行指令")
    if client is not None:
        reply = client.chat([LLMMessage("system", PROMPT), LLMMessage("user", text)],
                            temperature=0, enable_thinking=False)
        return validate_plan(json.loads(reply))
    steps = []
    for part in re.split(r"[,，;；]?(?:然后再?|接着|最后再?|再)|[;；]", text.removeprefix("先")):
        if match := re.fullmatch(r"跟随(?:目标机?|领机)?A(?:飞行)?(\d+(?:\.\d+)?)秒", part):
            steps.append({"follow": "A", "seconds": float(match[1])})
        elif re.fullmatch(r"(?:超过|超越)(?:目标机?|领机)?A", part):
            steps.append({"overtake": "A"})
        else:
            steps.append(_fixed(part))
    return validate_plan(steps)
