"""Astra 飞行计划。大模型只返回数据，数值换算和整队校验均在本地完成。"""
from __future__ import annotations

import json
import re
import warnings

from .llm import LLMMessage


PROMPT = """将中文飞行指令转换为 JSON 数组，只输出数组。按先后顺序每步一个对象，最多16步。
1. 同时调整多轴放在同一步。绝对值 altitude_m、heading_deg、speed_mps；相对量 climb_m、
turn_deg、accelerate_mps，下降、左转、减速为负。同一轴只写一个字段，明确数值用数字（公里换算为米）。
方向词朝北/东/南/西（及东北/东南/西南/西北）转 heading_deg（0/90/180/270 等），掉头转 {"turn_deg":180}。
固定步骤可带 seconds（到达后保持秒数）；仅保持当前状态或等待用 {"seconds":20}。
2. 模糊相对量只能输出字符串 small（稍微、一点）、medium（适度、一些）、large（大幅、很多），
反方向加负号。例：“稍微加速，同时向左转一点”输出 [{"accelerate_mps":"small","turn_deg":"-small"}]。
3. 相对机动目标为单个大写字母，未说明的可选字段必须省略：
- 跟随：{"follow":"A"}，可选 seconds、distance_m（后距米）、lateral_m（侧偏米，左负右正）。
- 超越：{"overtake":"A"}，可选 side（"left" 或 "right"）。
- 远离/脱离：{"leave":"A"}，可选 distance_m（拉开距离米）或 seconds。
4. 条件写在受控步骤的 when 中，subject 是 SELF（本机）或目标字母，field 是 altitude_m、
speed_mps、heading_deg、vertical_mps（垂直速度）或 distance_m（与该机的距离），op 是 >、>=、<、<=。
“A爬升/下降”分别为 vertical_mps > 1 或 < -1。“跟着爬升/下降”按单次小幅调整处理。
“如果A高度超过6500米，就飞高一点”输出
[{"when":{"subject":"A","field":"altitude_m","op":">","value":6500},"climb_m":"small"}]。
不得添加、遗漏或改写目标。无法完整表达、多个条件约束同一步、否则分支、循环或不相关请求返回 []。"""

AXES = (("altitude_m", "climb_m"), ("heading_deg", "turn_deg"), ("speed_mps", "accelerate_mps"))
FIXED_KEYS = {"altitude_m", "climb_m", "heading_deg", "turn_deg", "speed_mps", "accelerate_mps", "seconds"}
REL_KEYS = {
    "follow": {"follow", "seconds", "distance_m", "lateral_m"},
    "overtake": {"overtake", "side"},
    "leave": {"leave", "distance_m", "seconds"},
}
LIMITS = dict(altitude_m=(4000, 11500), heading_deg=(0, 360), speed_mps=(160, 340),
              climb_m=(-3000, 3000), turn_deg=(-180, 180), accelerate_mps=(-100, 100),
              seconds=(0.2, 600), distance_m=(300, 5000), lateral_m=(-2000, 2000))
LEVELS = {"small": (100, 5, 5), "medium": (300, 15, 15), "large": (500, 30, 30)}
DIRECTIONS = {"北": 0, "东北": 45, "东": 90, "东南": 135, "南": 180, "西南": 225, "西": 270, "西北": 315}
FIELDS = {"高度": "altitude_m", "航向": "heading_deg", "速度": "speed_mps",
          "垂直速度": "vertical_mps", "距离": "distance_m"}
OPS = {"高于": ">", "超过": ">", "大于": ">", "低于": "<", "小于": "<", "不足": "<",
       "达到": ">=", "不低于": ">=", "不超过": "<=", "不高于": "<="}
RESUME = {"恢复自主", "恢复自主飞行", "取消接管", "取消任务"}
_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}
_CN_NUM_RE = re.compile(
    r"(半|[零〇一二两三四五六七八九十百千]+(?:点[零〇一二两三四五六七八九]+)?)"
    r"(?=米/秒|米每秒|M/S|公里|千米|KM|米|度|°|秒|M(?![A-Z]))"
)


def _aircraft(name):
    return isinstance(name, str) and re.fullmatch("[A-Z]", name)


def _to_meters(number: str, unit: str) -> float:
    return float(number) * (1000.0 if unit in ("公里", "千米", "KM") else 1.0)


def _cn_numbers(text: str) -> str:
    """将紧邻单位前的常见中文数字转为阿拉伯数字，不影响“一点”“一些”等模糊词。"""
    def convert(match):
        token = match[1]
        if token == "半":
            return "0.5"
        int_part, _, frac_part = token.partition("点")
        total, num = 0, 0
        for ch in int_part:
            if ch in _CN_DIGITS:
                num = _CN_DIGITS[ch]
            else:
                unit = _CN_UNITS[ch]
                total += (num or 1) * unit
                num = 0
        total += num
        if frac_part:
            return f"{total}." + "".join(str(_CN_DIGITS[ch]) for ch in frac_part)
        return str(total)

    return _CN_NUM_RE.sub(convert, text)


def _extract_json(reply: str):
    """兼容模型包裹 Markdown 代码块或附带少量说明文字的 JSON 数组输出。"""
    text = reply.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        text = fenced[1].strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("["), text.rfind("]")
        if 0 <= start < end:
            return json.loads(text[start:end + 1])
        raise


def _check_condition(c):
    if not isinstance(c, dict) or c.keys() != {"subject", "field", "op", "value"}:
        raise ValueError("条件缺少对象、观测量、比较符或阈值")
    if not _aircraft(c["subject"]) and c["subject"] != "SELF":
        raise ValueError("条件对象应为本机或目标字母")
    if (c["field"] not in FIELDS.values() or c["op"] not in OPS.values()
            or type(c["value"]) not in (int, float) or not -1e6 <= c["value"] <= 1e6
            or c["field"] == "distance_m" and c["subject"] == "SELF"):
        raise ValueError("不支持该飞行条件")


def validate_plan(plan: list[dict]) -> list[dict]:
    if not isinstance(plan, list) or not 1 <= len(plan) <= 16:
        raise ValueError("请指定 1 至 16 个可执行步骤")
    result = []
    for i, raw in enumerate(plan):
        if not isinstance(raw, dict) or not raw:
            raise ValueError("任务格式不正确")
        step = raw.copy()
        if "when" in step:
            _check_condition(step["when"])
        keys = step.keys() - {"when"}
        rel = keys & REL_KEYS.keys()
        if rel:
            if len(rel) != 1:
                raise ValueError("每步仅能执行一种相对机动")
            task = next(iter(rel))
            if not keys <= REL_KEYS[task] or not _aircraft(step[task]):
                raise ValueError("相对机动字段或目标格式不正确")
            if "side" in keys and step["side"] not in ("left", "right"):
                raise ValueError("超越方向仅支持 left 或 right")
            if task == "follow" and i < len(plan) - 1:
                step.setdefault("seconds", 10)
        elif not keys or not keys <= FIXED_KEYS or any(a in keys and b in keys for a, b in AXES):
            raise ValueError("飞行目标有冲突或含未知字段")
        for axis, (_, key) in enumerate(AXES):
            value = step.get(key)
            if isinstance(value, str):
                level = LEVELS.get(value.removeprefix("-"))
                if not level:
                    raise ValueError("未知的调整幅度")
                step[key] = level[axis] * (-1 if value.startswith("-") else 1)
        for key in keys & LIMITS.keys():
            lo, hi = (500, 10000) if key == "distance_m" and "leave" in keys else LIMITS[key]
            if type(step[key]) not in (int, float) or not lo <= step[key] <= hi:
                raise ValueError(f"{key} 必须在 {lo} 到 {hi} 之间")
        result.append(step)
    return result


def targets(plan):
    return {name for step in plan for name in (
        step.get("follow"), step.get("overtake"), step.get("leave"), step.get("when", {}).get("subject")
    ) if name and name != "SELF"}


def check_targets(plan, available):
    missing = targets(plan) - available
    if missing:
        raise ValueError("找不到领机 " + "、".join(sorted(missing)))


def _fixed(text: str) -> dict:
    step = {}
    for item in re.split(r"[,，、]?(?:并且|并同时|并|同时|和)", text):
        if item in ("掉头", "调头", "向后转", "反向飞行"):
            axis, relative, value = 1, True, 180.0
        elif match := re.fullmatch(r"(?:向|朝|往|飞向|转向|转至)?正?(东北|东南|西南|西北|北|东|南|西)(?:方向)?(?:飞行|飞)?", item):
            axis, relative, value = 1, False, float(DIRECTIONS[match[1]])
        else:
            # 有明确数值时仍严格匹配单位，不能把残缺命令当作模糊语义。
            vague = re.fullmatch(r"(稍微|略微|适度|大幅)?(?:向)?(左转|右转|爬升|上升|下降|飞高|飞低|加速|减速)"
                                 r"(一点点?|一些|很多)?", item)
            if vague and (vague[1] or vague[3]):
                verb = vague[2]
                axis = 1 if verb.endswith("转") else 2 if verb.endswith("速") else 0
                level = {"大幅": "large", "很多": "large", "适度": "medium", "一些": "medium"}
                value = level.get(vague[1] or vague[3], "small")
                relative = True
            else:
                match = re.fullmatch(r"(?:向)?(左转|右转|航向|爬升|上升|下降|高度|加速|减速|速度)"
                                     r"(到|至|调整到|设为|为)?(\d+(?:\.\d+)?)(米/秒|米每秒|M/S|公里|千米|KM|米|度|°|M)", item)
                if not match:
                    raise ValueError(f"无法解析“{item}”，请检查动作和单位")
                verb, absolute, number, unit = match.groups()
                axis = 0 if unit in ("公里", "千米", "KM", "米", "M") else 1 if unit in ("度", "°") else 2
                verbs = (("高度", "爬升", "上升", "下降"), ("航向", "左转", "右转"), ("速度", "加速", "减速"))[axis]
                if verb not in verbs:
                    raise ValueError("动作与单位不匹配")
                relative = not absolute and verb != verbs[0]
                value = _to_meters(number, unit) if axis == 0 else float(number)
            if relative and verb in ("下降", "飞低", "左转", "减速"):
                value = "-" + value if isinstance(value, str) else -value
        if step.keys() & set(AXES[axis]):
            raise ValueError("同轴指令冲突")
        step[AXES[axis][int(relative)]] = value
    return step


def _condition(text):
    text = re.sub(r"^(?:本机|我机)(?=与|距)", "", text)
    match = re.fullmatch(r"(?:与|距|距离)?(?:目标机?|领机)?(本机|我机|[A-Z])的?(.+)", text)
    if not match:
        raise ValueError("请指明条件所对应的飞机")
    subject, body = match.groups()
    if subject in ("本机", "我机"):
        subject = "SELF"
    if body in ("爬升", "上升", "下降"):
        op, value = ("<", -1) if body == "下降" else (">", 1)
        return dict(subject=subject, field="vertical_mps", op=op, value=value)
    match = re.fullmatch(r"(高度|航向|垂直速度|速度|距离)?([^\d-]+)(-?\d+(?:\.\d+)?)(米每秒|米/秒|M/S|公里|千米|KM|米|度|°|M)", body)
    if not match or match[2] not in OPS:
        raise ValueError("无法识别比较条件")
    field, op, value, unit = match.groups()
    field = field or "距离"
    expected = "度" if field == "航向" else "米" if field in ("高度", "距离") else "米/秒"
    norm_unit = {"°": "度", "M": "米", "公里": "米", "千米": "米", "KM": "米", "米每秒": "米/秒", "M/S": "米/秒"}.get(unit, unit)
    if norm_unit != expected:
        raise ValueError("条件单位不匹配")
    num = _to_meters(value, unit) if expected == "米" else float(value)
    return dict(subject=subject, field=FIELDS[field], op=OPS[op], value=num)


def _local(text):
    steps = []
    text = _cn_numbers(text).replace("时再", "时就").replace("，我就", "，就").replace(",我就", ",就")
    for part in re.split(r"[,，;；]?(?:然后再?|接着|最后再?|再)|[;；]", text.removeprefix("先")):
        condition = re.fullmatch(r"(?:如果|当|等到|若)(.+?)时?(?:[，,](?:就|则)?|就|则)(.+)", part)
        if condition:
            part = condition[2].replace("跟着爬升", "稍微爬升").replace("跟着下降", "稍微下降")
        if match := re.fullmatch(
            r"(?:在)?(?:目标机?|领机)?([A-Z])的?(?:(左|右)侧|后方)(\d+(?:\.\d+)?)(公里|千米|KM|米|M)(?:处)?(?:跟随|伴飞)(?:飞行)?(?:(\d+(?:\.\d+)?)秒)?",
            part,
        ):
            dist = _to_meters(match[3], match[4])
            step = {"follow": match[1], "lateral_m": (-1 if match[2] == "左" else 1) * dist} if match[2] else {"follow": match[1], "distance_m": dist}
            if match[5]:
                step["seconds"] = float(match[5])
        elif match := re.fullmatch(
            r"跟随(?:目标机?|领机)?([A-Z])(?:飞行)?(?:(?:保持|距离?|后方)(\d+(?:\.\d+)?)(公里|千米|KM|米|M))?(?:飞行)?(?:(\d+(?:\.\d+)?)秒)?",
            part,
        ):
            step = {"follow": match[1]}
            if match[2]:
                step["distance_m"] = _to_meters(match[2], match[3])
            if match[4]:
                step["seconds"] = float(match[4])
        elif match := re.fullmatch(r"(?:从(左|右)(?:侧|边))?(?:超过|超越)(?:目标机?|领机)?([A-Z])", part):
            step = {"overtake": match[2]}
            if match[1]:
                step["side"] = "left" if match[1] == "左" else "right"
        elif match := re.fullmatch(
            r"(?:远离|脱离|拉开与)(?:目标机?|领机)?([A-Z])(?:(?:的?距离)?(?:到|至)?(\d+(?:\.\d+)?)(公里|千米|KM|米|M))?(?:(\d+(?:\.\d+)?)秒)?",
            part,
        ):
            step = {"leave": match[1]}
            if match[2]:
                step["distance_m"] = _to_meters(match[2], match[3])
            if match[4]:
                step["seconds"] = float(match[4])
        elif match := re.fullmatch(
            r"(?:(?:保持|维持)(?:当前(?:状态|高度|航向|速度|姿态))?(?:平飞)?|平飞(?:保持|维持)?|等待?)(\d+(?:\.\d+)?)秒",
            part,
        ):
            step = {"seconds": float(match[1])}
        elif match := re.fullmatch(r"(.+?)(?:[,，]?(?:并|后)?(?:保持|维持))(\d+(?:\.\d+)?)秒", part):
            step = _fixed(match[1])
            step["seconds"] = float(match[2])
        else:
            step = _fixed(part)
        if condition:
            step["when"] = _condition(condition[1])
        steps.append(step)
    return steps


def parse_plan(text: str, client=None) -> list[dict]:
    """交还口令始终本地执行。仅在模型服务不可用时尝试整句本地解析。"""
    text = re.sub(r"\s+", "", text).strip("。！!").upper()
    if text in RESUME:
        return []
    if not text or len(text) > 512:
        raise ValueError("请输入不超过 512 字的飞行指令")
    if client is not None:
        try:
            reply = client.chat([LLMMessage("system", PROMPT), LLMMessage("user", text)],
                                temperature=0, enable_thinking=False)
            plan = validate_plan(_extract_json(reply))
        except (RuntimeError, OSError, json.JSONDecodeError):
            warnings.warn("LLM 服务不可用或返回格式异常，尝试本地解析", stacklevel=2)
        else:
            # 排除 S弯/Z字/U型/V形 等常见形态词，避免把非目标字母误判为漏掉领机。
            named = set(re.findall(r"(?<![A-Z0-9./])([A-Z])(?![A-Z/弯字型形])", text))
            if named - targets(plan) or (re.search("如果|等到|若|当(?!前)", text) and not any("when" in s for s in plan)):
                raise ValueError("解析结果遗漏目标或条件")
            # 对本地也能读懂的句子，防止模型重排步骤、擅自定量或补上未要求的时长。
            try:
                expected = _local(text)
            except ValueError:
                return plan
            if plan != validate_plan(expected):
                raise ValueError("解析结果与指令中的目标、顺序或参数不一致")
            return plan
    return validate_plan(_local(text))
