"""Astra 飞行计划与交互指令解析。大模型只返回数据，数值换算和整队校验均在本地完成。"""
from __future__ import annotations

import json
import re
import warnings

from .llm import LLMMessage


PROMPT = """将中文飞行指令转换为 JSON，只输出 JSON（不加解释）。
一、普通飞行计划（替换当前队列）直接输出 JSON 数组，每步一个对象，最多16步：
1. 固定三轴可多轴并行。绝对值 altitude_m、heading_deg、speed_mps；相对量 climb_m、
turn_deg、accelerate_mps（下降/左转/减速为负），同一轴只写一个字段，公里换算为米。
朝北/东/南/西（含四斜向）转 heading_deg（0/90/180/270 等），掉头转 {"turn_deg":180}。
固定步骤可带 seconds（到达后保持秒数）；纯保持/等待用 {"seconds":20}；纯保持/平飞直到某条件只写 {"until":条件}（不写 seconds），例：“保持平飞直到A高度超过6200米”输出 [{"until":{"subject":"A","field":"altitude_m","op":">","value":6200}}]。
2. 模糊相对量只能输出 small（稍微/一点）、medium（适度/一些）、large（大幅/很多）；左转/下降/减速必须加负号（"-small"/"-medium"/"-large"），例：“左转一点，同时稍微降一点”输出 [{"turn_deg":"-small","climb_m":"-small"}]。
3. 相对机动目标为单个大写字母，未说明的可选字段省略：
- 跟随：{"follow":"A"}，可选 seconds、distance_m（后距米）、lateral_m（侧偏米，左负右正）。
- 超越：{"overtake":"A"}，可选 side（"left" 或 "right"）。
- 远离/脱离：{"leave":"A"}，可选 distance_m（拉开距离米）或 seconds。
4. 条件（用于 when 等待触发、until 过程终止、if 即时分支）：
- 原子条件：{"subject":"A"|"SELF","field":"altitude_m"|"speed_mps"|"heading_deg"|"vertical_mps"|"distance_m","op":">"|">="|"<"|"<=","value":数字}；键名必须写为 "op" 和 "value"（禁止写成 ">":数值）；distance_m 表示与目标机的距离，subject 必须写目标字母（如 "A"），不要写 "SELF" 或 "compare_to"。
  两机相对差值加可选 "compare_to":"SELF"|"A"，表示 subject.field - compare_to.field op value（正差值例：“A比我高300米”为 {"subject":"A","compare_to":"SELF","field":"altitude_m","op":">","value":300}；低/慢/负差值 value 取负，例：“A比我慢12米每秒”为 {"subject":"A","compare_to":"SELF","field":"speed_mps","op":"<","value":-12}）。
  “A爬升/下降”为 vertical_mps > 1 或 < -1。“跟着爬升/下降”按单次小幅调整处理。
- 复合条件：{"all":[条件,...]}（且）、{"any":[条件,...]}（或）、{"not":条件}（非，如“A没有爬升”为 {"not":{"subject":"A","field":"vertical_mps","op":">","value":1}}）；子条件也须写满键名，如 {"all":[{"subject":"A","field":"altitude_m","op":">","value":6300},{"subject":"A","field":"distance_m","op":"<","value":1800}]}。
- 不带“否则”的“如果/当/等到…就…”必须把条件写在步骤的 "when" 中，绝不使用 if/then；例：“如果A没有爬升，就稍微加速”输出 [{"when":{"not":{"subject":"A","field":"vertical_mps","op":">","value":1}},"accelerate_mps":"small"}]。
- 仅在明确出现“否则”时才使用条件分支（即时判断一次），仍需放在数组中：[{"if":条件,"then":[步骤,...],"else":[步骤,...]}]。
二、队列增量编辑或状态查询必须直接输出单个 JSON 对象（不要包裹在数组中）：
- 追加到队尾：{"op":"append","steps":[步骤,...]}
- 跳过当前步：{"op":"skip"}
- 取消后续只留当前步：{"op":"trim"}
- 修改当前步参数：{"op":"modify","patch":{字段:新值}}（字段限三轴/seconds/distance_m/lateral_m/side）
- 状态查询：{"op":"query","topic":"self"|"leader"|"queue"|"all"}（查领机可带 "target":"A"）
不得添加、遗漏或改写目标。无法完整表达、循环或不相关请求返回 []。"""

AXES = (("altitude_m", "climb_m"), ("heading_deg", "turn_deg"), ("speed_mps", "accelerate_mps"))
FIXED_KEYS = {"altitude_m", "climb_m", "heading_deg", "turn_deg", "speed_mps", "accelerate_mps", "seconds"}
REL_KEYS = {
    "follow": {"follow", "seconds", "distance_m", "lateral_m"},
    "overtake": {"overtake", "side"},
    "leave": {"leave", "distance_m", "seconds"},
}
MODIFY_KEYS = FIXED_KEYS | {"distance_m", "lateral_m", "side"}
LIMITS = dict(altitude_m=(4000, 11500), heading_deg=(0, 360), speed_mps=(160, 340),
              climb_m=(-3000, 3000), turn_deg=(-180, 180), accelerate_mps=(-100, 100),
              seconds=(0.2, 600), distance_m=(300, 5000), lateral_m=(-2000, 2000))
LEVELS = {"small": (100, 5, 5), "medium": (300, 15, 15), "large": (500, 30, 30)}
DIRECTIONS = {"北": 0, "东北": 45, "东": 90, "东南": 135, "南": 180, "西南": 225, "西": 270, "西北": 315}
FIELDS = {"高度": "altitude_m", "航向": "heading_deg", "速度": "speed_mps",
          "垂直速度": "vertical_mps", "距离": "distance_m"}
OPS = {"高于": ">", "超过": ">", "大于": ">", "低于": "<", "小于": "<", "不足": "<",
       "达到": ">=", "不低于": ">=", "不少于": ">=", "至少": ">=", "不超过": "<=", "不高于": "<="}
FLIP_OP = {">": "<", ">=": "<=", "<": ">", "<=": ">="}
RESUME = {"恢复自主", "恢复自主飞行", "取消接管", "取消任务"}
QUERY_TOPICS = {"self", "leader", "queue", "all"}
_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}
_CN_NUM_RE = re.compile(
    r"(半|[零〇一二两三四五六七八九十百千]+(?:点[零〇一二两三四五六七八九]+)?)"
    r"(?=米/秒|米每秒|M/S|公里|千米|KM|米|度|°|秒|M(?![A-Z]))"
)


class _LocalParseMiss(ValueError):
    """本地规则语法未覆盖（非硬约束违规），可转交 LLM 解析。"""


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
    """兼容模型包裹 Markdown 代码块或附带少量说明文字的 JSON 数组/对象输出。"""
    text = reply.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        text = fenced[1].strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        candidates = [(text.find(lo), text.rfind(hi)) for lo, hi in (("[", "]"), ("{", "}"))]
        valid = [(s, e) for s, e in candidates if 0 <= s < e]
        if valid:
            start, end = min(valid, key=lambda pair: pair[0])
            return json.loads(text[start:end + 1])
        raise


def _check_condition(c, depth: int = 0) -> int:
    if not isinstance(c, dict) or not c or depth > 3:
        raise ValueError("不支持该飞行条件")
    keys = set(c.keys())
    if keys == {"all"} or keys == {"any"}:
        items = c[next(iter(keys))]
        if not isinstance(items, list) or not 2 <= len(items) <= 8:
            raise ValueError("复合条件需包含 2 至 8 个子条件")
        atoms = sum(_check_condition(sub, depth + 1) for sub in items)
        if atoms > 8:
            raise ValueError("复合条件最多包含 8 个原子条件")
        return atoms
    if keys == {"not"}:
        return _check_condition(c["not"], depth + 1)
    required = {"subject", "field", "op", "value"}
    if not required <= keys <= (required | {"compare_to"}):
        raise ValueError("条件缺少对象、观测量、比较符或阈值")
    if not _aircraft(c["subject"]) and c["subject"] != "SELF":
        raise ValueError("条件对象应为本机或目标字母")
    if "compare_to" in c:
        ref = c["compare_to"]
        if (not _aircraft(ref) and ref != "SELF") or ref == c["subject"] or c["field"] == "distance_m":
            raise ValueError("不支持该相对差值条件")
    if (c["field"] not in FIELDS.values() or c["op"] not in OPS.values()
            or type(c["value"]) not in (int, float) or not -1e6 <= c["value"] <= 1e6
            or c["field"] == "distance_m" and c["subject"] == "SELF"):
        raise ValueError("不支持该飞行条件")
    return 1


def _resolve_levels_and_limits(step: dict, keys: set[str], *, allow_wide_dist: bool = False) -> None:
    for axis, (_, key) in enumerate(AXES):
        value = step.get(key)
        if isinstance(value, str):
            level = LEVELS.get(value.removeprefix("-"))
            if not level:
                raise ValueError("未知的调整幅度")
            step[key] = level[axis] * (-1 if value.startswith("-") else 1)
    for key in keys & LIMITS.keys():
        if key == "distance_m" and (allow_wide_dist or "leave" in keys):
            lo, hi = (300, 10000) if allow_wide_dist else (500, 10000)
        else:
            lo, hi = LIMITS[key]
        if type(step[key]) not in (int, float) or not lo <= step[key] <= hi:
            raise ValueError(f"{key} 必须在 {lo} 到 {hi} 之间")


def _validate_steps(plan: list[dict], depth: int = 0) -> list[dict]:
    limit = 16 if depth == 0 else 8
    if not isinstance(plan, list) or not 1 <= len(plan) <= limit:
        raise ValueError(f"请指定 1 至 {limit} 个可执行步骤")
    result = []
    for i, raw in enumerate(plan):
        if not isinstance(raw, dict) or not raw:
            raise ValueError("任务格式不正确")
        step = raw.copy()
        if "when" in step:
            _check_condition(step["when"])
        if "until" in step:
            _check_condition(step["until"])
        if any(k in step for k in ("if", "then", "else")):
            if depth >= 2 or (step.keys() - {"when"}) != {"if", "then", "else"}:
                raise ValueError("条件分支格式不正确或嵌套过深")
            _check_condition(step["if"])
            step["then"] = _validate_steps(step["then"], depth + 1)
            step["else"] = _validate_steps(step["else"], depth + 1)
            result.append(step)
            continue
        keys = step.keys() - {"when", "until"}
        rel = keys & REL_KEYS.keys()
        if rel:
            if len(rel) != 1:
                raise ValueError("每步仅能执行一种相对机动")
            task = next(iter(rel))
            if not keys <= REL_KEYS[task] or not _aircraft(step[task]):
                raise ValueError("相对机动字段或目标格式不正确")
            if "side" in keys and step["side"] not in ("left", "right"):
                raise ValueError("超越方向仅支持 left 或 right")
            if task == "follow" and i < len(plan) - 1 and "until" not in step:
                step.setdefault("seconds", 10)
        elif (not keys and "until" not in step) or not keys <= FIXED_KEYS or any(a in keys and b in keys for a, b in AXES):
            raise ValueError("飞行目标有冲突或含未知字段")
        _resolve_levels_and_limits(step, keys)
        result.append(step)
    return result


def validate_plan(plan: list[dict]) -> list[dict]:
    return _validate_steps(plan, 0)


def validate_command(raw) -> dict:
    """校验统一指令包，兼容直接传入飞行步骤数组或单元素 [{"op":...}] 封装。"""
    if isinstance(raw, list):
        if len(raw) == 1 and isinstance(raw[0], dict) and "op" in raw[0]:
            return validate_command(raw[0])
        return {"op": "replace", "steps": validate_plan(raw)}
    if not isinstance(raw, dict):
        raise ValueError("指令格式不正确")
    if "op" not in raw and "if" in raw:
        return {"op": "replace", "steps": validate_plan([raw])}
    op = raw.get("op")
    if op in ("replace", "append"):
        if raw.keys() != {"op", "steps"}:
            raise ValueError("任务指令格式不正确")
        return {"op": op, "steps": validate_plan(raw["steps"])}
    if op in ("skip", "trim"):
        if raw.keys() != {"op"}:
            raise ValueError("队列操作不应包含多余字段")
        return {"op": op}
    if op == "modify":
        if raw.keys() != {"op", "patch"} or not isinstance(raw["patch"], dict) or not raw["patch"]:
            raise ValueError("修改指令缺少有效参数")
        patch = raw["patch"].copy()
        keys = set(patch.keys())
        if not keys <= MODIFY_KEYS or any(a in keys and b in keys for a, b in AXES):
            raise ValueError("不支持修改该飞行参数或存在同轴冲突")
        if "side" in patch and patch["side"] not in ("left", "right"):
            raise ValueError("超越方向仅支持 left 或 right")
        _resolve_levels_and_limits(patch, keys, allow_wide_dist=True)
        return {"op": "modify", "patch": patch}
    if op == "query":
        if not {"op", "topic"} <= set(raw.keys()) <= {"op", "topic", "target"}:
            raise ValueError("状态查询格式不正确")
        topic = raw["topic"]
        if topic not in QUERY_TOPICS:
            raise ValueError("不支持的查询类型")
        cmd = {"op": "query", "topic": topic}
        if "target" in raw:
            if not _aircraft(raw["target"]):
                raise ValueError("查询目标应为单个大写字母")
            cmd["target"] = raw["target"]
        return cmd
    raise ValueError("不支持的指令操作类型")


def _cond_targets(c) -> set[str]:
    if not isinstance(c, dict):
        return set()
    if "all" in c:
        return {name for sub in c["all"] for name in _cond_targets(sub)}
    if "any" in c:
        return {name for sub in c["any"] for name in _cond_targets(sub)}
    if "not" in c:
        return _cond_targets(c["not"])
    return {name for name in (c.get("subject"), c.get("compare_to")) if name and name != "SELF"}


def targets(plan_or_cmd) -> set[str]:
    if isinstance(plan_or_cmd, dict):
        op = plan_or_cmd.get("op")
        if op in ("replace", "append"):
            return targets(plan_or_cmd["steps"])
        if op == "query":
            target = plan_or_cmd.get("target")
            return {target} if target else set()
        return set()
    found = set()
    for step in plan_or_cmd:
        for key in ("follow", "overtake", "leave"):
            if name := step.get(key):
                found.add(name)
        for key in ("when", "until", "if"):
            if cond := step.get(key):
                found |= _cond_targets(cond)
        if "then" in step:
            found |= targets(step["then"]) | targets(step["else"])
    return found


def check_targets(plan_or_cmd, available):
    missing = targets(plan_or_cmd) - available
    if missing:
        raise ValueError("找不到领机 " + "、".join(sorted(missing)))


def _canonical(obj):
    """用于 LLM 与本地结果的语义等价核验，屏蔽合取/析取子句顺序和相对差值左右顺序。"""
    if isinstance(obj, list):
        return [_canonical(x) for x in obj]
    if not isinstance(obj, dict):
        return float(obj) if type(obj) is int else obj
    if obj.keys() == {"all"} or obj.keys() == {"any"}:
        key = next(iter(obj.keys()))
        items = [_canonical(x) for x in obj[key]]
        return {key: sorted(items, key=lambda item: json.dumps(item, sort_keys=True))}
    if obj.keys() == {"not"} and isinstance(obj["not"], dict) and "op" in obj["not"]:
        neg_op = {">": "<=", ">=": "<", "<": ">=", "<=": ">"}[obj["not"]["op"]]
        return _canonical({**obj["not"], "op": neg_op})
    if "compare_to" in obj and obj["subject"] > obj["compare_to"]:
        return _canonical({
            **obj,
            "subject": obj["compare_to"],
            "compare_to": obj["subject"],
            "op": FLIP_OP[obj["op"]],
            "value": -obj["value"],
        })
    return {k: _canonical(v) for k, v in obj.items()}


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
                    raise _LocalParseMiss(f"无法解析“{item}”，请检查动作和单位")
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


def _atom_condition(text: str, default_subject: str | None = None) -> dict:
    # 1. 否定前缀（避免误切分“不高于/不低于/不超过/不少于”等比较词）
    if neg := re.fullmatch(r"(?:不是|并非|不满足)(.+)", text):
        return {"not": _atom_condition(neg[1], default_subject)}
    if neg := re.fullmatch(r"(?:目标机?|领机)?(本机|我机|我|[A-Z])(?:没有|未|不在|不)(爬升|上升|下降)", text):
        subj = "SELF" if neg[1] in ("本机", "我机", "我") else neg[1]
        op, val = ("<", -1) if neg[2] == "下降" else (">", 1)
        return {"not": dict(subject=subj, field="vertical_mps", op=op, value=val)}

    # 2. 两机相对差值：如“A比我高300米”“我比A慢20米每秒”“A比我高”
    diff = re.fullmatch(
        r"(?:目标机?|领机)?(本机|我机|我|[A-Z])比(?:目标机?|领机)?(本机|我机|我|[A-Z])"
        r"(高|低|快|慢)(?:出|了)?(超过|大于|高于|不少于|至少|达到|低于|小于|不超过|不足)?"
        r"(?:(\d+(?:\.\d+)?)(米每秒|米/秒|M/S|公里|千米|KM|米|M))?(以上)?",
        text,
    )
    if diff:
        s1, s2, adj, op_word, number, unit, above = diff.groups()
        subj = "SELF" if s1 in ("本机", "我机", "我") else s1
        ref = "SELF" if s2 in ("本机", "我机", "我") else s2
        field = "altitude_m" if adj in ("高", "低") else "speed_mps"
        if number is not None:
            expected = "米" if field == "altitude_m" else "米/秒"
            norm_unit = {"M": "米", "公里": "米", "千米": "米", "KM": "米", "米每秒": "米/秒", "M/S": "米/秒"}.get(unit, unit)
            if norm_unit != expected:
                raise ValueError("条件单位不匹配")
            mag = _to_meters(number, unit) if field == "altitude_m" else float(number)
        else:
            mag = 0.0
        op = OPS[op_word] if op_word else (">=" if above else ">")
        if adj in ("低", "慢"):
            op, mag = FLIP_OP[op], -mag
        return dict(subject=subj, compare_to=ref, field=field, op=op, value=mag)

    # 3. 常规单对象条件（支持缺省主语时沿用上文主语）
    cleaned = re.sub(r"^(?:本机|我机)(?=与|距)", "", text)
    match = re.fullmatch(r"(?:与|距|距离)?(?:目标机?|领机)?(本机|我机|我|[A-Z])的?(.+)", cleaned)
    if not match:
        if default_subject:
            subject, body = default_subject, cleaned
        else:
            raise _LocalParseMiss("请指明条件所对应的飞机")
    else:
        subject, body = match.groups()
        if subject in ("本机", "我机", "我"):
            subject = "SELF"
    if body in ("爬升", "上升", "下降"):
        op, value = ("<", -1) if body == "下降" else (">", 1)
        return dict(subject=subject, field="vertical_mps", op=op, value=value)
    match = re.fullmatch(r"(高度|航向|垂直速度|速度|距离)?([^\d-]+)(-?\d+(?:\.\d+)?)(米每秒|米/秒|M/S|公里|千米|KM|米|度|°|M)", body)
    if not match or match[2] not in OPS:
        raise _LocalParseMiss("无法识别比较条件")
    field, op, value, unit = match.groups()
    field = field or "距离"
    expected = "度" if field == "航向" else "米" if field in ("高度", "距离") else "米/秒"
    norm_unit = {"°": "度", "M": "米", "公里": "米", "千米": "米", "KM": "米", "米每秒": "米/秒", "M/S": "米/秒"}.get(unit, unit)
    if norm_unit != expected:
        raise ValueError("条件单位不匹配")
    num = _to_meters(value, unit) if expected == "米" else float(value)
    return dict(subject=subject, field=FIELDS[field], op=OPS[op], value=num)


def _condition(text: str, default_subject: str | None = None) -> dict:
    or_parts = re.split(r"[,，]?(?:或者|或)", text)
    if len(or_parts) > 1:
        sub = []
        prev = default_subject
        for part in or_parts:
            node = _condition(part, prev)
            sub.append(node)
            prev = node.get("subject", prev)
        return {"any": sub}
    and_parts = re.split(r"[,，]?(?:并且|而且|且|同时)", text)
    if len(and_parts) > 1:
        sub = []
        prev = default_subject
        for part in and_parts:
            node = _atom_condition(part, prev)
            sub.append(node)
            prev = node.get("subject", prev)
        return {"all": sub}
    return _atom_condition(text, default_subject)


_PURE_HOLD_RE = r"(?:一直|持续)?(?:(?:保持|维持)(?:当前(?:状态|高度|航向|速度|姿态))?(?:平飞)?|平飞(?:保持|维持)?|等待?)"


def _parse_single_action(part: str) -> dict:
    part = re.sub(r"^(?:一直|持续)(?=跟随|远离|脱离)", "", part)
    if match := re.fullmatch(
        r"(?:在)?(?:目标机?|领机)?([A-Z])的?(?:(左|右)侧|后方)(\d+(?:\.\d+)?)(公里|千米|KM|米|M)(?:处)?(?:跟随|伴飞)(?:飞行)?(?:(\d+(?:\.\d+)?)秒)?",
        part,
    ):
        dist = _to_meters(match[3], match[4])
        step = {"follow": match[1], "lateral_m": (-1 if match[2] == "左" else 1) * dist} if match[2] else {"follow": match[1], "distance_m": dist}
        if match[5]:
            step["seconds"] = float(match[5])
        return step
    if match := re.fullmatch(
        r"跟随(?:目标机?|领机)?([A-Z])(?:飞行)?(?:(?:保持|距离?|后方)(\d+(?:\.\d+)?)(公里|千米|KM|米|M))?(?:飞行)?(?:(\d+(?:\.\d+)?)秒)?",
        part,
    ):
        step = {"follow": match[1]}
        if match[2]:
            step["distance_m"] = _to_meters(match[2], match[3])
        if match[4]:
            step["seconds"] = float(match[4])
        return step
    if match := re.fullmatch(r"(?:从(左|右)(?:侧|边))?(?:超过|超越)(?:目标机?|领机)?([A-Z])", part):
        step = {"overtake": match[2]}
        if match[1]:
            step["side"] = "left" if match[1] == "左" else "right"
        return step
    if match := re.fullmatch(
        r"(?:远离|脱离|拉开与)(?:目标机?|领机)?([A-Z])(?:(?:的?距离)?(?:到|至)?(\d+(?:\.\d+)?)(公里|千米|KM|米|M))?(?:(\d+(?:\.\d+)?)秒)?",
        part,
    ):
        step = {"leave": match[1]}
        if match[2]:
            step["distance_m"] = _to_meters(match[2], match[3])
        if match[4]:
            step["seconds"] = float(match[4])
        return step
    if match := re.fullmatch(_PURE_HOLD_RE + r"(\d+(?:\.\d+)?)秒", part):
        return {"seconds": float(match[1])}
    if match := re.fullmatch(r"(.+?)(?:[,，]?(?:并|后)?(?:保持|维持))(\d+(?:\.\d+)?)秒", part):
        step = _fixed(match[1])
        step["seconds"] = float(match[2])
        return step
    return _fixed(part)


def _local(text: str) -> list[dict]:
    steps = []
    text = _cn_numbers(text).replace("时再", "时就").replace("，我就", "，就").replace(",我就", ",就")
    for part in re.split(r"[,，;；]?(?:然后再?|接着|最后再?|再)|[;；]", text.removeprefix("先")):
        if not part:
            continue
        if branch := re.fullmatch(r"(?:如果|当|若)(.+?)时?(?:[，,](?:就|则)?|就|则)(.+?)[，,]?否则(?:就|则)?(.+)", part):
            then_part = branch[2].replace("跟着爬升", "稍微爬升").replace("跟着下降", "稍微下降")
            else_part = branch[3].replace("跟着爬升", "稍微爬升").replace("跟着下降", "稍微下降")
            steps.append({
                "if": _condition(branch[1]),
                "then": [_parse_single_action(then_part)],
                "else": [_parse_single_action(else_part)],
            })
            continue
        condition = re.fullmatch(r"(?:如果|当|等到|若)(.+?)时?(?:[，,](?:就|则)?|就|则)(.+)", part)
        if condition:
            part = condition[2].replace("跟着爬升", "稍微爬升").replace("跟着下降", "稍微下降")
        until = re.fullmatch(r"(.+?)[，,]?直到(.+?)(?:为止)?", part)
        if until:
            body = until[1]
            if re.fullmatch(_PURE_HOLD_RE, body):
                step = {}
                default_subj = None
            else:
                step = _parse_single_action(body)
                default_subj = step.get("follow") or step.get("overtake") or step.get("leave")
            step["until"] = _condition(until[2], default_subj)
        else:
            step = _parse_single_action(part)
        if condition:
            step["when"] = _condition(condition[1])
        steps.append(step)
    return steps


def _local_query(text: str) -> dict | None:
    clean = _cn_numbers(text).rstrip("？?吗呢")
    if re.search(
        r"\d+(?:\.\d+)?(?:米|度|°|秒|公里|千米|KM|M)|改成|改为|改到|设为|调成|调为|调到|"
        r"追?加|添|补|跳过|取消|清空|删除|只保留|只执行|只做|跟随|伴飞|超过|超越|超了|远离|脱离|拉开|"
        r"如果|等到|直到|爬升|下降|左转|右转|加速|减速|掉头|调头",
        clean,
    ):
        return None
    if re.fullmatch(r"(?:汇报|报告|查询|查看)(?:当前|现在)?(?:飞行)?(?:状态|情况|态势)|(?:当前|现在)(?:飞行)?(?:状态|情况|态势)(?:怎么样|如何|是什么)?", clean):
        return {"op": "query", "topic": "all"}
    if not re.search(r"飞机|双机|两架|全场|总体|全部", clean) and re.search(
        r"(?:什么|哪些|剩余|剩下|查看|查询|汇报|报告|当前|现在).*(?:任务|步骤|队列|计划)|(?:任务|步骤|队列|计划)(?:是什么|还有|剩)|(?:正在|在)(?:做什么|执行什么|干什么)",
        clean,
    ):
        return {"op": "query", "topic": "queue"}
    if re.search(r"多少|多高|多快|多远|在哪|什么|如何|怎么样|汇报|报告|查询|查看|方位|位置|距离", clean):
        if m := re.search(r"(?:目标机?|领机)?([A-Z])(?![A-Z/弯字型形])", clean):
            return {"op": "query", "topic": "leader", "target": m[1]}
        if re.search(r"领机|目标机", clean):
            return {"op": "query", "topic": "leader", "target": "A"}
        if re.search(r"本机|我机|自己|我|多高|多快|高度|速度|航向", clean):
            return {"op": "query", "topic": "self"}
    return None


def _local_modify(field_text: str, value_text: str) -> dict:
    field_text = field_text.strip()
    value_text = _cn_numbers(value_text.strip())
    if field_text in ("保持时间", "时长", "时间", "持续时间", "秒数"):
        if m := re.fullmatch(r"(\d+(?:\.\d+)?)秒", value_text):
            return {"seconds": float(m[1])}
    elif field_text in ("高度",):
        if m := re.fullmatch(r"(\d+(?:\.\d+)?)(公里|千米|KM|米|M)", value_text):
            return {"altitude_m": _to_meters(m[1], m[2])}
    elif field_text in ("航向",):
        if m := re.fullmatch(r"(\d+(?:\.\d+)?)(?:度|°)", value_text):
            return {"heading_deg": float(m[1])}
        if m := re.fullmatch(r"(?:正)?(东北|东南|西南|西北|北|东|南|西)(?:方向)?", value_text):
            return {"heading_deg": float(DIRECTIONS[m[1]])}
    elif field_text in ("速度",):
        if m := re.fullmatch(r"(\d+(?:\.\d+)?)(?:米/秒|米每秒|M/S)", value_text):
            return {"speed_mps": float(m[1])}
    elif field_text in ("跟距", "后距", "距离", "脱离距离", "拉开距离"):
        if m := re.fullmatch(r"(\d+(?:\.\d+)?)(公里|千米|KM|米|M)", value_text):
            return {"distance_m": _to_meters(m[1], m[2])}
    elif field_text in ("侧偏", "侧向距离", "横向距离", "横向偏移"):
        if m := re.fullmatch(r"(左|右)?(?:侧|偏)?(-?\d+(?:\.\d+)?)(公里|千米|KM|米|M)", value_text):
            dist = _to_meters(m[2], m[3])
            return {"lateral_m": -abs(dist) if m[1] == "左" else abs(dist) if m[1] == "右" else dist}
    elif field_text in ("方向", "超越方向", "超越侧", "侧方"):
        if value_text in ("左", "左侧", "左边"):
            return {"side": "left"}
        if value_text in ("右", "右侧", "右边"):
            return {"side": "right"}
    elif field_text in ("", "目标"):
        return _fixed(value_text)
    raise _LocalParseMiss(f"无法解析修改参数“{field_text} -> {value_text}”")


def _local_command(text: str) -> dict:
    if re.fullmatch(r"(?:跳过|取消)(?:当前|这一?|本)(?:步|步骤|任务)|(?:直接)?(?:执行|进入)?下一步", text):
        return {"op": "skip"}
    if re.fullmatch(r"(?:取消|清空|删除)(?:后面|后续|剩余)(?:的)?(?:所有)?(?:步骤|任务)?|只(?:保留|执行|做)(?:当前|这一?)(?:步|步骤|任务)", text):
        return {"op": "trim"}
    if query := _local_query(text):
        return query
    if match := re.fullmatch(r"(?:在(?:当前|原有)?(?:任务|队列)?(?:后面|末尾))?(?:追加|新增|后面加上|接着追加)(?:一步)?[：:,，]?(.+)", text):
        return {"op": "append", "steps": _local(match[1])}
    if match := re.fullmatch(r"(?:把|将)?(?:当前|这一?|本)?(?:步|步骤|任务)?的?(?:目标)?(.*?)(?:修改|改|变更)(?:为|成|到|至)(.+)", text):
        if match[1] or re.search(r"当前|这一?|本(?:步|步骤|任务)", text):
            return {"op": "modify", "patch": _local_modify(match[1], match[2])}
    if match := re.fullmatch(r"(?:把|将)?(?:当前|这一?|本)(?:步|步骤|任务)的?(?:目标)?(.*?)(?:调整|调)(?:为|成|到|至)(.+)", text):
        return {"op": "modify", "patch": _local_modify(match[1], match[2])}
    return {"op": "replace", "steps": _local(text)}


_SEQ_SEP_RE = re.compile(
    r"[;；]"
    r"|[,，、]?(?:然后再?|紧接着|接着(?:再)?|随后|完事后|完了(?:就|再)?)"
    r"|[,，、]最后(?:再)?(?!面|边|头|一步|的)"
    r"|[,，、]?再(?![补加添改调问查看次遍圈一也]|追加|新增)"
)
_HOLD_CLAUSE_RE = re.compile(
    r"^(?:一直|持续|再|就)?(?:保持|维持|稳飞|稳住|平飞|等待?|一直等|等到|直到)"
)
_COND_CUE_RE = re.compile(
    r"如果|要是|只要|一旦|若|当(?!前)|等|直到|为止|否则|不然|时候|时|发现|判断|是不是"
)


def _split_sequential_clauses(text: str) -> list[str]:
    """按显式多步序贯连接词拆分子句，过滤非序贯的“再”与空段，用于防 LLM 静默丢步。"""
    clauses = []
    start = 0
    for match in _SEQ_SEP_RE.finditer(text):
        left = text[start:match.start()].strip(",，、：:")
        right = text[match.end():].strip(",，、：:")
        if not left or not right:
            continue
        sep = match.group(0)
        if sep.lstrip(",，、") == "再":
            if left.endswith(("不", "别", "莫", "勿", "同时", "并", "且", "还", "又", "刚", "才")):
                continue
            if not sep.startswith((",", "，", "、")) and left.endswith(("时", "的时候", "之时", "了")):
                continue
            if (re.match(r"^(?:如果|当|等到|若|只要|一旦|等(?!待|[零〇一二两三四五六七八九十百千半\d]+秒))", left)
                    and not re.search(r"[,，]|就|则", left)):
                continue
        clauses.append(left)
        start = match.end()
    tail = text[start:].strip(",，、：:")
    if tail:
        clauses.append(tail)
    return clauses


def _sequential_capacity(steps: list[dict]) -> tuple[int, int]:
    """返回 (基础序贯步数, 可吸收保持/终止子句的合并步数)；if-else 按分支增量递归计步。"""
    base, mergeable = 0, 0
    for step in steps:
        if "then" in step:
            t_base, t_merge = _sequential_capacity(step["then"])
            e_base, e_merge = _sequential_capacity(step["else"])
            base += t_base + e_base - 1
            mergeable += t_merge + e_merge
        else:
            base += 1
            action_keys = step.keys() - {"when", "until", "seconds"}
            if "until" in step or ("seconds" in step and action_keys):
                mergeable += 1
    return base, mergeable


def _has_control_keyword(steps: list[dict], key: str) -> bool:
    for step in steps:
        if key in step:
            return True
        if "then" in step and (_has_control_keyword(step["then"], key) or _has_control_keyword(step["else"], key)):
            return True
    return False


def parse_command(text: str, client=None) -> dict:
    """统一指令解析：先走本地规则解析与硬约束校验，仅语法未覆盖时转交 LLM 并做 Astra 强校验。"""
    text = re.sub(r"\s+", "", text).strip("。！!").upper()
    if text in RESUME:
        return {"op": "replace", "steps": []}
    if not text or len(text) > 512:
        raise ValueError("请输入不超过 512 字的飞行指令")
    try:
        return validate_command(_local_command(text))
    except _LocalParseMiss as local_exc:
        if client is None:
            raise
        try:
            reply = client.chat([LLMMessage("system", PROMPT), LLMMessage("user", text)],
                                temperature=0, enable_thinking=False)
            cmd = validate_command(_extract_json(reply))
        except (RuntimeError, OSError, json.JSONDecodeError):
            warnings.warn("LLM 服务不可用或返回格式异常，保留本地解析提示", stacklevel=2)
            raise local_exc
        # 排除 S弯/Z字/U型/V形 等常见形态词，避免把非目标字母误判为漏掉领机。
        named = set(re.findall(r"(?<![A-Z0-9./])([A-Z])(?![A-Z/弯字型形])", text))
        if cmd["op"] in ("replace", "append"):
            steps = cmd["steps"]
            has_cond = _has_control_keyword(steps, "when") or _has_control_keyword(steps, "if") or _has_control_keyword(steps, "until")
            if named - targets(cmd) or (re.search("如果|等到|若|当(?!前)|直到", text) and not has_cond):
                raise ValueError("解析结果遗漏目标或条件")
            if has_cond and not _COND_CUE_RE.search(text):
                raise ValueError("解析结果与原文条件不一致")
            if "否则" in text and not _has_control_keyword(steps, "if"):
                raise ValueError("解析结果遗漏否则分支")
            clauses = _split_sequential_clauses(text)
            if len(clauses) > 1:
                base, mergeable = _sequential_capacity(steps)
                hold_clauses = sum(bool(_HOLD_CLAUSE_RE.match(c)) for c in clauses[1:])
                if base + min(mergeable, hold_clauses) < len(clauses):
                    raise ValueError("解析结果遗漏后续步骤")
        elif cmd["op"] == "query" and named and named - targets(cmd):
            raise ValueError("查询结果遗漏目标飞机")
        return cmd


def parse_plan(text: str, client=None) -> list[dict]:
    """兼容接口：返回飞行步骤列表，空列表仅代表明确的交还口令。"""
    cmd = parse_command(text, client)
    if cmd["op"] != "replace":
        raise ValueError("该指令为队列编辑或状态查询，请通过交互终端执行")
    return cmd["steps"]
