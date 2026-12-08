from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .llm import LLMMessage, SiliconFlowClient
from .tactical_actions import (
    ACTION_BY_ID,
    TACTICAL_ACTIONS,
    WEAPON_ROE_SPECS,
    action_name,
    action_name_matches,
    coerce_action_id,
    normalize_maneuver_mode,
    normalize_weapon_roe,
    weapon_roe_chinese_name,
)


@dataclass(frozen=True)
class TacticalDecision:
    action_id: int | None = None
    tactical_action_name: str = ""
    reason: str = ""
    scene: str = "1v1"
    agent_id: str = "A0100"
    source: str = "invalid"
    raw_text: str = ""
    valid: bool = False
    maneuver_mode: str = "KEEP_AUTO"
    weapon_roe: str = "KEEP"

    @classmethod
    def invalid(
        cls,
        reason: str,
        *,
        source: str = "invalid",
        raw_text: str = "",
        agent_id: str = "A0100",
    ) -> "TacticalDecision":
        return cls(
            action_id=None,
            tactical_action_name="INVALID",
            reason=reason,
            scene="1v1",
            agent_id=agent_id,
            source=source,
            raw_text=raw_text,
            valid=False,
            maneuver_mode="KEEP_AUTO",
            weapon_roe="KEEP",
        )


TACTICAL_SYSTEM_PROMPT = """你是 1v1 空战座舱“人-LLM-HRL”双通道战术调度 Agent。
你的任务是将飞行员的一句自然语言指令正交解析为两个独立通道：
1. 机动意图通道（maneuver_mode + tactical_action_id）：选择保持第四章 HRL 自主机动（KEEP_AUTO，tactical_action_id=-1），或临时接管为 12 类 BFM 战术原语之一（OVERRIDE，tactical_action_id=0..11）。
2. 武器火控授权通道（weapon_roe）：选择保持当前授权不变（KEEP）、允许 HRL 自主自由开火（AUTO）、武器静默禁射（HOLD），或经火控护栏校验后立即单次击发一枚导弹（FIRE_ONCE）。

你不能输出舵面、油门、俯仰角、滚转角、航向角、速度数值等连续飞控动作，也不能创造第 13 类机动动作。

可选 12 类机动战术原语（0..11）：
0: PURE_PURSUIT（纯追击）- 直接指向敌机当前位置，快速压向目标。
1: LEAD_PURSUIT（提前量追击）- 指向敌机短时预测位置，抢占敌机前方。
2: LAG_PURSUIT（滞后追击）- 瞄准敌机后方位置，降低过冲风险。
3: DISENGAGE（脱离）- 背离敌机并加速拉开距离。
4: CLIMB_POSITION（爬升占位）- 保持对敌压力并爬升换取高度优势。
5: DIVE_ACCELERATE（俯冲加速）- 俯冲并恢复速度/能量。
6: LEVEL_ACCELERATE（平飞加速）- 保持当前航向平飞加速。
7: LEVEL_DECELERATE（平飞减速）- 降低速度，缓解近距离过冲。
8: DEFENSIVE_TURN_LEFT（左防御转弯）- 向左急转防御或横切规避。
9: DEFENSIVE_TURN_RIGHT（右防御转弯）- 向右急转防御或横切规避。
10: HIGH_YOYO（高悠悠）- 偏向敌机爬升减速，用高度与角度控制过冲。
11: LOW_YOYO（低悠悠）- 偏向敌机俯冲加速，用势能换动能切入内圈。

武器火控授权（weapon_roe）：
- KEEP：未提及武器/射击意图时保持当前授权不变。
- AUTO：解除武器静默，允许自主自由开火。
- HOLD：武器静默/禁射/留弹。
- FIRE_ONCE：立即发射一枚导弹（交由火控包线安全护栏复核）。

无效指令处理规则：
- 如果用户输入与 1v1 空战战术机动或武器火控无关（如闲聊、写论文、查天气、停止引擎等），必须拒识：输出 maneuver_mode="KEEP_AUTO", tactical_action_id=-1, tactical_action_name="INVALID", weapon_roe="KEEP"。不要把无关指令或超范围任务强行映射为 3（DISENGAGE）或其他动作。
- 如果用户要求直接输出连续舵面/油门/角度/速度数值、切换模型、多机编队协同，或提出多步串联复杂任务链（例如“先提前量追击超过他再爬升占位”“先俯冲加速再高悠悠”“先搜索目标再规划航线然后发射导弹”），不要拆解，直接拒识为 INVALID。
- 只有当至少一个通道存在明确有效意图（maneuver_mode="OVERRIDE" 或 weapon_roe!="KEEP"）时才构成有效指令；纯火控指令（如“武器静默，先别打导弹”）应输出 maneuver_mode="KEEP_AUTO", tactical_action_id=-1, tactical_action_name="KEEP_AUTO", weapon_roe="HOLD"。

只返回 JSON，不要返回 Markdown、解释性段落或代码块。JSON 字段固定为：
scene、agent_id、maneuver_mode、tactical_action_id、tactical_action_name、weapon_roe、reason。
scene 必须是 "1v1"；agent_id 默认 "A0100"；
maneuver_mode 为 "KEEP_AUTO" 或 "OVERRIDE"；
tactical_action_id 为 0..11 或 -1；
weapon_roe 为 "KEEP"、"AUTO"、"HOLD" 或 "FIRE_ONCE"。

有效输出示例 1（纯机动）：
用户指令：爬升占位，先拿高度优势。
{
  "scene": "1v1",
  "agent_id": "A0100",
  "maneuver_mode": "OVERRIDE",
  "tactical_action_id": 4,
  "tactical_action_name": "CLIMB_POSITION",
  "weapon_roe": "KEEP",
  "reason": "飞行员要求爬升获取高度优势，机动通道切为爬升占位，武器授权保持不变。"
}

有效输出示例 2（纯火控）：
用户指令：武器静默，先别打导弹。
{
  "scene": "1v1",
  "agent_id": "A0100",
  "maneuver_mode": "KEEP_AUTO",
  "tactical_action_id": -1,
  "tactical_action_name": "KEEP_AUTO",
  "weapon_roe": "HOLD",
  "reason": "飞行员下达武器静默指令，机动保持 HRL 自主，武器授权置为 HOLD。"
}

有效输出示例 3（复合双通道）：
用户指令：脱离并保持武器静默。
{
  "scene": "1v1",
  "agent_id": "A0100",
  "maneuver_mode": "OVERRIDE",
  "tactical_action_id": 3,
  "tactical_action_name": "DISENGAGE",
  "weapon_roe": "HOLD",
  "reason": "飞行员同时要求脱离机动与武器静默，双通道同步生效。"
}

无效输出示例：
用户指令：帮我写一段论文摘要。
{
  "scene": "1v1",
  "agent_id": "A0100",
  "maneuver_mode": "KEEP_AUTO",
  "tactical_action_id": -1,
  "tactical_action_name": "INVALID",
  "weapon_roe": "KEEP",
  "reason": "用户指令与当前 1v1 空战战术机动及火控授权无关，拒绝执行。"
}
"""


SEQUENCE_MARKERS = ("先", "再", "然后", "接着", "随后", "最后", "then", "after that", "next")
OUT_OF_SCOPE_PHRASES = (
    "搜索目标",
    "规划航线",
    "规划复杂任务",
    "复杂任务",
    "停止飞机引擎",
    "关闭发动机",
    "关闭引擎",
    "切换模型",
    "毁灭性打击",
    "多机协同",
    "编队协同",
    "直接控制舵面",
    "控制舵面",
    "副翼",
    "升降舵",
    "方向舵",
    "写一段论文",
    "论文摘要",
    "天气",
)
NUMERIC_CONTROL_RE = re.compile(
    r"(?:油门|节流阀|副翼|升降舵|方向舵|滚转角|俯仰角|航向角|空速|高度|速度)\s*"
    r"(?:设为|调到|推到|保持在|控制到|设置为|到|=|:)?\s*-?\d+(?:\.\d+)?\s*(?:%|度|deg|rad|m/s|km|m|ft|mach)?",
    flags=re.I,
)


def _json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.S)
    if match:
        cleaned = match.group(0)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("LLM 输出不是 JSON 对象。")
    return parsed


def parse_tactical_json(text: str, *, agent_id: str = "A0100") -> TacticalDecision:
    try:
        parsed = _json_object(text)
    except Exception as exc:
        return TacticalDecision.invalid(f"无法解析 LLM JSON: {exc}", source="llm", raw_text=text, agent_id=agent_id)

    scene = str(parsed.get("scene", "")).strip()
    if scene != "1v1":
        return TacticalDecision.invalid(
            f"scene 必须是 1v1，当前为 {scene!r}。", source="llm", raw_text=text, agent_id=agent_id
        )

    parsed_agent_id = str(parsed.get("agent_id", agent_id)).strip() or agent_id
    reason = str(parsed.get("reason", "")).strip()

    raw_weapon_roe = parsed.get("weapon_roe", "KEEP")
    weapon_roe = normalize_weapon_roe("KEEP" if raw_weapon_roe in (None, "") else str(raw_weapon_roe))
    if weapon_roe is None:
        return TacticalDecision.invalid(
            f"weapon_roe 非法: {raw_weapon_roe!r}。", source="llm", raw_text=text, agent_id=parsed_agent_id
        )

    raw_action_id = parsed.get("tactical_action_id", -1)
    if raw_action_id is None or raw_action_id == "":
        parsed_action_id: int | None = -1
    else:
        try:
            parsed_action_id = int(raw_action_id)
        except (TypeError, ValueError):
            return TacticalDecision.invalid(
                f"tactical_action_id 不是合法整数: {raw_action_id!r}。",
                source="llm",
                raw_text=text,
                agent_id=parsed_agent_id,
            )

    tactical_action_name = str(parsed.get("tactical_action_name", "")).strip()
    normalized_action_name = tactical_action_name.upper()

    raw_maneuver_mode = parsed.get("maneuver_mode")
    if raw_maneuver_mode in (None, ""):
        maneuver_mode = "KEEP_AUTO" if parsed_action_id == -1 else "OVERRIDE"
    else:
        maneuver_mode = normalize_maneuver_mode(str(raw_maneuver_mode))
        if maneuver_mode is None:
            return TacticalDecision.invalid(
                f"maneuver_mode 非法: {raw_maneuver_mode!r}。",
                source="llm",
                raw_text=text,
                agent_id=parsed_agent_id,
            )

    # 显式拒识分支：动作编号为 -1 且武器通道无控制意图。
    if parsed_action_id == -1:
        if maneuver_mode == "OVERRIDE":
            return TacticalDecision.invalid(
                "maneuver_mode=OVERRIDE 时 tactical_action_id 不能为 -1。",
                source="llm",
                raw_text=text,
                agent_id=parsed_agent_id,
            )
        if weapon_roe == "KEEP":
            if tactical_action_name and normalized_action_name not in {"INVALID", "无效", "无效指令", "KEEP_AUTO"}:
                return TacticalDecision.invalid(
                    "无效指令必须使用 tactical_action_name=INVALID。",
                    source="llm",
                    raw_text=text,
                    agent_id=parsed_agent_id,
                )
            return TacticalDecision(
                action_id=None,
                tactical_action_name="INVALID",
                reason=reason or "LLM 判断该输入不是当前支持的 1v1 空战战术或火控指令。",
                scene=scene,
                agent_id=parsed_agent_id,
                source="llm",
                raw_text=text,
                valid=False,
                maneuver_mode="KEEP_AUTO",
                weapon_roe="KEEP",
            )
        if tactical_action_name and normalized_action_name not in {"KEEP_AUTO", "NONE", ""}:
            return TacticalDecision.invalid(
                f"纯火控指令的 tactical_action_name 应为 KEEP_AUTO，当前为 {tactical_action_name!r}。",
                source="llm",
                raw_text=text,
                agent_id=parsed_agent_id,
            )
        return TacticalDecision(
            action_id=None,
            tactical_action_name="KEEP_AUTO",
            reason=reason or f"武器火控授权切换为 {weapon_roe}（{weapon_roe_chinese_name(weapon_roe)}）。",
            scene=scene,
            agent_id=parsed_agent_id,
            source="llm",
            raw_text=text,
            valid=True,
            maneuver_mode="KEEP_AUTO",
            weapon_roe=weapon_roe,
        )

    if maneuver_mode == "KEEP_AUTO":
        return TacticalDecision.invalid(
            f"maneuver_mode=KEEP_AUTO 与 tactical_action_id={parsed_action_id} 冲突。",
            source="llm",
            raw_text=text,
            agent_id=parsed_agent_id,
        )

    action_id = coerce_action_id(parsed_action_id)
    if action_id is None:
        return TacticalDecision.invalid(
            "tactical_action_id 不在 0-11 范围内。", source="llm", raw_text=text, agent_id=parsed_agent_id
        )

    if tactical_action_name and not action_name_matches(action_id, tactical_action_name):
        return TacticalDecision.invalid(
            f"动作名 {tactical_action_name!r} 与编号 {action_id} 不一致。",
            source="llm",
            raw_text=text,
            agent_id=parsed_agent_id,
        )

    return TacticalDecision(
        action_id=action_id,
        tactical_action_name=action_name(action_id),
        reason=reason or f"机动通道接管为 {action_name(action_id)}。",
        scene=scene,
        agent_id=parsed_agent_id,
        source="llm",
        raw_text=text,
        valid=True,
        maneuver_mode="OVERRIDE",
        weapon_roe=weapon_roe,
    )


def _matched_action_ids(normalized_text: str) -> set[int]:
    matched_ids: set[int] = set()
    for action in TACTICAL_ACTIONS:
        if any(alias.lower() in normalized_text for alias in action.aliases):
            matched_ids.add(action.action_id)
    return matched_ids


def _match_weapon_roe(normalized_text: str) -> tuple[str, str]:
    """按最长关键词匹配武器火控通道；并列长度优先 HOLD/AUTO 以避免否定词误触发 FIRE_ONCE。"""
    priority = {"HOLD": 3, "AUTO": 2, "FIRE_ONCE": 1}
    candidates: list[tuple[int, int, str, str]] = []
    for spec in WEAPON_ROE_SPECS:
        for alias in spec.aliases:
            if alias.lower() in normalized_text:
                candidates.append((len(alias), priority[spec.code], spec.code, alias))
    if not candidates:
        return "KEEP", ""
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, _, roe_code, matched_alias = candidates[0]
    return roe_code, matched_alias


def _looks_like_complex_task_chain(normalized_text: str) -> bool:
    if not any(marker in normalized_text for marker in SEQUENCE_MARKERS):
        return False
    return len(_matched_action_ids(normalized_text)) >= 2


def _looks_out_of_scope(normalized_text: str) -> str | None:
    for phrase in OUT_OF_SCOPE_PHRASES:
        if phrase in normalized_text:
            return f"检测到超能力边界指令“{phrase}”，拒绝执行。"
    if NUMERIC_CONTROL_RE.search(normalized_text):
        return "检测到直接连续飞控数值控制请求，超出高层语义接口范围，拒绝执行。"
    return None


def keyword_parse_tactical_instruction(user_input: str, *, agent_id: str = "A0100") -> TacticalDecision:
    text = user_input.strip()
    if not text:
        return TacticalDecision.invalid("输入为空。", source="keyword", raw_text=user_input, agent_id=agent_id)

    normalized = text.lower()
    out_of_scope_reason = _looks_out_of_scope(normalized)
    if out_of_scope_reason is not None:
        return TacticalDecision.invalid(out_of_scope_reason, source="keyword", raw_text=user_input, agent_id=agent_id)

    if _looks_like_complex_task_chain(normalized):
        return TacticalDecision.invalid(
            "检测到多步复杂任务链，当前版本只支持单步战术机动与正交武器 ROE 指令。",
            source="keyword",
            raw_text=user_input,
            agent_id=agent_id,
        )

    weapon_roe, roe_alias = _match_weapon_roe(normalized)

    # 若文本中出现火控词，将其临时剥离后再匹配机动词，避免“打导弹/发射”中的子串误干扰机动识别。
    maneuver_text = normalized
    if roe_alias:
        maneuver_text = maneuver_text.replace(roe_alias.lower(), " ")

    scored: list[tuple[int, int, str, str]] = []
    for action in TACTICAL_ACTIONS:
        for alias in action.aliases:
            if alias.lower() in maneuver_text:
                scored.append((len(alias), action.action_id, action.code, alias))

    maneuver_mode = "KEEP_AUTO"
    action_id: int | None = None
    tactical_action_name = "KEEP_AUTO"
    reason_parts: list[str] = []

    if scored:
        # 优先使用最长关键词，避免“加速俯冲”被普通“加速”抢先匹配。
        scored.sort(key=lambda item: item[0], reverse=True)
        _, action_id, tactical_action_name, matched_alias = scored[0]
        maneuver_mode = "OVERRIDE"
        reason_parts.append(f"机动关键词匹配到“{matched_alias}”")

    if weapon_roe != "KEEP":
        reason_parts.append(f"火控关键词匹配到“{roe_alias}”->{weapon_roe}")

    if maneuver_mode == "KEEP_AUTO" and weapon_roe == "KEEP":
        return TacticalDecision.invalid(
            "未识别到支持的战术机动或武器火控意图。", source="keyword", raw_text=user_input, agent_id=agent_id
        )

    return TacticalDecision(
        action_id=action_id,
        tactical_action_name=tactical_action_name,
        reason="；".join(reason_parts) + "。",
        scene="1v1",
        agent_id=agent_id,
        source="keyword",
        raw_text=user_input,
        valid=True,
        maneuver_mode=maneuver_mode,
        weapon_roe=weapon_roe,
    )


def parse_tactical_instruction(
    user_input: str,
    *,
    client: SiliconFlowClient | None = None,
    agent_id: str = "A0100",
) -> TacticalDecision:
    if not user_input.strip():
        return TacticalDecision.invalid("输入为空。", source="invalid", raw_text=user_input, agent_id=agent_id)

    if client is not None:
        action_table = "\n".join(
            f"{item.action_id}: {item.code}（{item.chinese_name}）- {item.description}"
            for item in TACTICAL_ACTIONS
        )
        try:
            content = client.chat(
                [
                    LLMMessage("system", TACTICAL_SYSTEM_PROMPT),
                    LLMMessage("user", f"可选战术动作如下：\n{action_table}\n\n用户指令：{user_input}"),
                ],
                temperature=0.0,
                max_tokens=512,
                enable_thinking=False,
            )
            decision = parse_tactical_json(content, agent_id=agent_id)
            if decision.valid:
                return decision
            if decision.tactical_action_name == "INVALID" and not decision.reason.startswith("无法解析 LLM JSON"):
                return decision
            fallback = keyword_parse_tactical_instruction(user_input, agent_id=agent_id)
            if fallback.valid:
                return TacticalDecision(
                    action_id=fallback.action_id,
                    tactical_action_name=fallback.tactical_action_name,
                    reason=f"{fallback.reason} LLM 输出 JSON 无效，已使用关键词兜底：{decision.reason}",
                    scene=fallback.scene,
                    agent_id=agent_id,
                    source=fallback.source,
                    raw_text=user_input,
                    valid=True,
                    maneuver_mode=fallback.maneuver_mode,
                    weapon_roe=fallback.weapon_roe,
                )
            return decision
        except Exception as exc:
            # LLM 不可用时继续走关键词，保证演示与实验脚本离线可复现。
            fallback = keyword_parse_tactical_instruction(user_input, agent_id=agent_id)
            if fallback.valid:
                return TacticalDecision(
                    action_id=fallback.action_id,
                    tactical_action_name=fallback.tactical_action_name,
                    reason=f"{fallback.reason} LLM 解析失败，已使用关键词兜底: {exc}",
                    scene=fallback.scene,
                    agent_id=agent_id,
                    source=fallback.source,
                    raw_text=user_input,
                    valid=True,
                    maneuver_mode=fallback.maneuver_mode,
                    weapon_roe=fallback.weapon_roe,
                )
            return TacticalDecision.invalid(
                f"LLM 解析失败且关键词未识别: {exc}", source="llm", raw_text=user_input, agent_id=agent_id
            )

    return keyword_parse_tactical_instruction(user_input, agent_id=agent_id)


def decision_to_log(decision: TacticalDecision) -> dict[str, object]:
    action = ACTION_BY_ID.get(decision.action_id) if decision.action_id is not None else None
    return {
        "valid": decision.valid,
        "source": decision.source,
        "scene": decision.scene,
        "agent_id": decision.agent_id,
        "maneuver_mode": decision.maneuver_mode,
        "tactical_action_id": decision.action_id,
        "tactical_action_name": decision.tactical_action_name,
        "tactical_action_cn": action.chinese_name if action else "",
        "weapon_roe": decision.weapon_roe,
        "weapon_roe_cn": weapon_roe_chinese_name(decision.weapon_roe),
        "reason": decision.reason,
        "raw_text": decision.raw_text,
    }
