"""第五章无武器飞行指令和双机仿真回归。所有权重均在临时目录生成。"""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gymnasium import spaces

from agent_system.commands import VisualizeConfig, build_visualize_command
from agent_system.flight_control import FlightTasks
from agent_system.flight_plan import check_targets, parse_command, parse_plan
from agent_system.routing import keyword_route
from algorithms.ppo.ppo_policy import PPOPolicy
from config import get_config
from dogfight2.follow_simulation import model_scenario
from dogfight2.replay_acmi_dogfight import load_tracks
from dogfight2.run_follow_dogfight import run_live
from envs.JSBSim.tasks import keep_targets as keep
from envs.JSBSim.tasks.singlecombat_task import LOWLEVEL_ACT_SPACE
from envs.JSBSim.utils.utils import parse_config
from scripts import run_agent_app as app


def test_plan():
    assert parse_plan("先爬升到6000米，同时右转30度，然后跟随 A 飞行10秒，最后超过目标A") == [
        dict(altitude_m=6000, turn_deg=30), dict(follow="A", seconds=10), dict(overtake="A")]
    assert parse_plan("下降50米，再减速10米每秒") == [dict(climb_m=-50), dict(accelerate_mps=-10)]
    assert parse_plan("恢复自主") == []
    assert keyword_route("回放1v1轨迹").route == "visualize"
    assert keyword_route("人机交互1v1").route == "human_loop"
    model = SimpleNamespace(chat=lambda *a, **k: '[{"follow":"A","seconds":10},{"overtake":"A"}]')
    assert parse_plan("先跟着 A 飞十秒再超过它", model) == parse_plan("跟随A10秒再超过A")
    for text in ("先左转20度然后随便飞", "跟随AB10秒", "爬升200度", "左转30度同时右转20度"):
        with pytest.raises(ValueError):
            parse_plan(text)
    for reply in ("[]", '[{"follow":"AB","seconds":10}]', '[{"turn_deg":NaN}]', '[{"turn_deg":true}]',
                  '[{"turn_deg":20},{"unknown":1}]'):
        with pytest.raises(ValueError):
            parse_plan("无效", SimpleNamespace(chat=lambda *a, **k: reply))


def test_default_llm_and_local_fallback(tmp_path, monkeypatch):
    key = "SILICONFLOW_API_KEY"
    monkeypatch.setenv(key, "test-only")
    args = ["--actor-path", str(tmp_path / "high.pt"), "--lowlevel-actor-path", str(tmp_path / "low.pt")]
    for name in ("high.pt", "low.pt", "model_config.json"):
        (tmp_path / name).touch()
    assert app.parse_args(args).llm
    assert not app.parse_args(args + ["--local"]).llm
    monkeypatch.setenv(key, "")
    assert not app.parse_args(args).llm
    calls = []

    def unavailable(*args, **kwargs):
        calls.append(1)
        raise TimeoutError

    model = SimpleNamespace(chat=unavailable)
    # 交还口令、规范句与硬约束违规均在本地完成，不触发 LLM 调用。
    assert parse_plan("恢复自主", model) == [] and not calls
    assert parse_plan("稍微加速，同时向左转一点", model) == [{"accelerate_mps": 5, "turn_deg": -5}] and not calls
    for hard_invalid in ("爬升200度", "左转30度同时右转20度", "如果A高度超过6000度，就加速10米每秒", "向右转270度"):
        with pytest.raises(ValueError):
            parse_command(hard_invalid, model)
    assert not calls
    # 仅本地语法未覆盖的口语句转交 LLM；服务不可用时保留本地解析提示。
    with pytest.warns(UserWarning, match="本地解析"), pytest.raises(ValueError):
        parse_plan("先稍微加速，再做些别的", model)
    assert len(calls) == 1


def test_llm_conditions_levels_and_targets():
    reply = [{"when": {"subject": "A", "field": "altitude_m", "op": ">", "value": 6500},
              "climb_m": "small", "turn_deg": "-medium"},
             {"follow": "A"}, {"follow": "B"}]
    client = SimpleNamespace(chat=lambda *a, **kw: json.dumps(reply))
    # 使用自然口语句触发 LLM 路径，同时校验本地模糊换算、整队目标预检与遗漏拦截。
    text = "要是A海拔突破6500米了，就稍微抬高一点并适度往左偏，完了跟A再跟B"
    plan = parse_plan(text, client)
    assert plan[0]["climb_m"] == 100 and plan[0]["turn_deg"] == -15
    assert plan[1:] == [{"follow": "A", "seconds": 10}, {"follow": "B"}]
    check_targets(plan, {"A", "B"})
    with pytest.raises(ValueError, match="领机 B"):
        check_targets(plan, {"A"})
    # 规范句直接本地命中，不依赖 LLM 返回内容。
    bad_client = SimpleNamespace(chat=lambda *a, **k: (_ for _ in ()).throw(AssertionError("不应调用 LLM")))
    assert parse_plan("大幅减速", bad_client) == [{"accelerate_mps": -30}]
    assert parse_plan("先跟随A再跟随B3秒", bad_client)[-1]["seconds"] == 3
    reply.pop()
    with pytest.raises(ValueError, match="遗漏"):
        parse_plan(text, client)
    with pytest.raises(ValueError, match="条件"):
        parse_plan("要是A海拔突破6500米了，就抬高一点", SimpleNamespace(chat=lambda *a, **k: '[{"when":null,"climb_m":"small"}]'))
    for condition in ({}, {"subject": "A", "field": "altitude_m", "op": "==", "value": 6500},
                      {"subject": "A", "field": "altitude_m", "op": ">", "value": True}):
        reply_bad = [{"when": condition, "climb_m": "small"}]
        with pytest.raises(ValueError, match="条件"):
            parse_plan("要是A海拔突破6500米了，就抬高一点", SimpleNamespace(chat=lambda *a, r=reply_bad, **k: json.dumps(r)))


def test_hold_relative_params_json_extract_and_colloquial():
    # 1. 保持/等待与固定目标定时保持 + 中文数字
    assert parse_plan("保持当前航向平飞二十秒") == [{"seconds": 20.0}]
    assert parse_plan("先等五秒，再爬升到七公里保持十秒") == [
        {"seconds": 5.0}, {"altitude_m": 7000.0, "seconds": 10.0}
    ]
    # 2. follow 跟距/侧偏、overtake 左右侧、leave 脱离、掉头
    plan = parse_plan("先在A右侧五百米伴飞十秒，再跟随A保持两公里，接着从左侧超过A，最后远离A到三公里")
    assert plan == [
        {"follow": "A", "lateral_m": 500.0, "seconds": 10.0},
        {"follow": "A", "distance_m": 2000.0, "seconds": 10},
        {"overtake": "A", "side": "left"},
        {"leave": "A", "distance_m": 3000.0},
    ]
    assert parse_plan("先掉头，再脱离A十秒") == [{"turn_deg": 180.0}, {"leave": "A", "seconds": 10.0}]
    assert parse_plan("在A后方两公里跟随") == [{"follow": "A", "distance_m": 2000.0}]
    with pytest.raises(ValueError, match="领机 B"):
        check_targets(parse_plan("远离B到三公里"), {"A"})
    # 4. LLM 返回代码块或附带说明文字的 JSON 容错（使用口语句触发 LLM）
    fenced = SimpleNamespace(chat=lambda *a, **k: '```json\n[{"heading_deg": 90}]\n```')
    assert parse_plan("把机头对准正东边", fenced) == [{"heading_deg": 90}]
    wrapped = SimpleNamespace(chat=lambda *a, **k: '好的，指令如下：[{"turn_deg": 180}]，请执行')
    assert parse_plan("把飞机调个方向往回飞", wrapped) == [{"turn_deg": 180}]
    # 5. 单字母形态词防误判 + 方向词 + 公里 + 模糊词“一点”不被中文数字误改
    s_turn = SimpleNamespace(chat=lambda *a, **k: '[{"turn_deg": -15}, {"turn_deg": 20}]')
    assert parse_plan("向左飞个S弯再右转二十度", s_turn) == [{"turn_deg": -15}, {"turn_deg": 20}]
    assert parse_plan("稍微加速一点，同时右转三十度") == [{"accelerate_mps": 5, "turn_deg": 30.0}]
    assert parse_plan("朝东飞，同时爬升一点五公里") == [{"heading_deg": 90.0, "climb_m": 1500.0}]
    assert parse_plan("下降半公里") == [{"climb_m": -500.0}]
    assert parse_plan("如果本机与A距离小于两公里，就朝西南飞") == [
        {"when": {"subject": "A", "field": "distance_m", "op": "<", "value": 2000.0}, "heading_deg": 225.0}
    ]


def test_hold_side_overtake_and_leave_execution():
    own, leader, tasks = Aircraft(-2000, 500), Aircraft(), FlightTasks()
    target = keep.TargetState(None, own)
    # 纯保持 5 秒 -> 爬升 200 米保持 4 秒
    assert "保持当前状态 5 秒" in tasks.update(own, leader, target, parse_plan("等待5秒，再爬升200米保持4秒"))
    own.now = 4
    tasks.update(own, leader, target)
    assert len(tasks.steps) == 2
    own.now = 5
    tasks.update(own, leader, target)
    assert len(tasks.steps) == 1 and target.target[0] == 6200
    own.now, own.values[0] = 8, 6200
    tasks.update(own, leader, target)
    own.now = 11
    tasks.update(own, leader, target)
    assert len(tasks.steps) == 1
    own.now = 12
    assert "完成" in tasks.update(own, leader, target) and not tasks.steps

    # 自定义跟距与右侧伴飞 + 指定左侧超越（即便本机当前偏右，仍按指令走左侧）
    own.now, own.values[0] = 20, 6000
    plan = parse_plan("跟随A保持2000米，再从左侧超过A")
    plan[0]["lateral_m"] = 500.0
    plan[0]["seconds"] = 3.0
    assert "后距 2000 米" in tasks.update(own, leader, target, plan)
    own.now = 23
    tasks.update(own, leader, target)
    assert len(tasks.steps) == 1 and tasks.side == -1

    # 远离 A 到 3000 米：向背离领机方向拉开并在达到距离后完成
    own.now = 30
    own.position[:2] = (-1000, 0)
    assert "远离 A" in tasks.update(own, leader, target, parse_plan("远离A到3公里"))
    assert target.target[1] == pytest.approx(180.0) and target.target[2] >= 270.0
    own.now = 35
    own.position[:2] = (-3100, 0)
    tasks.update(own, leader, target)
    own.now = 36
    assert "完成" in tasks.update(own, leader, target) and not tasks.steps

    # 定时脱离 A 4 秒
    own.now = 40
    own.position[:2] = (-1000, 0)
    assert "持续 4 秒" in tasks.update(own, leader, target, parse_plan("脱离A4秒"))
    own.now = 44
    assert "完成" in tasks.update(own, leader, target) and not tasks.steps


def test_compound_relative_if_else_until_and_command_parsing():
    # 复合条件（与 / 或 / 非）与两机相对差值
    p_all = parse_plan("如果A高度超过6500米且距离小于2公里，就爬升300米")
    assert p_all == [{
        "when": {"all": [
            {"subject": "A", "field": "altitude_m", "op": ">", "value": 6500.0},
            {"subject": "A", "field": "distance_m", "op": "<", "value": 2000.0},
        ]},
        "climb_m": 300.0,
    }]
    p_any = parse_plan("如果本机速度低于200米每秒或高度低于5000米，就大幅加速")
    assert p_any[0]["when"] == {"any": [
        {"subject": "SELF", "field": "speed_mps", "op": "<", "value": 200.0},
        {"subject": "SELF", "field": "altitude_m", "op": "<", "value": 5000.0},
    ]}
    assert p_any[0]["accelerate_mps"] == 30
    p_not = parse_plan("如果A没有爬升，就右转20度")
    assert p_not == [{"when": {"not": {"subject": "A", "field": "vertical_mps", "op": ">", "value": 1}}, "turn_deg": 20.0}]

    # 两机差值 + LLM 语义等价（A - SELF > 20 与 SELF - A < -20）
    p_diff = parse_plan("如果我比A慢20米每秒，就加速20米每秒")
    assert p_diff == [{
        "when": {"subject": "SELF", "compare_to": "A", "field": "speed_mps", "op": "<", "value": -20.0},
        "accelerate_mps": 20.0,
    }]
    equiv_llm = SimpleNamespace(chat=lambda *a, **k: json.dumps([{
        "when": {"subject": "A", "compare_to": "SELF", "field": "speed_mps", "op": ">", "value": 20},
        "accelerate_mps": 20,
    }]))
    assert parse_plan("发现咱自己比A慢了二十米每秒时，赶紧加速二十米每秒", equiv_llm)[0]["when"]["subject"] == "A"

    # 条件分支 if-else 与 过程终止 until
    p_branch = parse_plan("如果A比我高200米，就爬升300米，否则右转20度")
    assert p_branch == [{
        "if": {"subject": "A", "compare_to": "SELF", "field": "altitude_m", "op": ">", "value": 200.0},
        "then": [{"climb_m": 300.0}],
        "else": [{"turn_deg": 20.0}],
    }]
    p_until = parse_plan("持续跟随A直到距离小于1200米，再远离A")
    assert p_until == [
        {"follow": "A", "until": {"subject": "A", "field": "distance_m", "op": "<", "value": 1200.0}},
        {"leave": "A"},
    ]
    assert parse_plan("保持平飞直到A高度超过6200米") == [
        {"until": {"subject": "A", "field": "altitude_m", "op": ">", "value": 6200.0}}
    ]
    with pytest.raises(ValueError, match="领机 B"):
        check_targets(parse_plan("如果B比我高200米，就爬升300米，否则右转20度"), {"A"})

    # 队列增量编辑与状态查询（同时保证常规命令不被误判）
    assert parse_command("在后面追加左转30度") == {"op": "append", "steps": [{"turn_deg": -30.0}]}
    assert parse_command("跳过当前步骤") == {"op": "skip"}
    assert parse_command("取消后续步骤") == {"op": "trim"}
    assert parse_command("把当前步的目标高度改成6500米") == {"op": "modify", "patch": {"altitude_m": 6500.0}}
    assert parse_command("保持时间改为20秒") == {"op": "modify", "patch": {"seconds": 20.0}}
    assert parse_command("现在本机多高？") == {"op": "query", "topic": "self"}
    assert parse_command("A在我什么方位？") == {"op": "query", "topic": "leader", "target": "A"}
    assert parse_command("当前剩余什么任务？") == {"op": "query", "topic": "queue"}
    assert parse_command("汇报当前状态") == {"op": "query", "topic": "all"}
    assert parse_command("高度调整到6000米") == {"op": "replace", "steps": [{"altitude_m": 6000.0}]}
    assert parse_command("高度6000米") == {"op": "replace", "steps": [{"altitude_m": 6000.0}]}

    # 单元素 [{"op": ...}] 数组解包兼容（使用口语句触发 LLM，含完整内层校验，多元素或非法 op 仍拒绝）
    wrapped_append = SimpleNamespace(chat=lambda *a, **k: '[{"op":"append","steps":[{"turn_deg":-30}]}]')
    assert parse_command("在计划最后面再补一个左转三十度", wrapped_append) == {"op": "append", "steps": [{"turn_deg": -30.0}]}
    wrapped_modify = SimpleNamespace(chat=lambda *a, **k: '[{"op":"modify","patch":{"seconds":20}}]')
    assert parse_command("把眼前这一步的稳飞时长换到二十秒", wrapped_modify) == {"op": "modify", "patch": {"seconds": 20.0}}
    wrapped_query = SimpleNamespace(chat=lambda *a, **k: '[{"op":"query","topic":"leader","target":"A"}]')
    assert parse_command("帮我瞅瞅A眼下高度和速度啥情况？", wrapped_query) == {"op": "query", "topic": "leader", "target": "A"}
    wrapped_bad_target = SimpleNamespace(chat=lambda *a, **k: '[{"op":"append","steps":[{"follow":"B"}]}]')
    with pytest.raises(ValueError, match="领机 B"):
        check_targets(parse_command("给队列末尾补上跟B飞", wrapped_bad_target), {"A"})
    wrapped_bad_limit = SimpleNamespace(chat=lambda *a, **k: '[{"op":"modify","patch":{"altitude_m":14000}}]')
    with pytest.raises(ValueError, match="altitude_m"):
        parse_command("把眼前这一步的海拔调到一万四千米", wrapped_bad_limit)
    for bad_reply in ('[{"op":"unknown"}]', '[{"op":"skip"},{"turn_deg":10}]'):
        with pytest.raises(ValueError):
            parse_command("给我随便整点复杂的操作", SimpleNamespace(chat=lambda *a, r=bad_reply, **k: r))


def test_post_llm_sequential_omission_guard():
    def mock_client(payload):
        return SimpleNamespace(chat=lambda *a, p=payload, **k: json.dumps(p))

    # 1. 半合法混合指令被 LLM 静默丢步时必须拦截（覆盖 然后/再/；/含保持前缀/三步丢中段/append/if-else/超16步截断）
    dropped_cases = [
        ("先左转20度，然后随便飞飞", [{"turn_deg": -20}]),
        ("先左转20度，再帮我写首诗", [{"turn_deg": -20}]),
        ("先左转20度；发射两枚中距导弹", [{"turn_deg": -20}]),
        ("先左转20度保持10秒，然后随便飞飞", [{"turn_deg": -20, "seconds": 10}]),
        ("先爬升200米，然后随便飞飞，最后右转10度", [{"climb_m": 200}, {"turn_deg": 10}]),
        ("给当前队列末尾添两步：先左转20度，然后随便飞飞", {"op": "append", "steps": [{"turn_deg": -20}]}),
        ("要是A海拔比咱高200米，就先左转20度，然后随便飞飞，否则右转20度", [{
            "if": {"subject": "A", "compare_to": "SELF", "field": "altitude_m", "op": ">", "value": 200},
            "then": [{"turn_deg": -20}],
            "else": [{"turn_deg": 20}],
        }]),
        ("先往右拐10度" + "，再往左拐10度，再往右拐10度" * 8, [{"turn_deg": 10}] * 16),
    ]
    for text, reply in dropped_cases:
        with pytest.raises(ValueError, match="遗漏后续步骤"):
            parse_command(text, mock_client(reply))

    # 1b. LLM 为凑步数凭空捏造原文未提及的条件（如 until speed > 0）也必须拦截
    hallucinated_cond = [{"turn_deg": -20}, {"until": {"subject": "SELF", "field": "speed_mps", "op": ">", "value": 0}}]
    with pytest.raises(ValueError, match="条件不一致"):
        parse_command("先左转20度，然后随便飞飞", mock_client(hallucinated_cond))

    # 2. 合法口语边界场景不得误杀（保持/终止合并、条件再、最后面再补、不再、if-else 分支内多步）
    assert parse_plan("先往左拐20度，然后稳飞10秒", mock_client([{"turn_deg": -20, "seconds": 10}])) == [
        {"turn_deg": -20, "seconds": 10}
    ]
    assert parse_plan(
        "先稳着平飞，然后直到A海拔超过6200米",
        mock_client([{"until": {"subject": "A", "field": "altitude_m", "op": ">", "value": 6200}}]),
    ) == [{"until": {"subject": "A", "field": "altitude_m", "op": ">", "value": 6200}}]
    assert parse_plan(
        "等到A海拔突破6500米再往左拐20度",
        mock_client([{"when": {"subject": "A", "field": "altitude_m", "op": ">", "value": 6500}, "turn_deg": -20}]),
    )[0]["turn_deg"] == -20
    assert parse_command(
        "在现有计划最后面再补一个左转三十度",
        mock_client({"op": "append", "steps": [{"turn_deg": -30}]}),
    ) == {"op": "append", "steps": [{"turn_deg": -30}]}
    assert parse_plan(
        "如果A不再往下掉，就顺手稍微提一点速度",
        mock_client([{"when": {"not": {"subject": "A", "field": "vertical_mps", "op": "<", "value": -1}}, "accelerate_mps": "small"}]),
    )[0]["accelerate_mps"] == 5
    branch = parse_plan(
        "要是A高度超过6500米且离咱不到两公里，就拉高两百米再跟A十秒，否则直接左转二十度",
        mock_client([{
            "if": {"all": [
                {"subject": "A", "field": "altitude_m", "op": ">", "value": 6500},
                {"subject": "A", "field": "distance_m", "op": "<", "value": 2000},
            ]},
            "then": [{"climb_m": 200}, {"follow": "A", "seconds": 10}],
            "else": [{"turn_deg": -20}],
        }]),
    )
    assert len(branch[0]["then"]) == 2 and len(branch[0]["else"]) == 1


def test_compound_branch_until_queue_edit_and_query_execution():
    # 1. if-else 即时判定（命中主分支 vs 命中否则分支，均不阻塞等待）
    own, leader, tasks = Aircraft(), Aircraft(), FlightTasks()
    target = keep.TargetState(None, own)
    branch_plan = parse_plan("如果A比我高200米，就爬升300米，否则右转20度")
    leader.values[0] = 6300.0
    assert "主分支" in tasks.update(own, leader, target, branch_plan)
    assert target.target[0] == 6300.0 and tasks.wait_since is None
    leader.values[0] = 6000.0
    assert "否则分支" in tasks.update(own, leader, target, branch_plan)
    assert target.target[1] == pytest.approx(10.0) and tasks.wait_since is None

    # 2. 复合条件等待（all 须同时满足）+ until 过程终止
    own, leader, tasks = Aircraft(-2000, 0), Aircraft(), FlightTasks()
    target = keep.TargetState(None, own)
    plan = parse_plan("如果A高度超过6500米且距离小于1500米，就爬升200米")
    assert "等待" in tasks.update(own, leader, target, plan)
    own.now, leader.values[0] = 1, 6600.0  # 距离仍为 2000，不满足
    tasks.update(own, leader, target)
    assert tasks.wait_since == 0
    own.now, own.position[0] = 2, -1000.0  # 两个条件同时满足
    tasks.update(own, leader, target)
    assert tasks.wait_since is None and target.target[0] == 6200.0

    # until 提前中止：持续跟随 A 直到距离 < 1200 米，再右转 20 度
    own, leader, tasks = Aircraft(-2000, 0), Aircraft(), FlightTasks()
    target = keep.TargetState(None, own)
    until_plan = parse_plan("持续跟随A直到距离小于1200米，再右转20度")
    assert "直到" in tasks.update(own, leader, target, until_plan)
    own.now = 50  # 超过 10 秒仍持续跟随（未被误加默认 10 秒）
    tasks.update(own, leader, target)
    assert len(tasks.steps) == 2
    own.now, own.position[0] = 51, -1000.0
    assert "目标" in tasks.update(own, leader, target)
    assert len(tasks.steps) == 1 and target.target[1] == pytest.approx(10.0)

    # 3. 队列增量编辑（append / modify / trim / skip）与不打断飞行的实时状态查询
    own, leader, tasks = Aircraft(-1000, 0), Aircraft(), FlightTasks()
    own.values = [6000.0, 0.0, 240.0]
    leader.values = [6200.0, 0.0, 250.0]
    target = keep.TargetState(None, own)
    tasks.update(own, leader, target, parse_command("爬升300米，再右转20度"))
    assert len(tasks.steps) == 2

    # 查询不打断任务，且返回实时遥测与领机方位
    reply = tasks.update(own, leader, target, parse_command("汇报当前状态"))
    assert "高度 6000 米" in reply and "正前方 1000 米" in reply and "+200 米" in reply and "共 2 步" in reply
    assert len(tasks.steps) == 2 and target.target[0] == 6300.0

    # 追加 -> 修改当前步高度 -> 取消后续 -> 跳过最后一步恢复自主
    assert "追加 1 步" in tasks.update(own, leader, target, parse_command("在后面追加左转30度"))
    assert len(tasks.steps) == 3
    assert "已修改当前步骤" in tasks.update(own, leader, target, parse_command("把当前步的目标高度改成6500米"))
    assert target.target[0] == 6500.0 and len(tasks.steps) == 3
    assert "取消后续 2 步" in tasks.update(own, leader, target, parse_command("取消后续步骤"))
    assert len(tasks.steps) == 1
    assert "恢复自主" in tasks.update(own, leader, target, parse_command("跳过当前步骤"))
    assert not tasks.steps


class Aircraft:
    now = 0
    is_alive = True

    def __init__(self, north=0, east=0):
        self.values = [6000., 350., 240.]
        self.position = np.array([north, east, 0.])

    def get_property_values(self, keys):
        return self.values

    def get_sim_time(self):
        return self.now

    def get_position(self):
        return self.position

    def get_velocity(self):
        return np.array([240., 0., 0.])


def test_wait_freezes_axes_then_fires_only_once():
    own, leader, tasks = Aircraft(), Aircraft(), FlightTasks()
    target = keep.TargetState(None, own)
    plan = parse_plan("如果A高度超过6500米，就飞高一点，再跟随A")
    assert "等待" in tasks.update(own, leader, target, plan)
    own.now, own.values[0], leader.values[0] = 1, 6005, 6500
    tasks.update(own, leader, target)
    np.testing.assert_equal(target.target, [6000, 350, 240])
    assert tasks.wait_since == 0
    own.now, leader.values[0] = 2, 6510
    tasks.update(own, leader, target)
    assert target.target[0] == 6105 and tasks.wait_since is None
    own.now, own.values[0], leader.values[0] = 3, 6105, 6400
    tasks.update(own, leader, target)
    own.now = 4
    assert "持续跟随" in tasks.update(own, leader, target)
    own.now = 1000
    tasks.update(own, leader, target)
    assert len(tasks.steps) == 1
    tasks.update(own, leader, target, [])
    assert not tasks.steps


def test_unavailable_target_preserves_plan_and_wait_timeout():
    own, leader, tasks = Aircraft(), Aircraft(), FlightTasks()
    target = keep.TargetState(None, own)
    plan = parse_plan("如果A爬升，我就跟着爬升")
    assert "等待" in tasks.update(own, leader, target, plan)
    for text in ("先跟随A，再跟随B", "先爬升300米，再等到B速度超过250米每秒就稍微加速"):
        assert "领机 B" in tasks.update(own, leader, target, parse_plan(text))
        assert tasks.steps == plan and tasks.wait_since == 0
    own.now = 91
    assert "等待条件超时" in tasks.update(own, leader, target)
    assert not tasks.steps
    assert "目标" in tasks.update(own, leader, target, parse_plan("如果本机与A距离小于500米，就稍微右转"))
    assert target.target[1] == 355


def test_fixed_target_replacement_and_handover():
    own, tasks = Aircraft(), FlightTasks()
    target = keep.TargetState(None, own)
    tasks.update(own, None, target, parse_plan("爬升300米再左转20度"))
    own.now, own.values[0] = 3, 6100.
    tasks.update(own, None, target)
    np.testing.assert_equal(target.target, [6300, 350, 240])
    np.testing.assert_equal(target.written, [0, 0, 0])
    tasks.update(own, None, target, parse_plan("右转20度"))
    np.testing.assert_equal(target.target, [6100, 10, 240])
    own.now, own.values[1] = 4, 359.
    tasks.update(own, None, target, [])
    np.testing.assert_equal(target.target, own.values)
    np.testing.assert_equal(target.written, [4, 4, 4])
    tasks.update(own, None, target, parse_plan("加速30米每秒再下降20米"))
    own.now += 91
    assert "超时" in tasks.update(own, None, target)
    assert not tasks.steps


def test_consecutive_follow_overtake_and_failure():
    own, leader, tasks = Aircraft(-1000, 10), Aircraft(), FlightTasks()
    target = keep.TargetState(None, own)
    chain = parse_plan("跟随A 10秒再超过A")
    tasks.update(own, leader, target, chain)
    for now, east in [(8, 300), (9, 10), (18, 10)]:
        own.now, own.position[1] = now, east
        tasks.update(own, leader, target)
    assert len(tasks.steps) == 2
    own.now = 19
    tasks.update(own, leader, target)
    assert len(tasks.steps) == 1 and target.target[2] > 240
    own.position[:2] = (350, 450)
    own.now = 30
    tasks.update(own, leader, target)
    assert tasks.steps
    own.now = 33
    assert "完成" in tasks.update(own, leader, target)
    assert "同向" in tasks.update(own, leader, target, parse_plan("超过A"))
    assert "找不到" in tasks.update(own, None, target, chain)
    assert not tasks.steps


@pytest.fixture
def models(tmp_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        def make(name, width, space, interface=None):
            folder = tmp_path / name
            folder.mkdir()
            args = get_config().parse_args("--hidden-size 16 --act-hidden-size 16 --recurrent-hidden-size 16 --memory-encoder igru".split())
            args.keep_interface = interface
            policy = PPOPolicy(args, spaces.Box(-10., 10., (width,)), space)
            policy.save_model_config(folder)
            path = folder / "actor_latest.pt"
            torch.save(policy.actor.state_dict(), path)
            return path, policy.actor

        low, pilot = make("low", 12, LOWLEVEL_ACT_SPACE)
        interface = keep.metadata(parse_config(keep.SCENARIO), pilot)
        high, _ = make("high", 21, spaces.MultiDiscrete([6, 6, 4]), interface)
        yield high, low
    finally:
        torch.set_num_threads(threads)


def test_default_llm_in_simulation(models, tmp_path, monkeypatch):
    high, low = models
    calls = []

    def mock_chat(self, messages, **kwargs):
        calls.append(messages[-1].content)
        return '[{"when":{"subject":"A","field":"altitude_m","op":">","value":6000},"climb_m":"small"}]'

    monkeypatch.setenv("SILICONFLOW_API_KEY", "test-only")
    monkeypatch.setattr(app.SiliconFlowClient, "chat", mock_chat)
    dst = tmp_path / "mock"
    text = "要是A海拔突破6000米了，就稍微抬高一点"
    assert app.main(["--actor-path", str(high), "--lowlevel-actor-path", str(low), "--offline",
                     "--instruction", text, "--duration-sec", "1", "--output-dir", str(dst)]) == 0
    rows = [json.loads(row) for row in (dst / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert calls == [text] and len(rows) == 5
    assert rows[0]["state"][0] + 100 == pytest.approx(rows[-1]["target"][0])
    assert sum(bool(row["event"]) for row in rows) == 1


def test_astra_with_keep(models, tmp_path):
    high, low = models
    assert model_scenario(high) == keep.SCENARIO
    spec = build_visualize_command(VisualizeConfig(
        scenario_name=keep.SCENARIO, model_dir=str(high.parent),
        lowlevel_actor_path=str(low), instruction="跟随 A 10秒"))
    assert isinstance(spec.command, list) and not spec.validation_errors
    assert spec.command[-1] == "跟随 A 10秒"
    args = spec.command[2:] + ["--local", "--offline", "--duration-sec", "1"]
    sim = app.Astra(app.parse_args(args))
    try:
        pilot = sim.controller
        pilot.plan = parse_plan("爬升300米")
        sim.step()
        assert pilot.record["source"] == "manual"
        assert pilot.policy._step_count == 1 and np.linalg.norm(pilot.policy.rnn_states) > 0
        assert pilot.record["target"][0] == pytest.approx(pilot.record["state"][0] + 300)
        pilot.plan = []
        sim.step()
        assert pilot.record["source"] == "keep" and pilot.policy._step_count == 2
        assert pilot.record["actor"] == [5, 5, 3]
        np.testing.assert_allclose(pilot.record["target"], pilot.record["state"])
    finally:
        sim.close()
    output = tmp_path / "offline"
    assert app.main(args + ["--output-dir", str(output)]) == 0
    assert len(load_tracks(output / "flight.txt.acmi")) == 2
    assert len((output / "steps.jsonl").read_text(encoding="utf-8").splitlines()) == 5
    config = high.with_name("model_config.json")
    data = json.loads(config.read_text(encoding="utf-8"))
    data["keep_interface"]["lowlevel_sha256"] = "wrong"
    config.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="指纹"):
        app.Astra(app.parse_args(args))


def test_live_stream(models, tmp_path, monkeypatch):
    high, low = models
    args = app.parse_args(["--actor-path", str(high), "--lowlevel-actor-path", str(low),
                           "--local", "--duration-sec", "1", "--route", "gentle"])
    # 只模拟游戏端，保留真实的 JSBSim、指令线程、显示计时和双机位姿发送。
    slots = [args.leader_plane_id, args.follower_plane_id]
    sent, modes = [], []
    client = SimpleNamespace(
        planes=lambda: slots, use_external_pose=lambda slot: None, confirm_pose=lambda *a: None,
        send_pose=lambda slot, pose: sent.append(slot),
        command=lambda name, **kw: modes.append(kw["flag"]) if name == "SET_CLIENT_UPDATE_MODE" else None,
    )
    commands = iter(["跟随A10秒"])

    def read():
        try:
            return next(commands)
        except StopIteration:
            raise EOFError

    monkeypatch.setattr("builtins.input", read)
    sim = app.Astra(args)
    try:
        run_live(sim, tmp_path, args, client, app.produce)
        assert sim.controller.record["source"] == "manual"
    finally:
        sim.close()
    assert modes == [True, False] and len(sent) >= 4
    assert sent == slots * (len(sent) // 2)
    assert (tmp_path / "display_timing.json").is_file()
