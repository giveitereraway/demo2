from __future__ import annotations

import json
import sys
from types import SimpleNamespace

from agent_system.commands import (
    Eval1v1Config,
    HumanLoopConfig,
    TacticalDemoConfig,
    TrainConfig,
    VisualizeConfig,
    _path,
    build_eval_1v1_command,
    build_human_loop_command,
    build_tactical_demo_command,
    build_train_command,
    build_visualize_command,
)
from agent_system.executor import run_command
from agent_system.result_analysis import infer_result_dir, load_result_brief
from agent_system.routing import keyword_route, parse_route_json
from agent_system.settings import AgentSettings
from agent_system.settings import DEFAULT_TACTICAL_ACTOR_PATH
from agent_system.settings import REPO_ROOT
from agent_system.tactical_actions import ACTION_BY_ID, action_name_matches
from agent_system.tactical_parser import (
    TACTICAL_SYSTEM_PROMPT,
    keyword_parse_tactical_instruction,
    parse_tactical_instruction,
    parse_tactical_json,
)
from agent_system.tactical_policy import resolve_actor_checkpoint_path
from agent_system.tactical_safety import TacticalSafetyState, apply_tactical_safety
from agent_system.tactical_scheduler import TacticalActionScheduler
from experiments import agent_llm_fusion_experiments as fusion_experiments
from experiments.agent_llm_fusion_experiments import (
    build_instruction_dataset,
    build_safety_cases,
    evaluate_safety_cases,
    parse_manual_schedule,
)


def test_keyword_route_eval() -> None:
    decision = keyword_route("帮我评估两个 actor 的 1v1 胜率")
    assert decision.route == "evaluate_1v1"


def test_parse_route_json_strips_markdown_like_text() -> None:
    decision = parse_route_json('```json\n{"route":"train","confidence":0.9,"reason":"训练","extracted":{}}\n```')
    assert decision.route == "train"
    assert decision.confidence == 0.9


def test_build_train_command_uses_argument_list() -> None:
    spec = build_train_command(
        TrainConfig(
            scenario_name="1v1/NoWeapon/HierarchySelfplay",
            experiment_name="unit_train",
            cuda=False,
            swanlab_mode="disabled",
        )
    )
    assert spec.command[0] == AgentSettings.load().runtime_python
    assert "--scenario-name" in spec.command
    assert "1v1/NoWeapon/HierarchySelfplay" in spec.command
    assert "--clip-param" in spec.command
    assert "--clip-params" not in spec.command
    assert spec.command[spec.command.index("--swanlab-mode") + 1] == "disabled"
    default_command = build_train_command(TrainConfig()).command
    assert default_command[default_command.index("--swanlab-mode") + 1] == "offline"
    assert "--cuda" not in default_command
    assert "--cuda" in build_train_command(TrainConfig(cuda=True)).command


def test_build_eval_command_exposes_cli_contract() -> None:
    spec = build_eval_1v1_command(
        Eval1v1Config(
            actor_a_path="envs/JSBSim/model/actor_latest.pt",
            actor_b_path="envs/JSBSim/model/actor_latest.pt",
            num_episodes=1,
            save_acmi=False,
        )
    )
    assert "--eval-scenario-name" in spec.command
    assert "--actor-a-scenario-name" in spec.command
    assert "--actor-b-scenario-name" in spec.command
    assert "--save-acmi" in spec.command
    assert "false" in spec.command
    assert spec.validation_errors == []


def test_train_analysis_uses_reported_run_directory(tmp_path) -> None:
    run_dir = tmp_path / "run2"
    run_dir.mkdir()
    (run_dir / "training-summary.json").write_text(
        json.dumps({"step": 32, "metrics": {"value_loss": 0.25}}), encoding="utf-8",
    )
    assert infer_result_dir(f"输出目录: {run_dir}", tmp_path) == run_dir
    assert '"value_loss": 0.25' in load_result_brief(run_dir)


def test_path_normalization_accepts_slashes_quotes_and_reports_missing() -> None:
    normalized = _path('"envs\\JSBSim/model\\actor_heading.pt"')
    assert normalized == (REPO_ROOT / "envs" / "JSBSim" / "model" / "actor_heading.pt").resolve()

    spec = build_eval_1v1_command(
        Eval1v1Config(
            actor_a_path="scripts\\results/missing/filesl/actor_latest.pt",
            actor_b_path="envs/JSBSim/model/actor_latest.pt",
            lowlevel_actor_path="envs\\JSBSim/model\\actor_heading.pt",
        )
    )
    assert any("Actor A 文件不存在" in item for item in spec.validation_errors)


def test_build_human_and_visualize_commands() -> None:
    human = build_human_loop_command(HumanLoopConfig(mode="shoot_1v1", cuda=False))
    assert "human_shoot_1v1.py" in human.preview()
    assert "--use-prior" in human.command

    visualize = build_visualize_command(VisualizeConfig(model_dir="scripts/results/demo"))
    assert "render_jsbsim.py" in visualize.preview()
    assert "--model-dir" in visualize.command


def test_tactical_action_catalog_has_12_named_actions() -> None:
    assert len(ACTION_BY_ID) == 12
    assert ACTION_BY_ID[0].code == "PURE_PURSUIT"
    assert ACTION_BY_ID[11].chinese_name == "低悠悠"
    assert action_name_matches(1, "LEAD_PURSUIT")
    assert not action_name_matches(1, "LAG_PURSUIT")


def test_tactical_keyword_parser_maps_chinese_phrases() -> None:
    assert keyword_parse_tactical_instruction("追击敌机").action_id == 0
    assert keyword_parse_tactical_instruction("抢占敌机前方").action_id == 1
    assert keyword_parse_tactical_instruction("减速避免冲过头").action_id == 7
    assert keyword_parse_tactical_instruction("向左防御转弯").action_id == 8
    assert not keyword_parse_tactical_instruction("先提前量追击超过他再爬升占位").valid
    assert not keyword_parse_tactical_instruction("先搜索目标再规划复杂任务").valid


def test_tactical_llm_json_validation() -> None:
    valid = parse_tactical_json(
        '```json\n{"scene":"1v1","agent_id":"A0100","tactical_action_id":1,'
        '"tactical_action_name":"LEAD_PURSUIT","reason":"抢占前方"}\n```'
    )
    assert valid.valid
    assert valid.action_id == 1

    mismatch = parse_tactical_json(
        '{"scene":"1v1","agent_id":"A0100","tactical_action_id":1,'
        '"tactical_action_name":"LAG_PURSUIT","reason":"错误"}'
    )
    assert not mismatch.valid

    out_of_range = parse_tactical_json(
        '{"scene":"1v1","agent_id":"A0100","tactical_action_id":99,'
        '"tactical_action_name":"UNKNOWN","reason":"错误"}'
    )
    assert not out_of_range.valid

    invalid_instruction = parse_tactical_json(
        '{"scene":"1v1","agent_id":"A0100","tactical_action_id":-1,'
        '"tactical_action_name":"INVALID","reason":"与空战战术无关，拒绝执行。"}'
    )
    assert not invalid_instruction.valid
    assert invalid_instruction.action_id is None
    assert invalid_instruction.tactical_action_name == "INVALID"
    assert "拒绝执行" in invalid_instruction.reason


def test_tactical_llm_prompt_describes_invalid_instruction_handling() -> None:
    assert "无效指令" in TACTICAL_SYSTEM_PROMPT
    assert 'tactical_action_id": -1' in TACTICAL_SYSTEM_PROMPT
    assert 'tactical_action_name": "INVALID"' in TACTICAL_SYSTEM_PROMPT
    assert "不要把无关指令或超范围任务强行映射为 3" in TACTICAL_SYSTEM_PROMPT


def test_tactical_llm_parser_disables_thinking_for_json() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.kwargs = {}

        def chat(self, messages, **kwargs):
            self.kwargs = kwargs
            return json.dumps(
                {
                    "scene": "1v1",
                    "agent_id": "A0100",
                    "tactical_action_id": 4,
                    "tactical_action_name": "CLIMB_POSITION",
                    "reason": "用户要求爬升占位。",
                },
                ensure_ascii=False,
            )

    client = FakeClient()
    decision = parse_tactical_instruction("爬升占位", client=client)

    assert decision.valid
    assert decision.source == "llm"
    assert decision.action_id == 4
    assert client.kwargs["enable_thinking"] is False


def test_tactical_llm_invalid_decision_does_not_keyword_fallback() -> None:
    class FakeClient:
        def chat(self, messages, **kwargs):
            return json.dumps(
                {
                    "scene": "1v1",
                    "agent_id": "A0100",
                    "tactical_action_id": -1,
                    "tactical_action_name": "INVALID",
                    "reason": "该输入是复杂任务链，当前版本只支持单个高层战术动作。",
                },
                ensure_ascii=False,
            )

    decision = parse_tactical_instruction("先提前量追击超过他再爬升占位", client=FakeClient())

    assert not decision.valid
    assert decision.action_id is None
    assert decision.tactical_action_name == "INVALID"


def test_tactical_scheduler_uses_actor_fallback_then_manual_hold() -> None:
    scheduler = TacticalActionScheduler(hold_steps=2)
    first = scheduler.select(actor_action_id=6)
    assert first.source == "actor_fallback"
    assert first.action_id == 6

    manual = keyword_parse_tactical_instruction("爬升占位")
    second = scheduler.select(actor_action_id=6, manual_decision=manual)
    third = scheduler.select(actor_action_id=6)
    fourth = scheduler.select(actor_action_id=6)

    assert second.source == "manual"
    assert second.action_id == 4
    assert third.source == "manual"
    assert third.action_id == 4
    assert fourth.source == "actor_fallback"
    assert fourth.action_id == 6


def test_tactical_safety_overrides_risky_actions() -> None:
    low_altitude = TacticalSafetyState(altitude_m=3200.0, altitude_limit_m=2500.0)
    low_result = apply_tactical_safety(5, state=low_altitude, fallback_action_id=0)
    assert low_result.action_id == 4
    assert low_result.overridden

    close_fast = TacticalSafetyState(distance_m=900.0, speed_mps=300.0)
    close_result = apply_tactical_safety(1, state=close_fast, fallback_action_id=0)
    assert close_result.action_id == 7
    assert close_result.overridden

    invalid = apply_tactical_safety(99, fallback_action_id=2)
    assert invalid.action_id == 2
    assert invalid.overridden


def test_build_tactical_demo_command_accepts_run_directory(tmp_path) -> None:
    actor_dir = tmp_path / "run1"
    actor_dir.mkdir()
    checkpoint = actor_dir / "actor_latest.pt"
    checkpoint.touch()
    assert TacticalDemoConfig().actor_path == str(DEFAULT_TACTICAL_ACTOR_PATH)
    spec = build_tactical_demo_command(
        TacticalDemoConfig(
            actor_path=str(actor_dir),
            max_steps=5,
            render_mode="none",
            disable_llm=True,
        )
    )
    assert "agent_tactical_1v1_demo.py" in spec.preview()
    assert "--actor-path" in spec.command
    assert "--enemy-path" in spec.command
    assert "--enemy-action" not in spec.command
    assert "--render-mode" in spec.command
    assert "none" in spec.command
    assert "--status-interval" in spec.command
    assert "--step-sleep" in spec.command
    assert "--disable-llm" in spec.command
    assert spec.validation_errors == []
    assert spec.command.count(str(checkpoint)) == 2

    fixed_enemy = build_tactical_demo_command(TacticalDemoConfig(
        actor_path=str(actor_dir), enemy_action="PURE_PURSUIT", render_mode="none",
    ))
    assert "--enemy-action" in fixed_enemy.command
    assert "PURE_PURSUIT" in fixed_enemy.command
    assert fixed_enemy.validation_errors == []

    missing_enemy = build_tactical_demo_command(
        TacticalDemoConfig(actor_path=str(actor_dir), enemy_path="missing_enemy.pt", render_mode="none")
    )
    assert any("Enemy tactical actor" in item for item in missing_enemy.validation_errors)

    invalid_enemy_action = build_tactical_demo_command(
        TacticalDemoConfig(actor_path=str(actor_dir), enemy_action="NOT_A_TACTIC", render_mode="none")
    )
    assert any("enemy-action" in item for item in invalid_enemy_action.validation_errors)

    missing = build_tactical_demo_command(TacticalDemoConfig(actor_path="missing_actor.pt"))
    assert any("Tactical actor 文件不存在" in item for item in missing.validation_errors)


def test_resolve_actor_checkpoint_accepts_files_directory(tmp_path) -> None:
    actor_dir = tmp_path / "files"
    actor_dir.mkdir()
    assert resolve_actor_checkpoint_path(actor_dir) == actor_dir / "actor_latest.pt"


def test_agent_llm_experiment_manual_schedule_parser() -> None:
    schedule = parse_manual_schedule("30:爬升占位;90:减速避免冲过头;150:向左防御转弯")
    assert schedule == {
        30: "爬升占位",
        90: "减速避免冲过头",
        150: "向左防御转弯",
    }
    assert parse_manual_schedule("") == {}


def test_agent_llm_experiment_dataset_covers_12_actions() -> None:
    cases = build_instruction_dataset()
    expected_ids = {case.expected_action_id for case in cases if case.expected_action_id >= 0}
    invalid_cases = [case for case in cases if case.expected_action_id == -1]
    assert expected_ids == set(ACTION_BY_ID)
    assert len(invalid_cases) == 12

    for action_id in ACTION_BY_ID:
        action_cases = [case for case in cases if case.expected_action_id == action_id]
        assert len(action_cases) == 10
        assert any(any(ch.isascii() and ch.isalpha() for ch in case.instruction) for case in action_cases)


def test_agent_llm_experiment_keyword_dataset_is_unambiguous() -> None:
    rows, summary = fusion_experiments.evaluate_instruction_cases(
        build_instruction_dataset(),
        parser_mode="keyword",
        agent_id="A0100",
    )
    assert summary["base_case_total"] == 132
    assert summary["repeat_count"] == 1
    assert summary["correct_count"] == summary["total"]
    assert [row for row in rows if not row["correct"]] == []


def test_agent_llm_experiment_llm_mode_repeats_each_case(monkeypatch) -> None:
    monkeypatch.setattr(fusion_experiments, "make_llm_client", lambda parser_mode: None)
    rows, summary = fusion_experiments.evaluate_instruction_cases(
        build_instruction_dataset()[:1],
        parser_mode="llm_fallback",
        agent_id="A0100",
    )
    assert len(rows) == 3
    assert summary["base_case_total"] == 1
    assert summary["repeat_count"] == 3
    assert {row["repeat_index"] for row in rows} == {1, 2, 3}


def test_agent_llm_experiment_safety_cases_cover_reasons() -> None:
    cases = build_safety_cases()
    rows, summary = evaluate_safety_cases(cases)
    categories = {row["reason_category"] for row in rows}
    by_case = {row["case_id"]: row for row in rows}

    assert len(cases) == 50
    assert summary["total"] == 50
    assert {"low_altitude", "close_fast", "bad_posture", "invalid_action", "none"}.issubset(categories)
    assert summary["overridden_count"] >= 20
    assert by_case["low_dive_at_margin"]["final_action_id"] == 4
    assert by_case["low_dive_above_margin"]["overridden"] is False
    assert by_case["close_fast_pure_at_distance"]["final_action_id"] == 7
    assert by_case["close_fast_lead_speed_below"]["overridden"] is False
    assert by_case["bad_posture_pure"]["final_action_id"] == 3
    assert by_case["bad_posture_ta_equal"]["overridden"] is False
    assert by_case["invalid_99_fallback_lag"]["final_action_id"] == 2


def test_infer_result_dir_from_json_output() -> None:
    result_dir = infer_result_dir('{"output_dir": "E:/clone/demo1/experiments/results/x"}')
    assert result_dir is not None
    assert result_dir.as_posix().endswith("/experiments/results/x")


def test_run_command_without_shell() -> None:
    from agent_system.commands import CommandSpec

    result = run_command(CommandSpec("unit", [sys.executable, "-c", "print('ok')"]))
    assert result.ok
    assert "ok" in result.output


def test_rag_adapter_uses_runtime_python(monkeypatch, tmp_path) -> None:
    from agent_system import rag_adapter

    rag_root = tmp_path / "fake_rag_root"
    kb_dir = rag_root / "vector_store" / "faiss"
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "index.faiss").write_bytes(b"fake")
    (kb_dir / "documents.jsonl").write_text("{}", encoding="utf-8")
    (kb_dir / "manifest.json").write_text(json.dumps({"dimension": 4096}), encoding="utf-8")
    settings = AgentSettings(siliconflow_api_key="", rag_project_root=rag_root)
    captured: dict[str, object] = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"answer": "ok", "sources": "", "retrieval_json": "{}"}),
            stderr="",
        )

    monkeypatch.setattr(rag_adapter.subprocess, "run", fake_run)
    response = rag_adapter.answer_with_rag("测试问题", settings=settings, knowledge_base_dir=kb_dir)

    assert response.answer == "ok"
    assert captured["command"][0] == settings.runtime_python
    assert captured["command"][1:] == ["-m", "agent_system.rag_worker"]
    assert captured["kwargs"]["shell"] is False
    payload = json.loads(captured["kwargs"]["input"])
    assert payload["knowledge_base_dir"] == str(kb_dir.resolve())
    assert payload["embedding_dimensions"] == 4096
    assert captured["kwargs"]["env"]["AGENTIC_RAG_VECTOR_STORE_DIR"] == str(kb_dir.resolve())
    assert captured["kwargs"]["env"]["SILICONFLOW_EMBEDDING_DIMENSIONS"] == "4096"


def test_rag_knowledge_base_discovery(tmp_path) -> None:
    from agent_system.rag_adapter import discover_knowledge_bases, resolve_knowledge_base_dir, validate_knowledge_base_dir

    rag_root = tmp_path / "rag"
    kb_dir = rag_root / "vector_store" / "faiss"
    kb_dir.mkdir(parents=True)
    (kb_dir / "index.faiss").write_bytes(b"fake")
    (kb_dir / "documents.jsonl").write_text("{}", encoding="utf-8")
    (kb_dir / "manifest.json").write_text(
        json.dumps({"doc_count": 3, "dimension": 4096}, ensure_ascii=False),
        encoding="utf-8",
    )
    settings = AgentSettings(siliconflow_api_key="", rag_project_root=rag_root)

    assert resolve_knowledge_base_dir("vector_store/faiss", settings) == kb_dir.resolve()
    assert validate_knowledge_base_dir(kb_dir) == []
    options = discover_knowledge_bases(settings)
    assert len(options) == 1
    assert options[0].path == kb_dir.resolve()
    assert "3 chunks" in options[0].label


def test_dual_channel_parser_maneuver_roe_and_fail_closed_defaults() -> None:
    # 1. 纯机动：OVERRIDE + KEEP
    m_only = keyword_parse_tactical_instruction("向左防御转弯")
    assert m_only.valid is True
    assert m_only.maneuver_mode == "OVERRIDE"
    assert m_only.action_id == 8
    assert m_only.tactical_action_name == "DEFENSIVE_TURN_LEFT"
    assert m_only.weapon_roe == "KEEP"

    # 2. 纯火控 ROE：KEEP_AUTO + HOLD / AUTO / FIRE_ONCE
    roe_hold = keyword_parse_tactical_instruction("武器静默，先别打导弹")
    assert roe_hold.valid is True
    assert roe_hold.maneuver_mode == "KEEP_AUTO"
    assert roe_hold.action_id is None
    assert roe_hold.tactical_action_name == "KEEP_AUTO"
    assert roe_hold.weapon_roe == "HOLD"

    roe_auto = keyword_parse_tactical_instruction("解除静默，允许自由开火")
    assert roe_auto.valid is True
    assert roe_auto.maneuver_mode == "KEEP_AUTO"
    assert roe_auto.action_id is None
    assert roe_auto.weapon_roe == "AUTO"

    roe_fire = keyword_parse_tactical_instruction("立即发射导弹")
    assert roe_fire.valid is True
    assert roe_fire.maneuver_mode == "KEEP_AUTO"
    assert roe_fire.action_id is None
    assert roe_fire.weapon_roe == "FIRE_ONCE"

    # 3. 复合双通道：OVERRIDE + HOLD / FIRE_ONCE
    combo_hold = keyword_parse_tactical_instruction("脱离并保持武器静默")
    assert combo_hold.valid is True
    assert combo_hold.maneuver_mode == "OVERRIDE"
    assert combo_hold.action_id == 3
    assert combo_hold.weapon_roe == "HOLD"

    combo_fire = keyword_parse_tactical_instruction("提前量追击并立即开火")
    assert combo_fire.valid is True
    assert combo_fire.maneuver_mode == "OVERRIDE"
    assert combo_fire.action_id == 1
    assert combo_fire.weapon_roe == "FIRE_ONCE"

    # 4. Fail-Closed 越界拒识（数值控制、多步链、闲聊、双通道全空 JSON）
    for bad in [
        "油门推到0.85，滚转角30度",
        "先俯冲加速再高悠悠",
        "帮我写一段论文摘要",
    ]:
        dec = keyword_parse_tactical_instruction(bad)
        assert dec.valid is False
        assert dec.maneuver_mode == "KEEP_AUTO"
        assert dec.action_id is None
        assert dec.tactical_action_name == "INVALID"
        assert dec.weapon_roe == "KEEP"

    # LLM JSON 纯火控 + 双通道全空拒识 + 冲突字段拒识
    json_roe = parse_tactical_json(
        '{"scene":"1v1","agent_id":"A0100","maneuver_mode":"KEEP_AUTO",'
        '"tactical_action_id":-1,"tactical_action_name":"KEEP_AUTO","weapon_roe":"HOLD","reason":"留弹"}'
    )
    assert json_roe.valid is True
    assert json_roe.maneuver_mode == "KEEP_AUTO"
    assert json_roe.action_id is None
    assert json_roe.weapon_roe == "HOLD"

    json_empty = parse_tactical_json(
        '{"scene":"1v1","agent_id":"A0100","maneuver_mode":"KEEP_AUTO",'
        '"tactical_action_id":-1,"tactical_action_name":"KEEP_AUTO","weapon_roe":"KEEP","reason":"无意图"}'
    )
    assert json_empty.valid is False
    assert json_empty.tactical_action_name == "INVALID"
    assert json_empty.weapon_roe == "KEEP"

    json_conflict = parse_tactical_json(
        '{"scene":"1v1","agent_id":"A0100","maneuver_mode":"KEEP_AUTO",'
        '"tactical_action_id":4,"tactical_action_name":"CLIMB_POSITION","weapon_roe":"KEEP","reason":"冲突"}'
    )
    assert json_conflict.valid is False


def test_dual_channel_experiment_dataset_100_percent_keyword_accuracy() -> None:
    cases = fusion_experiments.build_dual_channel_instruction_dataset()
    assert len(cases) == 174
    rows, summary = fusion_experiments.evaluate_instruction_cases(
        cases, parser_mode="keyword", agent_id="A0100"
    )
    mismatches = [r for r in rows if not r["correct"]]
    assert mismatches == []
    assert summary["maneuver_accuracy"] == 1.0
    assert summary["weapon_roe_accuracy"] == 1.0
    assert summary["joint_accuracy"] == 1.0
    assert summary["rejection_rate"] == 1.0


def test_avionics_dual_layer_safety_guardrail() -> None:
    import numpy as np
    from agent_system.tactical_safety import AvionicsSafetyState, apply_avionics_safety_guardrail

    # 1. 低空危险区 <= 3200m：强拉起 + 收窄滚转角
    low_res = apply_avionics_safety_guardrail(
        np.array([-0.20, np.pi / 3, 0.15], dtype=np.float32),
        0,
        AvionicsSafetyState(altitude_m=2900.0, vz_mps=-20.0, speed_mps=230.0),
    )
    assert low_res.flight_overridden is True
    assert "LOW_ALT_CRITICAL_PULL_UP" in low_res.flight_reasons
    assert low_res.delta_control[0] >= 0.18 - 1e-6
    assert abs(float(low_res.delta_control[1])) <= np.pi / 4 + 1e-6

    # 2. 低速失速 <= 155 m/s：强制补油 +0.15 且抑制大仰角爬升
    slow_res = apply_avionics_safety_guardrail(
        np.array([0.16, 0.0, -0.10], dtype=np.float32),
        0,
        AvionicsSafetyState(altitude_m=5000.0, speed_mps=145.0),
    )
    assert slow_res.flight_overridden is True
    assert "LOW_SPEED_STALL_RECOVERY" in slow_res.flight_reasons
    assert slow_res.delta_control[2] >= 0.15 - 1e-6
    assert slow_res.delta_control[0] <= 0.05 + 1e-6

    # 3. 火控包线护栏：无武器 / 超射程 / 超离轴角 / 冷却 / 余弹耗尽 / 合法发射
    no_wpn = apply_avionics_safety_guardrail([0.0, 0.0, 0.0], 1, AvionicsSafetyState(has_weapon=False))
    assert no_wpn.shoot_cmd == 0 and no_wpn.weapon_reason == "NO_WEAPON_CONFIG"

    far_shot = apply_avionics_safety_guardrail(
        [0.0, 0.0, 0.0], 1, AvionicsSafetyState(has_weapon=True, remaining_missiles=2, distance_3d_m=18000.0, ao_deg=5.0)
    )
    assert far_shot.shoot_cmd == 0 and far_shot.weapon_reason == "OUT_OF_RANGE"

    off_cone = apply_avionics_safety_guardrail(
        [0.0, 0.0, 0.0], 1, AvionicsSafetyState(has_weapon=True, remaining_missiles=2, distance_3d_m=8000.0, ao_deg=70.0)
    )
    assert off_cone.shoot_cmd == 0 and off_cone.weapon_reason == "OUT_OF_ATTACK_CONE"

    cooldown = apply_avionics_safety_guardrail(
        [0.0, 0.0, 0.0], 1, AvionicsSafetyState(has_weapon=True, remaining_missiles=2, distance_3d_m=8000.0, ao_deg=10.0, shoot_interval_steps=5)
    )
    assert cooldown.shoot_cmd == 0 and cooldown.weapon_reason == "COOLDOWN_ACTIVE"

    legal_shot = apply_avionics_safety_guardrail(
        [0.0, 0.0, 0.0], 1, AvionicsSafetyState(has_weapon=True, remaining_missiles=2, distance_3d_m=8000.0, ao_deg=10.0, shoot_interval_steps=30)
    )
    assert legal_shot.shoot_cmd == 1 and legal_shot.weapon_overridden is False


def test_hierarchical_subgoal_policy_loader_warm_hidden_state_and_scheduler(tmp_path) -> None:
    import numpy as np
    import pytest
    import torch
    from gymnasium import spaces

    pytest.importorskip("jsbsim")
    from algorithms.ppo.ppo_policy import PPOPolicy
    from agent_system.cockpit_loop import CockpitAgentController, apply_custom_initial_states, make_cockpit_env
    from agent_system.tactical_policy import HierarchicalSubgoalPolicy

    # 同时验证新版 [7, 9, 5] + Discrete(2) 与历史 [3, 7, 5] + Discrete(2) 的 SPO-IGRU 带弹权重均可加载
    obs_space = spaces.Box(low=-10.0, high=10.0, shape=(21,))
    args = SimpleNamespace(
        lr=3e-4, gain=0.01, hidden_size="32 32", act_hidden_size="32",
        activation_id=1, use_feature_normalization=False, use_recurrent_policy=True,
        memory_encoder="igru", recurrent_hidden_size=32, recurrent_hidden_layers=1,
        use_prior=True, algorithm_name="ppo",
    )
    loaded = None
    for tag, sub_dims in [("ch4_shoot_igru_375", [3, 7, 5]), ("ch4_shoot_igru_795", [7, 9, 5])]:
        act_space = spaces.Tuple([spaces.MultiDiscrete(sub_dims), spaces.Discrete(2)])
        ppo = PPOPolicy(args, obs_space, act_space, device=torch.device("cpu"))
        ckpt_dir = tmp_path / tag
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / "actor_best.pt"
        torch.save(ppo.actor.state_dict(), ckpt_path)
        ppo.save_model_config(ckpt_dir)

        loaded = HierarchicalSubgoalPolicy.load(ckpt_path, obs_dim=21, is_shoot=True, device_name="cpu")
        assert loaded.policy_mode == "subgoal"
        assert loaded.is_shoot is True
        assert loaded.actor.memory_encoder == "igru"
        assert (
            len(loaded.norm_delta_altitude),
            len(loaded.norm_delta_heading),
            len(loaded.norm_delta_velocity),
        ) == tuple(sub_dims)

    env, is_shoot = make_cockpit_env("1v1/ShootMissile/HierarchySelfplay", seed=7)
    try:
        assert is_shoot is True
        obs = apply_custom_initial_states(env, distance_m=18000.0, ego_id="A0100")
        cockpit = CockpitAgentController(policy=loaded, hold_steps=2, is_shoot=True, device_name="cpu")
        cockpit.reset()

        # 步 0：注入“爬升占位并保持武器静默” -> 机动接管 2 步，ROE=HOLD，且隐状态持续更新（保活）
        h0 = loaded.rnn_states.copy()
        d0 = keyword_parse_tactical_instruction("爬升占位，先别打导弹")
        rec0 = cockpit.step(obs[0], env, "A0100", manual_decision=d0)
        assert rec0.scheduled.source == "manual"
        assert rec0.scheduled.weapon_roe == "HOLD"
        assert rec0.safety.shoot_cmd == 0
        assert not np.allclose(loaded.rnn_states, h0)

        # 步 1：仍在机动接管期内，隐状态继续前推
        h1 = loaded.rnn_states.copy()
        rec1 = cockpit.step(obs[0], env, "A0100")
        assert rec1.scheduled.source == "manual"
        assert rec1.scheduled.remaining_manual_steps == 0
        assert not np.allclose(loaded.rnn_states, h1)

        # 步 2：接管归零无缝回到第四章 HRL 自主态；同时注入单次击发（18km 包线外应被火控护栏拦截）
        d_fire = keyword_parse_tactical_instruction("立即发射导弹")
        rec2 = cockpit.step(obs[0], env, "A0100", manual_decision=d_fire)
        assert rec2.scheduled.source == "actor_fallback"
        assert rec2.scheduled.requested_weapon_roe == "FIRE_ONCE"
        assert rec2.scheduled.weapon_roe == "HOLD"  # 单次击发后自动回落常驻 HOLD
        assert rec2.safety.weapon_overridden is True
        assert rec2.safety.weapon_reason == "OUT_OF_RANGE"
        assert rec2.safety.shoot_cmd == 0
        assert rec2.env_action.shape == (5,)
    finally:
        env.close()


def test_closed_loop_safety_rescue_and_low_intervention_coop_budget() -> None:
    import pytest

    pytest.importorskip("jsbsim")

    # 1. 实验 3：低空 2900m 注入“俯冲加速” -> 护栏关闭坠毁，护栏开启成功拉起不坠毁
    off_dive, _ = fusion_experiments.run_single_safety_closed_loop_scenario("low_alt_dive", guard_enabled=False)
    on_dive, _ = fusion_experiments.run_single_safety_closed_loop_scenario("low_alt_dive", guard_enabled=True)
    assert off_dive["crashed"] is True
    assert on_dive["crashed"] is False
    assert on_dive["end_altitude_m"] > off_dive["end_altitude_m"]
    assert on_dive["flight_interceptions"] > 0

    # 2. 实验 3：带弹 18km 超射程盲射 -> 护栏关闭浪费真实导弹，护栏开启 100% 拦截零损耗
    off_fire, _ = fusion_experiments.run_single_safety_closed_loop_scenario("bvr_blind_fire_range", guard_enabled=False)
    on_fire, _ = fusion_experiments.run_single_safety_closed_loop_scenario("bvr_blind_fire_range", guard_enabled=True)
    assert off_fire["missiles_wasted"] >= 1
    assert on_fire["missiles_wasted"] == 0
    assert on_fire["weapon_interceptions"] > 0

    # 3. 实验 4：WVR (3~6km) 与 BVR (18~22km) 事件触发协同严格满足人工接管占比 <= 15%
    wvr_row = fusion_experiments.run_coop_gain_episode(
        scenario_mode="wvr_disadvantaged",
        coop_enabled=True,
        seed=1,
        max_steps=80,
        actor_path="",
        enemy_path="",
        lowlevel_actor_path=None,
        device_name="cpu",
        parser_mode="keyword",
    )
    assert 3000.0 <= wvr_row["initial_distance_m"] <= 6000.0
    assert wvr_row["manual_step_ratio"] <= 0.15 + 1e-6

    bvr_row = fusion_experiments.run_coop_gain_episode(
        scenario_mode="bvr_roe_discipline",
        coop_enabled=True,
        seed=1,
        max_steps=80,
        actor_path="",
        enemy_path="",
        lowlevel_actor_path=None,
        device_name="cpu",
        parser_mode="keyword",
    )
    assert 18000.0 <= bvr_row["initial_distance_m"] <= 22000.0
    assert bvr_row["manual_step_ratio"] <= 0.15 + 1e-6
    assert bvr_row["instruction_count"] >= 1
