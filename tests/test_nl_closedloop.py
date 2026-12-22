"""统一 JSBSim 自然语言闭环引擎、Live 进程桥接与第五章实验二评测回归测试。"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import socket
import subprocess
import sys

from gymnasium import spaces
import numpy as np
from PIL import Image
import pytest
import torch

from agent_system.nl_sim_engine import NLJSBSimSession, NLSimConfig
from algorithms.ppo.ppo_policy import PPOPolicy
from config import get_config
from dogfight2.replay_acmi_dogfight import load_tracks
from envs.JSBSim.tasks import keep_targets as keep
from envs.JSBSim.tasks.singlecombat_task import LOWLEVEL_ACT_SPACE
from envs.JSBSim.utils.utils import parse_config
from experiments import chapter5_closedloop_eval as eval2


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def synthetic_models(tmp_path):
    """在临时目录构造轻量化低层、KEEP 高层与端到端直接飞控权重，不依赖仓库外部大权重。"""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        def _save_policy(name: str, obs_dim: int, act_space, interface=None):
            folder = tmp_path / name
            folder.mkdir()
            args = get_config().parse_args(
                "--hidden-size 16 --act-hidden-size 16 --recurrent-hidden-size 16 --memory-encoder igru".split()
            )
            args.keep_interface = interface
            policy = PPOPolicy(args, spaces.Box(-10.0, 10.0, (obs_dim,)), act_space)
            policy.save_model_config(folder)
            path = folder / "actor_latest.pt"
            torch.save(policy.actor.state_dict(), path)
            return path, policy.actor

        low_path, low_actor = _save_policy("low", 12, LOWLEVEL_ACT_SPACE)
        interface = keep.metadata(parse_config(keep.SCENARIO), low_actor)
        keep_path, _ = _save_policy("keep", 21, spaces.MultiDiscrete([6, 6, 4]), interface)
        direct_path, _ = _save_policy("direct", 15, spaces.MultiDiscrete([41, 41, 41, 30]))
        yield {"low": low_path, "keep": keep_path, "direct": direct_path}
    finally:
        torch.set_num_threads(threads)


def test_keep_pid_session_intervention_query_reject_and_handover(synthetic_models):
    cfg = NLSimConfig(
        actor_path=synthetic_models["keep"],
        lowlevel_actor_path=synthetic_models["low"],
        opponent_mode="pid_gentle",
        duration_sec=10.0,
        use_llm=False,
        warm_hidden_state=True,
        enable_guardrail=True,
    )
    session = NLJSBSimSession(cfg)
    try:
        s0 = session.step()
        assert s0["mode"] == "autonomous" and s0["policy_mode"] == "keep"
        assert s0["hidden_norm"] > 0.0

        # 下达中文干预指令进入人工模式，且 RL 隐状态继续推进保活
        session.apply_instruction("爬升300米保持5秒")
        s1 = session.step()
        assert s1["mode"] == "manual" and len(s1["queue"]) == 1 and s1["hidden_norm"] > 0.0

        # 非法指令被拦截且绝不破坏现役任务队列
        with pytest.raises(ValueError):
            session.apply_instruction("把高度降到2000米")
        s2 = session.step()
        assert s2["mode"] == "manual" and len(s2["queue"]) == 1

        # 实时状态查询返回播报且不打断当前任务
        session.apply_instruction("汇报当前状态")
        s3 = session.step()
        assert "本机：高度" in s3["event"] and s3["mode"] == "manual" and len(s3["queue"]) == 1

        # 主动恢复自主无缝交还 RL
        session.resume_autonomous()
        s4 = session.step()
        assert s4["mode"] == "autonomous" and not s4["queue"]
    finally:
        session.close()


def test_direct_model_and_ablation_warm_hidden_state(synthetic_models):
    # 1. 端到端直接飞控 + 规则基线对手 + 人工接管切换至第三章底层飞控
    cfg_warm = NLSimConfig(
        actor_path=synthetic_models["direct"],
        lowlevel_actor_path=synthetic_models["low"],
        opponent_mode="baseline",
        duration_sec=10.0,
        use_llm=False,
        warm_hidden_state=True,
        enable_guardrail=True,
    )
    sess = NLJSBSimSession(cfg_warm)
    try:
        s0 = sess.step()
        assert s0["mode"] == "autonomous" and s0["policy_mode"] == "direct"
        sess.apply_instruction("左转20度")
        s1 = sess.step()
        assert s1["mode"] == "manual" and s1["hidden_norm"] > 0.0
        sess.resume_autonomous()
        s2 = sess.step()
        assert s2["mode"] == "autonomous"
    finally:
        sess.close()

    # 2. 关闭隐状态保活（消融 A）：人工期不推进隐状态，交还自主前重置记忆
    cfg_cold = NLSimConfig(
        actor_path=synthetic_models["keep"],
        lowlevel_actor_path=synthetic_models["low"],
        opponent_mode="rl",
        opponent_model_path=synthetic_models["direct"],
        duration_sec=10.0,
        use_llm=False,
        warm_hidden_state=False,
        enable_guardrail=False,
    )
    sess_cold = NLJSBSimSession(cfg_cold)
    try:
        sess_cold.step()
        sess_cold.apply_instruction("爬升200米")
        s_manual = sess_cold.step()
        h_before = s_manual["hidden_norm"]
        s_manual_2 = sess_cold.step()
        # 人工期不更新隐状态，范数保持冻结不变
        assert s_manual_2["hidden_norm"] == pytest.approx(h_before)
        sess_cold.resume_autonomous()
        s_handover = sess_cold.step()
        assert s_handover["mode"] == "autonomous"
    finally:
        sess_cold.close()


def test_nl_live_subprocess_and_console_bridge(synthetic_models, tmp_path):
    """端到端验证 dogfight2.nl_live 子进程：stdin/stdout 帧同步 + 本地 TCP 控制台中文指令与暂停 + ACMI 落盘。"""
    output_root = tmp_path / "nl_live_out"
    proc = subprocess.Popen(
        [
            sys.executable, "-B", "-X", "utf8", "-u", "-m", "dogfight2.nl_live",
            str(synthetic_models["keep"]),
            "--lowlevel-actor-path", str(synthetic_models["low"]),
            "--opponent-mode", "pid_level",
            "--local",
            "--no-console",
            "--duration-sec", "10",
            "--output-root", str(output_root),
        ],
        cwd=REPO_ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdin is not None and proc.stdout is not None

    def _read_frame():
        while True:
            line = proc.stdout.readline()
            assert line, f"nl_live 意外提前退出，stderr={proc.stderr.read() if proc.stderr else ''}"
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(msg, dict) and msg.get("type") in ("frame", "error"):
                return msg

    try:
        first = _read_frame()
        assert first["type"] == "frame" and first["mode"] == "autonomous"
        port = int(first["console_port"])

        # 模拟伴随 Tkinter 控制窗通过本地回环 TCP 发送中文指令与暂停控制
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
            sock_file = sock.makefile("r", encoding="utf-8")
            hello = json.loads(sock_file.readline())
            assert hello["type"] == "hello" and hello["policy_mode"] == "keep"

            # 1. 发送中文干预指令并等待 ack
            sock.sendall((json.dumps({"action": "instruction", "text": "爬升300米"}, ensure_ascii=False) + "\n").encode("utf-8"))
            got_ack = False
            for _ in range(10):
                msg = json.loads(sock_file.readline())
                if msg.get("type") == "ack":
                    assert msg["ok"] is True
                    got_ack = True
                    break
            assert got_ack

            # 推进 1 步，确认进入 manual 模式
            proc.stdin.write("{}\n")
            proc.stdin.flush()
            f1 = _read_frame()
            assert f1["mode"] == "manual" and len(f1["queue"]) == 1

            # 2. 发送暂停，验证仿真时间冻结不超时
            proc.stdin.write(json.dumps({"paused": True}) + "\n")
            proc.stdin.flush()
            f_pause = _read_frame()
            assert f_pause["paused"] is True and f_pause["time"] == f1["time"]

            # 3. 恢复运行并一键恢复自主
            proc.stdin.write(json.dumps({"paused": False, "resume_auto": True}) + "\n")
            proc.stdin.flush()
            f_auto = _read_frame()
            assert f_auto["paused"] is False and f_auto["mode"] == "autonomous"

        # 关闭 stdin 触发优雅收尾落盘
        proc.stdin.close()
        final_frame = _read_frame()
        assert final_frame["end_reason"] == "stopped"
        assert proc.wait(timeout=10) == 0

        rec_path = Path(final_frame["recording"])
        assert rec_path.is_file()
        assert len(load_tracks(rec_path)) == 2
        assert (rec_path.parent / "telemetry.csv").is_file()
        assert (rec_path.parent / "steps.jsonl").is_file()
        summary = json.loads((rec_path.parent / "session.json").read_text(encoding="utf-8"))
        assert summary["policy_mode"] == "keep" and summary["end_reason"] == "stopped"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_chapter5_closedloop_eval_short_run(synthetic_models, tmp_path):
    """验证第五章实验二离线评测核心函数可完整运行并生成 ACMI/汇总/报告。"""
    sc = eval2.ClosedLoopScenario(
        scenario_id="T1_short",
        title="测试闭环剧本",
        short_title="T1 测试",
        opponent_mode="pid_level",
        initial_mode="follow",
        duration_sec=3.0,
        instructions=(
            eval2.ScheduledInstruction(0.4, "爬升300米", label="爬升"),
            eval2.ScheduledInstruction(0.8, "把高度降到2000米", expect_reject=True, label="越界"),
            eval2.ScheduledInstruction(1.0, "汇报当前状态", is_query=True, label="查询"),
            eval2.ScheduledInstruction(1.6, "恢复自主", is_handover=True, label="交还"),
        ),
    )
    results = {}
    for var in eval2.VARIANTS:
        res = eval2.run_single_episode(
            sc,
            var,
            actor_path=synthetic_models["keep"],
            lowlevel_actor_path=synthetic_models["low"],
            opponent_model_path=None,
            use_llm=False,
            seed=1,
            run_dir=tmp_path / "runs" / sc.scenario_id / var.key,
        )
        results[(sc.scenario_id, var.key)] = res
        m = res["metrics"]
        assert m["valid_accepted"] == 3 and m["invalid_rejected"] == 1
        assert m["invalid_zero_disruption"] == 1 and m["query_zero_disruption"] == 1
        assert m["steps_total"] >= 1 and len(res["step_evaluations"]) == m["steps_total"]
        st0 = res["step_evaluations"][0]
        assert st0["status"] in ("自动完成达标", "主轴达标-人为切换", "护栏安全限幅", "未收敛")
        assert (tmp_path / "runs" / sc.scenario_id / var.key / "flight.txt.acmi").is_file()

    eval2.write_markdown_summary(
        tmp_path, [sc], results, actor_path=synthetic_models["keep"], use_llm=False
    )
    md = (tmp_path / "summary_table.md").read_text(encoding="utf-8")
    assert "T1 测试" in md and "完整协同方案" in md and "人工干预逐步骤达标评估表" in md


def test_workbench_py38_syntax_and_chinese_atlas():
    """确保 DogFight 2 前端模块严格保持 Python 3.8 语法兼容且中文首页图集支持 5 张模式卡片。"""
    for rel in ("dogfight2/replay_workbench.py", "dogfight2/workbench_home.py", "dogfight2/live_flight_client.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel, feature_version=(3, 8))

    atlas = Image.open(REPO_ROOT / "dogfight2/assets/home_text_zh.png")
    assert atlas.size == (512, 456)


def test_chapter5_closedloop_replot_3d_and_pdf(tmp_path):
    """验证 --replot 可仅凭已落盘遥测离线生成 3D fig1 及全部 3 张图的 PNG + 矢量 PDF。"""
    scenarios = eval2.build_scenarios()
    header = (
        "time_sec,mode,source,guardrail,own_alt_m,own_hdg_deg,own_spd_mps,"
        "own_roll_deg,own_pitch_deg,own_nz_g,own_east_m,own_north_m,"
        "tgt_alt_m,tgt_hdg_deg,tgt_spd_mps,opp_alt_m,opp_hdg_deg,opp_spd_mps,"
        "opp_east_m,opp_north_m,distance_m,ao_deg,ta_deg,hidden_norm,queue_len\n"
    )
    sample_rows = (
        "0.00,autonomous,autonomous,0,6096.0,0.0,244.0,0.0,0.0,1.0,0.0,0.0,6096.0,0.0,244.0,6096.0,0.0,252.0,-50.0,1000.0,1001.0,0.0,0.0,1.0,0\n"
        "4.00,manual,manual,0,6300.0,5.0,240.0,5.0,3.0,1.2,100.0,1000.0,6500.0,0.0,240.0,6096.0,0.0,252.0,-50.0,2000.0,1010.0,5.0,5.0,1.2,1\n"
        "10.00,autonomous,autonomous,1,6500.0,0.0,242.0,0.0,0.0,1.0,150.0,2500.0,6500.0,0.0,242.0,6150.0,5.0,252.0,0.0,3500.0,1060.0,3.0,4.0,1.3,0\n"
    )
    for sc in scenarios:
        for var in eval2.VARIANTS:
            run_dir = tmp_path / "runs" / sc.scenario_id / var.key
            run_dir.mkdir(parents=True)
            (run_dir / "telemetry.csv").write_text(header + sample_rows, encoding="utf-8")
            payload = {
                "scenario_id": sc.scenario_id,
                "variant": var.key,
                "metrics": {"handover_peak_dnz_g": 1.5, "handover_peak_roll_rate_dps": 30.0},
                "step_evaluations": [
                    {"step_index": 1, "start_sec": 4.0, "end_sec": 8.0, "status": "自动完成达标", "steady_summary": "高6500m(±2.0m)"}
                ],
                "injections": [
                    {"time_sec": 4.0, "label": "压测", "expect_reject": False},
                    {"time_sec": 6.0, "label": "拦截", "expect_reject": True},
                ],
            }
            (run_dir / "session.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    assert eval2.main(["--replot", "--output-dir", str(tmp_path)]) == 0
    fig_dir = tmp_path / "figures"
    for stem in ("fig1_closedloop_trajectories", "fig2_tracking_and_handover", "fig3_closedloop_ablation"):
        assert (fig_dir / f"{stem}.png").stat().st_size > 1024
        assert (fig_dir / f"{stem}.pdf").stat().st_size > 1024


def test_chapter5_showcase_replot_and_summary(tmp_path):
    """验证 --showcase --replot 可独立输出单幅 3D fig1 与无毛刺三轴 fig2（PNG + 矢量 PDF）。"""
    sc = eval2.build_showcase_scenario()
    header = (
        "time_sec,mode,source,guardrail,own_alt_m,own_hdg_deg,own_spd_mps,"
        "own_roll_deg,own_pitch_deg,own_nz_g,own_east_m,own_north_m,"
        "tgt_alt_m,tgt_hdg_deg,tgt_spd_mps,opp_alt_m,opp_hdg_deg,opp_spd_mps,"
        "opp_east_m,opp_north_m,distance_m,ao_deg,ta_deg,hidden_norm,queue_len\n"
    )
    sample_rows = (
        "0.00,autonomous,autonomous,0,6096.0,0.0,244.0,0.0,0.0,1.0,0.0,0.0,6096.0,0.0,244.0,6096.0,0.0,252.0,-50.0,1000.0,1001.0,0.0,0.0,1.0,0\n"
        "8.00,manual,manual,0,6500.0,35.0,235.0,10.0,4.0,1.3,500.0,2000.0,6800.0,40.0,235.0,6096.0,0.0,252.0,-50.0,3000.0,1150.0,10.0,5.0,1.2,1\n"
        "28.00,autonomous,autonomous,0,6800.0,40.0,232.0,0.0,0.0,1.0,2200.0,6500.0,6800.0,40.0,232.0,6096.0,0.0,252.0,-50.0,7500.0,2460.0,15.0,10.0,1.3,0\n"
        "46.00,manual,manual,0,6350.0,5.0,250.0,-8.0,-3.0,1.1,2600.0,11000.0,6200.0,0.0,255.0,6096.0,0.0,252.0,-50.0,12000.0,2830.0,12.0,8.0,1.4,1\n"
        "66.00,autonomous,autonomous,0,6200.0,0.0,254.0,0.0,0.0,1.0,2600.0,16000.0,6200.0,0.0,254.0,6096.0,0.0,252.0,-50.0,17000.0,2830.0,10.0,6.0,1.4,0\n"
    )
    run_dir = tmp_path / "runs" / sc.scenario_id / "full"
    run_dir.mkdir(parents=True)
    (run_dir / "telemetry.csv").write_text(header + sample_rows, encoding="utf-8")
    payload = {
        "scenario_id": sc.scenario_id,
        "variant": "full",
        "metrics": {
            "survived": True, "valid_accepted": 3, "valid_total": 3,
            "invalid_zero_disruption": 0, "invalid_total": 0,
            "steps_auto_completed": 1, "steps_effective_pass": 2, "steps_total": 2,
            "handover_peak_dnz_g": 1.6,
        },
        "step_evaluations": [
            {
                "step_index": 1, "description": "转向40° 8秒",
                "start_sec": 6.0, "end_sec": 18.0, "arrival_sec": 4.0,
                "target_summary": "航向40.0° 保持8s", "steady_summary": "向40.0°(±0.5°)",
                "guardrail_steps": 0, "status": "自动完成达标",
            },
            {
                "step_index": 2, "description": "高度6800米、转向-40° 20秒",
                "start_sec": 28.0, "end_sec": 48.0, "arrival_sec": 7.0,
                "target_summary": "高度6800m 航向320.0° 保持20s", "steady_summary": "高6800m(±4.0m) 向320.0°(±0.8°)",
                "guardrail_steps": 0, "status": "主轴达标-人为切换",
            },
        ],
        "injections": [
            {"time_sec": 6.0, "label": "干预1: 右转平飞保持", "instruction": "向右转四十度稳住八秒", "accepted": True, "parse_ms": 500.0, "error": "", "expect_reject": False},
            {"time_sec": 28.0, "label": "干预2: 爬升左转保持", "instruction": "把海拔拉到六千八百米，同时向左转四十度，到达后保持二十秒", "accepted": True, "parse_ms": 520.0, "error": "", "expect_reject": False},
            {"time_sec": 48.0, "label": "主动恢复自主", "instruction": "恢复自主", "accepted": True, "parse_ms": 0.1, "error": "", "expect_reject": False},
        ],
        "handover_times": [18.0, 48.0],
    }
    (run_dir / "session.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    eval2.write_showcase_markdown_summary(tmp_path, sc, payload, actor_path=Path("actor_best.pt"), use_llm=True)
    assert "人工干预逐步骤达标评估" in (tmp_path / "summary_table.md").read_text(encoding="utf-8")

    assert eval2.main(["--showcase", "--replot", "--output-dir", str(tmp_path)]) == 0
    fig_dir = tmp_path / "figures"
    for stem in ("fig1_closedloop_trajectories", "fig1_2", "fig2_tracking_and_handover"):
        assert (fig_dir / f"{stem}.png").stat().st_size > 1024
        assert (fig_dir / f"{stem}.pdf").stat().st_size > 1024
