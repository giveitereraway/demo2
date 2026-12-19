"""第四章底层高机动飞控 V2.1 任务、奖励与热启动恢复回归测试。"""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from envs.JSBSim.core.catalog import Catalog as c
from envs.JSBSim.envs.singlecontrol_env import SingleControlEnv
from envs.JSBSim.reward_functions.heading_agile_v2_1_reward import HeadingAgileV2_1Reward
from envs.JSBSim.reward_functions.heading_agile_v2_reward import HeadingAgileV2Reward
from envs.JSBSim.tasks.heading_agile_v2_1_task import (
    CASES_V2_1,
    SCENARIO_V2_1,
    validation_case_v2_1,
)
from envs.JSBSim.tasks.heading_agile_v2_task import TARGET
from runner.jsbsim_runner import JSBSimRunner
from scripts.train.train_jsbsim import get_config, make_eval_env, make_train_env, parse_args


ACTION = np.array([[20, 20, 20, 15]])
REPO_ROOT = Path(__file__).resolve().parents[1]
V2_RUN1_DIR = REPO_ROOT / "scripts/results/SingleControl/1/heading_agile_v2/ppo/heading_agile_v2_spo_igru_singlecontrol/run1"


def arguments(*options):
    return parse_args(
        [
            "--env-name", "SingleControl",
            "--scenario-name", SCENARIO_V2_1,
            "--n-rollout-threads", "1",
            "--n-eval-rollout-threads", "1",
            "--use-eval",
            *options,
        ],
        get_config(),
    )


def test_v2_1_reward_preserves_small_angle_and_incentivizes_high_g_turns():
    # 小角度 (<=18°) 且无侧滑/角速度项时，与 V2 稳态精度严格一致（除平飞过坡度墙微调阈值外）
    for dpsi in (0.0, 5.0, 12.0, 18.0):
        r_v2, _ = HeadingAgileV2Reward.components(dpsi, 30.0, 5.0, 25.0, 230.0)
        r_v21, _ = HeadingAgileV2_1Reward.components(dpsi, 30.0, 5.0, 25.0, 230.0, 0.0, 0.0)
        assert r_v21 == pytest.approx(r_v2, abs=1e-6)

    # 大角度 (>=45°) 时，收敛角速度越快奖励越高，侧滑越大奖励越低
    slow_turn, _ = HeadingAgileV2_1Reward.components(90.0, 60.0, 15.0, 80.0, 220.0, 1.0, 8.0)
    fast_turn, _ = HeadingAgileV2_1Reward.components(90.0, 60.0, 15.0, 80.0, 220.0, 1.0, 17.0)
    slippy_turn, _ = HeadingAgileV2_1Reward.components(90.0, 60.0, 15.0, 80.0, 220.0, 14.0, 17.0)
    assert fast_turn > slow_turn + 0.04
    assert fast_turn > slippy_turn + 0.03

    # 平飞急转严禁 150° 倒扣；俯冲急转 (e_h = -600m) 允许 115° 斜扣但仍惩罚 160° 倒扣
    level_85, _ = HeadingAgileV2_1Reward.components(90.0, 0.0, 0.0, 85.0, 230.0, 0.0, 15.0)
    level_150, _ = HeadingAgileV2_1Reward.components(90.0, 0.0, 0.0, 150.0, 230.0, 0.0, 15.0)
    dive_115, _ = HeadingAgileV2_1Reward.components(90.0, -600.0, 0.0, 115.0, 230.0, 0.0, 15.0)
    dive_165, _ = HeadingAgileV2_1Reward.components(90.0, -600.0, 0.0, 165.0, 230.0, 0.0, 15.0)
    assert level_85 > level_150 + 0.10
    assert dive_115 > dive_165 + 0.10


def test_v2_1_sampling_stream_and_low_alt_drill():
    env = SingleControlEnv(SCENARIO_V2_1)
    env.seed(2026)
    try:
        obs = env.reset()
        assert obs.shape == (1, 12) and env.time_interval == 0.2
        np.testing.assert_array_equal(env.action_space.nvec, [41, 41, 41, 30])

        # 验证采样覆盖 >90° 大角度、低空改出初态以及 K=4 制导流锁存行为
        saw_large_turn = False
        saw_low_alt = False
        saw_stream = False
        sim = env.agents[env.ego_ids[0]]

        for _ in range(80):
            obs = env.reset()
            h_m = sim.get_property_value(c.position_h_sl_m)
            tgt_psi, tgt_h_ft, tgt_u = sim.get_property_values(TARGET)
            assert 3800.0 - 1e-3 <= tgt_h_ft * 0.3048 <= 10000.0 + 1e-3
            assert 175.0 - 1e-3 <= tgt_u <= 315.0 + 1e-3

            if h_m < 3900.0:
                saw_low_alt = True
                assert tgt_h_ft * 0.3048 >= 4200.0 - 1e-3
            if abs(sim.get_property_value(c.delta_heading)) > 90.0:
                saw_large_turn = True
            if env.task.stream is not None:
                saw_stream = True
                locked_target = sim.get_property_values(TARGET)
                for sub in range(3):
                    env.step(ACTION)
                    # K=4 内前 3 个子步不改写锁存目标
                    np.testing.assert_allclose(sim.get_property_values(TARGET), locked_target, atol=1e-6)

        assert saw_large_turn and saw_low_alt and saw_stream
    finally:
        env.close()


def test_v2_1_validation_cases_and_cli():
    cases = [validation_case_v2_1(2026, i) for i in range(576)]
    assert len(set(row[0] for row in cases)) == 48
    assert tuple(row[1] for row in cases[:12]) == CASES_V2_1
    assert arguments().eval_episodes == 576
    assert arguments().heading_stream_eval_episodes == 48
    with pytest.raises(SystemExit):
        arguments("--eval-episodes", "9")


def test_v2_1_warmstart_restore_tag_and_eval(tmp_path):
    if not (V2_RUN1_DIR / "actor_tracking_best.pt").is_file():
        pytest.skip("本机未找到 V2 run1 actor_tracking_best.pt，跳过真实权重热启动检查")

    args = arguments(
        "--eval-episodes", "12",
        "--buffer-size", "4",
        "--data-chunk-length", "2",
        "--ppo-epoch", "1",
        "--num-mini-batch", "1",
        "--num-env-steps", "4",
        "--policy-loss", "spo",
        "--memory-encoder", "igru",
        "--model-dir", str(V2_RUN1_DIR),
        "--restore-tag", "tracking_best",
    )
    envs, evaluation = make_train_env(args), make_eval_env(args)
    try:
        runner = JSBSimRunner(
            dict(all_args=args, envs=envs, eval_envs=evaluation, device="cpu", render_mode="txt", run_dir=tmp_path)
        )
        # 确认热启动加载的权重与 actor_tracking_best.pt 完全一致（而非 actor_latest.pt）
        ref_sd = torch.load(str(V2_RUN1_DIR / "actor_tracking_best.pt"), map_location="cpu", weights_only=True)
        for key, tensor in runner.policy.actor.state_dict().items():
            assert torch.allclose(tensor, ref_sd[key])

        runner.run()
        best = json.loads((tmp_path / "heading_tracking_best.json").read_text(encoding="utf-8"))
        assert best["episodes"] == 12 and best["stream_episodes"] == 1
        assert "v2_eval_break_joint_rate" in best["metrics"]
        assert (tmp_path / "actor_tracking_best.pt").is_file()
        assert (tmp_path / "actor_latest.pt").is_file()
    finally:
        evaluation.close()
        envs.close()
