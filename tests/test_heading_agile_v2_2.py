"""第四章底层高机动飞控 V2.2 任务、斜扣急转奖励、防触地坡度护栏与 V2.1 热启动回归测试。"""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from envs.JSBSim.core.catalog import Catalog as c
from envs.JSBSim.envs.singlecontrol_env import SingleControlEnv
from envs.JSBSim.reward_functions.heading_agile_v2_2_reward import HeadingAgileV2_2Reward
from envs.JSBSim.reward_functions.heading_agile_v2_reward import HeadingAgileV2Reward
from envs.JSBSim.tasks.heading_agile_v2_2_task import CASES_V2_2, SCENARIO_V2_2
from envs.JSBSim.tasks.heading_agile_v2_task import TARGET
from runner.jsbsim_runner import JSBSimRunner
from scripts.train.train_jsbsim import get_config, make_eval_env, make_train_env, parse_args


ACTION = np.array([[20, 20, 20, 15]])
REPO_ROOT = Path(__file__).resolve().parents[1]
V2_1_RUN1_DIR = REPO_ROOT / "scripts/results/SingleControl/1/heading_agile_v2_1/ppo/heading_agile_v2_1_spo_igru/run1"
V2_RUN1_DIR = REPO_ROOT / "scripts/results/SingleControl/1/heading_agile_v2/ppo/heading_agile_v2_spo_igru_singlecontrol/run1"
WARMSTART_DIR = V2_1_RUN1_DIR if (V2_1_RUN1_DIR / "actor_tracking_best.pt").is_file() else V2_RUN1_DIR


def arguments(*options):
    return parse_args(
        [
            "--env-name", "SingleControl",
            "--scenario-name", SCENARIO_V2_2,
            "--n-rollout-threads", "1",
            "--n-eval-rollout-threads", "1",
            "--use-eval",
            *options,
        ],
        get_config(),
    )


def test_v2_2_reward_preserves_gun_cone_aim_and_unlocks_oblique_slice_with_low_deck_guard():
    # 火炮杀伤锥内 (|e_ψ| <= 15°) 保持 V2 原版三轴联合稳态瞄准奖励不变
    for dpsi in (0.0, 4.0, 10.0, 15.0):
        r_v2, _ = HeadingAgileV2Reward.components(dpsi, 30.0, 5.0, 25.0, 230.0)
        r_v22, _ = HeadingAgileV2_2Reward.components(dpsi, 30.0, 5.0, 25.0, 230.0, 6000.0, 0.0)
        assert r_v22 == pytest.approx(r_v2, abs=1e-6)

    # 大角度 (>=40°) 完全解绑 min(H, A, V) 木桶项并显著激励高角速度收敛 (18~22 °/s > 8 °/s)
    slow_turn, items_slow = HeadingAgileV2_2Reward.components(90.0, -300.0, -40.0, 108.0, 200.0, 5500.0, 8.0)
    fast_turn, items_fast = HeadingAgileV2_2Reward.components(90.0, -300.0, -40.0, 108.0, 200.0, 5500.0, 20.0)
    assert fast_turn > slow_turn + 0.10
    assert items_fast[3] > items_slow[3] + 0.10

    # 中高空 (5500m) 允许平飞急转坡度至 118°、俯冲斜扣至 145°，但严禁 170° 完全倒扣
    high_level_112, items_hl112 = HeadingAgileV2_2Reward.components(90.0, 0.0, 0.0, 112.0, 210.0, 5500.0, 18.0)
    high_level_165, _ = HeadingAgileV2_2Reward.components(90.0, 0.0, 0.0, 165.0, 210.0, 5500.0, 18.0)
    high_dive_138, items_hd138 = HeadingAgileV2_2Reward.components(90.0, -500.0, 0.0, 138.0, 210.0, 5500.0, 20.0)
    high_dive_172, _ = HeadingAgileV2_2Reward.components(90.0, -500.0, 0.0, 172.0, 210.0, 5500.0, 20.0)
    assert items_hl112[4] == pytest.approx(0.0, abs=1e-6)
    assert items_hd138[4] == pytest.approx(0.0, abs=1e-6)
    assert high_level_112 > high_level_165 + 0.12
    assert high_dive_138 > high_dive_172 + 0.12

    # 近地 (<3000m) 防触地护栏自动收紧过坡度阈值至 92°，惩罚近地 125° 斜扣下劈
    low_deck_88, _ = HeadingAgileV2_2Reward.components(90.0, 0.0, 0.0, 88.0, 210.0, 2950.0, 16.0)
    low_deck_125, _ = HeadingAgileV2_2Reward.components(90.0, 0.0, 0.0, 125.0, 210.0, 2950.0, 16.0)
    assert low_deck_88 > low_deck_125 + 0.12

    # 速度惩罚阈值下移至 150 m/s，160 m/s 交汇满收油门切半径不触发失速惩罚
    _, items_u160 = HeadingAgileV2_2Reward.components(90.0, 0.0, 0.0, 95.0, 160.0, 5000.0, 18.0)
    _, items_u130 = HeadingAgileV2_2Reward.components(90.0, 0.0, 0.0, 95.0, 130.0, 5000.0, 18.0)
    assert items_u160[5] == 0.0
    assert items_u130[5] > 0.20


def test_v2_2_envelope_bounds_and_oblique_merge_stream():
    env = SingleControlEnv(SCENARIO_V2_2)
    env.seed(2026)
    try:
        obs = env.reset()
        assert obs.shape == (1, 12) and env.time_interval == 0.2
        np.testing.assert_array_equal(env.action_space.nvec, [41, 41, 41, 30])

        saw_low_alt_drill = False
        saw_sub_3800_normal = False
        saw_stream = False
        sim = env.agents[env.ego_ids[0]]

        for _ in range(100):
            env.reset()
            h_m = sim.get_property_value(c.position_h_sl_m)
            _, tgt_h_ft, tgt_u = sim.get_property_values(TARGET)
            tgt_h_m = tgt_h_ft * 0.3048
            assert 3000.0 - 1e-3 <= tgt_h_m <= 10000.0 + 1e-3
            assert 160.0 - 1e-3 <= tgt_u <= 315.0 + 1e-3

            if h_m < 3160.0:
                saw_low_alt_drill = True
                assert tgt_h_m >= 3300.0 - 1e-3
            elif h_m < 3800.0:
                saw_sub_3800_normal = True

            if env.task.stream is not None:
                saw_stream = True
                np.testing.assert_array_equal(env.task.stream.spd_grid, [-80.0, -30.0, 0.0, 25.0, 60.0])
                locked_target = sim.get_property_values(TARGET)
                for _ in range(3):
                    env.step(ACTION)
                    np.testing.assert_allclose(sim.get_property_values(TARGET), locked_target, atol=1e-6)

        assert saw_low_alt_drill and saw_sub_3800_normal and saw_stream
    finally:
        env.close()


def test_v2_2_cli_and_warmstart_from_v2_1(tmp_path):
    assert len(CASES_V2_2) == 12
    assert arguments().eval_episodes == 576
    assert arguments().heading_stream_eval_episodes == 48

    if not (WARMSTART_DIR / "actor_tracking_best.pt").is_file():
        pytest.skip("本机未找到 V2.1/V2 actor_tracking_best.pt，跳过真实权重热启动检查")

    args = arguments(
        "--eval-episodes", "12",
        "--buffer-size", "4",
        "--data-chunk-length", "2",
        "--ppo-epoch", "1",
        "--num-mini-batch", "1",
        "--num-env-steps", "4",
        "--policy-loss", "spo",
        "--memory-encoder", "igru",
        "--model-dir", str(WARMSTART_DIR),
        "--restore-tag", "tracking_best",
    )
    envs, evaluation = make_train_env(args), make_eval_env(args)
    try:
        runner = JSBSimRunner(
            dict(all_args=args, envs=envs, eval_envs=evaluation, device="cpu", render_mode="txt", run_dir=tmp_path)
        )
        ref_sd = torch.load(str(WARMSTART_DIR / "actor_tracking_best.pt"), map_location="cpu", weights_only=True)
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
