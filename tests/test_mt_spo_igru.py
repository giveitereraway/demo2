"""第四章 MT-SPO-IGRU (K=4) 双时间尺度分层任务、训练闭环与 1v1 异频评估一致性测试。"""
import importlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from algorithms.ppo.ppo_policy import PPOPolicy
from algorithms.ppo.ppo_trainer import get_num_action_heads
from envs.JSBSim.core.catalog import Catalog as c
from envs.JSBSim.envs.singlecombat_env import SingleCombatEnv, SingleCombatRadarDegradationEnv
from envs.JSBSim.tasks import mt_guidance_targets
from envs.JSBSim.tasks.singlecombat_task import load_lowlevel_policy
from runner.selfplay_jsbsim_runner import SelfplayJSBSimRunner
from scripts.train.train_jsbsim import get_config, make_eval_env, make_train_env, parse_args


REPO_ROOT = Path(__file__).resolve().parents[1]
V2_LOWLEVEL = (
    REPO_ROOT
    / "scripts/results/SingleControl/1/heading_agile_v2/ppo/heading_agile_v2_spo_igru_singlecontrol/run1/actor_tracking_best.pt"
)
FALLBACK_LOWLEVEL = REPO_ROOT / "envs/JSBSim/model/actor_heading.pt"
LOWLEVEL_PATH = V2_LOWLEVEL if V2_LOWLEVEL.is_file() else FALLBACK_LOWLEVEL
eval_1v1 = importlib.import_module("experiments.1v1")


def test_mt_unarmed_macro_step_bounds_and_radar_clock():
    env = SingleCombatRadarDegradationEnv(
        mt_guidance_targets.MT_UNARMED_SCENARIO,
        radar_level=2,
        lowlevel_actor_path=str(LOWLEVEL_PATH),
    )
    env.seed(2026)
    try:
        obs = env.reset()
        assert obs.shape == (2, 18)
        np.testing.assert_array_equal(env.action_space.nvec, [7, 15, 5])
        assert get_num_action_heads(env.action_space) == 3
        np.testing.assert_allclose(obs[:, 15:18], 0.0, atol=1e-6)

        before_counts = {uid: env._degraders[uid].transform_count for uid in env.agents}
        # 触发下界限幅（当前 ~6096m，-800m 仍在区间内，多步验证上下界与右急转 +90°）
        act = np.array([[0, 13, 0], [6, 1, 4]], dtype=np.int64)
        obs_next, rewards, dones, _ = env.step(act)
        assert env.current_step == 4
        assert obs_next.shape == (2, 18)
        assert rewards.shape == (2, 1) and dones.shape == (2, 1)

        # K=4 宏步内雷达退化器必须按 0.2s 物理步推进恰好 4 次，且默认启用 LOS 视线制导与 0.99 SMDP 折扣
        assert env.task.smdp_step_gamma == pytest.approx(0.99)
        for uid in env.agents:
            assert env._degraders[uid].transform_count - before_counts[uid] == 4
            tgt = env.task.mt_targets[uid]
            assert tgt.heading_frame == "los"
            assert tgt.substep_live_los is True
            assert tgt.latched_dpsi_deg is not None
            np.testing.assert_array_equal(tgt.spd_levels, [-80.0, -30.0, 0.0, 25.0, 60.0])
            assert (tgt.alt_low, tgt.alt_high) == (3000.0, 10000.0)
            assert (tgt.spd_low, tgt.spd_high) == (160.0, 315.0)
            assert 3000.0 <= tgt.h_ref <= 10000.0
            assert 160.0 <= tgt.u_ref <= 315.0
    finally:
        env.close()


def test_mt_shoot_missile_macro_launch_and_single_penalty():
    env = SingleCombatEnv(
        mt_guidance_targets.MT_SHOOT_SCENARIO,
        lowlevel_actor_path=str(LOWLEVEL_PATH),
    )
    env.seed(2026)
    try:
        obs = env.reset()
        assert obs.shape == (2, 24)
        assert get_num_action_heads(env.action_space) == 4
        np.testing.assert_allclose(obs[:, 21:24], 0.0, atol=1e-6)

        # 显式固定双方位置为 7.8km 正对头（排除 reset 随机换边影响，满足 <14km 且攻击角 ~0° <= 45°），请求 shoot=1
        sim_a, sim_b = env.agents["A0100"], env.agents["B0100"]
        st_a, st_b = sim_a.init_state.copy(), sim_b.init_state.copy()
        st_a.update({"ic_lat_geod_deg": 60.0, "ic_long_gc_deg": 120.0, "ic_psi_true_deg": 0.0})
        st_b.update({"ic_lat_geod_deg": 60.07, "ic_long_gc_deg": 120.0, "ic_psi_true_deg": 180.0})
        sim_a.reload(st_a)
        sim_b.reload(st_b)
        env.task.reset(env)

        act = np.array([[3, 7, 2, 1], [3, 7, 2, 0]], dtype=np.int64)
        _, rewards, _, _ = env.step(act)
        assert env.current_step == 4
        # A0100 在 K=4 宏步内由于 25 步冷却保护最多只能发射 1 枚导弹
        assert env.task.remaining_missiles["A0100"] == 1
        assert env.task.remaining_missiles["B0100"] == 2
        assert len(env.agents["A0100"].launch_missiles) == 1
        assert np.isfinite(rewards).all()
    finally:
        env.close()


def test_train_macro_env_matches_1v1_eval_controller_bit_for_bit(tmp_path):
    args = parse_args(
        [
            "--env-name", "SingleCombat",
            "--scenario-name", mt_guidance_targets.MT_UNARMED_SCENARIO,
            "--algorithm-name", "ppo",
            "--policy-loss", "spo",
            "--memory-encoder", "igru",
            "--use-selfplay",
            "--lowlevel-actor-path", str(LOWLEVEL_PATH),
            "--seed", "7",
        ],
        get_config(),
    )
    mt_env = SingleCombatEnv(mt_guidance_targets.MT_UNARMED_SCENARIO, lowlevel_actor_path=str(LOWLEVEL_PATH))
    direct_env = SingleCombatEnv("1v1/NoWeapon/Selfplay")
    try:
        policy = PPOPolicy(args, mt_env.observation_space, mt_env.action_space, device=torch.device("cpu"))
        actor_file = tmp_path / "actor_latest.pt"
        torch.save(policy.actor.state_dict(), actor_file)
        policy.save_model_config(tmp_path)

        device = torch.device("cpu")
        ll_policy = eval_1v1.load_lowlevel_policy(device, LOWLEVEL_PATH)
        ctrl_a = eval_1v1.load_controller("actor_a", actor_file, mt_guidance_targets.MT_UNARMED_SCENARIO, ll_policy, device)
        ctrl_b = eval_1v1.load_controller("actor_b", actor_file, mt_guidance_targets.MT_UNARMED_SCENARIO, ll_policy, device)
        eval_1v1.validate_setup(direct_env, [ctrl_a, ctrl_b])

        # 固定相同初态（不洗牌换边）对比 3 个宏步 (3×4=12 物理步)
        init_a = mt_env.agents["A0100"].init_state.copy()
        init_b = mt_env.agents["B0100"].init_state.copy()

        # 同步 direct_env 的奖励配置与火炮开关，精确检验 K=4 宏步 SMDP 折扣累加与 4 步逐帧推进 100% 等价
        direct_env.task.use_artillery = mt_env.task.use_artillery
        direct_env.task.reward_functions = [
            rf.__class__(mt_env.config) for rf in mt_env.task.reward_functions
        ]

        mt_env.reset()
        mt_env.agents["A0100"].reload(init_a)
        mt_env.agents["B0100"].reload(init_b)
        mt_env.task.reset(mt_env)
        mt_obs = mt_env._pack(mt_env.get_obs())

        direct_env.reset()
        direct_env.agents["A0100"].reload(init_a)
        direct_env.agents["B0100"].reload(init_b)
        direct_env.task.reset(direct_env)
        d_obs = direct_env._pack(direct_env.get_obs())

        rnn_0 = np.zeros((1, *policy.actor.state_shape), dtype=np.float32)
        rnn_1 = np.zeros((1, *policy.actor.state_shape), dtype=np.float32)
        masks = np.ones((1, 1), dtype=np.float32)
        mt_rew_total = np.zeros((2, 1), dtype=np.float64)
        for _ in range(3):
            with torch.no_grad():
                a0, _, r0 = policy.actor(mt_obs[0:1], rnn_0, masks, deterministic=True)
                a1, _, r1 = policy.actor(mt_obs[1:2], rnn_1, masks, deterministic=True)
            rnn_0, rnn_1 = r0.numpy(), r1.numpy()
            mt_obs, r_macro, _, _ = mt_env.step(np.stack([a0.numpy().squeeze(0), a1.numpy().squeeze(0)], axis=0))
            mt_rew_total += r_macro

        ctrl_a.reset()
        ctrl_b.reset()
        d_rew_smdp = np.zeros((2, 1), dtype=np.float64)
        for sub_idx in range(12):
            act_0 = ctrl_a.act(d_obs[0], env=direct_env, agent_id="A0100")
            act_1 = ctrl_b.act(d_obs[1], env=direct_env, agent_id="B0100")
            d_obs, r_step, _, _ = direct_env.step(np.stack([act_0, act_1], axis=0))
            d_rew_smdp += (0.99 ** (sub_idx % 4)) * r_step

        np.testing.assert_allclose(mt_rew_total, d_rew_smdp, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(
            mt_env.agents["A0100"].get_position(),
            direct_env.agents["A0100"].get_position(),
            rtol=1e-6,
            atol=1e-5,
        )
    finally:
        mt_env.close()
        direct_env.close()


def test_mt_vs_end_to_end_mixed_timescale_and_fingerprint_check(tmp_path):
    mt_dir = tmp_path / "mt"
    e2e_dir = tmp_path / "e2e"
    mt_dir.mkdir()
    e2e_dir.mkdir()

    mt_args = parse_args(
        [
            "--env-name", "SingleCombat",
            "--scenario-name", mt_guidance_targets.MT_SHOOT_SCENARIO,
            "--algorithm-name", "ppo",
            "--policy-loss", "spo",
            "--memory-encoder", "igru",
            "--use-selfplay",
            "--lowlevel-actor-path", str(LOWLEVEL_PATH),
        ],
        get_config(),
    )
    e2e_args = parse_args(
        [
            "--env-name", "SingleCombat",
            "--scenario-name", "1v1/ShootMissile/Selfplay",
            "--algorithm-name", "ppo",
            "--policy-loss", "spo",
            "--memory-encoder", "igru",
            "--use-selfplay",
        ],
        get_config(),
    )

    mt_env = SingleCombatEnv(mt_guidance_targets.MT_SHOOT_SCENARIO, lowlevel_actor_path=str(LOWLEVEL_PATH))
    e2e_env = SingleCombatEnv("1v1/ShootMissile/Selfplay")
    try:
        mt_pol = PPOPolicy(mt_args, mt_env.observation_space, mt_env.action_space, device=torch.device("cpu"))
        e2e_pol = PPOPolicy(e2e_args, e2e_env.observation_space, e2e_env.action_space, device=torch.device("cpu"))
        torch.save(mt_pol.actor.state_dict(), mt_dir / "actor_latest.pt")
        mt_pol.save_model_config(mt_dir)
        torch.save(e2e_pol.actor.state_dict(), e2e_dir / "actor_latest.pt")
        e2e_pol.save_model_config(e2e_dir)

        device = torch.device("cpu")
        ll_pol = eval_1v1.load_lowlevel_policy(device, LOWLEVEL_PATH)
        ctrl_mt = eval_1v1.load_controller("actor_a", mt_dir / "actor_latest.pt", mt_guidance_targets.MT_SHOOT_SCENARIO, ll_pol, device)
        ctrl_e2e = eval_1v1.load_controller("actor_b", e2e_dir / "actor_latest.pt", "1v1/ShootMissile/Selfplay", None, device)
        eval_1v1.validate_setup(e2e_env, [ctrl_mt, ctrl_e2e])

        obs = e2e_env.reset()
        for step_idx in range(6):
            a_act = ctrl_mt.act(obs[0], env=e2e_env, agent_id="A0100")
            b_act = ctrl_e2e.act(obs[1], env=e2e_env, agent_id="B0100")
            assert a_act.shape == (5,) and b_act.shape == (5,)
            obs, _, _, _ = e2e_env.step(np.stack([a_act, b_act], axis=0))

        # 验证退化雷达视线隔离（绝不泄漏真值）以及旧版 mt_v1 权重向后兼容加载
        e2e_env._radar_track_overrides = {
            "A0100": np.array([1000.0, 1000.0, 6000.0, 6000.0, 0.0, 0.0, 0.0, 200.0], dtype=np.float64)
        }
        try:
            ego_p = e2e_env.agents["A0100"].get_position()
            e2e_env._radar_track_overrides["A0100"][:2] = [ego_p[0], ego_p[1] + 5000.0]  # 正东方 90°
            ctrl_mt.mt_state.latch([3, 7, 2], e2e_env.agents["A0100"], env=e2e_env, agent_id="A0100")
            assert ctrl_mt.mt_state.psi_ref == pytest.approx(90.0, abs=1e-4)
            # 模拟宏步内部子步敌机退化雷达航迹转至正北方 0°，锁存偏角 Δψ*=+10°（索引 9）应实时更新为 10°
            ctrl_mt.mt_state.latch([3, 9, 2], e2e_env.agents["A0100"], env=e2e_env, agent_id="A0100")
            assert ctrl_mt.mt_state.psi_ref == pytest.approx(100.0, abs=1e-4)
            e2e_env._radar_track_overrides["A0100"][:2] = [ego_p[0] + 5000.0, ego_p[1]]  # 正北方 0°
            ctrl_mt.mt_state.refresh_live_los(e2e_env.agents["A0100"], env=e2e_env, agent_id="A0100")
            assert ctrl_mt.mt_state.psi_ref == pytest.approx(10.0, abs=1e-4)
        finally:
            e2e_env._radar_track_overrides = None

        legacy_cfg = json.loads((mt_dir / "model_config.json").read_text(encoding="utf-8"))
        legacy_cfg["mt_interface"]["version"] = "mt_v1"
        legacy_cfg["mt_interface"].pop("heading_frame", None)
        legacy_cfg["mt_interface"].pop("substep_live_los", None)
        legacy_cfg["mt_interface"].pop("smdp_gamma", None)
        (mt_dir / "model_config.json").write_text(json.dumps(legacy_cfg), encoding="utf-8")
        ctrl_legacy = eval_1v1.load_controller("actor_a", mt_dir / "actor_latest.pt", mt_guidance_targets.MT_SHOOT_SCENARIO, ll_pol, device)
        assert ctrl_legacy.mt_spec.get("heading_frame") is None
        ctrl_legacy.act(obs[0], env=e2e_env, agent_id="A0100")
        assert ctrl_legacy.mt_state.heading_frame == "ego"
        assert ctrl_legacy.mt_state.substep_live_los is False

        # 篡改保存的底层指纹后加载必须拒绝，防止误传不匹配底层权重
        bad_cfg = json.loads((mt_dir / "model_config.json").read_text(encoding="utf-8"))
        bad_cfg["mt_interface"]["lowlevel_fingerprint"] = "0" * 64
        (mt_dir / "model_config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
        with pytest.raises(ValueError, match="指纹不匹配"):
            eval_1v1.load_controller("actor_a", mt_dir / "actor_latest.pt", mt_guidance_targets.MT_SHOOT_SCENARIO, ll_pol, device)
    finally:
        mt_env.close()
        e2e_env.close()


def test_mt_selfplay_runner_smoke(tmp_path):
    args = parse_args(
        [
            "--env-name", "SingleCombat",
            "--scenario-name", mt_guidance_targets.MT_UNARMED_SCENARIO,
            "--algorithm-name", "ppo",
            "--policy-loss", "spo",
            "--memory-encoder", "igru",
            "--use-selfplay",
            "--selfplay-algorithm", "fsp",
            "--n-choose-opponents", "1",
            "--combat-radar-degradation",
            "--lowlevel-actor-path", str(LOWLEVEL_PATH),
            "--n-rollout-threads", "1",
            "--n-eval-rollout-threads", "1",
            "--buffer-size", "4",
            "--data-chunk-length", "2",
            "--ppo-epoch", "1",
            "--num-mini-batch", "1",
            "--num-env-steps", "4",
            "--use-eval",
            "--eval-interval", "1",
            "--eval-episodes", "1",
        ],
        get_config(),
    )
    envs, eval_envs = make_train_env(args), make_eval_env(args)
    try:
        runner = SelfplayJSBSimRunner(
            dict(all_args=args, envs=envs, eval_envs=eval_envs, device="cpu", render_mode="txt", run_dir=tmp_path)
        )
        runner.run()
        saved_cfg = json.loads((tmp_path / "model_config.json").read_text(encoding="utf-8"))
        assert saved_cfg["mt_interface"]["macro_steps"] == 4
        assert saved_cfg["mt_interface"]["substep_live_los"] is True
        assert (tmp_path / "actor_latest.pt").is_file()
        assert (tmp_path / "actor_best.pt").is_file()
        assert (tmp_path / "actor_highest_elo.pt").is_file()
    finally:
        eval_envs.close()
        envs.close()


def test_mt_artillery_zero_sum_reward_and_fsp_milestone_warmstart(tmp_path):
    env = SingleCombatEnv(mt_guidance_targets.MT_UNARMED_SCENARIO, lowlevel_actor_path=str(LOWLEVEL_PATH))
    try:
        env.reset()
        assert env.task.use_artillery is True
        art_rf = env.task.reward_functions[-1]
        assert art_rf.__class__.__name__ == "ArtilleryCombatReward"

        # 模拟 A0100 对 B0100 造成 25 点机炮伤害（hp_weight=5.0）并最终机炮击落：奖励必须严格零和且补齐 +200 机炮击杀分
        assert art_rf.hp_weight == pytest.approx(5.0)
        env.agents["B0100"].bloods = 75.0
        r_a = art_rf.get_reward(env.task, env, "A0100")
        r_b = art_rf.get_reward(env.task, env, "B0100")
        assert r_a == pytest.approx(125.0)
        assert r_b == pytest.approx(-125.0)

        env.agents["B0100"].bloods = 0.0
        env.agents["B0100"].shotdown()
        r_a_kill = art_rf.get_reward(env.task, env, "A0100")
        assert r_a + r_a_kill == pytest.approx(700.0)

        # 验证 v3_gun 角态势函数严格反对称，且正对瞄准（AO=2°, TA=179.8°）严格高于 -90° 侧闪（AO=90°, TA=155°）
        posture_rf = next(rf for rf in env.task.reward_functions if rf.__class__.__name__ == "PostureReward")
        orn_fn = posture_rf.orientation_fn
        ao_test, ta_test = np.deg2rad(22.0), np.deg2rad(145.0)
        assert (orn_fn(ao_test, ta_test) - 0.25) + (orn_fn(np.pi - ta_test, np.pi - ao_test) - 0.25) == pytest.approx(0.0, abs=1e-7)
        nose_on = orn_fn(np.deg2rad(2.0), np.deg2rad(179.8)) * 100.0
        broadside = orn_fn(np.deg2rad(90.0), np.deg2rad(155.0)) * 100.0
        assert nose_on > 0.0 > broadside
        assert nose_on - broadside > 40.0

        # 验证敌机机动超载/触地坠毁而本机存活时，ArtilleryCombatReward 对称补偿 +200
        env.reset()
        env.agents["B0100"].crash()
        r_a_cr = art_rf.get_reward(env.task, env, "A0100")
        assert r_a_cr == pytest.approx(200.0)

        # 验证 use_artillery=true 超时双活平局时按净血量严格零和破平局
        env.reset()
        env.current_step = env.max_steps - 1
        env.agents["A0100"].bloods = 95.0
        env.agents["B0100"].bloods = 35.0
        _, _, dones, info = env._step_once(np.array([[3, 7, 2], [3, 7, 2]]))
        assert np.all(dones)
        score_ab = info["selfplay_result"]["score"]
        assert 0.70 < score_ab < 0.85
    finally:
        env.close()

    # 验证从仅含 actor_10.pt（无 critic_10.pt）的自博弈里程碑热启动可自动回退 critic_latest.pt 并注入历史锚点池
    stage1_dir = tmp_path / "stage1"
    stage2_dir = tmp_path / "stage2"
    stage1_dir.mkdir()
    stage2_dir.mkdir()

    base_cli = [
        "--env-name", "SingleCombat",
        "--scenario-name", mt_guidance_targets.MT_UNARMED_SCENARIO,
        "--algorithm-name", "ppo",
        "--policy-loss", "spo",
        "--memory-encoder", "igru",
        "--use-selfplay",
        "--selfplay-algorithm", "fsp",
        "--n-choose-opponents", "1",
        "--lowlevel-actor-path", str(LOWLEVEL_PATH),
        "--n-rollout-threads", "1",
        "--n-eval-rollout-threads", "1",
        "--buffer-size", "4",
        "--data-chunk-length", "2",
        "--ppo-epoch", "1",
        "--num-mini-batch", "1",
        "--num-env-steps", "4",
    ]
    args1 = parse_args(base_cli, get_config())
    envs1 = make_train_env(args1)
    try:
        pol = PPOPolicy(args1, envs1.observation_space, envs1.action_space, device=torch.device("cpu"))
        pol.save_model_config(stage1_dir)
        torch.save(pol.actor.state_dict(), stage1_dir / "actor_0.pt")
        torch.save(pol.actor.state_dict(), stage1_dir / "actor_10.pt")
        torch.save(pol.critic.state_dict(), stage1_dir / "critic_latest.pt")
    finally:
        envs1.close()

    args2 = parse_args(base_cli + ["--model-dir", str(stage1_dir), "--restore-tag", "10"], get_config())
    envs2 = make_train_env(args2)
    try:
        runner2 = SelfplayJSBSimRunner(
            dict(all_args=args2, envs=envs2, eval_envs=None, device="cpu", render_mode="txt", run_dir=stage2_dir)
        )
        assert "prev_0" in runner2.policy_pool and "prev_10" in runner2.policy_pool
        assert (stage2_dir / "actor_prev_10.pt").is_file()
    finally:
        envs2.close()
