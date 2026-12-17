"""无武器 KEEP 场景回归，所有模型和快照均在临时目录创建。"""
import json

import numpy as np
import pytest
import torch
from gymnasium import spaces

from algorithms.ppo.ppo_policy import PPOPolicy
from algorithms.ppo.ppo_trainer import get_num_action_heads
from config import get_config
from envs.JSBSim.envs import SingleCombatEnv
from envs.JSBSim.tasks.keep_targets import (
    ALTITUDE_LOCK_OBS_INDEX,
    HOLD_SCENARIO,
    INITIAL_KEEP_PROB,
    KEEP,
    SCENARIO,
    TargetState,
    fingerprint,
    grid,
    metadata,
    random_fraction,
)
from envs.JSBSim.tasks.singlecombat_task import LOWLEVEL_ACT_SPACE
from envs.JSBSim.utils.utils import parse_config
from envs.env_wrappers import DummyVecEnv
from experiments.keep_pairing import paired_summary
from runner.keep_opponents import DirectPool, sliding_window
from runner.selfplay_jsbsim_runner import SelfplayJSBSimRunner
from scripts.train.train_jsbsim import parse_args


CPU = torch.device("cpu")
SMALL = "--hidden-size 16 --act-hidden-size 16 --recurrent-hidden-size 16 --memory-encoder igru".split()


def test_target_lifetime_and_wrap():
    class Sim:
        now = 0.
        values = [5000., 358., 240.]

        def get_sim_time(self):
            return self.now

        def get_property_values(self, keys):
            return self.values

    sim = Sim()
    state = TargetState(grid(parse_config(SCENARIO)), sim)
    np.testing.assert_array_equal(state.update(KEEP, sim), 0.)
    np.testing.assert_allclose(state.update([3, 3, 2], sim), [.45, np.deg2rad(7), .10])
    np.testing.assert_allclose(state.target, [5450., 5., 274.])
    sim.now = .2
    sim.values = [5050., 2., 250.]
    obs = state.observation(np.arange(15), sim)
    np.testing.assert_array_equal(obs, state.observation(np.arange(15), sim))
    np.testing.assert_allclose(obs[15:], [.4, np.deg2rad(3), 24/340., 1/6., 1/6., 1/6.])
    np.testing.assert_allclose(state.update([5, 2, 3], sim), [.4, 0., 24/340.])
    np.testing.assert_allclose(state.last_change, [0., -3., 0.])
    sim.now = .4
    np.testing.assert_allclose(state.observation(np.zeros(15), sim)[18:], [2/7., 1/6., 2/7.])
    np.testing.assert_allclose([random_fraction(p) for p in [0., .1, .2, .4, .6, 1.]], [0, .25, .5, .75, 1, 1])


@pytest.fixture
def weights(tmp_path):
    def make(name, width):
        folder = tmp_path / name
        folder.mkdir()
        policy = PPOPolicy(get_config().parse_args(SMALL), spaces.Box(-10., 10., (width,)), LOWLEVEL_ACT_SPACE)
        policy.save_model_config(folder)
        torch.save(policy.actor.state_dict(), folder / "actor_latest.pt")
        return folder, policy.actor

    low, _ = make("low", 12)
    ref, actor = make("ref", 15)
    (ref / "training-summary.json").write_text('{"step": 100}', encoding="utf-8")
    steps = {}
    for step in [25, 24, 50, 75]:
        name = f"actor_{step}.pt"
        steps[name] = step
        # 25 步为最终模型的重复副本，应被自动排除。
        torch.save(actor.state_dict(), ref / name)
        with torch.no_grad():
            next(actor.parameters()).add_(.01)
    (ref / "snapshot_steps.json").write_text(json.dumps(steps), encoding="utf-8")
    return low / "actor_latest.pt", ref


def short_env(low=None):
    env = SingleCombatEnv(SCENARIO if low else "1v1/NoWeapon/Selfplay", lowlevel_actor_path=low)
    for condition in env.task.termination_conditions:
        if hasattr(condition, "max_steps"):
            condition.max_steps = 2
    return env


def test_mixed_rollout_resume_and_evaluation(weights, tmp_path, monkeypatch):
    low, ref = weights
    cli = ("--env-name SingleCombat --use-selfplay --selfplay-algorithm mix_pfsp --policy-loss spo "
           "--n-rollout-threads 4 --n-choose-opponents 4 --log-interval 1 --eval-interval 1 "
           "--save-interval 1 --num-env-steps 48 --buffer-size 4 --num-mini-batch 1 --ppo-epoch 1 "
           "--data-chunk-length 2 --use-eval --n-eval-rollout-threads 1 --eval-episodes 4").split()
    cli += SMALL + ["--scenario-name", SCENARIO, "--lowlevel-actor-path", str(low), "--keep-opponent-dir", str(ref)]
    first, resumed = tmp_path / "first", tmp_path / "resumed"

    def build(folder, args):
        folder.mkdir()
        torch.manual_seed(args.seed)

        def training_env():
            env = short_env(str(low))
            env.set_initial_course(args.keep_start * args.buffer_size, args.num_env_steps // args.n_rollout_threads)
            return env

        def validation_env():
            env = short_env(str(low))
            env.set_initial_course(1, 1)
            return env

        train = DummyVecEnv([training_env] * 4)
        val = DummyVecEnv([validation_env])
        return SelfplayJSBSimRunner(dict(all_args=args, envs=train, eval_envs=val,
                                         device=CPU, render_mode="txt", run_dir=folder))

    run = build(first, parse_args(cli, get_config()))
    try:
        assert run.obs_space.shape == (21,)
        assert list(run.act_space.nvec) == [6, 6, 4]
        assert get_num_action_heads(run.act_space) == 3
        assert run.direct_pool.manifest["strategy"] == "linear_window"
        assert run.direct_pool.manifest["count"] == 3
        assert [c["step"] for c in run.direct_pool.candidates] == [24, 50, 75]
        assert INITIAL_KEEP_PROB == pytest.approx(.40)
        for head in run.policy.actor.act.action_outs:
            assert head.logits_net.bias.softmax(0)[-1].item() == pytest.approx(INITIAL_KEEP_PROB)
        assert all(not p.requires_grad for p in run.direct_pool.actor.parameters())
        save = run.save

        def interrupt(episode):
            save(episode)
            if episode == 0:
                assert run.direct_pool.group is None
            if episode == 1:
                raise InterruptedError

        monkeypatch.setattr(run, "save", interrupt)
        with pytest.raises(InterruptedError):
            run.run()
        assert run.direct_pool.group == 0
        assert not (first / "keep_final.json").exists()
    finally:
        run.envs.close()
        run.eval_envs.close()

    args = parse_args(cli + ["--model-dir", str(first)], get_config())
    assert args.keep_start == 2
    run = build(resumed, args)
    try:
        run.run()
        assert run.mix_version == 3
        assert run.direct_pool.group == 1
        assert run.latest_metrics["direct_episodes"] == 2
        assert run.training_opponent_ids.count(None) == 1
        assert sum(s["count"] for s in run.selfplay_algo.stats.values()) == 20
        assert run.buffer.actions.shape[-1] == 3
        assert run.buffer.action_log_probs.shape[-1] == 1
        np.testing.assert_array_equal(run.buffer.obs[-1, :, :, 15:], 0.)
        np.testing.assert_array_equal(run.direct_pool.states, 0.)
    finally:
        run.envs.close()
        run.eval_envs.close()

    # 同种子连续运行应与第二批中断后恢复的参数、采样器统计及对手组完全一致。
    uninterrupted = build(tmp_path / "uninterrupted", parse_args(cli, get_config()))
    try:
        uninterrupted.run()
        for model in ("actor", "critic"):
            expected = getattr(uninterrupted.policy, model).state_dict()
            actual = getattr(run.policy, model).state_dict()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert run.selfplay_algo.state_dict() == uninterrupted.selfplay_algo.state_dict()
        assert run.training_opponent_ids == uninterrupted.training_opponent_ids
        assert run.policy_pool == uninterrupted.policy_pool
        assert run.no_improvement_evals == uninterrupted.no_improvement_evals
    finally:
        uninterrupted.envs.close()
        uninterrupted.eval_envs.close()

    from experiments.partial_observability_gru_eval import load_base_eval_module
    module = load_base_eval_module()
    monkeypatch.setattr(module, "SAVE_ACMI", False)
    monkeypatch.setattr(module, "SAVE_PLOTS", False)
    ev = short_env()
    try:
        frozen = module.load_lowlevel_policy(CPU, actor_path=low)
        path = resumed / "actor_latest.pt"
        # 放宽 keep_final.json 后允许加载未完训或中间快照，只要接口版本与底层飞控指纹一致。
        unfinished = module.load_controller("actor_a", first / path.name, SCENARIO, frozen, CPU)
        assert unfinished.keep_levels is not None
        a = module.load_controller("actor_a", path, SCENARIO, frozen, CPU)
        b = module.load_controller("actor_b", ref / path.name, "1v1/NoWeapon/Selfplay", None, CPU)
        module.validate_setup(ev, [a, b])
        rows = [module.run_episode(i, ev, a, b, tmp_path) for i in range(4)]
        assert rows[0]["actor_a_init_altitude_ft"] == rows[1]["actor_b_init_altitude_ft"]
        assert rows[0]["pair_seed"] == rows[1]["pair_seed"] != rows[2]["pair_seed"]
        assert paired_summary(rows, 7)["keep_comparison"]["pairs"] == 2
        report = module.build_summary(rows, tmp_path, controllers={"actor_a": a, "actor_b": b})
        assert report["keep_fingerprints"]["lowlevel"] == args.keep_interface["lowlevel_sha256"]
        assert report["keep_comparison"]["pairs"] == 2
        # 放宽后允许评估任意端到端快照以及开启火炮；仍严格校验 KEEP 底层飞控指纹。
        alt_b = module.load_controller("actor_b", ref / "actor_50.pt", "1v1/NoWeapon/Selfplay", None, CPU)
        ev.task.use_artillery = True
        module.validate_setup(ev, [a, alt_b])
        ev.task.use_artillery = False
        with torch.no_grad():
            next(frozen.parameters()).add_(1.)
        with pytest.raises(ValueError):
            module.load_controller("actor_a", path, SCENARIO, frozen, CPU)
    finally:
        ev.close()

    # 用 CLI 走一遍多条件汇总，验证同一对初态没有被当成四个独立样本。
    output = tmp_path / "cli"
    original_env = module.SingleCombatEnv

    def short_evaluation(scenario, **kwargs):
        if scenario == "1v1/NoWeapon/Selfplay":
            return short_env()
        return original_env(scenario, **kwargs)

    monkeypatch.setattr(module, "SingleCombatEnv", short_evaluation)
    module.main([
        "--device", "cpu", "--actor-a-scenario-name", SCENARIO,
        "--actor-a-path", str(path), "--actor-a-lowlevel-actor-path", str(low),
        "--actor-b-path", str(ref / path.name), "--actor-b-scenario-name", "1v1/NoWeapon/Selfplay",
        "--radar-degradation", "true", "--radar-levels", "0,1", "--num-episodes", "4",
        "--output-dir", str(output), "--save-plots", "false", "--save-acmi", "false",
    ])
    cli_report = module.load_summary(output / "summary.json")
    assert cli_report["num_episodes"] == 8
    assert cli_report["keep_comparison"]["pairs"] == 2
    assert cli_report["keep_comparison"]["conditions"] == 2
    assert cli_report["keep_comparison"] == paired_summary(module.load_csv(output / "all_episodes.csv"),
                                                           module.SEED)["keep_comparison"]
    assert cli_report["use_artillery"] is False

    # 验证显式 --use-artillery true 与中间快照对手（如 actor_50.pt）可正常完成评估。
    output_artillery = tmp_path / "cli_artillery"
    module.main([
        "--device", "cpu", "--actor-a-scenario-name", SCENARIO,
        "--actor-a-path", str(path), "--actor-a-lowlevel-actor-path", str(low),
        "--actor-b-path", str(ref / "actor_50.pt"), "--actor-b-scenario-name", "1v1/NoWeapon/Selfplay",
        "--use-artillery", "true",
        "--radar-degradation", "true", "--radar-levels", "0", "--num-episodes", "2",
        "--output-dir", str(output_artillery), "--save-plots", "false", "--save-acmi", "false",
    ])
    artillery_report = module.load_summary(output_artillery / "summary.json")
    assert artillery_report["use_artillery"] is True
    assert artillery_report["num_episodes"] == 2


def test_summary_pairs_across_conditions():
    rows = [dict(episode=i, pair_seed=i // 2, condition_id=k, keep_actor="actor_b",
                 actor_a_reward=1., actor_b_reward=2. + k,
                 actor_a_advantage_window_occupancy=.4, actor_b_advantage_window_occupancy=.6,
                 actor_a_early_stop=0, actor_b_early_stop=0)
            for i in range(4) for k in range(2)]
    result = paired_summary(rows, 8)["keep_comparison"]
    assert result["pairs"] == 2 and result["conditions"] == 2 and result["meets_goal"]
    assert result["reward_difference_ci95"] == [1.5, 1.5]
    rows[0]["actor_b_early_stop"] = 1
    result = paired_summary(rows, 8)["keep_comparison"]
    assert result["keep"]["early_stop_rate"] == .125
    assert result["direct"]["early_stop_rate"] == 0.
    assert not result["meets_goal"]
    with pytest.raises(ValueError):
        paired_summary(rows[:-1], 8)


def test_decoupled_keep_variants_default_lowlevel_and_degradation(tmp_path):
    """验证解耦后的 HierarchySelfplayKeep（[6, 6, 4]）支持任意编码器/自博弈算法、默认底层飞控与观测退化。"""
    # 1. 不传 --keep-opponent-dir、不传 --lowlevel-actor-path，使用 ppo + gru + fsp + 联合观测退化。
    cli_fsp = (
        "--env-name SingleCombat --scenario-name 1v1/NoWeapon/HierarchySelfplayKeep "
        "--use-selfplay --selfplay-algorithm fsp --policy-loss clip --memory-encoder gru "
        "--selfplay-joint-degradation --n-rollout-threads 2 --n-choose-opponents 2 "
        "--log-interval 1 --eval-interval 1 --save-interval 1 --num-env-steps 16 --buffer-size 4 "
        "--num-mini-batch 1 --ppo-epoch 1 --data-chunk-length 2 "
        "--hidden-size 16 --act-hidden-size 16 --recurrent-hidden-size 16"
    ).split()
    args_fsp = parse_args(cli_fsp, get_config())
    assert args_fsp.keep_interface["keep"] == [5, 5, 3]
    assert args_fsp.lowlevel_actor_path.endswith("actor_heading.pt")

    env_default = SingleCombatEnv(SCENARIO)
    try:
        assert env_default.observation_space.shape == (21,)
        assert tuple(env_default.action_space.nvec.tolist()) == (6, 6, 4)
    finally:
        env_default.close()

    # 2. 不传 --keep-opponent-dir 跑完整 mix_pfsp 短训，确认 direct_pool=None 且跑满预算写 keep_final.json。
    cli_mix = (
        "--env-name SingleCombat --scenario-name 1v1/NoWeapon/HierarchySelfplayKeep "
        "--use-selfplay --selfplay-algorithm mix_pfsp --policy-loss clip --memory-encoder gru "
        "--n-rollout-threads 2 --n-choose-opponents 2 --log-interval 1 --eval-interval 1 "
        "--save-interval 1 --num-env-steps 16 --buffer-size 4 --num-mini-batch 1 --ppo-epoch 1 "
        "--data-chunk-length 2 --hidden-size 16 --act-hidden-size 16 --recurrent-hidden-size 16"
    ).split()
    args_mix = parse_args(cli_mix, get_config())
    run_dir = tmp_path / "keep_no_direct"
    run_dir.mkdir()
    train_envs = DummyVecEnv([lambda: short_env(args_mix.lowlevel_actor_path)] * 2)
    eval_envs = DummyVecEnv([lambda: short_env(args_mix.lowlevel_actor_path)])
    try:
        runner = SelfplayJSBSimRunner(dict(
            all_args=args_mix, envs=train_envs, eval_envs=eval_envs,
            device=CPU, render_mode="txt", run_dir=run_dir,
        ))
        assert runner.direct_pool is None
        assert list(runner.act_space.nvec) == [6, 6, 4]
        runner.run()
        assert (run_dir / "keep_final.json").is_file()
        assert (run_dir / "actor_latest.pt").is_file()
    finally:
        train_envs.close()
        eval_envs.close()

    # 3. 传了 --keep-opponent-dir 但未开启自博弈或对手数不为 4 时仍应明确拦截。
    with pytest.raises(SystemExit):
        parse_args(cli_fsp + ["--keep-opponent-dir", str(run_dir)], get_config())
    cli_no_sp = [tok for tok in cli_fsp if tok != "--use-selfplay"] + ["--n-rollout-threads", "4", "--n-choose-opponents", "4"]
    with pytest.raises(SystemExit):
        parse_args(cli_no_sp + ["--keep-opponent-dir", str(run_dir)], get_config())


@pytest.mark.parametrize(
    "algo,use_eval",
    [
        ("fsp", True),
        ("sp", True),
        ("pfsp", True),
        ("fsp", False),
    ],
)
def test_non_mix_selfplay_with_keep_opponent_dir(weights, tmp_path, algo, use_eval):
    """验证 FSP / SP / PFSP 均可正常混入 --keep-opponent-dir 端到端冻结对手池并记录直控指标。"""
    low, ref = weights
    cli = (
        f"--env-name SingleCombat --scenario-name {SCENARIO} "
        f"--use-selfplay --selfplay-algorithm {algo} --policy-loss spo "
        "--n-rollout-threads 4 --n-choose-opponents 4 --log-interval 1 --eval-interval 1 "
        "--save-interval 1 --num-env-steps 64 --buffer-size 4 --num-mini-batch 1 --ppo-epoch 1 "
        "--data-chunk-length 2 --n-eval-rollout-threads 1 --eval-episodes 4"
    ).split()
    if use_eval:
        cli.append("--use-eval")
    cli += SMALL + ["--lowlevel-actor-path", str(low), "--keep-opponent-dir", str(ref)]
    args = parse_args(cli, get_config())

    run_dir = tmp_path / f"{algo}_eval_{int(use_eval)}"
    run_dir.mkdir()
    torch.manual_seed(args.seed)

    def training_env():
        env = short_env(str(low))
        env.set_initial_course(0, args.num_env_steps // args.n_rollout_threads)
        return env

    train_envs = DummyVecEnv([training_env] * 4)
    eval_envs = DummyVecEnv([lambda: short_env(str(low))])
    try:
        runner = SelfplayJSBSimRunner(dict(
            all_args=args, envs=train_envs, eval_envs=eval_envs,
            device=CPU, render_mode="txt", run_dir=run_dir,
        ))
        assert runner.mix_pfsp is False
        assert runner.direct_pool is not None
        assert runner.direct_pool.manifest["strategy"] == "linear_window"
        assert [c["step"] for c in runner.direct_pool.candidates] == [24, 50, 75]
        runner.run()

        # 总预算 64 步 = 4 轮更新（每轮 16 步）；进度 >= 20% 后应激活并轮换端到端冻结对手组。
        assert runner.direct_pool.group is not None
        assert runner.direct_pool.rotation >= 2
        assert len(runner.training_opponent_ids) == 4
        assert runner.training_opponent_ids.count(None) == 1
        assert runner.latest_metrics["direct_episodes"] > 0
        assert 0.0 <= runner.latest_metrics["direct_score"] <= 1.0
        assert "keep_altitude_rate" in runner.latest_metrics
        assert (run_dir / "keep_final.json").is_file()
        assert (run_dir / "actor_latest.pt").is_file()
    finally:
        train_envs.close()
        eval_envs.close()


def test_direct_pool_linear_sliding_window_and_bounds(tmp_path):
    """验证线性滑窗的区间筛选、最终权重与重复权重排除、边界进度采样及按需加载。"""
    assert sliding_window(0.20) == pytest.approx((0.20, 0.40))
    assert sliding_window(0.50) == pytest.approx((0.35, 0.55))
    assert sliding_window(0.60) == pytest.approx((0.40, 0.60))
    assert sliding_window(1.00) == pytest.approx((0.60, 0.80))
    assert sliding_window(1.25) == pytest.approx((0.60, 0.80))

    ref = tmp_path / "dense_ref"
    ref.mkdir()
    policy = PPOPolicy(get_config().parse_args(SMALL), spaces.Box(-10., 10., (15,)), LOWLEVEL_ACT_SPACE)
    policy.save_model_config(ref)
    latest_weights = {k: v.clone() for k, v in policy.actor.state_dict().items()}
    torch.save(latest_weights, ref / "actor_latest.pt")
    (ref / "training-summary.json").write_text('{"step": 100}', encoding="utf-8")

    steps = {}
    saved_35 = None
    for step in range(10, 105, 5):
        name = f"actor_{step}.pt"
        steps[name] = step
        if step == 40:
            # 区间内与 actor_latest.pt 同指纹的快照应被排除。
            torch.save(latest_weights, ref / name)
            continue
        if step == 45:
            # 区间内与更早快照同指纹的重复副本应被排除，保留最早步数 35。
            torch.save(saved_35, ref / name)
            continue
        with torch.no_grad():
            next(policy.actor.parameters()).add_(0.01)
        state = {k: v.clone() for k, v in policy.actor.state_dict().items()}
        if step == 35:
            saved_35 = state
        torch.save(state, ref / name)
    (ref / "snapshot_steps.json").write_text(json.dumps(steps), encoding="utf-8")

    pool = DirectPool(ref, CPU, seed=7)
    expected_steps = [s for s in range(20, 85, 5) if s not in (40, 45)]
    assert [item["step"] for item in pool.candidates] == expected_steps
    assert pool.manifest["strategy"] == "linear_window"
    assert pool.manifest["count"] == len(expected_steps)
    assert pool.manifest["step_range"] == [20, 80]
    assert pool.manifest["name_range"] == ["actor_20.pt", "actor_80.pt"]

    groups = np.array_split(np.arange(8), 4)
    for progress in (0.0, 0.199):
        pool.select(progress, groups)
        assert pool.group is None
        assert pool.current_snapshot is None
        assert pool.current_window is None
    assert pool.rotation == 0

    for progress, expected_lo, expected_hi in (
        (0.20, 0.20, 0.40),
        (0.50, 0.35, 0.55),
        (1.00, 0.60, 0.80),
    ):
        drawn = set()
        for _ in range(24):
            expected_group = pool.rotation % 4
            pool.select(progress, groups)
            assert pool.group == expected_group
            assert pool.current_window == pytest.approx((expected_lo, expected_hi))
            snap = pool.current_snapshot
            assert expected_lo - 1e-12 <= snap["fraction"] <= expected_hi + 1e-12
            assert fingerprint(pool.actor.state_dict()) == snap["sha256"]
            assert all(not p.requires_grad for p in pool.actor.parameters())
            drawn.add(snap["step"])
        assert len(drawn) >= 2


def test_direct_pool_empty_window_fallback_and_min_snapshots(tmp_path):
    """验证稀疏目录空窗时回退至离窗口中心最近的快照，且不足 3 份有效快照时报错。"""
    def make_ref(folder, candidate_steps):
        folder.mkdir()
        policy = PPOPolicy(get_config().parse_args(SMALL), spaces.Box(-10., 10., (15,)), LOWLEVEL_ACT_SPACE)
        policy.save_model_config(folder)
        torch.save(policy.actor.state_dict(), folder / "actor_latest.pt")
        (folder / "training-summary.json").write_text('{"step": 100}', encoding="utf-8")
        steps = {}
        for step in candidate_steps:
            with torch.no_grad():
                next(policy.actor.parameters()).add_(0.02)
            name = f"actor_{step}.pt"
            steps[name] = step
            torch.save(policy.actor.state_dict(), folder / name)
        (folder / "snapshot_steps.json").write_text(json.dumps(steps), encoding="utf-8")
        return folder

    sparse = make_ref(tmp_path / "sparse", [20, 50, 80])
    pool = DirectPool(sparse, CPU, seed=3)
    groups = np.array_split(np.arange(4), 4)

    # p=0.30 对应窗口 [0.25, 0.45]（空窗），中心 0.35 距 0.20 和 0.50 等距，按更早步数回退到 20。
    pool.select(0.30, groups)
    assert pool.current_snapshot["step"] == 20

    # p=0.36 对应窗口 [0.28, 0.48]（空窗），中心 0.38 距 0.50 更近，回退到 50。
    pool.select(0.36, groups)
    assert pool.current_snapshot["step"] == 50

    # 区间 [20%, 80%] 内仅 2 份有效快照（10 和 90 位于区间外），初始化应拒绝。
    too_few = make_ref(tmp_path / "too_few", [10, 30, 60, 90])
    with pytest.raises(ValueError, match="20%~80%"):
        DirectPool(too_few, CPU, seed=3)


def test_altitude_hold_target_state_and_metadata(weights):
    """验证高度 3 s 保持锁的首步解锁、非 KEEP（含 0 m）触发锁、锁定拦截、到期解锁与接口兼容性。"""
    low, _ = weights
    from envs.JSBSim.tasks.singlecombat_task import load_lowlevel_policy

    low_policy = load_lowlevel_policy(low)
    base_meta = metadata(parse_config(SCENARIO), low_policy)
    hold_meta = metadata(parse_config(HOLD_SCENARIO), low_policy)
    assert len(base_meta["feedback"]) == 6
    assert "altitude_hold_seconds" not in base_meta
    assert len(hold_meta["feedback"]) == 7
    assert hold_meta["altitude_hold_seconds"] == pytest.approx(3.0)
    assert hold_meta["altitude_lock_obs_index"] == ALTITUDE_LOCK_OBS_INDEX

    class Sim:
        now = 0.0
        values = [6000.0, 10.0, 240.0]

        def get_sim_time(self):
            return self.now

        def get_property_values(self, keys):
            return self.values

    sim = Sim()
    levels = grid(parse_config(HOLD_SCENARIO))
    state = TargetState(levels, sim, altitude_hold_s=3.0)

    # 首步 t=0 未锁定，22 维观测末尾为 0，发 KEEP 不触发锁定。
    obs0 = state.observation(np.zeros(15), sim)
    assert obs0.shape == (22,)
    assert obs0[ALTITUDE_LOCK_OBS_INDEX] == 0.0
    assert not state.is_altitude_locked(sim)
    state.update(KEEP, sim)
    assert not state.is_altitude_locked(sim)

    # t=0 写入 +450 m（索引 3），触发 3.0 s 锁定；重复读观测幂等。
    state.update([3, 3, 2], sim)
    assert state.target[0] == pytest.approx(6450.0)
    sim.now = 0.2
    obs_locked = state.observation(np.zeros(15), sim)
    np.testing.assert_array_equal(obs_locked, state.observation(np.zeros(15), sim))
    assert obs_locked[ALTITUDE_LOCK_OBS_INDEX] == pytest.approx(14.0 / 15.0)
    assert state.is_altitude_locked(sim)

    # 锁定期间非 KEEP 高度写入被拦截；高度 KEEP + 航向/速度自由改写正常执行且不重置高度锁。
    with pytest.raises(ValueError, match="高度轴处于保持锁定期"):
        state.update([2, 5, 3], sim)
    state.update([5, 0, 0], sim)
    assert state.target[0] == pytest.approx(6450.0)
    assert state.target[1] == pytest.approx(325.0)
    assert state.target[2] == pytest.approx(172.0)

    # t=2.8 仍锁定（剩余 1/15），t=3.0 准时解锁。
    sim.now = 2.8
    assert state.observation(np.zeros(15), sim)[ALTITUDE_LOCK_OBS_INDEX] == pytest.approx(1.0 / 15.0)
    sim.now = 3.0
    assert state.observation(np.zeros(15), sim)[ALTITUDE_LOCK_OBS_INDEX] == 0.0
    assert not state.is_altitude_locked(sim)

    # 0 m 改平（索引 2）同样触发 3.0 s 保持锁，人工交还时 unlock_altitude 可立即解锁。
    state.update([2, 5, 3], sim)
    sim.now = 3.2
    assert state.is_altitude_locked(sim)
    state.unlock_altitude(sim)
    assert not state.is_altitude_locked(sim)


def test_altitude_hold_action_mask_on_policy_and_spo_update(weights):
    """验证 PPOActor 的高度轴 Action Mask 在随机/确定性前向与 evaluate_actions 中严格一致且梯度健康。"""
    from algorithms.ppo.ppo_trainer import PPOTrainer
    from envs.JSBSim.tasks.singlecombat_task import load_lowlevel_policy

    low, _ = weights
    args = get_config().parse_args(SMALL + ["--policy-loss", "spo", "--clip-param", "0.2"])
    args.keep_interface = metadata(parse_config(HOLD_SCENARIO), load_lowlevel_policy(low))
    obs_space = spaces.Box(-10.0, 10.0, (22,))
    act_space = spaces.MultiDiscrete([6, 6, 4])
    policy = PPOPolicy(args, obs_space, act_space, device=CPU)

    # 验证初始 KEEP 偏置仍为三轴统一 0.40。
    for head in policy.actor.act.action_outs:
        assert head.logits_net.bias.softmax(0)[-1].item() == pytest.approx(INITIAL_KEEP_PROB)

    # 强行把高度头非 KEEP 档位 0 的偏置拉到 +15，确认锁定时仍以 100% 概率选 KEEP(5)。
    with torch.no_grad():
        policy.actor.act.action_outs[0].logits_net.bias[0] = 15.0

    obs = np.zeros((4, 22), dtype=np.float32)
    obs[0, ALTITUDE_LOCK_OBS_INDEX] = 14.0 / 15.0
    obs[2, ALTITUDE_LOCK_OBS_INDEX] = 1.0 / 15.0
    rnn_a = np.zeros((4, *policy.actor.state_shape), dtype=np.float32)
    rnn_c = np.zeros((4, *policy.critic.state_shape), dtype=np.float32)
    masks = np.ones((4, 1), dtype=np.float32)

    for deterministic in (True, False):
        for _ in range(10):
            actions, log_probs, _ = policy.actor(obs, rnn_a, masks, deterministic=deterministic)
            assert int(actions[0, 0]) == 5 and int(actions[2, 0]) == 5
            assert int(actions[1, 0]) == 0 and int(actions[3, 0]) == 0
            eval_lp, entropy = policy.actor.evaluate_actions(obs, rnn_a, actions, masks)
            torch.testing.assert_close(eval_lp, log_probs, rtol=0, atol=1e-5)
            assert torch.isfinite(entropy).all()

    # 跑一次完整 SPO 更新，确认锁定/未锁定混合批次下损失与梯度均有限。
    trainer = PPOTrainer(args, device=CPU)
    values, actions, log_probs, _, _ = policy.get_actions(obs, rnn_a, rnn_c, masks)
    advantages = np.array([[1.0], [-0.5], [0.2], [-0.8]], dtype=np.float32)
    returns = values.detach().cpu().numpy() + advantages
    sample = (
        obs,
        actions.detach().cpu().numpy(),
        masks,
        log_probs.detach().cpu().numpy(),
        advantages,
        returns,
        values.detach().cpu().numpy(),
        rnn_a,
        rnn_c,
    )
    pl, vl, el, ratio, a_grad, c_grad = trainer.ppo_update(policy, sample)
    assert all(np.isfinite(x) for x in (pl.item(), vl.item(), el.item(), a_grad, c_grad))
    assert torch.isfinite(ratio).all()


def test_keep_hold_rollout_1v1_and_astra_integration(weights, tmp_path, monkeypatch):
    """验证 HierarchySelfplayKeepHold 训练满足 >=15 步间隔、支持 1v1 评测（含双 KEEP 对打）与 Astra 识别。"""
    from dogfight2.follow_simulation import model_scenario
    from experiments.partial_observability_gru_eval import load_base_eval_module
    from scripts import run_agent_app as app

    low, ref = weights

    def hold_env(scenario_name, max_ep_steps=20):
        env = SingleCombatEnv(scenario_name, lowlevel_actor_path=str(low))
        for cond in env.task.termination_conditions:
            if hasattr(cond, "max_steps"):
                cond.max_steps = max_ep_steps
        return env

    cli = (
        f"--env-name SingleCombat --scenario-name {HOLD_SCENARIO} "
        "--use-selfplay --selfplay-algorithm mix_pfsp --policy-loss spo "
        "--n-rollout-threads 4 --n-choose-opponents 4 --log-interval 1 --eval-interval 1 "
        "--save-interval 1 --num-env-steps 160 --buffer-size 20 --num-mini-batch 1 --ppo-epoch 1 "
        "--data-chunk-length 4 --use-eval --n-eval-rollout-threads 1 --eval-episodes 4"
    ).split() + SMALL + ["--lowlevel-actor-path", str(low), "--keep-opponent-dir", str(ref)]
    args = parse_args(cli, get_config())
    hold_dir = tmp_path / "keep_hold_run"
    hold_dir.mkdir()
    torch.manual_seed(args.seed)

    train_envs = DummyVecEnv([lambda: hold_env(HOLD_SCENARIO, 20)] * 4)
    eval_envs = DummyVecEnv([lambda: hold_env(HOLD_SCENARIO, 4)])
    try:
        runner = SelfplayJSBSimRunner(dict(
            all_args=args, envs=train_envs, eval_envs=eval_envs,
            device=CPU, render_mode="txt", run_dir=hold_dir,
        ))
        assert runner.obs_space.shape == (22,)
        assert list(runner.act_space.nvec) == [6, 6, 4]
        runner.run()

        # 验证 rollout 期间所有锁定步的高度动作均为 KEEP(5)，且同局内任意两次非 KEEP 高度写入间隔 >= 15 步。
        alt_lock = runner.buffer.obs[:-1, :, 0, ALTITUDE_LOCK_OBS_INDEX] > 1e-6
        alt_act = runner.buffer.actions[:, :, 0, 0]
        if np.any(alt_lock):
            assert np.all(alt_act[alt_lock] == KEEP[0])
        for env_i in range(alt_act.shape[1]):
            writes = np.flatnonzero(alt_act[:, env_i] != KEEP[0])
            if len(writes) >= 2:
                # 同一局内（masks 全为 1）的相邻两次非 KEEP 高度写入间隔必 >= 15 步。
                for prev_t, next_t in zip(writes[:-1], writes[1:]):
                    if np.all(runner.buffer.masks[prev_t + 1:next_t + 1, env_i, 0, 0] > 0):
                        assert next_t - prev_t >= 15
        assert "keep_altitude_locked_rate" in runner.latest_metrics
        assert (hold_dir / "keep_final.json").is_file()
    finally:
        train_envs.close()
        eval_envs.close()

    # 准备一份第一组无锁 [6,6,4] 权重，验证 model_scenario 区分、1v1 对端到端及 KeepHold vs Keep 同场对战。
    hold_actor = hold_dir / "actor_latest.pt"
    assert model_scenario(hold_actor) == HOLD_SCENARIO

    base_dir = tmp_path / "keep_base_run"
    base_dir.mkdir()
    base_args = get_config().parse_args(SMALL)
    from envs.JSBSim.tasks.singlecombat_task import load_lowlevel_policy
    base_args.keep_interface = metadata(parse_config(SCENARIO), load_lowlevel_policy(low))
    base_policy = PPOPolicy(base_args, spaces.Box(-10.0, 10.0, (21,)), spaces.MultiDiscrete([6, 6, 4]))
    base_policy.save_model_config(base_dir)
    base_actor = base_dir / "actor_latest.pt"
    torch.save(base_policy.actor.state_dict(), base_actor)
    assert model_scenario(base_actor) == SCENARIO

    module = load_base_eval_module()
    monkeypatch.setattr(module, "SAVE_ACMI", False)
    monkeypatch.setattr(module, "SAVE_PLOTS", False)
    ev = short_env()
    try:
        frozen = module.load_lowlevel_policy(CPU, actor_path=low)
        a_hold = module.load_controller("actor_a", hold_actor, HOLD_SCENARIO, frozen, CPU)
        b_direct = module.load_controller("actor_b", ref / "actor_latest.pt", "1v1/NoWeapon/Selfplay", None, CPU)
        b_base = module.load_controller("actor_b", base_actor, SCENARIO, frozen, CPU)
        assert a_hold.obs_dim == 22 and a_hold.keep_altitude_hold_s == pytest.approx(3.0)
        assert a_hold.actor._keep_alt_lock_obs_index == ALTITUDE_LOCK_OBS_INDEX

        # 1) KeepHold vs 端到端
        module.validate_setup(ev, [a_hold, b_direct])
        rows_direct = [module.run_episode(i, ev, a_hold, b_direct, tmp_path) for i in range(2)]
        assert len(rows_direct) == 2

        # 2) KeepHold（第二组）vs Keep（第一组）直接同场对照
        module.validate_setup(ev, [a_hold, b_base])
        rows_h2h = [module.run_episode(i, ev, a_hold, b_base, tmp_path) for i in range(2)]
        report_h2h = module.build_summary(rows_h2h, tmp_path, controllers={"actor_a": a_hold, "actor_b": b_base})
        assert report_h2h["keep_comparison"]["pairs"] == 1
    finally:
        ev.close()

    # 3) Astra 离线仿真直接识别并加载 KeepHold 模型
    astra_out = tmp_path / "astra_keep_hold"
    assert app.main([
        "--actor-path", str(hold_actor), "--lowlevel-actor-path", str(low),
        "--local", "--offline", "--duration-sec", "1", "--output-dir", str(astra_out),
    ]) == 0
    assert len((astra_out / "steps.jsonl").read_text(encoding="utf-8").splitlines()) == 5
