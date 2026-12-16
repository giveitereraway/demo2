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
from envs.JSBSim.tasks.keep_targets import KEEP, SCENARIO, TargetState, grid, random_fraction
from envs.JSBSim.tasks.singlecombat_task import LOWLEVEL_ACT_SPACE
from envs.JSBSim.utils.utils import parse_config
from envs.env_wrappers import DummyVecEnv
from experiments.keep_pairing import paired_summary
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
    np.testing.assert_allclose(state.update([4, 7, 4], sim), [.15, np.deg2rad(10), .2])
    np.testing.assert_allclose(state.target, [5150., 8., 308.])
    sim.now = .2
    sim.values = [5050., 2., 250.]
    obs = state.observation(np.arange(15), sim)
    np.testing.assert_array_equal(obs, state.observation(np.arange(15), sim))
    np.testing.assert_allclose(obs[15:], [.1, np.deg2rad(6), 58/340., 1/6., 1/6., 1/6.])
    np.testing.assert_allclose(state.update([7, 4, 5], sim), [.1, 0., 58/340.])
    np.testing.assert_allclose(state.last_change, [0., -6., 0.])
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
        assert list(run.act_space.nvec) == [8, 10, 6]
        assert get_num_action_heads(run.act_space) == 3
        assert [s["step"] for s in run.direct_pool.manifest["snapshots"]] == [24, 50, 75]
        for head in run.policy.actor.act.action_outs:
            assert head.logits_net.bias.softmax(0)[-1].item() == pytest.approx(.7)
        assert all(not p.requires_grad for a in run.direct_pool.actors for p in a.parameters())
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
        with pytest.raises(ValueError, match="完成训练"):
            module.load_controller("actor_a", first / path.name, SCENARIO, frozen, CPU)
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
        with torch.no_grad():
            next(b.actor.parameters()).add_(1.)
            next(frozen.parameters()).add_(1.)
        with pytest.raises(ValueError, match="基线"):
            module.validate_setup(ev, [a, b])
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
