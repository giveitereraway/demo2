"""V2 单机环境与验证回归测试，不调用训练循环。"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from envs.JSBSim.core.catalog import Catalog as c
from envs.JSBSim.envs.singlecontrol_env import SingleControlEnv
from envs.JSBSim.reward_functions.heading_agile_v2_reward import HeadingAgileV2Reward as Reward
from envs.JSBSim.tasks.heading_agile_v2_task import (
    CASES, CURRENT, ERRORS, SCENARIO, TARGET, validation_case, write_target,
)
from runner.heading_agile_v2 import command_metrics, record_tracking_best
from runner.jsbsim_runner import JSBSimRunner
from scripts.train.train_jsbsim import get_config, make_eval_env, make_train_env, parse_args


ACTION = np.array([[20, 20, 20, 15]])


def arguments(*options):
    return parse_args(["--env-name", "SingleControl", "--scenario-name", SCENARIO,
                       "--n-rollout-threads", "1", "--n-eval-rollout-threads", "1",
                       "--use-eval", *options], get_config())


@pytest.fixture
def env():
    instance = SingleControlEnv(SCENARIO)
    instance.seed(2026)
    try:
        yield instance
    finally:
        instance.close()


def test_monotone_and_penalties():
    assert Reward.components(0, 0, 0, 0, 200)[0] == pytest.approx(1.)
    for axis in range(3):
        args = [45, 100, 24, 60, 220]
        values = []
        for error in (0, 5, 10, 20, 35, 45, 100, 450, 900):
            args[axis] = error
            values.append(Reward.components(*args)[0])
            args[axis] *= -1
            assert Reward.components(*args)[0] == pytest.approx(values[-1])
        assert np.all(np.diff(values) < 0)
    assert Reward.components(0, 450, 0, 0, 220)[0] == pytest.approx(0.552)
    assert Reward.components(0, 0, 0, 0, 150)[0] == pytest.approx(0.875)
    assert Reward.components(0, 0, 0, 0, 120)[0] == pytest.approx(0.5)
    assert Reward.components(0, 0, 0, 110, 200)[1][3] > Reward.components(45, 0, 0, 60, 200)[1][3]


def test_interface_keep_and_zero(env):
    obs = env.reset()
    assert obs.shape == (1, 12) and env.time_interval == 0.2
    np.testing.assert_array_equal(env.action_space.nvec, [41, 41, 41, 30])
    sim = env.agents[env.ego_ids[0]]
    np.testing.assert_allclose(sim.get_property_values(ERRORS), env.task.offsets, atol=1e-6)
    bounds = ([4000, 10000], [170, 320])
    write_target(sim, (359, 450, -500), *bounds)
    old = sim.get_property_values(TARGET)
    assert old[2] == 170
    assert sim.get_property_value(c.delta_heading) == pytest.approx(-1)
    write_target(sim, (0, None, 0), *bounds)
    assert sim.get_property_value(c.target_altitude_ft) == old[1]
    write_target(sim, (None, 0, None), *bounds)
    np.testing.assert_allclose(sim.get_property_values(ERRORS), 0, atol=1e-6)


def test_stage_and_step_stride_survive_reset(env, monkeypatch):
    # 此用例只测普通指令的时长范围，连续回合另测。
    monkeypatch.setattr(env.config, "v2_stream_probability", 0.0)
    task = env.task
    task.step_stride = 32
    for stage, start in enumerate((0, 5_000_000, 15_000_000, 20_000_000, 60_000_000)):
        task.total_steps = start
        env.reset()
        assert task.stage == stage
        assert len(task.case) <= min(stage + 1, 3)
        low, high = env.config.v2_curriculum[stage]["duration_s"]
        assert low <= task.deadline * env.time_interval <= high
        env.step(ACTION)
        env.reset()
        assert task.total_steps == start + 32


def test_late_stage_partial_updates_and_bounds(env):
    env.reset()
    env.current_step = 20
    sim = env.agents[env.ego_ids[0]]
    env.task.total_steps = 60_000_000
    kinds = set()
    partial = False
    for _ in range(120):
        old = sim.get_property_values(TARGET)
        env.task.new_command(env, sim)
        new = sim.get_property_values(TARGET)
        kinds.add(env.task.case)
        assert 4000 <= new[1] * 0.3048 <= 10000
        assert 170 <= new[2] <= 320
        for i, offset in enumerate(env.task.offsets):
            if offset is None:
                partial = True
                assert old[i] == new[i] and "HAV"[i] not in env.task.case
    assert partial and len(kinds) == 8


def test_switch_rewards_old_target_observes_new_target(env, monkeypatch):
    env.reset()
    sim = env.agents[env.ego_ids[0]]
    bounds = ([4000, 10000], [170, 320])
    write_target(sim, (45, 450, 0), *bounds)
    env.task.deadline = 1
    monkeypatch.setattr(env.task, "new_command", lambda e, s: write_target(s, (0, 0, 0), *bounds))
    obs, reward, done, info = env.step(ACTION)
    assert not done.item() and not info["v2_early"]
    assert abs(info["v2_errors"][1]) > 400
    roll, speed = sim.get_property_values([c.attitude_roll_rad, c.velocities_u_mps])
    expected = Reward.components(*info["v2_errors"], np.degrees(roll), speed)[0]
    assert reward.item() == pytest.approx(expected)
    np.testing.assert_allclose(obs[0, :3], 0, atol=1e-7)


def test_stable_switch_requires_speed_and_respects_fixed_duration(env):
    env.reset()
    task = env.task
    task.fixed, task.earliest, task.deadline = False, 1, 60
    sim = env.agents[env.ego_ids[0]]
    for step in range(1, 12):
        env.current_step = step
        write_target(sim, (0, 0, -15 if step == 5 else 0), [4000, 10000], [100, 400])
        if step == 10:
            task.fixed = True
        if step == 11:
            task.fixed = False
        _, done, info = task.finish_step(env, {})
        assert not done
        assert ("v2_errors" in info) == (step == 11)
    assert info["v2_early"]


def test_validation_balance_and_seed():
    cases = [validation_case(2026, i) for i in range(576)]
    assert len(set(row[0] for row in cases)) == 64
    assert tuple(row[1] for row in cases[:9]) == CASES
    assert len(set(row[2] for row in cases if row[1] == "HAV")) == 8
    for initial, _, (_, altitude, speed) in cases:
        assert 4000 <= initial[1] * 0.3048 + altitude <= 10000
        assert 170 <= initial[2] * 0.3048 + speed <= 320
    assert arguments().eval_episodes == 576
    with pytest.raises(SystemExit):
        parse_args(["--env-name", "SingleControl", "--scenario-name", SCENARIO,
                    "--heading-error-limits", "10", "100"], get_config())
    with pytest.raises(SystemExit):
        arguments("--eval-episodes", "32")
    with pytest.raises(SystemExit):
        arguments("--heading-error-limits", "10", "100")


@pytest.mark.parametrize("mode", [[], ["--heading-measurement-noise"], ["--heading-mixed-degradation"]])
def test_fixed_validation_and_reseed(mode):
    vec = make_eval_env(arguments(*mode))
    try:
        env = vec.envs[0]
        initial = vec.reset(seeds=[2026])
        state = env.agents[env.ego_ids[0]].get_property_values(CURRENT)
        for step in range(1, 61):
            _, _, done, infos = vec.step(ACTION[None])
            assert done.item() == (step == 60)
            assert ("heading_tracking_errors" in infos[0]) == (step == 60)
        assert infos[0]["v2_case"] == "hold" and infos[0]["heading_tracking_timeout"]
        assert env.task.case == "H7"
        np.testing.assert_allclose(env.agents[env.ego_ids[0]].get_property_values(CURRENT), state)
        np.testing.assert_allclose(vec.reset(seeds=[2026]), initial)
        assert env.task.case == "hold"
    finally:
        vec.close()


def test_parallel_validation_assignment(env):
    for rank in range(4):
        env.task.configure_evaluation(env, rank, 4)
        env.seed(2026 + rank)
        for index in range(rank, 36, 4):
            expected, case, offsets = validation_case(2026, index)
            assert env.task.eval_initial() == expected
            assert (env.task.case, env.task.offsets) == (case, offsets)


def test_safety_before_timeout(env):
    env.task.configure_evaluation(env, 0, 1)
    env.seed(2026)
    env.reset()
    env.task.termination_conditions[2].altitude_limit = 20000
    _, _, done, info = env.step(ACTION)
    assert done.item() and not info.get("heading_tracking_timeout", False)
    assert "heading_tracking_errors" in info


def test_direction_metrics_and_tracking_best(tmp_path):
    segments = [dict(v2_stage=3, v2_errors=[0, 0, v], v2_offsets=[0, 0, v], v2_early=False)
                for v in (34, -68)]
    metrics = command_metrics(segments, [10, 100, 24])
    assert metrics["v2_accel_mae_mps"] == 34 and metrics["v2_decel_mae_mps"] == 68
    saves = []
    runner = SimpleNamespace(all_args=arguments(), save_dir=tmp_path, save_checkpoint=saves.append)
    episodes = [dict(v2_case=case, heading_tracking_timeout=True, heading_tracking_errors=[0, 50, 0])
                for case in CASES]
    episodes[-1]["heading_tracking_errors"] = [0, 101, 0]
    assert record_tracking_best(runner, 1, episodes)["v2_eval_HAV_joint_rate"] == 0
    episodes[-1]["heading_tracking_errors"] = [0, 100, 0]
    record_tracking_best(runner, 2, episodes)
    episodes[-1]["heading_tracking_errors"] = [0, 0, 0]
    record_tracking_best(runner, 3, episodes)
    episodes[0]["heading_tracking_timeout"] = False
    record_tracking_best(runner, 4, episodes)
    assert saves == ["tracking_best"] * 3
    assert json.loads((tmp_path / "heading_tracking_best.json").read_text())["env_steps"] == 3


def test_runner_eval_only(tmp_path):
    args = arguments("--eval-episodes", "9", "--buffer-size", "2",
                     "--policy-loss", "spo", "--memory-encoder", "igru")
    envs, evaluation = make_train_env(args), make_eval_env(args)
    try:
        runner = JSBSimRunner(dict(all_args=args, envs=envs, eval_envs=evaluation,
                                   device="cpu", render_mode="txt", run_dir=tmp_path))
        assert np.isfinite(runner.eval(0))
        best = json.loads((tmp_path / "heading_tracking_best.json").read_text())
        assert best["episodes"] == 9 and best["stream_episodes"] == 1
        assert "v2_stream_score" in best["metrics"]
        first = json.loads((tmp_path / "heading_first_target.json").read_text())
        assert first["eval_episodes"] == 9
        assert first["pass_rate"] == pytest.approx(best["metrics"]["v2_eval_joint_rate"])
        assert (tmp_path / "actor_tracking_best.pt").is_file()
        assert not (tmp_path / "actor_latest.pt").exists()
    finally:
        evaluation.close()
        envs.close()
