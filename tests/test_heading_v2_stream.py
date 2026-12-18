"""V2 连续指令、分层训练环境及独立评估接口的一致性检查。"""
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gymnasium import spaces

from algorithms.ppo.ppo_policy import PPOPolicy
from envs.JSBSim.envs.singlecombat_env import SingleCombatEnv
from envs.JSBSim.envs.singlecontrol_env import SingleControlEnv
from envs.JSBSim.tasks import keep_targets as keep
from envs.JSBSim.tasks.heading_agile_v2_task import CASES, ERRORS, SCENARIO, TARGET
from envs.JSBSim.tasks.heading_v2_stream import command_bank
from envs.JSBSim.tasks.singlecombat_task import LOWLEVEL_ACT_SPACE
from envs.JSBSim.utils.utils import parse_config
from runner.heading_agile_v2 import record_tracking_best, stream_metrics
from scripts.train.train_jsbsim import get_config, parse_args


@pytest.fixture
def single():
    env = SingleControlEnv(SCENARIO)
    env.seed(8081)
    try:
        yield env
    finally:
        env.close()


def test_command_bank():
    _, hold, dt, train, validation = command_bank()
    assert hold == 3 and dt == 0.2
    assert train.shape == (48, 1000, 3) and validation.shape == (16, 1000, 3)
    assert not set(map(bytes, train)).intersection(map(bytes, validation))
    for split in (train, validation):
        assert not split.flags.writeable
        for row in split:
            assert np.all(np.diff(np.flatnonzero(row[:, 0] != 5)) >= 15)
        for axis in (1, 2):
            assert np.any((split[:, :-1, axis] != keep.KEEP[axis]) &
                          (split[:, 1:, axis] != keep.KEEP[axis]))


def test_gate_and_stream_transition_order(single, monkeypatch):
    task = single.task
    assert single.config.v2_stream_probability == 0.30
    monkeypatch.setattr(single.config, "v2_stream_probability", 1.0)
    task.total_steps, task.step_stride = 19_999_968, 32
    single.reset()
    assert task.stream is None
    action = np.array([[20, 20, 20, 15]])
    single.step(action)
    assert task.stream is None
    obs = single.reset()
    assert task.stage == 3 and task.stream is not None
    assert np.shares_memory(task.stream.commands, command_bank()[3])
    sim = single.agents[single.ego_ids[0]]
    target = task.stream.state
    for i in range(30):
        np.testing.assert_allclose(obs[0, :3], target.error(keep.measurements(sim)), atol=1e-6)
        old = target.target.copy()
        obs, _, done, info = single.step(action)
        assert not done.item() and "v2_errors" not in info
        errors = old - keep.measurements(sim)
        errors[1] = (errors[1] + 180) % 360 - 180
        np.testing.assert_allclose(task.stream.errors[i], np.abs(errors[[1, 0, 2]]), atol=1e-4)
        heading, feet, speed = sim.get_property_values(TARGET)
        np.testing.assert_allclose([feet * .3048, heading, speed], target.target, atol=1e-6)
    assert task.total_steps == 20_000_000 + 32 * 30
    assert 4000 <= feet * .3048 <= 10000 and 170 <= speed <= 320


def test_validation_windows_and_reset(single):
    task = single.task
    task.configure_evaluation(single, 0, 1, 9)
    single.seed(2026)
    first = single.reset()
    task.eval_index = 9
    single.reset()
    assert single.max_steps == 150
    assert np.shares_memory(task.stream.commands, command_bank()[4])
    sim = single.agents[single.ego_ids[0]]
    for i in range(150):
        _, _, done, info = single.step(np.array([[20, 20, 20, 15]]))
        if done.item():
            break
    assert info["v2_stream_errors"].shape == (i + 1, 3)
    assert "heading_tracking_errors" not in info
    np.testing.assert_allclose(info["v2_stream_errors"][-1], np.abs(sim.get_property_values(ERRORS)), atol=1e-4)
    assert task.total_steps == 0 and info["v2_stream_length"] == 150
    single.seed(2026)
    np.testing.assert_allclose(single.reset(), first)
    assert single.max_steps == 60 and task.stream is None


def test_stream_score_and_safety(tmp_path):
    limits = np.array([10, 100, 24])
    stream = dict(v2_stream_length=150, v2_stream_errors=np.zeros((15, 3)))
    metrics = stream_metrics([stream], limits)
    assert metrics["v2_stream_score"] == pytest.approx(0.1)
    assert metrics["v2_stream_joint_rate"] == pytest.approx(0.1)
    assert metrics["v2_stream_safety_failure_rate"] == 1
    fixed = [dict(v2_case=case, heading_tracking_errors=[0, 0, 0], heading_tracking_timeout=True)
             for case in CASES]
    saves = []
    args = SimpleNamespace(heading_error_limits=limits.tolist(), heading_target_eval_seed=2026)
    runner = SimpleNamespace(save_dir=tmp_path, all_args=args, save_checkpoint=saves.append)
    for i, scale in enumerate([1, 0, 2]):
        stream.update(heading_tracking_timeout=True, v2_stream_errors=np.tile(scale * limits, (150, 1)))
        record_tracking_best(runner, i, fixed, [stream])
    saved = json.loads((tmp_path / "heading_tracking_best.json").read_text())
    assert saved["env_steps"] == 1 and saved["metrics"]["v2_tracking_score"] == pytest.approx(1)
    assert saves == ["tracking_best", "tracking_best"]


def test_bounded_target_and_legacy():
    cfg = parse_config(keep.V2_SCENARIO)
    limits = keep.target_limits(cfg)
    assert limits == keep.target_limits(parse_config(SCENARIO)) == ((4000, 10000), (170, 320))
    assert keep.target_limits(parse_config(keep.HOLD_SCENARIO)) is None
    sim = SimpleNamespace(t=0, values=[4100., 350., 180.])
    sim.get_sim_time = lambda: sim.t
    sim.get_property_values = lambda keys: sim.values
    old = keep.TargetState(keep.grid(cfg), sim, 3)
    v2 = keep.TargetState(keep.grid(cfg), sim, 3, limits=limits)
    for state in (v2, old):
        state.update([0, 4, 0], sim)
    np.testing.assert_allclose(old.target, [3200, 35, 112])
    np.testing.assert_allclose(v2.target, [4000, 35, 170])
    np.testing.assert_allclose(v2.last_change, [-100, 45, -10])
    sim.t = 2.8
    with pytest.raises(ValueError):
        v2.update([2, 5, 3], sim)
    sim.values = [9900., 358., 310.]
    v2.update([5, 3, 2], sim)
    np.testing.assert_allclose(v2.target, [4000, 5, 320])
    sim.t = 3.
    v2.update([4, 5, 3], sim)
    np.testing.assert_allclose(v2.target, [10000, 5, 320])
    sim.values = [3600., 33., 130.]
    initial = keep.TargetState(keep.grid(cfg), sim, 3, limits=limits)
    initial.update(keep.KEEP, sim)
    np.testing.assert_allclose(initial.target, [4000, 33, 170])


def test_train_env_matches_1v1(tmp_path, monkeypatch):
    """使用临时未训练权重，只执行推理。核对边界、锁、误差和四路执行器输出。"""
    duel = importlib.import_module("experiments.1v1")
    cpu = torch.device("cpu")
    small = "--hidden-size 16 --act-hidden-size 16 --recurrent-hidden-size 16 --memory-encoder igru".split()
    low_dir = tmp_path / "low"
    low_dir.mkdir()
    low_actor = low_dir / "actor_latest.pt"
    low = PPOPolicy(get_config().parse_args(small), spaces.Box(-10., 10., (12,)), LOWLEVEL_ACT_SPACE)
    low.save_model_config(low_dir)
    torch.save(low.actor.state_dict(), low_actor)
    frozen = duel.load_lowlevel_policy(cpu, actor_path=low_actor)
    cli = ["--env-name", "SingleCombat", "--scenario-name", keep.V2_SCENARIO,
           "--use-selfplay", "--combat-radar-degradation", *small]
    with pytest.raises(SystemExit):
        parse_args(cli, get_config())
    args = parse_args(cli + ["--lowlevel-actor-path", str(low_actor)], get_config())
    assert args.keep_interface["target_limits_m_mps"] == [[4000, 10000], [170, 320]]
    env = SingleCombatEnv(keep.V2_SCENARIO, lowlevel_actor_path=str(low_actor))
    try:
        policy = PPOPolicy(args, env.observation_space, env.action_space)
        policy.save_model_config(tmp_path)
        checkpoint = tmp_path / "actor_latest.pt"
        torch.save(policy.actor.state_dict(), checkpoint)
        with pytest.raises(ValueError, match="指纹不匹配"):
            duel.load_controller("actor_a", checkpoint, keep.HOLD_SCENARIO, frozen, cpu)
        ctrl = duel.load_controller("actor_a", checkpoint, keep.V2_SCENARIO, frozen, cpu)
        assert ctrl.keep_target_limits == env.task.target_limits and ctrl.obs_dim == 22
        env.seed(881)
        env.reset()
        for state in env.init_states:
            state.update(ic_h_sl_ft=4100 / 0.3048, ic_u_fps=180 / 0.3048)
        obs = env.reset()
        uid = env.ego_ids[0]
        sim = env.agents[uid]
        state = env.task.targets[uid]
        for i in range(31):
            action = [0 if i % 15 == 0 else 5, 4 if i % 2 else 0, 0 if i % 3 else 3]
            def choose(*args, **kwargs):
                return torch.tensor([action]), None, torch.as_tensor(ctrl.rnn_states)
            monkeypatch.setattr(ctrl.actor, "forward", choose)
            raw = ctrl.act(obs[0, :15], env, uid)
            actual = env.task.normalize_action(env, uid, action)
            np.testing.assert_allclose(actual, env.task._normalize_lowlevel_action(raw))
            np.testing.assert_allclose(ctrl.target_state.target, state.target)
            np.testing.assert_allclose(ctrl.target_state.last_change, state.last_change)
            assert ctrl.target_state.is_altitude_locked(sim) == state.is_altitude_locked(sim)
            assert state.target[0] == 4000 and 170 <= state.target[2] <= 320
            # 模拟器单独推进，避免对相同动作重复调用 normalize_action。
            sim.set_property_values(env.task.action_var, actual)
            for _ in range(env.agent_interaction_steps):
                sim.run()
            obs = env._pack(env.get_obs())
    finally:
        env.close()
