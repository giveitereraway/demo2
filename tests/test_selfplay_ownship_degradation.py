from types import SimpleNamespace

import numpy as np
import pytest

from config import get_config
from envs.JSBSim.envs.selfplay_observation import (
    HIERARCHY_SELFPLAY_SCENARIO,
    JOINT_DEGRADATION_MAX_LEVEL,
    JOINT_TRAIN_PROBABILITIES,
    OWN_SHIP_TRAIN_PROBABILITIES,
    TACTICAL_SELFPLAY_SCENARIO,
    OwnshipObservationDegrader,
    SelfplayJointDegradationEnv,
    SelfplayOwnshipDegradationEnv,
    validate_unarmed_selfplay,
)
from envs.JSBSim.envs.singlecombat_env import RADAR_DEGRADATION_SPECS, RadarDegradationSpec
from experiments.partial_observability_gru_eval import (
    joint_conditions,
    ownship_conditions,
    parse_cli_args,
    radar_conditions,
)
from scripts.train.train_jsbsim import make_eval_env, make_train_env, parse_args as parse_train_args


def test_ownship_degradation_holds_and_delays_only_ownship_state():
    initial = np.arange(15, dtype=np.float32) / 10
    clean = OwnshipObservationDegrader(0, initial, np.random.default_rng(1))
    np.testing.assert_array_equal(clean.transform(initial), initial)

    draws = iter([1.0, 0.0, 1.0, 1.0])
    rng = SimpleNamespace(
        random=lambda: next(draws),
        normal=lambda mean, std, size: np.full(size, mean + std),
    )
    degraded = OwnshipObservationDegrader(2, initial, rng)
    frames = [initial + i for i in range(1, 5)]
    outputs = [degraded.transform(frame) for frame in frames]

    # 两步延迟先输出初始观测，丢帧使第一帧测量再保持一步。
    np.testing.assert_array_equal(outputs[0][:9], initial[:9])
    np.testing.assert_array_equal(outputs[1][:9], initial[:9])
    np.testing.assert_allclose(outputs[2][:9], frames[0][:9] + 0.03)
    np.testing.assert_array_equal(outputs[3][:9], outputs[2][:9])
    for output, frame in zip(outputs, frames):
        np.testing.assert_array_equal(output[9:], frame[9:])
    assert degraded.actual_dropout_rate == 0.25


def test_ownship_degradation_requires_artillery_disabled():
    validate_unarmed_selfplay(SimpleNamespace(task="singlecombat", use_artillery=False))
    with pytest.raises(ValueError):
        validate_unarmed_selfplay(SimpleNamespace(task="singlecombat", use_artillery=True))


def test_ownship_full_suite_increases_each_factor_and_keeps_quick_mode():
    conditions = ownship_conditions(quick=False)
    assert [condition.condition_id for condition in conditions] == [f"E{i}" for i in range(7)]
    specs = [condition.degradation for condition in conditions]
    assert [spec.delay_steps for spec in specs] == list(range(7))
    assert [spec.dropout_probability for spec in specs] == pytest.approx([i / 10 for i in range(7)])
    assert [spec.noise_std for spec in specs] == pytest.approx([0, 0.01, 0.03, 0.05, 0.07, 0.09, 0.11])
    assert ownship_conditions(quick=True) == (conditions[0], conditions[2])
    assert len(OWN_SHIP_TRAIN_PROBABILITIES) == 3


def test_radar_conditions_use_training_specs_and_increase_through_e5():
    radar = radar_conditions(quick=False)
    assert [c.condition_id for c in radar] == [f"E{i}" for i in range(6)]
    assert all(c.radar_level == i and c.ownship_level is None for i, c in enumerate(radar))
    assert tuple(c.degradation for c in radar) == (
        *RADAR_DEGRADATION_SPECS[:3],
        RadarDegradationSpec(0.30, 3, 300, 5, 90, 9),
        RadarDegradationSpec(0.40, 4, 400, 7, 120, 12),
        RadarDegradationSpec(0.50, 5, 500, 9, 150, 15),
    )
    assert radar_conditions(quick=True) == (radar[0], radar[2])


def test_joint_conditions_keep_e0_to_e4_and_quick_mode():
    joint = joint_conditions(quick=False)
    expected_ids = [f"E{i}" for i in range(JOINT_DEGRADATION_MAX_LEVEL + 1)]
    assert [c.condition_id for c in joint] == expected_ids
    assert all(c.ownship_level == i and c.radar_level == i for i, c in enumerate(joint))
    assert joint_conditions(quick=True) == (joint[0], joint[2])
    assert len(JOINT_TRAIN_PROBABILITIES) == 3

    cli = parse_cli_args(["--degradation-mode", "joint", "--degrade-both", "--quick"])
    assert cli.degradation_mode == "joint"
    assert cli.degrade_both is True
    assert cli.quick is True


def test_joint_degradation_cli_validation_and_mutual_exclusion():
    base_cli = [
        "--env-name", "SingleCombat",
        "--algorithm-name", "ppo",
        "--scenario-name", "1v1/NoWeapon/Selfplay",
        "--use-selfplay",
        "--policy-loss", "spo",
        "--memory-encoder", "igru",
        "--selfplay-joint-degradation",
    ]
    parsed = parse_train_args(base_cli, get_config())
    assert parsed.selfplay_joint_degradation is True
    assert parsed.policy_loss == "spo"
    assert parsed.memory_encoder == "igru"

    with pytest.raises(SystemExit):
        parse_train_args(base_cli + ["--selfplay-ownship-degradation"], get_config())
    with pytest.raises(SystemExit):
        parse_train_args(base_cli + ["--combat-radar-degradation"], get_config())
    parsed_hier = parse_train_args(
        [
            "--env-name", "SingleCombat",
            "--algorithm-name", "ppo",
            "--scenario-name", HIERARCHY_SELFPLAY_SCENARIO,
            "--use-selfplay",
            "--policy-loss", "spo",
            "--memory-encoder", "igru",
            "--selfplay-joint-degradation",
        ],
        get_config(),
    )
    assert parsed_hier.selfplay_joint_degradation is True

    with pytest.raises(SystemExit):
        parse_train_args(
            [
                "--env-name", "SingleCombat",
                "--algorithm-name", "ppo",
                "--scenario-name", "1v1/ShootMissile/HierarchySelfplay",
                "--use-selfplay",
                "--selfplay-joint-degradation",
            ],
            get_config(),
        )


def test_joint_degradation_env_rejects_invalid_scenario_or_level():
    with pytest.raises(ValueError):
        SelfplayJointDegradationEnv("1v1/ShootMissile/HierarchySelfplay")
    with pytest.raises(ValueError):
        SelfplayJointDegradationEnv("1v1/NoWeapon/Selfplay", degradation_level=JOINT_DEGRADATION_MAX_LEVEL + 1)


def test_joint_degradation_env_step_perturbs_both_ownship_and_radar_obs():
    pytest.importorskip("jsbsim")
    env = SelfplayJointDegradationEnv("1v1/NoWeapon/Selfplay", degradation_level=2)
    env.seed(2026)
    try:
        obs0 = env.reset()
        assert obs0.shape == (2, 15)
        cached_a = env.get_obs()
        cached_b = env.get_obs()
        for agent_id in env.agents:
            np.testing.assert_array_equal(cached_a[agent_id], cached_b[agent_id])

        # 连续推进数步越过 E2 的 2 步时延后，验证本机与敌机雷达观测均被退化且无 NaN。
        action = np.array([[20, 20, 20, 15], [20, 20, 20, 15]], dtype=np.int64)
        for _ in range(6):
            obs, _, _, _ = env.step(action)
            assert np.isfinite(obs).all()
        assert all(env.get_enemy_radar_track(agent_id) is not None for agent_id in env.agents)
        assert len(env._ownship_degraders) == 2
    finally:
        env.close()


@pytest.mark.parametrize(("scenario", "action"), [
    (TACTICAL_SELFPLAY_SCENARIO, np.zeros((2, 1), dtype=np.int64)),
    (HIERARCHY_SELFPLAY_SCENARIO, np.array([[1, 3, 2], [1, 3, 2]], dtype=np.int64)),
])
@pytest.mark.parametrize(("flag", "env_type", "has_radar"), [
    ("--selfplay-ownship-degradation", SelfplayOwnshipDegradationEnv, False),
    ("--selfplay-joint-degradation", SelfplayJointDegradationEnv, True),
])
def test_tactical_selfplay_ownship_degradation_stays_in_high_level_obs(scenario, action, flag, env_type, has_radar):
    args = parse_train_args([
        "--env-name", "SingleCombat", "--scenario-name", scenario,
        "--use-selfplay", "--use-eval", "--n-rollout-threads", "1", "--n-eval-rollout-threads", "1",
        "--policy-loss", "spo", "--memory-encoder", "igru", flag,
    ], get_config())
    train_env = make_train_env(args)
    try:
        assert isinstance(train_env.envs[0], env_type)
        assert train_env.envs[0].degradation_level is None
        assert train_env.reset().shape == (1, 2, 15)
    finally:
        train_env.close()

    eval_env = make_eval_env(args)
    env = eval_env.envs[0]
    lowlevel_ownship = []
    hook = env.task.lowlevel_policy.register_forward_pre_hook(
        lambda _, inputs: lowlevel_ownship.append(inputs[0][0, 3:].copy())
    )
    try:
        assert isinstance(env, env_type)
        assert env.degradation_level == 2
        obs = env.reset()
        ownship_changed = False
        for _ in range(6):
            task_obs = np.stack([env.task.get_obs(env, agent_id) for agent_id in env.agents])
            np.testing.assert_array_equal(obs[:, 9:], task_obs[:, 9:])
            ownship_changed |= not np.allclose(obs[:, :9], task_obs[:, :9])
            lowlevel_ownship.clear()
            obs, _, _, _ = env.step(action)
            np.testing.assert_allclose(lowlevel_ownship, task_obs[:, :9], atol=1e-7)
        assert ownship_changed
        for agent_id in env.agents:
            get_track = getattr(env, "get_enemy_radar_track", None)
            assert (get_track is not None and get_track(agent_id) is not None) == has_radar
    finally:
        hook.remove()
        eval_env.close()


@pytest.mark.parametrize(
    ("eval_scenario", "tactical_scenario", "family", "is_shoot"),
    [
        ("1v1/NoWeapon/Selfplay", "1v1/NoWeapon/TacticalHierarchySelfplay", "NoWeapon", False),
        ("1v1/DodgeMissile/Selfplay", "1v1/DodgeMissile/TacticalHierarchySelfplay", "DodgeMissile", False),
        ("1v1/ShootMissile/Selfplay", "1v1/ShootMissile/TacticalHierarchySelfplay", "ShootMissile", True),
    ],
)
def test_eval_1v1_actor_controller_matches_task_single_source_and_isolates_lowlevel_ownship(
    monkeypatch, eval_scenario, tactical_scenario, family, is_shoot
):
    """验证 1v1.py 单源复用任务战术映射（含 DodgeMissile 导弹感知），且低层不受高层本机退化污染。"""
    pytest.importorskip("jsbsim")
    import torch
    from experiments.partial_observability_gru_eval import load_base_eval_module

    eval_mod = load_base_eval_module()
    eval_env = eval_mod.SingleCombatEnv(eval_scenario)
    task_env = eval_mod.SingleCombatEnv(tactical_scenario)
    try:
        eval_env.seed(42)
        task_env.seed(42)
        eval_env.reset()
        task_env.reset()
        for uid in eval_env.agents:
            task_env.agents[uid].reload(eval_env.agents[uid].init_state.copy())
        eval_obs = eval_env._pack(eval_env.get_obs())
        agent_id = eval_env.ego_ids[0]

        if family in {"DodgeMissile", "ShootMissile"}:
            ego = eval_env.agents[agent_id]
            ego_pos = ego.get_position()
            fake_missile = SimpleNamespace(
                get_position=lambda: ego_pos + np.array([2500.0, 600.0, 0.0], dtype=np.float32),
                get_velocity=lambda: np.array([-550.0, -100.0, 0.0], dtype=np.float32),
            )
            monkeypatch.setattr(eval_env.agents[agent_id], "check_missile_warning", lambda: fake_missile)
            monkeypatch.setattr(task_env.agents[agent_id], "check_missile_warning", lambda: fake_missile)

        seen_high_obs = []
        seen_low_obs = []

        class StubHighActor:
            state_shape = (1, 8)

            def __call__(self, obs_batch, rnn_states, masks, deterministic=True):
                seen_high_obs.append(np.asarray(obs_batch[0]).copy())
                out = np.array([[6, 1] if is_shoot else [6]], dtype=np.int64)
                return torch.from_numpy(out), None, torch.from_numpy(rnn_states)

        class StubLowActor:
            state_shape = (1, 8)

            def __call__(self, obs_batch, rnn_states, masks, deterministic=True):
                seen_low_obs.append(np.asarray(obs_batch[0]).copy())
                out = np.array([[20, 20, 20, 15]], dtype=np.int64)
                return torch.from_numpy(out), None, torch.from_numpy(rnn_states)

        controller = eval_mod.ActorController(
            name="actor_a",
            path=eval_mod.REPO_ROOT / "dummy.pt",
            scenario_name=tactical_scenario,
            task_name=task_env.config.task,
            family=family,
            is_hierarchical=True,
            is_tactical=True,
            is_shoot=is_shoot,
            obs_dim=eval_obs.shape[1],
            actor_action_dim=2 if is_shoot else 1,
            actor=StubHighActor(),
            lowlevel_policy=StubLowActor(),
            device=torch.device("cpu"),
        )
        controller.reset()

        # 逐动作对比 1v1.py 与真实战术 Task 输出的 3 维底层指令严格一致。
        for action_id in range(12):
            ctrl_delta = controller._tactical_action_to_delta_control(eval_env, agent_id, action_id)
            task_delta = task_env.task._tactical_action_to_delta_control(task_env, agent_id, action_id)
            np.testing.assert_allclose(ctrl_delta, task_delta, atol=1e-6)

        # 对传入的高层观测前 9 维施加剧烈扰动，验证高层吃到退化观测而低层仍接收干净本机状态。
        clean_task_obs = eval_env.task.get_obs(eval_env, agent_id).astype(np.float32)
        degraded_obs = clean_task_obs.copy()
        degraded_obs[:9] = np.linspace(-3.0, 3.0, 9, dtype=np.float32)
        controller.act(degraded_obs, env=eval_env, agent_id=agent_id)

        np.testing.assert_allclose(seen_high_obs[-1][:9], degraded_obs[:9], atol=1e-6)
        np.testing.assert_allclose(seen_low_obs[-1][3:12], clean_task_obs[:9], atol=1e-6)
    finally:
        eval_env.close()
        task_env.close()
