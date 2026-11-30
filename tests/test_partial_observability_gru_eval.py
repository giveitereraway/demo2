import numpy as np
import pytest

from experiments.partial_observability_gru_eval import (
    AO_INDEX,
    DISTANCE_INDEX,
    MIXED_DEGRADATION_CONFIGS,
    RELATIVE_FEATURE_SLICE,
    RELATIVE_CONDITIONS,
    TA_INDEX,
    DegradationConfig,
    ObservationDegrader,
    action_continuity_metrics,
    plot_episode_reward_curves,
    plot_summaries,
    resolve_actor_path,
    scenario_config_path,
    trailing_moving_average,
    validate_experiment_design,
)


def make_obs(relative_value: float = 1.0) -> np.ndarray:
    obs = np.zeros(15, dtype=np.float32)
    obs[RELATIVE_FEATURE_SLICE] = relative_value
    obs[AO_INDEX] = 0.5
    obs[TA_INDEX] = 1.0
    obs[DISTANCE_INDEX] = relative_value
    return obs


def test_no_degradation_keeps_observation_unchanged():
    obs = make_obs()
    degrader = ObservationDegrader(DegradationConfig(), np.random.default_rng(1))
    degrader.reset(obs)

    actual = degrader.transform(obs)

    np.testing.assert_allclose(actual, obs)
    assert degrader.actual_dropout_rate == 0.0


def test_full_dropout_holds_last_valid_relative_observation():
    initial = make_obs(relative_value=1.0)
    updated = make_obs(relative_value=2.0)
    degrader = ObservationDegrader(
        DegradationConfig(dropout_probability=1.0),
        np.random.default_rng(2),
    )
    degrader.reset(initial)

    actual = degrader.transform(updated)

    np.testing.assert_allclose(
        actual[RELATIVE_FEATURE_SLICE], initial[RELATIVE_FEATURE_SLICE]
    )
    assert degrader.actual_dropout_rate == 1.0


def test_one_step_delay_returns_previous_relative_observation():
    initial = make_obs(relative_value=1.0)
    first = make_obs(relative_value=2.0)
    second = make_obs(relative_value=3.0)
    degrader = ObservationDegrader(
        DegradationConfig(delay_steps=1),
        np.random.default_rng(3),
    )
    degrader.reset(initial)

    first_output = degrader.transform(first)
    second_output = degrader.transform(second)

    np.testing.assert_allclose(
        first_output[RELATIVE_FEATURE_SLICE], initial[RELATIVE_FEATURE_SLICE]
    )
    np.testing.assert_allclose(
        second_output[RELATIVE_FEATURE_SLICE], first[RELATIVE_FEATURE_SLICE]
    )


def test_noise_is_reproducible_and_only_changes_configured_features():
    obs = make_obs(relative_value=1.0)
    config = DegradationConfig(
        angle_noise_std_deg=5.0,
        range_noise_std_m=300.0,
    )
    first = ObservationDegrader(config, np.random.default_rng(4))
    second = ObservationDegrader(config, np.random.default_rng(4))
    first.reset(obs)
    second.reset(obs)

    first_output = first.transform(obs)
    second_output = second.transform(obs)

    np.testing.assert_allclose(first_output, second_output)
    np.testing.assert_allclose(first_output[:9], obs[:9])
    assert first_output[AO_INDEX] != pytest.approx(obs[AO_INDEX])
    assert first_output[TA_INDEX] != pytest.approx(obs[TA_INDEX])
    assert first_output[DISTANCE_INDEX] != pytest.approx(obs[DISTANCE_INDEX])
    np.testing.assert_allclose(first_output[[9, 10, 14]], obs[[9, 10, 14]])


def test_mixed_degradation_increases_from_e1_to_e3():
    conditions = {
        condition.condition_id: condition for condition in RELATIVE_CONDITIONS
    }
    assert tuple(conditions) == ("E0", "E1", "E2", "E3")
    assert conditions["E0"].degradation == DegradationConfig()
    configs = [conditions[item_id].degradation for item_id in ("E1", "E2", "E3")]
    assert configs == [
        MIXED_DEGRADATION_CONFIGS[item_id] for item_id in ("E1", "E2", "E3")
    ]
    assert len({conditions[item_id].sensor_seed_group for item_id in ("E1", "E2", "E3")}) == 1

    fields = (
        "dropout_probability",
        "delay_steps",
        "angle_noise_std_deg",
        "range_noise_std_m",
    )
    for config in configs:
        assert config.dropout_probability > 0
        assert config.delay_steps > 0
        assert config.angle_noise_std_deg > 0
        assert config.range_noise_std_m > 0
    for field in fields:
        values = [getattr(config, field) for config in configs]
        assert values == sorted(values)

    validate_experiment_design()


def test_action_continuity_metrics_detect_large_jump():
    actions = [
        np.array([0.0, 0.0, 0.0, 0.5]),
        np.array([0.1, 0.0, 0.0, 0.5]),
        np.array([0.5, 0.0, 0.0, 0.5]),
    ]

    metrics = action_continuity_metrics(actions)

    assert metrics["actor_a_action_total_variation"] == pytest.approx(0.25)
    assert metrics["actor_a_large_action_jump_rate"] == pytest.approx(0.5)
    assert metrics["actor_a_action_second_difference"] == pytest.approx(0.3)


def test_trailing_moving_average_uses_available_recent_episodes():
    actual = trailing_moving_average([1.0, 2.0, 4.0, 8.0], window=2)

    np.testing.assert_allclose(actual, [1.0, 1.5, 3.0, 6.0])


def test_actor_directory_resolves_actor_latest(tmp_path):
    actor_path = tmp_path / "wandb" / "run" / "files" / "actor_latest.pt"
    actor_path.parent.mkdir(parents=True)
    actor_path.write_bytes(b"checkpoint")

    assert resolve_actor_path(tmp_path) == actor_path.resolve()


def test_core_selfplay_scenario_exists():
    path = scenario_config_path("1v1/NoWeapon/Selfplay")

    assert path.is_file()
    assert path.name == "Selfplay.yaml"


def test_summary_plot_accepts_advantage_confidence_interval(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    import experiments.partial_observability_gru_eval as module

    monkeypatch.setattr(module, "SAVE_PLOTS", True)
    monkeypatch.setattr(module, "PLOT_DPI", 40)
    summaries = []
    for index, condition_id in enumerate(
        ("E0", "E1", "E2", "E3", "E4", "E5", "E6")
    ):
        value = 0.4 + index * 0.01
        summaries.append(
            {
                "condition_id": condition_id,
                "actor_a_win_rate": value,
                "actor_a_avg_reward": value * 10.0,
                "win_score": value,
                "win_score_ci_low": value - 0.05,
                "win_score_ci_high": value + 0.05,
                "advantage_window_occupancy": value,
                "advantage_window_occupancy_ci_low": value - 0.05,
                "advantage_window_occupancy_ci_high": value + 0.05,
                "actor_a_mean_ao_deg": 30.0,
                "mean_distance_m": 3000.0,
                "actor_a_action_total_variation": 0.2,
            }
        )

    paths = plot_summaries(summaries, tmp_path)

    assert len(paths) == 1
    assert all(path.is_file() for path in paths)


def test_episode_reward_curves_include_all_degradation_levels(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    import experiments.partial_observability_gru_eval as module

    monkeypatch.setattr(module, "SAVE_PLOTS", True)
    monkeypatch.setattr(module, "PLOT_DPI", 40)
    monkeypatch.setattr(module, "REWARD_MOVING_AVERAGE_WINDOW", 2)
    rows = []
    for condition_id in ("E0", "E1", "E2", "E3", "E4", "E5", "E6"):
        for episode, reward in enumerate((1.0, 2.0, 3.0)):
            rows.append(
                {
                    "condition_id": condition_id,
                    "episode": episode,
                    "actor_a_reward": reward,
                }
            )

    paths = plot_episode_reward_curves(rows, tmp_path)

    assert [path.name for path in paths] == [
        "episode_reward_curves.png",
        "episode_reward_curves_smoothed.png",
    ]
    assert all(path.is_file() for path in paths)


def test_use_artillery_cli_flags_and_mutual_exclusion():
    from experiments.partial_observability_gru_eval import parse_cli_args

    assert parse_cli_args([]).use_artillery is None
    assert parse_cli_args(["--use-artillery"]).use_artillery is True
    assert parse_cli_args(["--use-artillery", "true"]).use_artillery is True
    assert parse_cli_args(["--use-artillery", "false"]).use_artillery is False
    assert parse_cli_args(["--no-use-artillery"]).use_artillery is False
    with pytest.raises(SystemExit):
        parse_cli_args(["--use-artillery", "--no-use-artillery"])


def test_main_applies_artillery_override_in_ownship_mode_and_records_config(
    tmp_path, monkeypatch
):
    import json
    from types import SimpleNamespace
    import experiments.partial_observability_gru_eval as module

    monkeypatch.setattr(module, "SAVE_ACMI", False)
    monkeypatch.setattr(module, "SAVE_PLOTS", False)

    actor_file = tmp_path / "actor_latest.pt"
    actor_file.write_bytes(b"checkpoint")

    observed_artillery = []

    class DummySim:
        is_alive = True
        is_crash = False
        is_shotdown = False
        bloods = 90.0

        def get_position(self):
            return np.zeros(3, dtype=np.float64)

    class DummyTask:
        use_artillery = False

        def normalize_action(self, env, agent_id, action):
            return np.zeros(4, dtype=np.float32)

    class DummyEnv:
        ego_ids = ["A0100"]
        enm_ids = ["B0100"]
        num_agents = 2
        time_interval = 0.2

        def __init__(self, scenario_name):
            self.config = SimpleNamespace(task="singlecombat", use_artillery=False)
            self.task = DummyTask()
            self.agents = {"A0100": DummySim(), "B0100": DummySim()}
            self.current_step = 0

        def seed(self, seed):
            observed_artillery.append((self.config.use_artillery, self.task.use_artillery))

        def step(self, actions):
            self.current_step += 1
            obs = np.zeros((2, 15), dtype=np.float32)
            rewards = np.zeros((2, 1), dtype=np.float32)
            dones = np.ones((2, 1), dtype=bool)
            return obs, rewards, dones, {}

        def close(self):
            pass

    class DummyController:
        is_hierarchical = False
        is_tactical = False

        def __init__(self, name):
            self.name = name

        def reset(self):
            pass

        def act(self, obs, env=None, agent_id=None):
            return np.array([20, 20, 20, 15], dtype=np.float32)

    fake_base = SimpleNamespace(
        torch=SimpleNamespace(manual_seed=lambda seed: None),
        resolve_device=lambda name: "cpu",
        load_lowlevel_policy=lambda device: None,
        load_controller=lambda name, *args: DummyController(name),
        SingleCombatEnv=DummyEnv,
        validate_setup=lambda env, controllers: None,
        reset_eval_env=lambda env: np.zeros((2, 15), dtype=np.float32),
        relative_state_metrics=lambda a, b: {
            "distance_m": 2000.0,
            "actor_a_ao_deg": 10.0,
            "actor_a_ta_deg": 20.0,
            "actor_b_ao_deg": 160.0,
            "actor_b_ta_deg": 170.0,
        },
        append_metric_history=lambda history, metrics: [
            history.setdefault(k, []).append(v) for k, v in metrics.items()
        ],
        status_name=lambda sim: "alive",
        initial_state_row=lambda env, a, b: {"init_distance_m": 5000.0},
        summarize_relative_history=lambda history: {"final_distance_m": 2000.0},
        decide_winner=lambda *args: "tie",
    )
    monkeypatch.setattr(module, "load_base_eval_module", lambda: fake_base)

    out_dir = tmp_path / "out_artillery_on"
    module.main(
        [
            "--actor-a-path", str(actor_file),
            "--actor-b-path", str(actor_file),
            "--episodes", "1",
            "--quick",
            "--use-artillery",
            "--output-dir", str(out_dir),
        ]
    )

    saved_config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_config["use_artillery"] is True
    assert observed_artillery == [(True, True), (True, True)]

    # 校验 --compare-result 对不同火炮开关结果的拦截，以及对旧归档缺省字段的向后兼容。
    legacy_dir = tmp_path / "legacy_result"
    legacy_dir.mkdir()
    legacy_config = dict(saved_config)
    del legacy_config["use_artillery"]
    (legacy_dir / "config.json").write_text(json.dumps(legacy_config), encoding="utf-8")
    (legacy_dir / "all_episodes.csv").write_text(
        (out_dir / "all_episodes.csv").read_text(encoding="utf-8-sig"),
        encoding="utf-8-sig",
    )
    loaded_legacy_cfg, _ = module.load_reward_result(legacy_dir)
    assert loaded_legacy_cfg["use_artillery"] is False
    with pytest.raises(ValueError, match="use_artillery"):
        module.plot_saved_model_rewards(
            {"armed": out_dir, "legacy_unarmed": legacy_dir},
            None,
            tmp_path / "compare_out",
        )


def test_apply_artillery_setting_enables_gun_damage_in_real_jsbsim_env():
    pytest.importorskip("jsbsim")
    from envs.JSBSim.envs.singlecombat_env import SingleCombatEnv
    from experiments.partial_observability_gru_eval import apply_artillery_setting

    env = SingleCombatEnv("1v1/NoWeapon/Selfplay")
    try:
        assert apply_artillery_setting(env, None) is False
        assert apply_artillery_setting(env, True) is True
        assert env.config.use_artillery is True
        assert env.task.use_artillery is True

        # 将蓝方置于红方正前方约 1.1 km 同高度追尾包线内（AO≈0°，R≈1.1 km <= 3 km），验证火炮实际扣血。
        env.reset()
        red_state = env.agents["A0100"].init_state.copy()
        blue_state = env.agents["B0100"].init_state.copy()
        red_state.update({"ic_lat_geod_deg": 60.0, "ic_long_gc_deg": 120.0, "ic_psi_true_deg": 0.0})
        blue_state.update({"ic_lat_geod_deg": 60.01, "ic_long_gc_deg": 120.0, "ic_psi_true_deg": 0.0})
        env.agents["A0100"].reload(red_state)
        env.agents["B0100"].reload(blue_state)
        env.task.reset(env)

        env.step(np.array([[20, 20, 20, 15], [20, 20, 20, 15]], dtype=np.int64))
        assert env.agents["B0100"].bloods < 100.0

        # 切换为关闭火炮后重置，同样动作下血量保持 100。
        assert apply_artillery_setting(env, False) is False
        env.reset()
        env.agents["A0100"].reload(red_state)
        env.agents["B0100"].reload(blue_state)
        env.task.reset(env)
        env.step(np.array([[20, 20, 20, 15], [20, 20, 20, 15]], dtype=np.int64))
        assert env.agents["B0100"].bloods == pytest.approx(100.0)
    finally:
        env.close()
