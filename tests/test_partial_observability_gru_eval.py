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


def test_mixed_heading_mode_uses_40_40_20_weights_without_tail_chase():
    pytest.importorskip("gymnasium")
    from collections import Counter
    from experiments.partial_observability_gru_eval import load_base_eval_module

    base = load_base_eval_module()
    assert base.MIXED_HEADING_MODES == ("head_on", "crossing", "random")
    assert base.MIXED_HEADING_WEIGHTS == pytest.approx((0.4, 0.4, 0.2))

    rng = np.random.default_rng(2026)
    total = 5000
    counts = Counter(
        base.sample_heading_pair(rng, 45.0, {"heading_mode": "mixed", "heading_noise_deg": 20.0})[2]
        for _ in range(total)
    )
    assert "tail_chase" not in counts
    assert set(counts) == {"head_on", "crossing", "random"}
    assert counts["head_on"] / total == pytest.approx(0.4, abs=0.03)
    assert counts["crossing"] / total == pytest.approx(0.4, abs=0.03)
    assert counts["random"] / total == pytest.approx(0.2, abs=0.03)

    # 显式指定 tail_chase 时仍保留独立模式可用。
    _, _, explicit_mode = base.sample_heading_pair(rng, 45.0, {"heading_mode": "tail_chase"})
    assert explicit_mode == "tail_chase"


def test_random_initial_state_altitude_margin_and_distance_in_both_scripts():
    pytest.importorskip("gymnasium")
    from types import SimpleNamespace
    import experiments.partial_observability_gru_eval as po_eval

    base = po_eval.load_base_eval_module()
    assert base.RANDOM_INITIAL_STATE_CONFIG["altitude_ft"] == [18000.0, 26000.0]
    assert base.RANDOM_INITIAL_STATE_CONFIG["altitude_difference_ft"] == [-2000.0, 2000.0]
    assert base.RANDOM_INITIAL_STATE_CONFIG["distance_m"] == [4576.0, 6576.0]
    assert base.RANDOM_INITIAL_STATE_CONFIG["heading_mode"] == "mixed"
    assert base.DEFAULT_DISTANCE_BY_FAMILY == {
        "NoWeapon": [4576.0, 6576.0],
        "DodgeMissile": [18000.0, 22000.0],
        "ShootMissile": [18000.0, 22000.0],
    }

    assert po_eval.RANDOM_INITIAL_STATE_CONFIG["altitude_ft"] == [18000.0, 26000.0]
    assert po_eval.RANDOM_INITIAL_STATE_CONFIG["altitude_difference_ft"] == [-2000.0, 2000.0]
    assert po_eval.RANDOM_INITIAL_STATE_CONFIG["distance_m"] == [4576.0, 6576.0]
    assert po_eval.RANDOM_INITIAL_STATE_CONFIG["heading_mode"] == "mixed"

    po_eval.configure_base_module(base)
    dummy_env = SimpleNamespace(
        np_random=np.random.default_rng(7),
        center_lon=120.0,
        center_lat=60.0,
        center_alt=0.0,
    )
    for _ in range(200):
        states, extra = base.sample_random_initial_states(dummy_env, [{}, {}])
        assert extra["init_geometry_mode"] in {"head_on", "crossing", "random"}
        assert 4576.0 <= extra["sampled_horizontal_distance_m"] <= 6576.0
        for state in states:
            assert 17000.0 <= state["ic_h_sl_ft"] <= 27000.0


def test_1v1_distance_adapts_by_task_family_and_preserves_overrides(tmp_path):
    pytest.importorskip("gymnasium")
    import experiments.partial_observability_gru_eval as po_eval

    base = po_eval.load_base_eval_module()

    # 1. 未显式覆盖 distance_m 时，NoWeapon 自动用近距 [4576, 6576]，带导弹族用中距 [18000, 22000]。
    no_weapon_cfg = base.resolve_random_initial_state_config("singlecombat")
    dodge_cfg = base.resolve_random_initial_state_config("singlecombat_dodge_missile")
    shoot_cfg = base.resolve_random_initial_state_config("singlecombat_shoot")
    assert no_weapon_cfg["distance_m"] == [4576.0, 6576.0]
    assert dodge_cfg["distance_m"] == [18000.0, 22000.0]
    assert shoot_cfg["distance_m"] == [18000.0, 22000.0]

    # 2. 仅覆盖 heading_mode 时，仍按任务族自动适配对应默认距离。
    args = base.build_arg_parser().parse_args(
        ["--random-initial-state-config-json", '{"heading_mode": "head_on"}']
    )
    base.apply_cli_args(args)
    resolved_shoot = base.resolve_random_initial_state_config(
        "singlecombat_shoot",
        base.RANDOM_INITIAL_STATE_CONFIG,
        explicit_distance=base._RANDOM_DISTANCE_EXPLICITLY_SET,
    )
    resolved_noweapon = base.resolve_random_initial_state_config(
        "singlecombat",
        base.RANDOM_INITIAL_STATE_CONFIG,
        explicit_distance=base._RANDOM_DISTANCE_EXPLICITLY_SET,
    )
    assert resolved_shoot["heading_mode"] == "head_on"
    assert resolved_shoot["distance_m"] == [18000.0, 22000.0]
    assert resolved_noweapon["distance_m"] == [4576.0, 6576.0]

    # 3. 显式传入 distance_m 时，不被任务族默认覆盖。
    args = base.build_arg_parser().parse_args(
        ["--random-initial-state-config-json", '{"distance_m": [4576.0, 6576.0]}']
    )
    base.apply_cli_args(args)
    resolved_explicit = base.resolve_random_initial_state_config(
        "singlecombat_shoot",
        base.RANDOM_INITIAL_STATE_CONFIG,
        explicit_distance=base._RANDOM_DISTANCE_EXPLICITLY_SET,
    )
    assert resolved_explicit["distance_m"] == [4576.0, 6576.0]

    # 4. 用户手动修改顶部 distance_m 为非默认值时，自动适配不覆盖手动设置。
    manual_cfg = dict(base.RANDOM_INITIAL_STATE_CONFIG)
    manual_cfg["distance_m"] = [9000.0, 12000.0]
    assert base.resolve_random_initial_state_config("singlecombat_shoot", manual_cfg)["distance_m"] == [
        9000.0,
        12000.0,
    ]


def test_1v1_top_level_defaults_not_overwritten_by_cli(tmp_path):
    pytest.importorskip("gymnasium")
    import experiments.partial_observability_gru_eval as po_eval

    base = po_eval.load_base_eval_module()
    actor_a = tmp_path / "a.pt"
    actor_b = tmp_path / "b.pt"
    out_dir = tmp_path / "out"
    custom_init = {"A0100": {"ic_h_sl_ft": 21000.0, "ic_u_fps": 820.0}}

    base.ACTOR_A_PATH = actor_a
    base.ACTOR_B_PATH = actor_b
    base.OUTPUT_DIR = out_dir
    base.CUSTOM_INITIAL_STATES = custom_init

    args = base.build_arg_parser().parse_args([])
    base.apply_cli_args(args)
    assert base.ACTOR_A_PATH == actor_a.resolve()
    assert base.ACTOR_B_PATH == actor_b.resolve()
    assert base.OUTPUT_DIR == out_dir.resolve()
    assert base.CUSTOM_INITIAL_STATES == custom_init

    # 命令行显式传入 JSON 字符串时可正常覆盖顶部字典配置。
    args_override = base.build_arg_parser().parse_args(
        ["--custom-initial-states-json", '{"B0100": {"ic_h_sl_ft": 19500.0}}']
    )
    base.apply_cli_args(args_override)
    assert base.CUSTOM_INITIAL_STATES == {"B0100": {"ic_h_sl_ft": 19500.0}}


def test_workers_cli_flags_and_worker_command_construction(tmp_path):
    from experiments.partial_observability_gru_eval import (
        build_condition_worker_command,
        parse_cli_args,
    )

    assert parse_cli_args([]).workers is None
    assert parse_cli_args(["--workers", "6"]).workers == 6
    with pytest.raises(SystemExit):
        parse_cli_args(["--workers", "0"])
    with pytest.raises(SystemExit):
        parse_cli_args(["--worker-child"])
    with pytest.raises(SystemExit):
        parse_cli_args(["--condition-index", "-1", "--worker-child"])

    snapshot = {
        "actor_a_path": str(tmp_path / "a.pt"),
        "actor_b_path": str(tmp_path / "b.pt"),
        "actor_a_scenario_name": "1v1/NoWeapon/Selfplay",
        "actor_b_scenario_name": "1v1/NoWeapon/Selfplay",
        "eval_scenario_name": "1v1/NoWeapon/Selfplay",
        "num_episodes_per_condition": 500,
        "device": "cpu",
        "degrade_both": False,
        "reward_smooth_method": "moving_average",
        "reward_moving_average_window": 50,
        "reward_gaussian_sigma": None,
    }
    cmd = build_condition_worker_command(
        3,
        tmp_path / "out",
        snapshot,
        degradation_mode="radar",
        ownship_degradation=False,
        quick_flag=False,
        artillery_override=True,
    )
    assert isinstance(cmd, list)
    assert all(isinstance(part, str) for part in cmd)
    assert "--workers" in cmd and cmd[cmd.index("--workers") + 1] == "1"
    assert "--condition-index" in cmd and cmd[cmd.index("--condition-index") + 1] == "3"
    assert "--worker-child" in cmd
    assert "--degradation-mode" in cmd and cmd[cmd.index("--degradation-mode") + 1] == "radar"
    assert "--use-artillery" in cmd and cmd[cmd.index("--use-artillery") + 1] == "true"
    assert "--reward-window" in cmd and cmd[cmd.index("--reward-window") + 1] == "50"
    assert "--degrade-both" not in cmd
    assert "--quick" not in cmd


def test_parallel_workers_matches_serial_and_uses_shell_false(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import experiments.partial_observability_gru_eval as module

    monkeypatch.setattr(module, "SAVE_ACMI", False)
    monkeypatch.setattr(module, "SAVE_PLOTS", False)

    actor_file = tmp_path / "actor_latest.pt"
    actor_file.write_bytes(b"checkpoint")
    thread_calls = []

    class DummySim:
        is_alive = True
        is_crash = False
        is_shotdown = False
        bloods = 100.0

        def __init__(self, pos):
            self._pos = np.asarray(pos, dtype=np.float64)
            self.enemies = []

        def get_position(self):
            return self._pos.copy()

        def get_property_values(self, props):
            return [6000.0, 200.0, 0.0, 0.0, 200.0][: len(props)]

    class DummyTask:
        use_artillery = False

        def get_obs(self, env, agent_id):
            return np.zeros(15, dtype=np.float32)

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
            sim_a = DummySim([0.0, 0.0, 6000.0])
            sim_b = DummySim([5000.0, 0.0, 6000.0])
            sim_a.enemies = [sim_b]
            sim_b.enemies = [sim_a]
            self.agents = {"A0100": sim_a, "B0100": sim_b}
            self.current_step = 0

        def seed(self, seed):
            pass

        def step(self, actions):
            self.current_step += 1
            obs = np.zeros((2, 15), dtype=np.float32)
            rewards = np.array([[12.5], [7.5]], dtype=np.float32)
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
        torch=SimpleNamespace(
            manual_seed=lambda seed: None,
            set_num_threads=lambda n: thread_calls.append(n),
        ),
        resolve_device=lambda name: SimpleNamespace(type="cpu", __str__=lambda self: "cpu"),
        load_lowlevel_policy=lambda device: None,
        load_controller=lambda name, *args: DummyController(name),
        SingleCombatEnv=DummyEnv,
        validate_setup=lambda env, controllers: None,
        reset_eval_env=lambda env: np.zeros((2, 15), dtype=np.float32),
        relative_state_metrics=lambda a, b: {
            "distance_m": 2000.0,
            "actor_a_ao_deg": 15.0,
            "actor_a_ta_deg": 25.0,
            "actor_b_ao_deg": 155.0,
            "actor_b_ta_deg": 165.0,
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

    serial_dir = tmp_path / "serial_out"
    module.main(
        [
            "--actor-a-path", str(actor_file),
            "--actor-b-path", str(actor_file),
            "--degradation-mode", "ownship",
            "--episodes", "2",
            "--quick",
            "--use-artillery", "true",
            "--device", "cpu",
            "--workers", "1",
            "--output-dir", str(serial_dir),
        ]
    )
    assert thread_calls == [1]

    invoked = []

    def fake_subprocess_run(cmd, **kwargs):
        assert isinstance(cmd, list)
        assert kwargs.get("shell") is False
        invoked.append(cmd)
        # 在同进程内执行子进程参数，验证 --worker-child 的端到端汇总一致性。
        script_index = cmd.index(str(module.Path(module.__file__).resolve()))
        module.main(cmd[script_index + 1 :])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(module.subprocess, "run", fake_subprocess_run)

    parallel_dir = tmp_path / "parallel_out"
    module.main(
        [
            "--actor-a-path", str(actor_file),
            "--actor-b-path", str(actor_file),
            "--degradation-mode", "ownship",
            "--episodes", "2",
            "--quick",
            "--use-artillery", "true",
            "--device", "cpu",
            "--workers", "2",
            "--output-dir", str(parallel_dir),
        ]
    )

    assert len(invoked) == 2
    serial_summary = json.loads((serial_dir / "summary.json").read_text(encoding="utf-8"))
    parallel_summary = json.loads((parallel_dir / "summary.json").read_text(encoding="utf-8"))
    assert parallel_summary["conditions"] == serial_summary["conditions"]
    assert (parallel_dir / "all_episodes.csv").read_text(encoding="utf-8-sig") == (
        serial_dir / "all_episodes.csv"
    ).read_text(encoding="utf-8-sig")
    # 校验串行与并行输出可直接通过 --compare-result 校验口径一致性。
    module.plot_saved_model_rewards(
        {"serial": serial_dir, "parallel": parallel_dir},
        None,
        tmp_path / "compare_out",
    )


def test_e0_only_cli_validation_and_baseline_result_integration(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import experiments.partial_observability_gru_eval as module

    assert module.parse_cli_args(["--e0-only"]).e0_only is True
    with pytest.raises(SystemExit):
        module.parse_cli_args(["--e0-only", "--quick"])
    with pytest.raises(SystemExit):
        module.parse_cli_args(["--e0-only", "--ownship-degradation"])
    with pytest.raises(SystemExit):
        module.parse_cli_args(
            ["--e0-only", "--model", "A", "a.pt", "--baseline-actor-path", "b.pt"]
        )

    monkeypatch.setattr(module, "SAVE_ACMI", False)
    monkeypatch.setattr(module, "SAVE_PLOTS", False)

    actor_file = tmp_path / "actor_latest.pt"
    actor_file.write_bytes(b"checkpoint")

    class DummySim:
        is_alive = True
        is_crash = False
        is_shotdown = False
        bloods = 100.0

        def __init__(self, pos):
            self._pos = np.asarray(pos, dtype=np.float64)
            self.enemies = []

        def get_position(self):
            return self._pos.copy()

        def get_property_values(self, props):
            return [6000.0, 200.0, 0.0, 0.0, 200.0][: len(props)]

    class DummyTask:
        use_artillery = False

        def get_obs(self, env, agent_id):
            return np.zeros(15, dtype=np.float32)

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
            sim_a = DummySim([0.0, 0.0, 6000.0])
            sim_b = DummySim([5000.0, 0.0, 6000.0])
            sim_a.enemies = [sim_b]
            sim_b.enemies = [sim_a]
            self.agents = {"A0100": sim_a, "B0100": sim_b}
            self.current_step = 0

        def seed(self, seed):
            pass

        def step(self, actions):
            self.current_step += 1
            return (
                np.zeros((2, 15), dtype=np.float32),
                np.array([[10.0], [8.0]], dtype=np.float32),
                np.ones((2, 1), dtype=bool),
                {},
            )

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
        torch=SimpleNamespace(manual_seed=lambda seed: None, set_num_threads=lambda n: None),
        resolve_device=lambda name: SimpleNamespace(type="cpu", __str__=lambda self: "cpu"),
        load_lowlevel_policy=lambda device: None,
        load_controller=lambda name, *args: DummyController(name),
        SingleCombatEnv=DummyEnv,
        validate_setup=lambda env, controllers: None,
        reset_eval_env=lambda env: np.zeros((2, 15), dtype=np.float32),
        relative_state_metrics=lambda a, b: {
            "distance_m": 2000.0,
            "actor_a_ao_deg": 15.0,
            "actor_a_ta_deg": 25.0,
            "actor_b_ao_deg": 155.0,
            "actor_b_ta_deg": 165.0,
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

    baseline_dir = tmp_path / "clean_baseline"
    module.main(
        [
            "--actor-a-path", str(actor_file),
            "--actor-b-path", str(actor_file),
            "--degradation-mode", "radar",
            "--e0-only",
            "--episodes", "2",
            "--use-artillery", "true",
            "--device", "cpu",
            "--output-dir", str(baseline_dir),
        ]
    )
    baseline_summary = json.loads((baseline_dir / "summary.json").read_text(encoding="utf-8"))
    baseline_config = json.loads((baseline_dir / "config.json").read_text(encoding="utf-8"))
    assert [c["condition_id"] for c in baseline_summary["conditions"]] == ["E0"]
    assert [c["condition_id"] for c in baseline_config["conditions"]] == ["E0"]

    model_dir = tmp_path / "model_eval"
    module.main(
        [
            "--actor-a-path", str(actor_file),
            "--actor-b-path", str(actor_file),
            "--degradation-mode", "radar",
            "--quick",
            "--episodes", "2",
            "--use-artillery", "true",
            "--device", "cpu",
            "--output-dir", str(model_dir),
        ]
    )
    # 校验 --e0-only 产出的目录可直接作为 --baseline-result 与多档位结果配对出图。
    monkeypatch.setattr(module, "SAVE_PLOTS", True)
    plot_path = module.plot_saved_model_rewards(
        {"ModelA": model_dir},
        baseline_dir,
        tmp_path / "compare_with_baseline",
    )
    assert plot_path is not None and plot_path.is_file()
    assert (tmp_path / "compare_with_baseline" / "plots" / "model_reward_curves_by_condition_smoothed.png").is_file()
