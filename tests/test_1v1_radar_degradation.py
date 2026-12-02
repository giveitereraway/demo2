import csv
import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from envs.JSBSim.envs.singlecombat_env import RadarDegradationSpec, RadarTrackDegrader
from envs.JSBSim.termination_conditions.timeout import Timeout
from experiments.partial_observability_gru_eval import load_base_eval_module, radar_conditions


@pytest.fixture
def evaluation(monkeypatch):
    module = load_base_eval_module()
    monkeypatch.setattr(module, "SAVE_ACMI", False)
    monkeypatch.setattr(module, "SAVE_PLOTS", False)
    return module


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class RecordingController:
    """记录真实环境交给策略的观测与导引几何，使用固定平飞动作。"""

    family = "NoWeapon"
    obs_dim = 15
    is_shoot = False

    def __init__(self, name, module):
        self.name = name
        self.module = module
        self.geometry_controller = module.ActorController.__new__(module.ActorController)
        self.reset()

    def reset(self):
        self.observations = []
        self.tracks = []
        self.geometries = []

    def act(self, obs, *, env, agent_id):
        self.observations.append(obs.copy())
        track = self.module._get_enemy_radar_track(env, agent_id)
        self.tracks.append(None if track is None else track.copy())
        self.geometries.append(self.geometry_controller._combat_geometry(env, agent_id))
        return np.array([20, 20, 20, 15], dtype=np.float32)


def test_radar_switch_accepts_bare_flag_and_explicit_boolean(evaluation):
    parser = evaluation.build_arg_parser()
    assert parser.parse_args([]).radar_degradation is False
    assert parser.parse_args(["--radar-degradation"]).radar_degradation is True
    assert parser.parse_args(["--radar-degradation", "true"]).radar_degradation is True
    assert parser.parse_args(["--radar-degradation", "false"]).radar_degradation is False


@pytest.mark.parametrize(
    ("cli_args", "expected"),
    [([], None), (["--use-artillery"], True), (["--use-artillery", "true"], True),
     (["--use-artillery", "false"], False)],
)
def test_artillery_cli_and_radar_worker_use_the_same_setting(evaluation, tmp_path, cli_args, expected):
    parser = evaluation.build_arg_parser()
    use_artillery = parser.parse_args(cli_args).use_artillery
    assert use_artillery is expected
    command = evaluation.build_radar_worker_command(0, tmp_path, use_artillery=use_artillery)
    assert parser.parse_args(command[3:]).use_artillery is expected


@pytest.mark.parametrize("fail_action", [False, True])
def test_radar_observation_and_tactical_geometry_share_track_and_restore_override(
    evaluation, fail_action
):
    """全丢帧冻结敌机旧航迹，异常返回也必须恢复决策前的覆盖。"""
    env = evaluation.SingleCombatEnv("1v1/NoWeapon/Selfplay")
    try:
        env.seed(7)
        evaluation.reset_eval_env(env)
        agent_id = env.ego_ids[0]
        initial_track = evaluation.extract_true_enemy_track(env, agent_id)
        degrader = RadarTrackDegrader(
            RadarDegradationSpec(dropout_probability=1.0), np.random.default_rng(11)
        )
        degrader.reset(initial_track)
        actions = np.array([[20, 20, 20, 15], [20, 20, 20, 15]])
        for _ in range(4):
            obs, _, _, _ = env.step(actions)
        clean_obs = obs[0].copy()
        controller = RecordingController("actor_a", evaluation)
        previous_overrides = {"other_agent": initial_track.copy()}
        env._radar_track_overrides = previous_overrides

        if fail_action:
            def fail(obs, **kwargs):
                raise RuntimeError("测试策略异常")

            controller.act = fail
            with pytest.raises(RuntimeError, match="测试策略异常"):
                evaluation.controller_action(controller, clean_obs, env, agent_id, degrader)
        else:
            evaluation.controller_action(controller, clean_obs, env, agent_id, degrader)
            np.testing.assert_array_equal(controller.tracks[0], initial_track)
            np.testing.assert_allclose(controller.observations[0][:9], clean_obs[:9])
            assert not np.allclose(controller.observations[0][9:], clean_obs[9:])
            expected_relative = initial_track[:2] - env.agents[agent_id].get_position()[:2]
            np.testing.assert_allclose(
                controller.geometries[0]["relative_xy"], expected_relative, atol=1e-3
            )
        assert env._radar_track_overrides is previous_overrides
    finally:
        env.close()


def test_radar_suite_main_pairs_initial_states_and_saves_reproducible_results(
    evaluation, monkeypatch, tmp_path
):
    """通过主入口验证六档目录、双方注入、换边和初态复用，以及关停后的 E0 一致性。"""
    env_type = evaluation.SingleCombatEnv

    def short_env(scenario):
        env = env_type(scenario)
        env.task.termination_conditions = [Timeout(SimpleNamespace(max_steps=8))]
        return env

    actor_a = RecordingController("actor_a", evaluation)
    actor_b = RecordingController("actor_b", evaluation)
    monkeypatch.setattr(evaluation, "SingleCombatEnv", short_env)
    monkeypatch.setattr(evaluation, "load_lowlevel_policy", lambda device: None)
    controllers = {"actor_a": actor_a, "actor_b": actor_b}
    monkeypatch.setattr(evaluation, "load_controller", lambda name, *args: controllers[name])
    sensor_streams = []

    def record_degrader(spec, rng):
        sensor_streams.append(rng.bit_generator.state)
        return RadarTrackDegrader(spec, rng)

    monkeypatch.setattr(evaluation, "RadarTrackDegrader", record_degrader)
    common_args = [
        "--actor-a-path", "actor_a.pt", "--actor-b-path", "actor_b.pt",
        "--num-episodes", "2", "--seed", "17", "--radar-seed", "91",
        "--device", "cpu", "--save-acmi", "false", "--save-plots", "false",
    ]
    result_dir = tmp_path / "radar"
    evaluation.main(common_args + ["--radar-degradation", "--output-dir", str(result_dir)])

    summary = json.loads((result_dir / "summary.json").read_text(encoding="utf-8"))
    conditions = radar_conditions(quick=False)
    assert [item["condition_id"] for item in summary["conditions"]] == [f"E{i}" for i in range(6)]
    assert summary["num_episodes"] == 12
    assert len(read_rows(result_dir / "all_episodes.csv")) == 12
    baseline = read_rows(result_dir / "E0/episodes.csv")
    initial_keys = [key for key in baseline[0] if key.startswith("init_") or "_init_" in key]
    for condition, item in zip(conditions, summary["conditions"]):
        rows = read_rows(result_dir / condition.condition_id / "episodes.csv")
        assert len(rows) == 2
        assert item["radar_parameters"] == asdict(condition.degradation)
        assert item["seed"] == 17 and item["radar_seed"] == 91
        assert rows[0]["actor_a_agent_id"] == "A0100"
        assert rows[1]["actor_a_agent_id"] == "B0100"
        for expected, actual in zip(baseline, rows):
            assert {key: actual[key] for key in initial_keys} == {
                key: expected[key] for key in initial_keys
            }

    # 双方在 E5 中均获得航迹覆盖，传感器没有遗留到已完成的对局之外。
    assert all(track is not None for track in actor_a.tracks + actor_b.tracks)
    assert sensor_streams[0] != sensor_streams[1]
    assert sensor_streams[:4] == sensor_streams[4:8]
    first_observations = [obs.copy() for obs in actor_a.observations + actor_b.observations]
    evaluation.main(common_args + ["--radar-degradation", "--output-dir", str(tmp_path / "repeat")])
    for first, repeated in zip(first_observations, actor_a.observations + actor_b.observations):
        np.testing.assert_array_equal(first, repeated)

    clean_dir = tmp_path / "clean"
    evaluation.main(common_args + ["--radar-degradation", "false", "--output-dir", str(clean_dir)])
    clean_rows = read_rows(clean_dir / "episodes.csv")
    for clean, e0 in zip(clean_rows, baseline):
        assert clean == {key: e0[key] for key in clean}
    assert all(track is None for track in actor_a.tracks + actor_b.tracks)

    # 模拟旧雷达参数。单档汇总缺失时，用总汇总恢复原始参数和种子。
    archived_parameters = asdict(RadarDegradationSpec(0.30, 3, 300, 4, 80, 8))
    summary["conditions"][3]["radar_parameters"] = archived_parameters
    evaluation.save_summary(summary, result_dir / "summary.json")
    (result_dir / "E3/summary.json").unlink()
    monkeypatch.setattr(evaluation, "RADAR_SENSOR_SEED", 999)
    monkeypatch.setattr(evaluation, "SEED", 999)
    restored = evaluation.plot_existing_results(result_dir)
    assert restored["conditions"][3]["radar_seed"] == 91
    assert restored["conditions"][3]["seed"] == 17
    assert restored["conditions"][3]["radar_degradation"] is True
    assert restored["conditions"][3]["radar_parameters"] == archived_parameters

    # 只有旧逐局 CSV 时，仍能补画图并保留档位号与种子。
    archived_dir = tmp_path / "archive" / "E6"
    archived_dir.mkdir(parents=True)
    archived_csv = (result_dir / "E5/episodes.csv").read_text(encoding="utf-8")
    (archived_dir / "episodes.csv").write_text(archived_csv.replace(",E5,5,", ",E6,6,"), encoding="utf-8")
    archived = evaluation.plot_existing_results(archived_dir)
    assert archived["condition_id"] == "E6"
    assert archived["radar_seed"] == 91
    assert archived["radar_parameters"] is None


def test_independent_igru_and_gru_lowlevel_policies_and_radar_summary_plots(
    evaluation, monkeypatch, tmp_path
):
    """验证 A/B 可分别加载 IGRU 与默认 GRU 低层控制器，且可生成跨 E0–E6 汇总图。"""
    import torch
    from gymnasium import spaces
    from algorithms.ppo.ppo_policy import PPOPolicy

    obs_space = spaces.Box(low=-10, high=10.0, shape=(12,))
    act_space = spaces.MultiDiscrete([41, 41, 41, 30])

    # 1. 构造一个 IGRU 低层权重 + model_config.json
    igru_dir = tmp_path / "lowlevel_igru"
    igru_dir.mkdir()
    igru_args = SimpleNamespace(
        lr=3e-4,
        gain=0.01,
        hidden_size="32 32",
        act_hidden_size="32",
        activation_id=1,
        use_feature_normalization=False,
        use_recurrent_policy=True,
        memory_encoder="igru",
        recurrent_hidden_size=32,
        recurrent_hidden_layers=1,
        use_prior=False,
        algorithm_name="ppo",
    )
    igru_policy = PPOPolicy(igru_args, obs_space, act_space, device=torch.device("cpu"))
    igru_path = igru_dir / "actor_latest.pt"
    torch.save(igru_policy.actor.state_dict(), igru_path)
    igru_policy.save_model_config(igru_dir)

    loaded_igru = evaluation.load_lowlevel_policy(torch.device("cpu"), actor_path=igru_path)
    assert loaded_igru.memory_encoder == "igru"
    assert loaded_igru.state_shape == (1, 32 + 12 + 1)

    # 2. 构造一个默认 GRU 低层权重（无 model_config.json）
    gru_path = tmp_path / "actor_heading_gru.pt"
    gru_actor = evaluation.PPOActor(
        evaluation.make_actor_args(use_prior=False), obs_space, act_space, device=torch.device("cpu")
    )
    torch.save(gru_actor.state_dict(), gru_path)
    loaded_gru = evaluation.load_lowlevel_policy(torch.device("cpu"), actor_path=gru_path)
    assert loaded_gru.memory_encoder == "gru"
    assert loaded_gru.state_shape == (1, 128)

    # 3. 验证 CLI 解析独立低层路径与回退行为
    args = evaluation.build_arg_parser().parse_args(
        [
            "--lowlevel-actor-path",
            str(gru_path),
            "--actor-a-lowlevel-actor-path",
            str(igru_path),
        ]
    )
    evaluation.apply_cli_args(args)
    assert evaluation.resolve_actor_lowlevel_path(evaluation.ACTOR_A_LOWLEVEL_ACTOR_PATH) == igru_path.resolve()
    assert evaluation.resolve_actor_lowlevel_path(evaluation.ACTOR_B_LOWLEVEL_ACTOR_PATH) == gru_path.resolve()

    # 4. 验证跨 E0–E6 汇总对比图生成
    monkeypatch.setattr(evaluation, "SAVE_PLOTS", True)
    fake_summaries = [
        {
            "condition_id": f"E{i}",
            "actor_a_win_rate": 0.4 + 0.05 * i,
            "actor_b_win_rate": 0.4 - 0.03 * i,
            "tie_rate": 0.2 - 0.02 * i,
            "actor_a_avg_reward": 1200.0 - 40.0 * i,
            "actor_b_avg_reward": 1150.0 - 90.0 * i,
            "avg_reward_margin": 50.0 + 50.0 * i,
            "actor_a_episode_mean_ao_avg_deg": 45.0 + i,
            "actor_b_episode_mean_ao_avg_deg": 50.0 + 2 * i,
            "actor_a_episode_mean_ta_avg_deg": 95.0 - i,
            "actor_b_episode_mean_ta_avg_deg": 88.0 - 2 * i,
            "actor_a_crash_rate": 0.01 * i,
            "actor_b_crash_rate": 0.02 * i,
            "actor_a_radar_dropout_rate": 0.07 * i,
        }
        for i in range(7)
    ]
    plot_paths = evaluation.plot_radar_summary(fake_summaries, tmp_path / "radar_plots")
    assert len(plot_paths) == 2
    assert all(path.is_file() for path in plot_paths)
    assert (tmp_path / "radar_plots" / "plots" / "plot_index.json").is_file()

    # 5. 验证 radar_levels 筛选和子进程 worker 命令构造
    assert evaluation.parse_radar_levels("0,2,5") == [0, 2, 5]
    evaluation.RADAR_LEVELS = [6]
    with pytest.raises(ValueError, match="不支持的雷达退化档位: 6"):
        evaluation.select_radar_conditions()
    evaluation.RADAR_LEVELS = [0, 3]
    assert [item.condition_id for item in evaluation.select_radar_conditions()] == ["E0", "E3"]
    cmd = evaluation.build_radar_worker_command(3, tmp_path / "out_parallel")
    assert "--radar-levels" in cmd and cmd[cmd.index("--radar-levels") + 1] == "3"
    assert "--workers" in cmd and cmd[cmd.index("--workers") + 1] == "1"
    assert "--radar-worker-child" in cmd
    assert "--actor-a-lowlevel-actor-path" in cmd
    assert "--actor-b-lowlevel-actor-path" in cmd
