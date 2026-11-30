from pathlib import Path

import numpy as np
import pytest

from experiments import heading_observation_degradation_eval as heading_eval
from experiments import partial_observability_gru_eval as po_eval


def test_defaults_are_500_episodes_and_20_window_moving_average():
    """验证单机与 1v1 脚本默认均为 500 局、20 局等权后向滑动平均，且支持切换高斯或关闭平滑。"""
    assert heading_eval.DEFAULT_NUM_SEEDS == 500
    assert po_eval.NUM_EPISODES_PER_CONDITION == 500
    assert po_eval.REWARD_SMOOTH_METHOD == "moving_average"
    assert po_eval.REWARD_MOVING_AVERAGE_WINDOW == 20
    assert [condition.name for condition in heading_eval.CONDITIONS] == [f"E{i}" for i in range(6)]

    default_args = heading_eval.parse_args(["--ppo-gru", "dummy_actor.pt"])
    assert default_args.num_seeds == 500
    assert default_args.reward_smooth == "moving_average"
    assert default_args.reward_window == 20
    assert default_args.reward_sigma is None

    gauss_args = heading_eval.parse_args([
        "--ppo-gru", "dummy_actor.pt",
        "--reward-smooth", "gaussian",
        "--reward-sigma", "2.5",
    ])
    assert gauss_args.reward_smooth == "gaussian"
    assert gauss_args.reward_sigma == pytest.approx(2.5)

    replot_args = heading_eval.parse_args(["--replot-dir", "saved_run"])
    assert replot_args.replot_dir == Path("saved_run")

    for bad_cli in (
        ["--ppo-gru", "dummy.pt", "--replot-dir", "saved_run"],
        ["--ppo-gru", "dummy.pt", "--reward-window", "0"],
        ["--ppo-gru", "dummy.pt", "--reward-sigma", "0"],
        ["--ppo-gru", "dummy.pt", "--reward-smooth", "invalid"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            heading_eval.parse_args(bad_cli)
        assert exc_info.value.code == 2


def test_gaussian_smooth_1d_preserves_constants_symmetry_and_short_series():
    """验证高斯平滑备选项的对称性、常数保值及短序列兼容性。"""
    constant = np.full(12, 42.5, dtype=np.float64)
    np.testing.assert_allclose(po_eval.gaussian_smooth_1d(constant, sigma=3.0), constant, atol=1e-12)

    impulse = np.array([0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0], dtype=np.float64)
    smoothed = po_eval.gaussian_smooth_1d(impulse, sigma=1.5)
    assert np.argmax(smoothed) == 3
    np.testing.assert_allclose(smoothed[:3], smoothed[6:3:-1], atol=1e-12)


def test_heading_outputs_both_combined_and_zoomed_smoothed_plots(tmp_path: Path, monkeypatch):
    """验证单机评估同时输出原图（原始细线+平滑粗线，统一 y 轴）与单独平滑图（各档独立适配 y 轴放大差异）。"""
    import matplotlib.pyplot as plt

    captured_figs = []
    real_close = plt.close
    monkeypatch.setattr(plt, "close", lambda fig: captured_figs.append(fig))

    episodes = {}
    models = ("ppo-gru", "spo-igru")
    for model_idx, model in enumerate(models):
        for cond_idx, condition in enumerate(heading_eval.CONDITIONS):
            base_level = 450.0 - 60.0 * cond_idx + 12.0 * model_idx
            episodes[model, condition.name] = [
                {
                    "trial_id": trial_id,
                    # 制造较大的单局极端噪点，检验单独平滑图剔除噪点并独立缩放 y 轴的效果
                    "episode_reward": float(base_level + (-180.0 if trial_id == 2 else (trial_id % 3) * 8.0)),
                }
                for trial_id in range(1, 9)
            ]

    try:
        out_dir = tmp_path / "default_ma"
        main_path = heading_eval.plot_episode_rewards(
            episodes, heading_eval.CONDITIONS, out_dir, reward_window=4,
        )
        smoothed_path = out_dir / "episode_rewards_by_condition_smoothed.png"
        assert main_path == out_dir / "episode_rewards_by_condition.png"
        assert main_path.is_file() and smoothed_path.is_file()
        assert len(captured_figs) == 2

        combined_fig, zoomed_fig = captured_figs
        assert "4 局滑动平均" in combined_fig._supxlabel.get_text()
        assert "各档位独立适配纵轴" in zoomed_fig._supxlabel.get_text()

        # 原图每个子图含 2 个模型 × 2 条线 = 4 条线；单独平滑图仅含 2 条平滑粗线
        assert len(combined_fig.axes[0].lines) == 4
        assert len(zoomed_fig.axes[0].lines) == 2

        # 原图 sharey=True，E0 与 E5 纵轴相同；单独平滑图 sharey=False，E0 与 E5 纵轴各自贴合本档范围且跨度更窄
        assert combined_fig.axes[0].get_ylim() == pytest.approx(combined_fig.axes[5].get_ylim())
        e0_ylim = zoomed_fig.axes[0].get_ylim()
        e5_ylim = zoomed_fig.axes[5].get_ylim()
        assert e0_ylim != pytest.approx(e5_ylim)
        assert (e0_ylim[1] - e0_ylim[0]) < (combined_fig.axes[0].get_ylim()[1] - combined_fig.axes[0].get_ylim()[0])

        # none 模式下不额外生成单独平滑图
        none_dir = tmp_path / "none_mode"
        heading_eval.plot_episode_rewards(
            episodes, heading_eval.CONDITIONS, none_dir, smooth_method="none",
        )
        assert (none_dir / "episode_rewards_by_condition.png").is_file()
        assert not (none_dir / "episode_rewards_by_condition_smoothed.png").exists()
    finally:
        for fig in captured_figs:
            real_close(fig)


def test_1v1_outputs_both_combined_and_zoomed_smoothed_plots(tmp_path: Path, monkeypatch):
    """验证 1v1 多模型对比与单模型曲线均同步生成原图及纵轴自适应放大版平滑图。"""
    import matplotlib.pyplot as plt

    captured_figs = []
    real_close = plt.close
    monkeypatch.setattr(plt, "close", lambda fig: captured_figs.append(fig))

    rows_ppo = [
        {
            "condition_id": cond,
            "episode": ep,
            "actor_a_reward": float((30.0 if cond == "E0" else 10.0) + (-200.0 if ep == 3 else (ep % 2) * 3.0)),
        }
        for cond in ("E0", "E1")
        for ep in range(8)
    ]
    rows_spo = [
        {
            "condition_id": cond,
            "episode": ep,
            "actor_a_reward": float((35.0 if cond == "E0" else 15.0) + (ep % 2) * 3.0),
        }
        for cond in ("E0", "E1")
        for ep in range(8)
    ]

    try:
        comp_main = po_eval.plot_model_reward_comparison(
            {"PPO-GRU": rows_ppo, "SPO-iGRU": rows_spo},
            None,
            tmp_path / "comp",
            reward_window=4,
        )
        comp_smoothed = tmp_path / "comp" / "plots" / "model_reward_curves_by_condition_smoothed.png"
        assert comp_main is not None and comp_main.is_file()
        assert comp_smoothed.is_file()

        combined_fig, zoomed_fig = captured_figs[-2], captured_figs[-1]
        assert len(combined_fig.axes[0].lines) == 4
        assert len(zoomed_fig.axes[0].lines) == 2
        # 原图被 -200 单局极值拉开，单独平滑图剔除原始噪点后纵轴显著收窄放大差异
        combined_span = combined_fig.axes[0].get_ylim()[1] - combined_fig.axes[0].get_ylim()[0]
        zoomed_e0_span = zoomed_fig.axes[0].get_ylim()[1] - zoomed_fig.axes[0].get_ylim()[0]
        assert zoomed_e0_span < combined_span * 0.5
        assert zoomed_fig.axes[0].get_ylim() != pytest.approx(zoomed_fig.axes[1].get_ylim())
    finally:
        for fig in captured_figs:
            real_close(fig)


def test_workers_no_timestamp_and_reuse_cli_validation():
    """验证 --workers、--no-timestamp-dir 和 --reuse-dir 的参数解析与约束校验。"""
    args = heading_eval.parse_args([
        "--ppo-gru", "dummy_gru.pt",
        "--device", "cpu",
        "--workers", "4",
        "--no-timestamp-dir",
        "--reuse-dir", "prev_run",
    ])
    assert args.workers == 4
    assert args.no_timestamp_dir is True
    assert args.reuse_dir == Path("prev_run")

    for bad_cli in (
        ["--ppo-gru", "dummy.pt", "--device", "cpu", "--workers", "0"],
        ["--ppo-gru", "dummy.pt", "--workers", "2"],
        ["--ppo-gru", "dummy.pt", "--device", "cuda:0", "--workers", "2"],
        ["--replot-dir", "saved_run", "--reuse-dir", "prev_run"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            heading_eval.parse_args(bad_cli)
        assert exc_info.value.code == 2


def test_reuse_dir_validates_config_and_reproduces_summary(tmp_path: Path):
    """验证 --reuse-dir 仅在配置和权重一致时复用并还原与原始一致的统计摘要。"""
    model_a = tmp_path / "a" / "actor_latest.pt"
    model_b = tmp_path / "b" / "actor_latest.pt"
    model_a.parent.mkdir(parents=True)
    model_b.parent.mkdir(parents=True)
    model_a.write_bytes(b"a")
    model_b.write_bytes(b"b")

    reuse_dir = tmp_path / "reuse_src"
    target_dir = tmp_path / "target_out"
    cond_e0 = heading_eval.CONDITIONS[0]
    expected_config = {
        "scenario": "1/heading",
        "device": "cpu",
        "workers": 4,
        "models": {
            "ppo-igru": {
                "path": str(model_a.resolve()),
                "memory_encoder": "igru",
                "state_shape": [1, 141],
            },
            "spo-igru": {
                "path": str(model_b.resolve()),
                "memory_encoder": "igru",
                "state_shape": [1, 141],
            },
        },
        "seeds": [1, 2],
        "sensor_seed": heading_eval.SENSOR_SEED,
        "conditions": [heading_eval.asdict(cond_e0)],
        "horizon_sec": 180.0,
        "step_sec": 0.2,
        "success_thresholds": {"heading_deg": 10.0, "altitude_m": 100.0, "speed_mps": 24.0},
        "training_sequence": {
            "target_reference": "previous_target",
            "stage_count": 6,
            "stage_duration_sec": 30.0,
            "stage_steps": 150,
            "terminate_on_heading_miss": True,
        },
    }
    saved_config = {
        **expected_config,
        "models": {"ppo-igru": expected_config["models"]["ppo-igru"]},
    }
    po_eval.save_json(saved_config, reuse_dir / "config.json")

    raw_rows = [
        {
            "model": "ppo-igru",
            "condition": "E0",
            "trial_id": trial_id,
            "seed": trial_id,
            "num_steps": 900,
            "duration_sec": 180.0,
            "done": False,
            "termination_reason": "horizon",
            "success": trial_id == 1,
            "settling_time_sec": None,
            "heading_mae_deg": 12.5 + trial_id,
            "heading_p95_deg": 60.0 + trial_id,
            "heading_final_abs_deg": 2.0 + trial_id,
            "altitude_mae_m": 180.0 + trial_id,
            "altitude_p95_m": 900.0 + trial_id,
            "altitude_final_abs_m": 10.0 + trial_id,
            "speed_mae_mps": 20.0 + trial_id,
            "speed_p95_mps": 50.0 + trial_id,
            "speed_final_abs_mps": 15.0 + trial_id,
            "violation_flag": False,
            "violation_step_rate": 0.0,
            "low_altitude_flag": False,
            "overload_flag": False,
            "extreme_state_flag": False,
            "smoothness_l1": 0.2,
            "smoothness_l2": 0.6,
            "control_rate_l1": 1.0,
            "control_rate_l2": 3.0,
            "completed_stages": 6,
            "episode_reward": 400.0 + 10.0 * trial_id,
            "actual_dropout_rate": 0.0,
            "attention_gate_mean": 0.25 + 0.02 * trial_id,
        }
        for trial_id in (1, 2)
    ]
    cond_dir = reuse_dir / "ppo-igru" / "E0"
    po_eval.save_csv(raw_rows, cond_dir / "episodes.csv")
    po_eval.save_csv([{"model": "ppo-igru", "condition": "E0", "stage_index": 1}], cond_dir / "stages.csv")

    loaded_cfg = heading_eval._load_reuse_config(reuse_dir, expected_config)
    reused = heading_eval._try_reuse_condition(
        reuse_dir, loaded_cfg, expected_config, "", "ppo-igru", cond_e0, target_dir,
    )
    assert reused is not None
    assert (target_dir / "ppo-igru" / "E0" / "episodes.csv").is_file()
    assert (target_dir / "ppo-igru" / "E0" / "stages.csv").is_file()
    assert heading_eval.summarize_condition(reused, None) == pytest.approx(
        heading_eval.summarize_condition(raw_rows, None)
    )

    # 复用目录不含 spo-igru 时返回 None，触发正常仿真
    assert heading_eval._try_reuse_condition(
        reuse_dir, loaded_cfg, expected_config, "", "spo-igru", cond_e0, target_dir,
    ) is None

    # 种子不一致时拒绝复用
    bad_config = {**expected_config, "seeds": [1, 2, 3]}
    with pytest.raises(ValueError, match="seeds"):
        heading_eval._load_reuse_config(reuse_dir, bad_config)

