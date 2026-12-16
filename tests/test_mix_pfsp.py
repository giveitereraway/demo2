import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from algorithms.utils.selfplay import MixPFSP
from config import get_config
from envs.JSBSim.envs.selfplay_observation import (
    SelfplayJointDegradationEnv,
    SelfplayOwnshipDegradationEnv,
)
from envs.JSBSim.envs.singlecombat_env import (
    SELFPLAY_SCORE_PRIOR_STEPS,
    SingleCombatEnv,
    SingleCombatRadarDegradationEnv,
)
from envs.env_wrappers import DummyVecEnv, SubprocVecEnv
from runner.selfplay_jsbsim_runner import SelfplayJSBSimRunner
from scripts.train.train_jsbsim import parse_args


def test_asymmetric_curriculum_forgetting_and_restore(tmp_path):
    sampler = MixPFSP(seed=7, window=20, min_games=20, delta=0.1, age_half_life=50.0)
    pool = dict.fromkeys(["0", "1", "2", "3", "4"], 1000.0)

    # 对手 0：先全胜建立峰值再连败，触发真实遗忘回落召回。
    for score in [1.0] * 20 + [0.0] * 20:
        sampler.update("0", score, version=10)
    # 对手 1：被压制的强敌（当前策略胜率接近 0），非对称课程应保留高权重。
    for _ in range(20):
        sampler.update("1", 0.0, version=10)
    # 对手 2：已被彻底攻克的弱手（当前策略胜率接近 1），课程权重应显著衰减。
    for _ in range(20):
        sampler.update("2", 1.0, version=10)
    # 对手 3 未交手（默认 0.5 峰值）；对手 4 未交手且作为最新快照获得 latest 加成。

    ids, probs = sampler.probabilities(pool, version=10)
    assert ids == ["0", "1", "2", "3", "4"]
    assert probs.sum() == pytest.approx(1.0)
    assert probs.min() >= 0.2 / 5 - 1e-12
    # 强敌 1 的采样概率应显著高于已被打穿的弱手 2。
    assert probs[1] > probs[2]
    # 对手 0 和 1 的窗口胜率相同，只有对手 0 触发防遗忘，独享 20% 的召回权重。
    assert probs[0] - probs[1] == pytest.approx(0.2)
    # 最新快照 4 比同为未交手的 3 精确多出 0.1 的 latest 权重。
    assert probs[4] - probs[3] == pytest.approx(0.1)

    # 全池参与不截断，且可通过 torch.load(..., weights_only=True) 安全恢复确定性随机流。
    large_pool = dict.fromkeys(map(str, range(105)), 1000.0)
    assert len(sampler.candidates(large_pool)) == 105
    checkpoint_file = tmp_path / "sampler.pt"
    torch.save(sampler.state_dict(), checkpoint_file)
    loaded_state = torch.load(checkpoint_file, weights_only=True)
    restored = MixPFSP(seed=7, window=20, min_games=20, delta=0.1, age_half_life=50.0)
    restored.load_state_dict(copy.deepcopy(loaded_state))
    assert [sampler.choose(pool, version=12) for _ in range(30)] == [
        restored.choose(pool, version=12) for _ in range(30)
    ]


def test_curriculum_uses_last_50_games_regardless_of_age():
    sampler = MixPFSP()
    pool = {"0": 1000.0, "1": 1000.0}
    # 最早的 10 局已滑出窗口，最近 50 局全胜。对手 1 尚未交手，课程权重为 1。
    for score in [0.0] * 10 + [1.0] * 50:
        sampler.update("0", score, version=10)

    win_rate = 51 / 52
    weight = 4 * win_rate * (1 - win_rate)
    # 无遗忘时课程采样占 70%，均匀采样占 20%，最新快照加成只给对手 1。
    expected = 0.7 * weight / (weight + 1) + 0.2 / 2
    for version in (10, 210, 1010):
        _, probs = sampler.probabilities(pool, version=version)
        assert probs == pytest.approx([expected, 1 - expected])


def test_only_forgetting_priority_decays_with_age():
    sampler = MixPFSP(weights=(0, 1, 0, 0))
    pool = {"0": 1000.0, "1": 1000.0}
    # 两个对手的胜率回落幅度相同，早一个半衰期交手的对手召回权重减半。
    for opponent_id, version in [("0", 10), ("1", 210)]:
        for score in [1.0] * 20 + [0.0] * 20:
            sampler.update(opponent_id, score, version=version)

    _, probs = sampler.probabilities(pool, version=210)
    assert probs == pytest.approx([1 / 3, 2 / 3])


def test_batch_without_replacement_and_stratified_eval_selection():
    sampler = MixPFSP(seed=42)
    pool = dict.fromkeys(map(str, range(10)), 1000.0)
    for _ in range(20):
        batch = sampler.choose_batch(pool, count=4, version=0)
        assert len(batch) == 4
        assert len(set(batch)) == 4

    # 池容量小于所需对手数时自动回退有放回抽样。
    small_pool = {"0": 1000.0, "1": 1000.0}
    small_batch = sampler.choose_batch(small_pool, count=4, version=0)
    assert len(small_batch) == 4
    assert set(small_batch).issubset({"0", "1"})

    # 定期评估按历史池分桶均匀抽取，覆盖早、中、晚各阶段快照。
    eval_rng = np.random.default_rng(123)
    eval_chosen = MixPFSP.choose_eval_opponents(pool, count=4, rng=eval_rng)
    assert len(eval_chosen) == 4
    assert len(set(eval_chosen)) == 4
    buckets = [set(map(str, bucket)) for bucket in np.array_split(np.arange(10), 4)]
    for chosen_id, bucket in zip(eval_chosen, buckets):
        assert chosen_id in bucket


def _fake_aircraft(position, velocity, alive=True):
    return SimpleNamespace(
        is_alive=alive,
        get_position=lambda: np.asarray(position, dtype=float),
        get_velocity=lambda: np.asarray(velocity, dtype=float),
    )


@pytest.mark.parametrize(
    "artillery,alive,prev_adv,expected",
    [
        (True, [True, True], [80, 0], 0.5),
        (False, [False, True], [80, 0], 0.0),
        (True, [True, False], [0, 80], 1.0),
        (False, [False, False], [50, 10], 0.5),
        # 无火炮双方存活：ego 稳定尾后追击（再加本步 +1 共 100 步），得分 = (100 + 10) / (100 + 0 + 20)
        (False, [True, True], [99, 0], (100.0 + 0.5 * SELFPLAY_SCORE_PRIOR_STEPS) / (100.0 + SELFPLAY_SCORE_PRIOR_STEPS)),
        # 双方均无咬尾且距离过远：得分严格为 0.5
        (False, [True, True], [0, 0], 0.5),
    ],
)
def test_smoothed_relative_advantage_score_and_zero_sum_symmetry(monkeypatch, artillery, alive, prev_adv, expected):
    from envs.JSBSim.envs.env_base import BaseEnv

    env = SingleCombatEnv.__new__(SingleCombatEnv)
    env.ego_ids, env.enm_ids = ["A0100"], ["B0100"]
    in_cone = prev_adv[0] > 0 and alive == [True, True] and not artillery
    distance = 1000.0 if in_cone else 8000.0
    env._jsbsims = {
        "A0100": _fake_aircraft([0.0, 0.0, 0.0], [200.0, 0.0, 0.0], alive[0]),
        "B0100": _fake_aircraft([distance, 0.0, 0.0], [200.0, 0.0, 0.0], alive[1]),
    }
    env.task = SimpleNamespace(use_artillery=artillery)
    env.advantage_steps = np.asarray(prev_adv, dtype=np.int64)
    env.score_steps = 199
    monkeypatch.setattr(
        BaseEnv,
        "step",
        lambda self, action: (None, None, np.ones((2, 1), dtype=bool), {}),
    )
    result = env.step(None)[3]["selfplay_result"]
    assert result["score"] == pytest.approx(expected)
    assert result["alive"] == alive

    # 验证无火炮存活对局交换双方优势步数后严格满足 s_ego + s_enm == 1。
    ego_s = (75.0 + 0.5 * SELFPLAY_SCORE_PRIOR_STEPS) / (75.0 + 15.0 + SELFPLAY_SCORE_PRIOR_STEPS)
    enm_s = (15.0 + 0.5 * SELFPLAY_SCORE_PRIOR_STEPS) / (15.0 + 75.0 + SELFPLAY_SCORE_PRIOR_STEPS)
    assert ego_s + enm_s == pytest.approx(1.0)


@pytest.mark.parametrize(
    "env_factory",
    [
        lambda: SingleCombatRadarDegradationEnv("1v1/NoWeapon/TacticalHierarchySelfplay", radar_level=2),
        lambda: SelfplayOwnshipDegradationEnv("1v1/NoWeapon/Selfplay", degradation_level=2),
        lambda: SelfplayJointDegradationEnv("1v1/NoWeapon/TacticalHierarchySelfplay", degradation_level=2),
    ],
)
def test_degradation_subclasses_emit_physical_selfplay_result(env_factory):
    env = env_factory()
    try:
        for condition in env.task.termination_conditions:
            if hasattr(condition, "max_steps"):
                condition.max_steps = 2
        env.seed(11)
        env.reset()
        zero_act = np.zeros((2, *env.action_space.shape), dtype=np.int64)
        _, _, dones1, info1 = env.step(zero_act)
        assert not np.all(dones1)
        assert "selfplay_result" not in info1
        _, _, dones2, info2 = env.step(zero_act)
        assert np.all(dones2)
        assert "selfplay_result" in info2
        assert 0.0 <= info2["selfplay_result"]["score"] <= 1.0
        assert info2["selfplay_result"]["steps"] == 2
    finally:
        env.close()


def _short_env(scenario: str, joint_degradation: bool = False):
    env = (
        SelfplayJointDegradationEnv(scenario, degradation_level=1)
        if joint_degradation
        else SingleCombatEnv(scenario)
    )
    for condition in env.task.termination_conditions:
        if hasattr(condition, "max_steps"):
            condition.max_steps = 2
    return env


@pytest.mark.parametrize(
    "scenario,vector_type,joint",
    [
        ("1v1/NoWeapon/Selfplay", SubprocVecEnv, False),
        ("1v1/NoWeapon/TacticalHierarchySelfplay", DummyVecEnv, True),
    ],
)
def test_training_decoupled_eval_and_resume(tmp_path, scenario, vector_type, joint):
    torch.set_num_threads(1)
    cli = [
        "--env-name", "SingleCombat",
        "--scenario-name", scenario,
        "--use-selfplay", "--selfplay-algorithm", "mix_pfsp",
        "--use-eval",
        "--n-rollout-threads", "2", "--n-choose-opponents", "2",
        "--n-eval-rollout-threads", "3", "--eval-episodes", "5", "--eval-interval", "1",
        "--save-interval", "1", "--num-env-steps", "24", "--buffer-size", "4",
        "--num-mini-batch", "1", "--ppo-epoch", "1", "--data-chunk-length", "2",
        "--hidden-size", "16 16", "--act-hidden-size", "16 16", "--recurrent-hidden-size", "16",
    ]
    if joint:
        cli.append("--selfplay-joint-degradation")
    args = parse_args(cli, get_config())

    envs = vector_type([lambda: _short_env(scenario, joint) for _ in range(2)])
    eval_envs = DummyVecEnv([lambda: _short_env(scenario, joint) for _ in range(3)])
    config = {
        "all_args": args,
        "envs": envs,
        "eval_envs": eval_envs,
        "device": torch.device("cpu"),
        "render_mode": "txt",
        "run_dir": tmp_path / "first",
    }
    try:
        runner = SelfplayJSBSimRunner(config)
        runner.run()
        # 仅在线 rollout（3 轮 × 2 线程 × 每轮 2 局 = 12 局）计入采样器统计，确定性 eval 的 5 局不混入。
        assert sum(stat["count"] for stat in runner.selfplay_algo.stats.values()) == 12
        assert runner.latest_metrics["eval_episodes_completed"] == 5
        assert 0.0 <= runner.latest_metrics["eval_selfplay_score"] <= 1.0
        assert len(runner.policy_pool) == 4

        frozen = {
            key: torch.load(tmp_path / "first" / f"actor_{key}.pt", weights_only=True)
            for key in runner.policy_pool
        }
        state = torch.load(tmp_path / "first" / "mix_pfsp_state.pt", weights_only=True)

        args.model_dir = str(tmp_path / "first")
        args.use_eval = False
        args.num_env_steps = 8
        config["run_dir"] = tmp_path / "resumed"
        resumed = SelfplayJSBSimRunner(config)
        assert resumed.selfplay_algo.state_dict()["stats"] == state["sampler"]["stats"]
        resumed.run()
        assert resumed.mix_version == 4
        assert sum(stat["count"] for stat in resumed.selfplay_algo.stats.values()) == 16
        assert len(resumed.policy_pool) == 5
        for key, weights in frozen.items():
            restored = torch.load(tmp_path / "resumed" / f"actor_{key}.pt", weights_only=True)
            assert all(torch.equal(weights[name], restored[name]) for name in weights)
    finally:
        envs.close()
        eval_envs.close()


@pytest.mark.parametrize(
    "valid_cli",
    [
        ["--env-name", "SingleCombat", "--scenario-name", "1v1/NoWeapon/Selfplay", "--use-selfplay", "--selfplay-algorithm", "mix_pfsp"],
        ["--env-name", "SingleCombat", "--scenario-name", "1v1/NoWeapon/HierarchySelfplay", "--use-selfplay", "--selfplay-algorithm", "mix_pfsp"],
        ["--env-name", "SingleCombat", "--scenario-name", "1v1/NoWeapon/TacticalHierarchySelfplay", "--use-selfplay", "--selfplay-algorithm", "mix_pfsp", "--combat-radar-degradation"],
        ["--env-name", "SingleCombat", "--scenario-name", "1v1/ShootMissile/Selfplay", "--use-selfplay", "--selfplay-algorithm", "mix_pfsp"],
        ["--env-name", "SingleCombat", "--scenario-name", "1v1/ShootMissile/HierarchySelfplay", "--use-selfplay", "--selfplay-algorithm", "mix_pfsp", "--combat-radar-degradation"],
        ["--env-name", "SingleCombat", "--scenario-name", "1v1/ShootMissile/TacticalHierarchySelfplay", "--use-selfplay", "--selfplay-algorithm", "mix_pfsp"],
    ],
)
def test_cli_accepts_supported_selfplay_scenarios(valid_cli):
    parsed = parse_args(valid_cli, get_config())
    assert parsed.selfplay_algorithm == "mix_pfsp"


@pytest.mark.parametrize(
    "invalid_cli",
    [
        ["--selfplay-algorithm", "mix_pfsp"],
        ["--env-name", "SingleCombat", "--scenario-name", "1v1/NoWeapon/vsBaseline", "--use-selfplay", "--selfplay-algorithm", "mix_pfsp"],
        ["--env-name", "SingleCombat", "--scenario-name", "1v1/DodgeMissile/HierarchySelfplay", "--use-selfplay", "--selfplay-algorithm", "mix_pfsp"],
        ["--env-name", "MultipleCombat", "--scenario-name", "2v2/NoWeapon/Selfplay", "--algorithm-name", "mappo", "--use-selfplay", "--selfplay-algorithm", "mix_pfsp"],
    ],
)
def test_cli_rejects_unsupported_modes(invalid_cli):
    with pytest.raises(SystemExit):
        parse_args(invalid_cli, get_config())
    with pytest.raises(ValueError):
        MixPFSP(0, weights=[1, 1, 0, 0])
