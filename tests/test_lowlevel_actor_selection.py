import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from algorithms.ppo.ppo_policy import PPOPolicy
from config import get_config
from envs.JSBSim.envs.selfplay_observation import (
    SelfplayJointDegradationEnv,
    SelfplayOwnshipDegradationEnv,
    TACTICAL_SELFPLAY_SCENARIO,
)
from envs.JSBSim.envs.singlecombat_env import SingleCombatEnv, SingleCombatRadarDegradationEnv
from envs.JSBSim.tasks.singlecombat_task import (
    DEFAULT_LOWLEVEL_ACTOR_PATH,
    LOWLEVEL_ACT_SPACE,
    LOWLEVEL_OBS_SPACE,
    load_lowlevel_policy,
    resolve_lowlevel_actor_path,
)
from project_env import REPO_ROOT
from scripts.train.train_jsbsim import main as train_main
from scripts.train.train_jsbsim import make_eval_env, make_train_env, parse_args as parse_train_args


def _save_heading_checkpoint(directory: Path, encoder: str, *, save_config: bool = True, filename: str = "actor_best.pt") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(
        lr=3e-4,
        gain=0.01,
        hidden_size="32 32" if save_config else "128 128",
        act_hidden_size="32" if save_config else "128 128",
        activation_id=1,
        use_feature_normalization=False,
        use_recurrent_policy=encoder != "mlp",
        memory_encoder=encoder,
        recurrent_hidden_size=32 if save_config else 128,
        recurrent_hidden_layers=1,
        history_length=6,
        attention_hidden_size=32,
        attention_heads=4,
        use_prior=False,
        algorithm_name="ppo",
    )
    policy = PPOPolicy(args, LOWLEVEL_OBS_SPACE, LOWLEVEL_ACT_SPACE, device=torch.device("cpu"))
    checkpoint_path = directory / filename
    torch.save(policy.actor.state_dict(), checkpoint_path)
    if save_config:
        policy.save_model_config(directory)
    return checkpoint_path


def _find_posix_sh() -> str | None:
    direct = shutil.which("sh")
    if direct:
        return direct
    git_path = shutil.which("git")
    if git_path:
        candidate = Path(git_path).resolve().parents[1] / "bin" / "sh.exe"
        if candidate.is_file():
            return str(candidate)
    return None


@pytest.mark.parametrize(
    ("encoder", "expected_shape"),
    [
        ("mlp", (1, 32)),
        ("gru", (1, 32)),
        ("igru", (1, 32 + 12 + 1)),
        ("temporal_attention", (6, 13)),
        ("gru_attention", (1, 32 + 6 * 13)),
    ],
)
def test_load_lowlevel_policy_supports_all_heading_encoders_and_runs_in_tactical_env(tmp_path, encoder, expected_shape):
    ckpt = _save_heading_checkpoint(tmp_path / f"lowlevel_{encoder}", encoder)
    loaded = load_lowlevel_policy(ckpt, device=torch.device("cpu"))
    assert loaded.memory_encoder == encoder
    assert loaded.state_shape == expected_shape
    assert not any(param.requires_grad for param in loaded.parameters())

    pytest.importorskip("jsbsim")
    env = SingleCombatEnv(TACTICAL_SELFPLAY_SCENARIO, lowlevel_actor_path=ckpt)
    try:
        assert env.task.lowlevel_actor_path == ckpt.resolve()
        assert env.task.lowlevel_policy.memory_encoder == encoder
        obs = env.reset()
        assert obs.shape == (2, 15)
        for state in env.task._inner_rnn_states.values():
            assert state.shape == (1, *expected_shape)
        action = np.array([[0], [1]], dtype=np.int64)
        for _ in range(3):
            obs, _, _, _ = env.step(action)
            assert np.isfinite(obs).all()
    finally:
        env.close()


def test_load_lowlevel_policy_legacy_gru_fallback_and_error_checks(tmp_path):
    # 默认路径加载原版 128 维 GRU
    default_policy = load_lowlevel_policy(None, device=torch.device("cpu"))
    assert default_policy.memory_encoder == "gru"
    assert default_policy.state_shape == (1, 128)

    # 无 model_config.json 时回退旧版 128 维 GRU
    legacy_ckpt = _save_heading_checkpoint(tmp_path / "legacy", "gru", save_config=False, filename="legacy_gru.pt")
    legacy_policy = load_lowlevel_policy(legacy_ckpt, device=torch.device("cpu"))
    assert legacy_policy.memory_encoder == "gru"
    assert legacy_policy.state_shape == (1, 128)

    # 目录路径与不存在路径应报错
    with pytest.raises(ValueError, match="不能是目录"):
        resolve_lowlevel_actor_path(tmp_path)
    with pytest.raises(FileNotFoundError, match="找不到底层控制器权重文件"):
        resolve_lowlevel_actor_path(tmp_path / "missing.pt")
    with pytest.raises(ValueError, match="不能为空"):
        resolve_lowlevel_actor_path("   ")

    # model_config.json 观测空间不匹配应报错
    bad_dir = tmp_path / "bad_space"
    bad_ckpt = _save_heading_checkpoint(bad_dir, "igru")
    config_path = bad_dir / "model_config.json"
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    cfg["observation_space"] = "Box(-10.0, 10.0, (15,), float32)"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="观测或动作空间"):
        load_lowlevel_policy(bad_ckpt, device=torch.device("cpu"))


@pytest.mark.parametrize(
    ("scenario", "action"),
    [
        ("1v1/NoWeapon/HierarchySelfplay", np.array([[1, 2, 1], [1, 2, 1]], dtype=np.int64)),
        ("1v1/DodgeMissile/TacticalHierarchySelfplay", np.array([[0], [2]], dtype=np.int64)),
        ("1v1/ShootMissile/TacticalHierarchySelfplay", np.array([[0, 0], [1, 0]], dtype=np.int64)),
    ],
)
def test_all_hierarchical_singlecombat_scenarios_support_custom_igru_lowlevel(tmp_path, scenario, action):
    pytest.importorskip("jsbsim")
    ckpt = _save_heading_checkpoint(tmp_path / "igru_shared", "igru")
    env = SingleCombatEnv(scenario, lowlevel_actor_path=ckpt)
    try:
        assert env.task.lowlevel_actor_path == ckpt.resolve()
        assert env.task.lowlevel_policy.memory_encoder == "igru"
        env.reset()
        for state in env.task._inner_rnn_states.values():
            assert state.shape == (1, 1, 32 + 12 + 1)
        obs, _, _, _ = env.step(action)
        assert np.isfinite(obs).all()
    finally:
        env.close()


def test_non_hierarchical_env_rejects_lowlevel_actor_path(tmp_path):
    ckpt = _save_heading_checkpoint(tmp_path / "igru_reject", "igru")
    with pytest.raises(ValueError, match="不是分层 SingleCombat 任务"):
        SingleCombatEnv("1v1/NoWeapon/Selfplay", lowlevel_actor_path=ckpt)


def test_train_jsbsim_parse_args_and_env_factories_forward_lowlevel_path(tmp_path):
    ckpt = _save_heading_checkpoint(tmp_path / "heading_igru", "igru")

    # 分层场景未显式指定时，自动记录默认低层模型路径
    default_args = parse_train_args(
        ["--env-name", "SingleCombat", "--scenario-name", TACTICAL_SELFPLAY_SCENARIO, "--use-selfplay"],
        get_config(),
    )
    assert default_args.lowlevel_actor_path == str(DEFAULT_LOWLEVEL_ACTOR_PATH)

    # 非分层场景未指定时保持 None
    direct_args = parse_train_args(
        ["--env-name", "SingleCombat", "--scenario-name", "1v1/NoWeapon/Selfplay", "--use-selfplay"],
        get_config(),
    )
    assert direct_args.lowlevel_actor_path is None

    # 非分层场景 / SingleControl / 目录 / 不存在路径均在 parse_args 阶段报错拦截
    for bad_cli in [
        ["--env-name", "SingleCombat", "--scenario-name", "1v1/NoWeapon/Selfplay", "--lowlevel-actor-path", str(ckpt)],
        ["--env-name", "SingleControl", "--scenario-name", "1/heading", "--lowlevel-actor-path", str(ckpt)],
        ["--env-name", "SingleCombat", "--scenario-name", TACTICAL_SELFPLAY_SCENARIO, "--lowlevel-actor-path", str(tmp_path)],
        ["--env-name", "SingleCombat", "--scenario-name", TACTICAL_SELFPLAY_SCENARIO, "--lowlevel-actor-path", str(tmp_path / "none.pt")],
    ]:
        with pytest.raises(SystemExit) as exc:
            parse_train_args(bad_cli, get_config())
        assert exc.value.code == 2

    # 覆盖 clean / mixed / radar / joint 四种环境的训练与验证工厂透传
    pytest.importorskip("jsbsim")
    cases = [
        ([], SingleCombatEnv),
        (["--selfplay-ownship-degradation"], SelfplayOwnshipDegradationEnv),
        (["--combat-radar-degradation"], SingleCombatRadarDegradationEnv),
        (["--selfplay-joint-degradation"], SelfplayJointDegradationEnv),
    ]
    for extra_flags, expected_env_type in cases:
        args = parse_train_args(
            [
                "--env-name", "SingleCombat",
                "--scenario-name", TACTICAL_SELFPLAY_SCENARIO,
                "--use-selfplay", "--use-eval",
                "--n-rollout-threads", "1", "--n-eval-rollout-threads", "1",
                "--lowlevel-actor-path", str(ckpt),
                *extra_flags,
            ],
            get_config(),
        )
        assert args.lowlevel_actor_path == str(ckpt.resolve())
        train_env = make_train_env(args)
        eval_env = make_eval_env(args)
        try:
            assert isinstance(train_env.envs[0], expected_env_type)
            assert isinstance(eval_env.envs[0], expected_env_type)
            assert train_env.envs[0].task.lowlevel_actor_path == ckpt.resolve()
            assert eval_env.envs[0].task.lowlevel_actor_path == ckpt.resolve()
            assert train_env.envs[0].task.lowlevel_policy.memory_encoder == "igru"
            assert eval_env.envs[0].task.lowlevel_policy.memory_encoder == "igru"
        finally:
            train_env.close()
            eval_env.close()


def test_train_jsbsim_subproc_vec_env_loads_custom_lowlevel_in_workers(tmp_path):
    pytest.importorskip("jsbsim")
    ckpt = _save_heading_checkpoint(tmp_path / "worker_igru", "igru")
    args = parse_train_args(
        [
            "--env-name", "SingleCombat",
            "--scenario-name", TACTICAL_SELFPLAY_SCENARIO,
            "--use-selfplay",
            "--n-rollout-threads", "2",
            "--lowlevel-actor-path", str(ckpt),
        ],
        get_config(),
    )
    vec_env = make_train_env(args)
    try:
        obs = vec_env.reset()
        assert obs.shape == (2, 2, 15)
        actions = np.zeros((2, 2, 1), dtype=np.int64)
        next_obs, _, _, _ = vec_env.step(actions)
        assert next_obs.shape == (2, 2, 15)
        assert np.isfinite(next_obs).all()
    finally:
        vec_env.close()


def test_train_jsbsim_main_validates_lowlevel_checkpoint_before_spawning_envs(tmp_path, monkeypatch):
    bad_ckpt = tmp_path / "corrupted.pt"
    bad_ckpt.write_bytes(b"not a valid torch checkpoint")

    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("低层模型校验失败时不应创建训练环境")

    monkeypatch.setattr("scripts.train.train_jsbsim.make_train_env", fail_if_called)
    with pytest.raises(Exception):
        train_main([
            "--env-name", "SingleCombat",
            "--scenario-name", TACTICAL_SELFPLAY_SCENARIO,
            "--use-selfplay",
            "--lowlevel-actor-path", str(bad_ckpt),
        ])
    assert called is False


def test_train_tactical_selfplay_shell_script_lowlevel_arg_parsing(tmp_path):
    sh_bin = _find_posix_sh()
    if sh_bin is None:
        pytest.skip("当前环境未检测到 POSIX sh")

    ckpt_named = _save_heading_checkpoint(tmp_path / "named", "igru")
    ckpt_pos = _save_heading_checkpoint(tmp_path / "pos", "gru")
    ckpt_env = _save_heading_checkpoint(tmp_path / "env", "mlp")

    # 构造轻量 python 桩脚本，记录脚本实际传给 train/train_jsbsim.py 的参数列表
    shim_dir = tmp_path / "bin"
    shim_dir.mkdir()
    capture_file = tmp_path / "captured_args.txt"
    python_shim = shim_dir / "python"
    python_shim.write_text(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$@" > "{capture_file.as_posix()}"\n',
        encoding="utf-8",
    )
    python_shim.chmod(0o755)

    def run_shell(cli_args, extra_env=None, cwd=REPO_ROOT):
        if capture_file.exists():
            capture_file.unlink()
        env = os.environ.copy()
        env["PATH"] = f"{shim_dir.as_posix()}{os.pathsep}{env.get('PATH', '')}"
        env.pop("LOWLEVEL_ACTOR_PATH", None)
        env.pop("SEED", None)
        env.pop("EXP_NAME", None)
        if extra_env:
            env.update(extra_env)
        proc = subprocess.run(
            [sh_bin, "scripts/train_tactical_selfplay.sh", *cli_args],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        captured = capture_file.read_text(encoding="utf-8").splitlines() if capture_file.exists() else []
        return proc, captured

    # 1. 默认调用不附加 --lowlevel-actor-path，保持原有 EXP_NAME 格式
    proc, args = run_shell(["spo-igru", "clean", "3"])
    assert proc.returncode == 0, proc.stderr
    assert "--lowlevel-actor-path" not in args
    assert args[args.index("--experiment-name") + 1] == "1v1_tactical_spo-igru_clean_1e8"
    assert args[args.index("--seed") + 1] == "3"
    assert "actor_heading.pt (default)" in proc.stdout

    # 2. 命名参数（空格与等号形式、位于开头或省略部分位置参数）
    proc, args = run_shell(["spo-igru", "--lowlevel-actor-path", str(ckpt_named)])
    assert proc.returncode == 0, proc.stderr
    assert args[args.index("--lowlevel-actor-path") + 1] == str(ckpt_named)
    assert args[args.index("--experiment-name") + 1] == "1v1_tactical_spo-igru_clean_1e8"

    proc, args = run_shell([f"--lowlevel-actor-path={ckpt_named}", "ppo-gru", "radar", "5"])
    assert proc.returncode == 0, proc.stderr
    assert args[args.index("--lowlevel-actor-path") + 1] == str(ckpt_named)
    assert "--combat-radar-degradation" in args
    assert args[args.index("--seed") + 1] == "5"

    # 3. 第 4 位置参数与环境变量
    proc, args = run_shell(["spo-igru", "mixed", "2", str(ckpt_pos)])
    assert proc.returncode == 0, proc.stderr
    assert args[args.index("--lowlevel-actor-path") + 1] == str(ckpt_pos)
    assert "--selfplay-ownship-degradation" in args

    proc, args = run_shell(["spo-igru", "joint", "4"], extra_env={"LOWLEVEL_ACTOR_PATH": str(ckpt_env)})
    assert proc.returncode == 0, proc.stderr
    assert args[args.index("--lowlevel-actor-path") + 1] == str(ckpt_env)
    assert "--selfplay-joint-degradation" in args

    # 4. 优先级：--lowlevel-actor-path > 第 4 位置参数 > LOWLEVEL_ACTOR_PATH
    proc, args = run_shell(
        ["spo-igru", "clean", "1", str(ckpt_pos), "--lowlevel-actor-path", str(ckpt_named)],
        extra_env={"LOWLEVEL_ACTOR_PATH": str(ckpt_env)},
    )
    assert proc.returncode == 0, proc.stderr
    assert args[args.index("--lowlevel-actor-path") + 1] == str(ckpt_named)

    proc, args = run_shell(
        ["spo-igru", "clean", "1", str(ckpt_pos)],
        extra_env={"LOWLEVEL_ACTOR_PATH": str(ckpt_env)},
    )
    assert proc.returncode == 0, proc.stderr
    assert args[args.index("--lowlevel-actor-path") + 1] == str(ckpt_pos)

    # 5. 从仓库根目录传相对路径时，cd scripts 不会破坏路径，且可被 train_jsbsim.parse_args 正常解析
    proc, args = run_shell(["spo-igru", "clean", "1", "--lowlevel-actor-path", "envs/JSBSim/model/actor_heading.pt"])
    assert proc.returncode == 0, proc.stderr
    forwarded_path = args[args.index("--lowlevel-actor-path") + 1]
    assert forwarded_path.endswith("envs/JSBSim/model/actor_heading.pt")
    parsed = parse_train_args(
        ["--env-name", "SingleCombat", "--scenario-name", TACTICAL_SELFPLAY_SCENARIO, "--lowlevel-actor-path", "envs/JSBSim/model/actor_heading.pt"],
        get_config(),
    )
    assert parsed.lowlevel_actor_path == str(DEFAULT_LOWLEVEL_ACTOR_PATH)

    # 6. 帮助与非法参数校验
    proc, _ = run_shell(["--help"])
    assert proc.returncode == 0
    assert "--lowlevel-actor-path" in proc.stdout

    for bad_args in [
        ["spo-igru", "--lowlevel-actor-path"],
        ["spo-igru", "--lowlevel-actor-path="],
        ["spo-igru", "--unknown-flag"],
        ["spo-igru", "clean", "1", str(ckpt_pos), "extra_arg"],
    ]:
        proc, _ = run_shell(bad_args)
        assert proc.returncode == 2
