"""无武器 KEEP 训练的冻结对手。只允许同一轮训练在 20%~80% 进度区间内的中间版本。"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
import yaml
from gymnasium import spaces

from algorithms.ppo.ppo_actor import PPOActor
from envs.JSBSim.tasks.keep_targets import ALTITUDE_LOCK_OBS_INDEX, KEEP, fingerprint, random_fraction
from envs.JSBSim.tasks.singlecombat_task import LOWLEVEL_ACT_SPACE, build_lowlevel_actor_args

# 线性滑窗采样常量：前 20% 进度不混入，后 80% 进度将 20% 宽滑窗从 [20%, 40%] 匀速推至 [60%, 80%]。
START_PROGRESS = 0.20
MIN_FRACTION = 0.20
MAX_FRACTION = 0.80
WINDOW_WIDTH = 0.20
MIN_SNAPSHOTS = 3
_BOUNDARY_EPS = 1e-12


def _weights(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def sliding_window(progress: float) -> tuple[float, float]:
    """根据当前分层训练进度，返回端到端快照池对应的 20% 恒宽线性滑窗 [lo, hi]。"""
    phase = float(np.clip((float(progress) - START_PROGRESS) / (1.0 - START_PROGRESS), 0.0, 1.0))
    span = MAX_FRACTION - MIN_FRACTION - WINDOW_WIDTH
    lo = MIN_FRACTION + span * phase
    hi = min(MAX_FRACTION, lo + WINDOW_WIDTH)
    return float(lo), float(hi)


def snapshot_steps(directory):
    """普通自博弈编号从第 0 轮开始，Mix-PFSP 编号为保存序号。可用显式清单覆盖。"""
    summary = json.loads((directory / "training-summary.json").read_text(encoding="utf-8"))
    total = int(summary["step"])
    manifest = directory / "snapshot_steps.json"
    if manifest.exists():
        steps = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(steps, dict) or any(not re.fullmatch(r"actor_\d+\.pt", name) for name in steps):
            raise ValueError("snapshot_steps.json 应将 actor_编号.pt 映射到累计步数")
        return total, {directory / name: int(step) for name, step in steps.items()}
    configs = list(directory.glob("swanlog/*/files/config.yaml"))
    if len(configs) != 1:
        raise ValueError("缺少唯一的 SwanLab 配置，请在基线目录提供 snapshot_steps.json")
    config = yaml.safe_load(configs[0].read_text(encoding="utf-8"))
    if config["scenario_name"]["value"] != "1v1/NoWeapon/Selfplay":
        raise ValueError("端到端快照必须来自无武器 Selfplay")
    batch = int(config["n_rollout_threads"]["value"]) * int(config["buffer_size"]["value"])
    mixed = config["selfplay_algorithm"]["value"] == "mix_pfsp"
    interval = int(config["save_interval"]["value"])
    steps = {}
    for path in directory.glob("actor_*.pt"):
        match = re.fullmatch(r"actor_(\d+)", path.stem)
        if match:
            index = int(match[1])
            steps[path] = batch * (index * interval if mixed else index + 1)
    return total, steps


class DirectPool:
    def __init__(self, directory, device, seed):
        root = Path(directory).resolve(strict=True)
        total, steps = snapshot_steps(root)
        if total <= 0:
            raise ValueError("端到端训练总步数必须为正整数")
        latest = root / "actor_latest.pt"
        excluded = fingerprint(_weights(latest))
        if not (root / "model_config.json").is_file():
            raise ValueError("端到端对手缺少 model_config.json")
        obs = spaces.Box(-10., 10., shape=(15,))
        args = build_lowlevel_actor_args(latest, obs)

        # 按步数和文件名确定性筛选 [20%, 80%] 区间快照，并排除最终权重及同指纹副本。
        used = {excluded}
        self.candidates = []
        pool_hash = hashlib.sha256()
        ordered = sorted(
            ((step, path) for path, step in steps.items() if 0 < step < total and path.is_file()),
            key=lambda item: (item[0], item[1].name),
        )
        for step, path in ordered:
            fraction = step / total
            if not (MIN_FRACTION - _BOUNDARY_EPS <= fraction <= MAX_FRACTION + _BOUNDARY_EPS):
                continue
            digest = fingerprint(_weights(path))
            if digest in used:
                continue
            used.add(digest)
            entry = {
                "path": path,
                "name": path.name,
                "step": int(step),
                "fraction": float(fraction),
                "sha256": digest,
            }
            self.candidates.append(entry)
            pool_hash.update(f"{entry['name']}:{entry['step']}:{entry['sha256']};".encode())

        if len(self.candidates) < MIN_SNAPSHOTS:
            raise ValueError(
                f"同一端到端训练目录在 {int(MIN_FRACTION * 100)}%~{int(MAX_FRACTION * 100)}% 区间内"
                f"至少需要 {MIN_SNAPSHOTS} 份与最终权重不同的中间快照"
            )

        # 仅保留单个复用网络，在每次换对手时按需加载权重，避免将大量快照常驻显存。
        self.actor = PPOActor(args, obs, LOWLEVEL_ACT_SPACE, device=device).eval().requires_grad_(False)
        self._loaded_path = None
        self.total_steps = total
        self.manifest = {
            "strategy": "linear_window",
            "start_progress": START_PROGRESS,
            "min_fraction": MIN_FRACTION,
            "max_fraction": MAX_FRACTION,
            "window_width": WINDOW_WIDTH,
            "final_sha256": excluded,
            "steps": total,
            "count": len(self.candidates),
            "step_range": [self.candidates[0]["step"], self.candidates[-1]["step"]],
            "name_range": [self.candidates[0]["name"], self.candidates[-1]["name"]],
            "pool_sha256": pool_hash.hexdigest(),
            "model_config": json.loads((root / "model_config.json").read_text(encoding="utf-8")),
        }
        self.rng = np.random.default_rng([seed, 281])
        self.group = None
        self.current_snapshot = None
        self.current_window = None
        self.record = []
        self.changes = []
        self.rotation = 0

    def select(self, progress, groups):
        self.group = None
        self.current_snapshot = None
        self.current_window = None
        if progress >= START_PROGRESS:
            self.group = self.rotation % len(groups)
            self.rotation += 1
            lo, hi = sliding_window(progress)
            self.current_window = (lo, hi)
            in_window = [
                item for item in self.candidates
                if lo - _BOUNDARY_EPS <= item["fraction"] <= hi + _BOUNDARY_EPS
            ]
            if in_window:
                chosen = in_window[int(self.rng.integers(len(in_window)))]
            else:
                # 稀疏目录导致当前滑窗为空时，回退至全局允许池内最接近窗口中心的快照。
                center = 0.5 * (lo + hi)
                chosen = min(
                    self.candidates,
                    key=lambda item: (abs(item["fraction"] - center), item["step"], item["name"]),
                )
            if self._loaded_path != chosen["path"]:
                self.actor.load_state_dict(_weights(chosen["path"]))
                self.actor.eval().requires_grad_(False)
                self._loaded_path = chosen["path"]
            self.current_snapshot = chosen
            self.states = np.zeros((len(groups[self.group]), *self.actor.state_shape), dtype=np.float32)

    def pack(self, actions, group, obs, masks):
        # 只在跨进程传输时扩展动作。学习者的原始动作始终是三个索引。
        packet = np.zeros((*actions.shape[:2], 5), dtype=actions.dtype)
        packet[:, :, 1:4] = actions
        direct, _, states = self.actor(obs[group, 0, :15], self.states, masks[group, 0])
        self.states = states.detach().cpu().numpy()
        packet[group, 1, 0] = 1
        packet[group, 1, 1:] = direct.detach().cpu().numpy()
        return packet

    def metrics(self, buffer, progress):
        action = buffer.actions[:, :, 0]
        feedback = buffer.obs[:-1, :, 0, 15:]
        stats = {"random_initial_probability": random_fraction(progress), "direct_episodes": len(self.record)}
        if self.record:
            stats["direct_score"] = float(np.mean(self.record))
            self.record.clear()
        change = np.mean(self.changes, axis=0)
        self.changes.clear()
        for i, name in enumerate(("altitude", "heading", "speed")):
            hold = action[:, :, i] == KEEP[i]
            valid = buffer.masks[:-1, :, 0, 0] > 0
            starts = hold.copy()
            starts[1:] &= ~hold[:-1] | ~valid[1:]
            stats[f"keep_{name}_rate"] = float(hold.mean())
            stats[f"keep_{name}_run_steps"] = float(hold.sum() / max(1, starts.sum()))
            stats[f"keep_{name}_change"] = float(change[i])
            stats[f"keep_{name}_error"] = float(np.abs(feedback[:, :, i]).mean())
            if i == 0 and buffer.obs.shape[-1] > ALTITUDE_LOCK_OBS_INDEX:
                locked = buffer.obs[:-1, :, 0, ALTITUDE_LOCK_OBS_INDEX] > 1e-6
                stats["keep_altitude_locked_rate"] = float(locked.mean())
                if np.any(~locked):
                    stats["keep_altitude_unlocked_keep_rate"] = float(hold[~locked].mean())
        return stats
