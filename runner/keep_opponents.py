"""无武器 KEEP 训练的冻结对手。只允许同一轮训练的中间版本。"""
import json
import re
from pathlib import Path

import numpy as np
import torch
import yaml
from gymnasium import spaces

from algorithms.ppo.ppo_actor import PPOActor
from envs.JSBSim.tasks.keep_targets import KEEP, fingerprint, random_fraction
from envs.JSBSim.tasks.singlecombat_task import LOWLEVEL_ACT_SPACE, build_lowlevel_actor_args


def _weights(path):
    return torch.load(path, map_location="cpu", weights_only=True)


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
        latest = root / "actor_latest.pt"
        excluded = fingerprint(_weights(latest))
        if not (root / "model_config.json").is_file():
            raise ValueError("端到端对手缺少 model_config.json")
        obs = spaces.Box(-10., 10., shape=(15,))
        args = build_lowlevel_actor_args(latest, obs)
        self.actors = []
        self.manifest = {"final_sha256": excluded, "steps": total, "snapshots": [],
                         "model_config": json.loads((root / "model_config.json").read_text(encoding="utf-8"))}
        used = {excluded}
        remaining = {p: s for p, s in steps.items() if 0 < s < total and p.is_file()}
        for fraction in (.25, .5, .75):
            while remaining:
                path = min(remaining, key=lambda p: (abs(remaining[p] - total * fraction), remaining[p], p.name))
                step = remaining.pop(path)
                weights = _weights(path)
                digest = fingerprint(weights)
                if digest in used:
                    continue
                used.add(digest)
                actor = PPOActor(args, obs, LOWLEVEL_ACT_SPACE, device=device)
                actor.load_state_dict(weights)
                self.actors.append(actor.eval().requires_grad_(False))
                self.manifest["snapshots"].append(dict(name=path.name, step=step, sha256=digest))
                break
            else:
                raise ValueError("同一端到端训练目录中需要三份与最终权重不同的中间快照")
        self.rng = np.random.default_rng([seed, 281])
        self.group = None
        self.record = []
        self.changes = []
        self.rotation = 0

    def select(self, progress, groups):
        self.group = None
        if progress >= .2:
            self.group = self.rotation % len(groups)
            self.rotation += 1
            self.actor = self.actors[int(self.rng.integers(len(self.actors)))]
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
        return stats
