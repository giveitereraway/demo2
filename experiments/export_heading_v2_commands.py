"""用冻结的旧 KeepHold 高层自对弈推理，导出单机 V2 可复用的离散指令。"""
import argparse
import importlib
from pathlib import Path

import numpy as np
import torch

from envs.JSBSim.envs.singlecombat_env import SingleCombatEnv
from envs.JSBSim.tasks import keep_targets


@torch.inference_mode()
def export(high_dir, low_path, output, seed):
    duel = importlib.import_module("experiments.1v1")
    torch.set_num_threads(1)
    device = torch.device("cpu")
    scenario = keep_targets.HOLD_SCENARIO
    env = SingleCombatEnv(scenario, lowlevel_actor_path=str(low_path))
    env.set_initial_course(1, 1)
    low = duel.load_lowlevel_policy(device, actor_path=low_path)
    names = ("actor_600.pt", "actor_800.pt", "actor_1000.pt", "actor_latest.pt")
    try:
        actors = [duel.load_controller("actor_a", high_dir / name, scenario, low, device).actor.eval()
                  for name in names]
        traces, seeds, models = [], [], []
        for attempt in range(128):
            episode_seed = seed + attempt
            env.seed(episode_seed)
            obs = env.reset()
            i = len(traces)
            pair = (i % 4, (i + 1 + i // 4 % 3) % 4)
            states = [np.zeros((1, *actors[j].state_shape), dtype=np.float32) for j in pair]
            masks = np.ones((1, 1), dtype=np.float32)
            steps = []
            for _ in range(1000):
                commands = []
                for side, j in enumerate(pair):
                    action, _, states[side] = actors[j](obs[side:side+1], states[side], masks, deterministic=True)
                    commands.append(action[0].cpu().numpy())
                actions = np.stack(commands)
                obs, _, done, _ = env.step(actions)
                steps.append(actions)
                if done.any():
                    break
            # 始终按完整的双方同局切分，绝不拼接中断的回合。
            if len(steps) == 1000:
                traces.append(np.stack(steps).transpose(1, 0, 2).astype(np.uint8))
                seeds.append(episode_seed)
                models.append(pair)
            if len(traces) == 32:
                break
        if len(traces) != 32:
            raise RuntimeError("冻结权重未生成足够多的完整指令序列")
        data = np.stack(traces)
        grid = keep_targets.grid(env.config)
        with output.open("xb") as stream:
            np.savez_compressed(stream, train=data[:24].reshape(-1, 1000, 3),
                                validation=data[24:].reshape(-1, 1000, 3), episode_seeds=seeds,
                                actor_indices=models, actor_names=names, dt=env.time_interval,
                                hold_s=env.task.altitude_hold_s, grid=np.concatenate(grid),
                                actor_hashes=[keep_targets.fingerprint(a.state_dict()) for a in actors],
                                low_hash=keep_targets.fingerprint(low.state_dict()))
        print("指令库", data.shape, "非 KEEP 比例", (data != keep_targets.KEEP).mean(axis=(0, 1, 2)))
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--high-dir", type=Path, required=True)
    parser.add_argument("--low-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=712030)
    args = parser.parse_args()
    export(args.high_dir, args.low_path, args.output, args.seed)
