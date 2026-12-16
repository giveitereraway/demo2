"""无武器 KEEP 最终对比使用的配对统计，重采样单位为初态。"""
from collections import defaultdict

import numpy as np


def paired_summary(rows, seed):
    if not rows or "keep_actor" not in rows[0]:
        return {}
    side = rows[0]["keep_actor"]
    other = "actor_b" if side == "actor_a" else "actor_a"
    groups = defaultdict(dict)
    conditions = {str(r.get("condition_id", "")) for r in rows}
    for r in rows:
        key = int(r["pair_seed"])
        slot = (str(r.get("condition_id", "")), int(r["episode"]) % 2)
        if slot in groups[key] or side != r["keep_actor"]:
            raise ValueError("配对记录重复或模型顺序不一致")
        delta = []
        for field in ("reward", "advantage_window_occupancy", "early_stop"):
            delta.append(float(r[f"{side}_{field}"]) - float(r[f"{other}_{field}"]))
        groups[key][slot] = delta
    if any(len(pair) != 2 * len(conditions) for pair in groups.values()):
        raise ValueError("每个初态在所有条件下都必须有两条换边记录")
    pairs = np.array([np.mean(list(pair.values()), axis=0) for pair in groups.values()])
    reward, occupancy, early = pairs.mean(axis=0)
    rng = np.random.default_rng(seed)
    ci = None
    if len(pairs) > 1:
        means = np.concatenate([rng.choice(pairs[:, 0], (100, len(pairs))).mean(1) for _ in range(100)])
        ci = np.quantile(means, [.025, .975]).tolist()
    # 每个初态在每个条件下都有两局，故各方逐局均值与分组等权均值相同。
    def averages(actor):
        return {
            "mean_reward": float(np.mean([float(r[f"{actor}_reward"]) for r in rows])),
            "advantage_window_occupancy": float(np.mean([float(r[f"{actor}_advantage_window_occupancy"]) for r in rows])),
            "early_stop_rate": float(np.mean([float(r[f"{actor}_early_stop"]) for r in rows])),
        }

    return {"keep_comparison": dict(
        keep_actor=side, pairs=len(pairs), conditions=len(conditions), bootstrap_seed=seed,
        keep=averages(side), direct=averages(other),
        reward_difference=float(reward), reward_difference_ci95=ci,
        occupancy_difference=float(occupancy), early_stop_difference=float(early),
        meets_goal=bool(ci and ci[0] > 0 and occupancy >= 0 and early <= 0),
    )}
