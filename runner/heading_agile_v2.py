"""单机 V2 验证和模型选择，使用物理误差，不替换原有的奖励最优模型。"""
import json
from pathlib import Path

import numpy as np


def command_metrics(commands, limits):
    """按实际完成的指令段统计，提前安全终止和局尾截断均不冒充到期样本。"""
    errors = np.abs([info["v2_errors"] for info in commands])
    passed = errors <= limits
    result = {
        "v2_stage": commands[-1]["v2_stage"],
        "v2_segments": len(commands),
        "v2_early_rate": np.mean([info["v2_early"] for info in commands]),
        "v2_joint_rate": passed.all(axis=1).mean(),
    }
    for i, name in enumerate(("heading", "altitude", "speed")):
        result[f"v2_{name}_pass"] = passed[:, i].mean()
    speed_delta = np.array([info["v2_offsets"][2] or 0 for info in commands])
    for name, mask in (("accel", speed_delta > 0), ("decel", speed_delta < 0)):
        if mask.any():
            result[f"v2_{name}_mae_mps"] = errors[mask, 2].mean()
    return result


def validation_metrics(episodes, limits):
    """安全终止计为失败。只有飞满 12 秒的样本才能计算 12 秒末误差。"""
    cases = np.array([info["v2_case"] for info in episodes])
    errors = np.abs([info["heading_tracking_errors"] for info in episodes])
    finished = np.array([info.get("heading_tracking_timeout", False) for info in episodes], dtype=bool)
    passed = (errors <= limits) & finished[:, None]
    joint = passed.all(axis=1)
    metrics = {"v2_eval_safety_failure_rate": float((~finished).mean()),
               "v2_eval_joint_rate": float(joint.mean())}
    for name in sorted(set(cases)):
        mask = cases == name
        complete = mask & finished
        metrics[f"v2_eval_{name}_joint_rate"] = float(joint[mask].mean())
        if complete.any():
            for i, axis in enumerate(("heading_deg", "altitude_m", "speed_mps")):
                metrics[f"v2_eval_{name}_{axis}"] = float(errors[complete, i].mean())
    for i, axis in enumerate(("heading", "altitude", "speed")):
        metrics[f"v2_eval_{axis}_pass"] = float(passed[:, i].mean())
        metrics[f"v2_eval_HAV_{axis}_pass"] = float(passed[cases == "HAV", i].mean())
    if finished.any():
        metrics["v2_eval_altitude_mae_m"] = float(errors[finished, 1].mean())
    return metrics


def stream_metrics(episodes, limits):
    """逐步按刚执行完的指令计分。保护退出后的计划步仍计入分母，得分为零。"""
    errors = np.concatenate([info["v2_stream_errors"] for info in episodes])
    planned = sum(info["v2_stream_length"] for info in episodes)
    finished = sum(bool(info.get("heading_tracking_timeout")) for info in episodes)
    result = {
        "v2_stream_episodes": len(episodes),
        "v2_stream_safety_failure_rate": 1 - finished / len(episodes),
        "v2_stream_joint_rate": float((errors <= limits).all(axis=1).sum() / planned),
        "v2_stream_score": float((1 / (1 + errors / limits)).mean(axis=1).sum() / planned),
    }
    for i, name in enumerate(("heading_deg", "altitude_m", "speed_mps")):
        result[f"v2_stream_mae_{name}"] = float(errors[:, i].mean())
    return result


def record_tracking_best(runner, steps, episodes, streams=()):
    args = runner.all_args
    metrics = validation_metrics(episodes, args.heading_error_limits)
    if streams:
        metrics.update(stream_metrics(streams, np.asarray(args.heading_error_limits)))
    # 保护终止优先，固定指令与连续指令一起参与选模。
    if "v2_eval_altitude_mae_m" not in metrics or not np.isfinite(list(metrics.values())).all():
        return metrics
    failures = sum(not info.get("heading_tracking_timeout", False) for info in (*episodes, *streams))
    break_keys = [f"v2_eval_{k}_joint_rate" for k in ("H90", "H135", "H175") if f"v2_eval_{k}_joint_rate" in metrics]
    if break_keys:
        break_rate = float(np.mean([metrics[k] for k in break_keys]))
        metrics["v2_eval_break_joint_rate"] = break_rate
        fixed_score = float((metrics["v2_eval_joint_rate"] + metrics["v2_eval_HAV_joint_rate"] + break_rate) / 3.0)
    else:
        fixed_score = 0.5 * (metrics["v2_eval_joint_rate"] + metrics["v2_eval_HAV_joint_rate"])
    combined = 0.75 * fixed_score + 0.25 * metrics["v2_stream_score"] if streams else fixed_score
    metrics["v2_tracking_score"] = combined
    score = [-failures / (len(episodes) + len(streams)), combined, -metrics["v2_eval_altitude_mae_m"]]
    path = Path(runner.save_dir) / "heading_tracking_best.json"
    if path.exists() and score <= json.loads(path.read_text(encoding="utf-8"))["score"]:
        return metrics
    runner.save_checkpoint("tracking_best")
    record = dict(env_steps=int(steps), eval_seed=args.heading_target_eval_seed,
                  episodes=len(episodes), stream_episodes=len(streams), error_limits_deg_m_mps=args.heading_error_limits,
                  score=score, metrics=metrics)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)
    return metrics
