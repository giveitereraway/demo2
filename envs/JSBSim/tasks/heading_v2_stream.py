"""V2 只回放高层的离散动作，按本机当前真值重建每个绝对目标。"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import keep_targets
from ..core.catalog import Catalog as c
from ..utils.utils import parse_config


ARCHIVE = Path(__file__).resolve().parents[1] / "configs/1/heading_agile_v2_streams.npz"


@lru_cache(maxsize=1)
def command_bank():
    """每进程只读一次。对局双方只能同时进入训练集或同时进入验证集。"""
    config = parse_config(keep_targets.V2_SCENARIO)
    levels = keep_targets.grid(config)
    hold_s = keep_targets.altitude_hold_seconds(config)
    dt = config.agent_interaction_steps / config.sim_freq
    with np.load(ARCHIVE, allow_pickle=False) as data:
        if (not np.array_equal(data["grid"], np.concatenate(levels))
                or float(data["hold_s"]) != hold_s or float(data["dt"]) != dt):
            raise ValueError("指令库的网格、保持时长或仿真周期不匹配")
        train, validation = data["train"], data["validation"]
        seeds = data["episode_seeds"]
        if (len(np.unique(seeds)) != len(seeds) or len(seeds) * 2 != len(train) + len(validation)):
            raise ValueError("指令库对局编号重复或双方数量不匹配")
    for array in (train, validation):
        if (array.ndim != 3 or array.shape[1:] != (config.max_steps, 3)
                or not len(array) or len(array) % 2 or array.dtype != np.uint8
                or np.any(array > keep_targets.KEEP)):
            raise ValueError("指令库形状或离散动作索引异常")
        for commands in array:
            writes = np.flatnonzero(commands[:, 0] != keep_targets.KEEP[0])
            if np.any(np.diff(writes) < round(hold_s / dt)):
                raise ValueError("指令库存在提前改写高度的动作")
        array.setflags(write=False)
    return levels, hold_s, dt, train, validation


class CommandStream:
    """一局一个指令序列，换令前累计本步误差，保护终止不补造后续样本。"""

    def __init__(self, sim, config, rng, *, validation_index=None):
        levels, hold_s, dt, train, validation = command_bank()
        limits = keep_targets.target_limits(config)
        if dt != config.agent_interaction_steps / config.sim_freq or limits is None:
            raise ValueError("单机接口与分层指令流不匹配")
        self.state = keep_targets.TargetState(levels, sim, hold_s, limits=limits)
        if validation_index is None:
            self.commands = train[rng.integers(len(train))]
            if len(self.commands) != config.max_steps:
                raise ValueError("单机回合长度与训练流不匹配")
        else:
            # 每条留出轨迹依次取不同时间窗，按样本编号索引，不依赖并行进程数和提前退出。
            cycle, row = divmod(validation_index, len(validation))
            length = round(config.v2_stream_eval_seconds / dt)
            if not 0 < length <= validation.shape[1]:
                raise ValueError("连续验证时长超出指令库范围")
            start = cycle * length % (validation.shape[1] - length + 1)
            self.commands = validation[row, start:start + length]
        self.errors = np.empty((len(self.commands), 3), dtype=np.float32)
        self.issue(sim, 0)

    def issue(self, sim, index):
        self.state.update(self.commands[index], sim)
        altitude, heading, speed = self.state.target
        sim.set_property_values([c.target_altitude_ft, c.target_heading_deg, c.target_velocities_u_mps],
                                [altitude / 0.3048, heading, speed])

    def after_action(self, sim, step, errors, done, info, evaluating):
        self.errors[step - 1] = np.abs(errors)
        if done:
            # 训练只传逐局均值，评估保留逐步绝对误差，便于使用同一组物理阈值。
            info["v2_stream_mae"] = self.errors[:step].mean(axis=0)
            info["v2_stream_length"] = len(self.commands)
            if evaluating:
                info["v2_stream_errors"] = self.errors[:step].copy()
        else:
            self.issue(sim, step)
