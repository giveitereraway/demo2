import numpy as np
from typing import Dict, List
from abc import ABC, abstractstaticmethod


def get_algorithm(algo_name):
    if algo_name == 'sp':
        return SP
    elif algo_name == 'fsp':
        return FSP
    elif algo_name == 'pfsp':
        return PFSP
    elif algo_name == 'mix_pfsp':
        return MixPFSP
    else:
        raise NotImplementedError("Unknown algorithm {}".format(algo_name))


class SelfplayAlgorithm(ABC):

    @abstractstaticmethod
    def choose(agents_elo: Dict[str, float], **kwargs) -> str:
        pass

    @abstractstaticmethod
    def update(agents_elo: Dict[str, float], eval_results: Dict[str, List[float]], **kwargs) -> None:
        pass


class SP(SelfplayAlgorithm):

    @staticmethod
    def choose(agents_elo: Dict[str, float], **kwargs) -> str:
        return list(agents_elo.keys())[-1]

    @staticmethod
    def update(agents_elo: Dict[str, float], eval_results: Dict[str, List[float]], **kwargs) -> None:
        pass


class FSP(SelfplayAlgorithm):

    @staticmethod
    def choose(agents_elo: Dict[str, float], **kwargs) -> str:
        return np.random.choice(list(agents_elo.keys()))

    @staticmethod
    def update(agents_elo: Dict[str, float], eval_results: Dict[str, List[float]], **kwargs) -> None:
        pass


class PFSP(SelfplayAlgorithm):

    @staticmethod
    def choose(agents_elo: Dict[str, float], lam=1, s=100, **kwargs) -> str:
        history_elo = np.array(list(agents_elo.values()))
        sample_probs = 1. / (1. + 10. ** (-(history_elo - np.median(history_elo)) / 400.)) * s
        """ meta-solver """
        k = float(len(sample_probs) + 1)
        meta_solver_probs = np.exp(lam / k * sample_probs) / np.sum(np.exp(lam / k * sample_probs))
        opponent_idx = np.random.choice(a=list(agents_elo.keys()), size=1, p=meta_solver_probs).item()
        return opponent_idx

    @staticmethod
    def update(agents_elo: Dict[str, float], eval_results: Dict[str, List[float]]) -> None:
        pass


class MixPFSP:
    """结合非对称课程优先级、遗忘回落召回、全池均匀覆盖与最新快照锚定的混合优先自博弈采样器。"""

    def __init__(
        self,
        seed: int = 1,
        window: int = 50,
        weights=(0.5, 0.2, 0.2, 0.1),
        min_games: int = 20,
        delta: float = 0.1,
        age_half_life: float = 200.0,
    ):
        self.weights = np.asarray(weights, dtype=float)
        if (
            self.weights.shape != (4,)
            or not np.isfinite(self.weights).all()
            or (self.weights < 0).any()
            or not np.isclose(self.weights.sum(), 1.0)
        ):
            raise ValueError("Mix-PFSP 的四项权重必须非负、有限且和为 1")
        if window < 1 or not 1 <= min_games <= window:
            raise ValueError("滑动窗口须为正数，且最低有效局数须在 [1, window] 范围内")
        if not np.isfinite(delta) or not 0.0 <= delta <= 1.0:
            raise ValueError("遗忘回落阈值 delta 须在 [0, 1] 内")
        if not np.isfinite(age_half_life) or age_half_life <= 0.0:
            raise ValueError("陈旧度折旧半衰期 age_half_life 必须为有限正数")
        self.window = int(window)
        self.min_games = int(min_games)
        self.delta = float(delta)
        self.age_half_life = float(age_half_life)
        self.rng = np.random.default_rng(seed)
        self.stats: Dict[str, dict] = {}

    def candidates(self, pool: Dict[str, float]) -> List[str]:
        ids = list(pool.keys())
        if not ids:
            raise ValueError("Mix-PFSP 对手池为空")
        return ids

    def update(self, opponent_id: str, score: float, version: int = 0) -> None:
        if not np.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("单局得分须在 [0, 1] 内")
        key = str(opponent_id)
        stat = self.stats.setdefault(
            key,
            {"results": [], "count": 0, "best": None, "last_version": int(version)},
        )
        stat["results"] = (stat["results"] + [float(score)])[-self.window:]
        stat["count"] = int(stat["count"]) + 1
        stat["last_version"] = int(version)
        raw_score = (1.0 + sum(stat["results"])) / (2.0 + len(stat["results"]))
        if len(stat["results"]) >= self.min_games:
            prev_best = stat["best"]
            stat["best"] = float(raw_score if prev_best is None else max(raw_score, prev_best))

    def probabilities(self, pool: Dict[str, float], version: int = 0):
        ids = self.candidates(pool)
        scores = np.full(len(ids), 0.5, dtype=float)
        forgotten = np.zeros(len(ids), dtype=float)
        current_version = int(version)

        for index, opponent_id in enumerate(ids):
            stat = self.stats.get(opponent_id)
            if stat is None or not stat["results"]:
                continue
            raw_score = (1.0 + sum(stat["results"])) / (2.0 + len(stat["results"]))
            age = max(0, current_version - int(stat["last_version"]))
            decay = 0.5 ** (age / self.age_half_life)
            # 长期未交手时将有效胜率向 0.5 先验平滑收缩，避免硬清零导致阶跃跳变。
            scores[index] = 0.5 + decay * (raw_score - 0.5)
            if len(stat["results"]) >= self.min_games and stat["best"] is not None:
                # 仅当真实交手胜率相比历史峰值显著回落时触发防遗忘召回。
                drop = max(float(stat["best"]) - raw_score - self.delta, 0.0)
                forgotten[index] = decay * drop

        uniform = np.full(len(ids), 1.0 / len(ids), dtype=float)
        # 非对称分段课程函数：峰值位于 0.5，对高胜率弱手衰减至 0，对低胜率强敌保留 >=0.5 高权重。
        curriculum = np.where(
            scores < 0.5,
            0.5 + scores,
            4.0 * scores * (1.0 - scores),
        )
        curriculum = curriculum / curriculum.sum() if curriculum.sum() > 0.0 else uniform
        forgotten = forgotten / forgotten.sum() if forgotten.sum() > 0.0 else uniform
        latest = np.zeros(len(ids), dtype=float)
        latest[-1] = 1.0

        probabilities = self.weights @ np.stack((curriculum, forgotten, uniform, latest))
        probabilities = probabilities / probabilities.sum()
        return ids, probabilities

    def choose(self, pool: Dict[str, float], version: int = 0) -> str:
        ids, probabilities = self.probabilities(pool, version)
        return str(self.rng.choice(ids, p=probabilities))

    def choose_batch(self, pool: Dict[str, float], count: int, version: int = 0) -> List[str]:
        if count < 1:
            raise ValueError("采样对手数必须为正整数")
        ids, probabilities = self.probabilities(pool, version)
        nonzero_count = int(np.count_nonzero(probabilities > 0.0))
        replace = len(ids) < count or nonzero_count < count
        chosen = self.rng.choice(ids, size=count, replace=replace, p=probabilities)
        return [str(item) for item in chosen.tolist()]

    @staticmethod
    def choose_eval_opponents(
        pool: Dict[str, float],
        count: int,
        rng: np.random.Generator,
    ) -> List[str]:
        """按历史池分层均匀抽取评估对手，与 FSP 验证基准保持同分布且降低抽样方差。"""
        if count < 1:
            raise ValueError("评估对手数必须为正整数")
        ids = list(pool.keys())
        if not ids:
            raise ValueError("评估对手池为空")
        if len(ids) >= count:
            buckets = np.array_split(np.arange(len(ids)), count)
            return [ids[int(rng.choice(bucket))] for bucket in buckets]
        repeats, remainder = divmod(count, len(ids))
        chosen = ids * repeats
        if remainder > 0:
            extra_indices = rng.choice(len(ids), size=remainder, replace=False)
            chosen.extend(ids[int(idx)] for idx in extra_indices)
        return [str(item) for item in chosen]

    def state_dict(self) -> dict:
        serialized_stats = {}
        for key, stat in self.stats.items():
            serialized_stats[str(key)] = {
                "results": [float(val) for val in stat["results"]],
                "count": int(stat["count"]),
                "best": None if stat["best"] is None else float(stat["best"]),
                "last_version": int(stat["last_version"]),
            }
        return {
            "config": {
                "window": int(self.window),
                "weights": [float(w) for w in self.weights.tolist()],
                "min_games": int(self.min_games),
                "delta": float(self.delta),
                "age_half_life": float(self.age_half_life),
            },
            "stats": serialized_stats,
            "rng": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict) -> None:
        if state.get("config") != self.state_dict()["config"]:
            raise ValueError("恢复 Mix-PFSP 时采样参数必须与保存时一致")
        restored_stats = {}
        for key, stat in state["stats"].items():
            restored_stats[str(key)] = {
                "results": [float(val) for val in stat["results"]],
                "count": int(stat["count"]),
                "best": None if stat["best"] is None else float(stat["best"]),
                "last_version": int(stat["last_version"]),
            }
        self.stats = restored_stats
        self.rng.bit_generator.state = state["rng"]
