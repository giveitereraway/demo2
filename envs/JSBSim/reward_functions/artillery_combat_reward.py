"""无武器机炮空战训练期零和血量差分与机炮击杀事件奖励函数。"""
from .reward_function_base import BaseRewardFunction


class ArtilleryCombatReward(BaseRewardFunction):
    """在训练期启用 use_artillery=true 时提供严格零和的机炮命中差分势函数与机炮击杀 +200 奖励（对称配平 EventDrivenReward 的 -200 被击落惩罚）。"""

    def __init__(self, config):
        super().__init__(config)
        # 默认作为势函数运行，使得累积奖励严格等于终局净血量优势 + 击杀奖励
        self.is_potential = getattr(self.config, f"{self.__class__.__name__}_potential", True)
        self.hp_weight = float(getattr(self.config, f"{self.__class__.__name__}_hp_weight", 1.0))
        self.kill_bonus = float(getattr(self.config, f"{self.__class__.__name__}_kill_bonus", 200.0))
        self.include_enemy_crash = bool(getattr(self.config, f"{self.__class__.__name__}_include_enemy_crash", True))
        self.reward_item_names = [self.__class__.__name__, f"{self.__class__.__name__}_hp", f"{self.__class__.__name__}_kill"]

    def get_reward(self, task, env, agent_id):
        ego = env.agents[agent_id]
        enm = ego.enemies[0]
        ego_hp = max(0.0, float(ego.bloods))
        enm_hp = max(0.0, float(enm.bloods))

        hp_term = self.hp_weight * (ego_hp - enm_hp)
        # 仅统计非导弹近距击杀（机炮直接击落，或机动压迫使敌机超载/触地坠毁且本机存活，与 EventDrivenReward -200 严格零和配平）
        missile_kill = any(getattr(m, "is_success", False) for m in getattr(ego, "launch_missiles", ()))
        enemy_down = bool(enm.is_shotdown) or (
            self.include_enemy_crash and bool(ego.is_alive) and bool(getattr(enm, "is_crash", False))
        )
        kill_term = self.kill_bonus if (enemy_down and not missile_kill) else 0.0
        total = hp_term + kill_term
        return self._process(total, agent_id, (hp_term, kill_term))
