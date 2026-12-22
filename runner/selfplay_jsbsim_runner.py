import torch
import logging
import json
import shutil
from pathlib import Path
import numpy as np
from typing import List
from .base_runner import Runner, ReplayBuffer
from .jsbsim_runner import JSBSimRunner


def _t2n(x):
    return x.detach().cpu().numpy()


class SelfplayJSBSimRunner(JSBSimRunner):

    def __init__(self, config):
        self.no_improvement_evals = 0
        self.convergence_recorded = False
        self.best_elo = -np.inf
        super().__init__(config)

    def load(self):
        self.use_selfplay = self.all_args.use_selfplay 
        assert self.use_selfplay == True, "Only selfplay can use SelfplayRunner"
        self.obs_space = self.envs.observation_space
        self.act_space = self.envs.action_space
        self.num_agents = self.envs.num_agents
        self.num_opponents = self.all_args.n_choose_opponents
        assert self.eval_episodes >= self.num_opponents, \
        f"Number of evaluation episodes:{self.eval_episodes} should be greater than number of opponents:{self.num_opponents}"
        self.init_elo = self.all_args.init_elo
        self.latest_elo = self.init_elo

        # policy & algorithm
        if self.algorithm_name == "ppo":
            from algorithms.ppo.ppo_trainer import PPOTrainer as Trainer
            from algorithms.ppo.ppo_policy import PPOPolicy as Policy
        else:
            raise NotImplementedError
        self.policy = Policy(self.all_args, self.obs_space, self.act_space, device=self.device)
        self.trainer = Trainer(self.all_args, device=self.device)

        # buffer
        self.buffer = ReplayBuffer(self.all_args, self.num_agents // 2, self.obs_space, self.act_space)

        # [Selfplay] allocate memory for opponent policy/data in training
        from algorithms.utils.selfplay import get_algorithm
        args = self.all_args
        self.selfplay_algo = get_algorithm(args.selfplay_algorithm)
        self.mix_pfsp = args.selfplay_algorithm == "mix_pfsp"
        self.direct_pool = None
        if self.mix_pfsp:
            self.selfplay_algo = self.selfplay_algo(args.seed)
            self.mix_version = 0
            self.mix_next_id = 0
            self.mix_eval_rng = np.random.default_rng(args.seed + 1)
            from envs.JSBSim.utils.utils import parse_config
            from envs.JSBSim.envs.singlecombat_env import (
                SELFPLAY_POSTURE_FAR_RANGE_M,
                SELFPLAY_POSTURE_SCORE_SCALE,
                SELFPLAY_SCORE_PRIOR_STEPS,
                SELFPLAY_SCORE_VERSION,
            )
            scene = parse_config(args.scenario_name)
            self.mix_protocol = {
                "scenario": str(args.scenario_name),
                "use_artillery": bool(getattr(scene, "use_artillery", False)),
                "score_version": int(SELFPLAY_SCORE_VERSION),
                "prior_steps": float(SELFPLAY_SCORE_PRIOR_STEPS),
                "posture_far_range_m": float(SELFPLAY_POSTURE_FAR_RANGE_M),
                "posture_score_scale": float(SELFPLAY_POSTURE_SCORE_SCALE),
            }
            if getattr(args, "keep_interface", None):
                self.mix_protocol.update(interface=args.keep_interface)
        if getattr(args, "keep_interface", None) and args.keep_opponent_dir:
            from .keep_opponents import DirectPool
            self.direct_pool = DirectPool(args.keep_opponent_dir, self.device, args.seed)
            self.policy.model_config["keep_reference"] = self.direct_pool.manifest
            if self.mix_pfsp:
                self.mix_protocol.update(reference=self.direct_pool.manifest,
                                         threads=self.n_rollout_threads, buffer=self.buffer_size,
                                         seed=args.seed, radar=args.combat_radar_degradation,
                                         reset_interval=self.eval_interval, total_steps=self.num_env_steps)
            logging.info(
                "KEEP 冻结端到端滑窗对手池：%d 份快照（%s ~ %s，区间 %.0f%%~%.0f%%，窗宽 %.0f%%）",
                self.direct_pool.manifest["count"],
                self.direct_pool.manifest["name_range"][0],
                self.direct_pool.manifest["name_range"][1],
                self.direct_pool.manifest["min_fraction"] * 100.0,
                self.direct_pool.manifest["max_fraction"] * 100.0,
                self.direct_pool.manifest["window_width"] * 100.0,
            )

        assert self.num_opponents <= self.n_rollout_threads, \
            "Number of different opponents({}) must less than or equal to number of training threads({})!" \
            .format(self.num_opponents, self.n_rollout_threads)
        self.policy_pool = {}  # type: dict[str, float]
        self.opponent_policy = [
            Policy(self.all_args, self.obs_space, self.act_space, device=self.device)
            for _ in range(self.num_opponents)]
        self.opponent_env_split = np.array_split(np.arange(self.n_rollout_threads), len(self.opponent_policy))
        self.opponent_obs = np.zeros_like(self.buffer.obs[0])
        self.opponent_rnn_states = np.zeros_like(self.buffer.rnn_states_actor[0])
        self.opponent_masks = np.ones_like(self.buffer.masks[0])

        if self.use_eval:
            self.eval_opponent_policy = Policy(self.all_args, self.obs_space, self.act_space, device=self.device)

        logging.info("\n Load selfplay opponents: Algo {}, num_opponents {}.\n"
                        .format(self.all_args.selfplay_algorithm, self.num_opponents))

        if self.model_dir is not None:
            if not self.mix_pfsp or not self.restore_mix_state():
                self.restore()
                self._seed_fsp_anchors_from_model_dir()

    def _seed_fsp_anchors_from_model_dir(self) -> None:
        """从热启动目录抽取最多 5 个历史里程碑快照注入 FSP 对手池，兼顾防遗忘与新阶段策略快速演化。"""
        if getattr(self, "mix_pfsp", False) or self.model_dir is None:
            return
        model_path = Path(self.model_dir)
        save_path = Path(self.save_dir)
        if model_path.resolve() == save_path.resolve():
            return
        tag = str(getattr(self.all_args, "restore_tag", "latest") or "latest").strip()
        max_ep = int(tag) if tag.isdecimal() else None
        numeric_snaps = []
        for f in model_path.glob("actor_*.pt"):
            stem_id = f.stem[len("actor_"):]
            if stem_id.isdecimal():
                ep = int(stem_id)
                if max_ep is None or ep <= max_ep:
                    numeric_snaps.append((ep, f))
        if not numeric_snaps:
            return
        numeric_snaps.sort(key=lambda item: item[0])
        indices = np.linspace(0, len(numeric_snaps) - 1, num=min(5, len(numeric_snaps)), dtype=int)
        chosen = [numeric_snaps[idx] for idx in sorted(set(indices.tolist()))]
        for ep, src in chosen:
            anchor_key = f"prev_{ep}"
            dst = save_path / f"actor_{anchor_key}.pt"
            shutil.copy2(src, dst)
            self.policy_pool[anchor_key] = float(self.init_elo)
        logging.info("已向 FSP 对手池注入 %d 个热启动历史锚点快照: %s", len(chosen), [f"prev_{ep}" for ep, _ in chosen])

    def warmup(self):
        if getattr(self, "mix_pfsp", False):
            if not self.policy_pool:
                self.save(-1)
            self.reset_opponent()
            return
        # reset env
        obs = self.envs.reset()
        # [Selfplay] divide ego/opponent of initial obs
        self.opponent_obs = obs[:, self.num_agents // 2:, ...]
        obs = obs[:, :self.num_agents // 2, ...]
        self.buffer.step = 0
        self.buffer.obs[0] = obs.copy()

    @torch.no_grad()
    def collect(self, step):
        self.policy.prep_rollout()
        values, actions, action_log_probs, rnn_states_actor, rnn_states_critic \
            = self.policy.get_actions(np.concatenate(self.buffer.obs[step]),
                                      np.concatenate(self.buffer.rnn_states_actor[step]),
                                      np.concatenate(self.buffer.rnn_states_critic[step]),
                                      np.concatenate(self.buffer.masks[step]))
        # split parallel data [N*M, shape] => [N, M, shape]
        values = np.array(np.split(_t2n(values), self.n_rollout_threads))
        actions = np.array(np.split(_t2n(actions), self.n_rollout_threads))
        action_log_probs = np.array(np.split(_t2n(action_log_probs), self.n_rollout_threads))
        rnn_states_actor = np.array(np.split(_t2n(rnn_states_actor), self.n_rollout_threads))
        rnn_states_critic = np.array(np.split(_t2n(rnn_states_critic), self.n_rollout_threads))

        # [Selfplay] get actions of opponent policy
        opponent_actions = np.zeros_like(actions)
        for policy_idx, policy in enumerate(self.opponent_policy):
            if self.direct_pool and policy_idx == self.direct_pool.group:
                continue
            env_idx = self.opponent_env_split[policy_idx]
            opponent_action, opponent_rnn_states \
                = policy.act(np.concatenate(self.opponent_obs[env_idx]),
                                np.concatenate(self.opponent_rnn_states[env_idx]),
                                np.concatenate(self.opponent_masks[env_idx]))
            opponent_actions[env_idx] = np.array(np.split(_t2n(opponent_action), len(env_idx)))
            self.opponent_rnn_states[env_idx] = np.array(np.split(_t2n(opponent_rnn_states), len(env_idx)))
        actions = np.concatenate((actions, opponent_actions), axis=1)
        if self.direct_pool and self.direct_pool.group is not None:
            group = self.opponent_env_split[self.direct_pool.group]
            actions = self.direct_pool.pack(actions, group, self.opponent_obs, self.opponent_masks)

        return values, actions, action_log_probs, rnn_states_actor, rnn_states_critic

    def insert(self, data: List[np.ndarray]):
        obs, actions, rewards, dones, action_log_probs, values, rnn_states_actor, rnn_states_critic = data

        dones_env = np.all(dones.squeeze(axis=-1), axis=-1)

        rnn_states_actor[dones_env == True] = np.zeros(((dones_env == True).sum(), *rnn_states_actor.shape[1:]), dtype=np.float32)
        rnn_states_critic[dones_env == True] = np.zeros(((dones_env == True).sum(), *rnn_states_critic.shape[1:]), dtype=np.float32)

        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)

        # [Selfplay] divide ego/opponent of collecting data
        self.opponent_obs = obs[:, self.num_agents // 2:, ...]
        self.opponent_masks = masks[:, self.num_agents // 2:, ...]
        self.opponent_rnn_states[dones_env == True] = np.zeros(((dones_env == True).sum(), *rnn_states_actor.shape[1:]), dtype=np.float32)
        
        obs = obs[:, :self.num_agents // 2, ...]
        actions = actions[:, :self.num_agents // 2, ...]
        if self.direct_pool and actions.shape[-1] == 5:
            actions = actions[:, :, 1:4]
            group = self.opponent_env_split[self.direct_pool.group]
            self.direct_pool.states[dones_env[group]] = 0
        rewards = rewards[:, :self.num_agents // 2, ...]
        masks = masks[:, :self.num_agents // 2, ...]

        self.buffer.insert(obs, actions, rewards, masks, action_log_probs, values, rnn_states_actor, rnn_states_critic)

    @torch.no_grad()
    def eval(self, total_num_steps):
        logging.info("\nStart evaluation...")
        self.policy.prep_rollout()
        total_episodes = 0
        mix_pfsp = getattr(self, "mix_pfsp", False)

        # [Selfplay] Choose opponent policy for evaluation
        if mix_pfsp:
            eval_choose_opponents = self.selfplay_algo.choose_eval_opponents(
                self.policy_pool, self.num_opponents, self.mix_eval_rng
            )
        else:
            eval_choose_opponents = [self.selfplay_algo.choose(self.policy_pool) for _ in range(self.num_opponents)]
        base_each_episodes, extra_episodes = divmod(self.eval_episodes, self.num_opponents)
        logging.info(f" Choose opponents {eval_choose_opponents} for evaluation")

        eval_average_episode_rewards = np.zeros(self.num_opponents, dtype=np.float32)
        opponent_average_episode_rewards = np.zeros(self.num_opponents, dtype=np.float32)
        eval_average_scores = np.zeros(self.num_opponents, dtype=np.float64)
        all_episode_scores = []

        # use for tacview's timestamp
        self.timestamp = 0
        for opponent_idx, policy_idx in enumerate(eval_choose_opponents):
            # 逐个对手精确收集对应局数，避免多线程异步结束时 np.split 报错或跨对手串账。
            target_episodes = base_each_episodes + (1 if opponent_idx < extra_episodes else 0)
            load_kwargs = {"map_location": self.device, "weights_only": True} if mix_pfsp else {"weights_only": True}
            self.eval_opponent_policy.actor.load_state_dict(
                torch.load(str(self.save_dir) + f'/actor_{policy_idx}.pt', **load_kwargs)
            )
            self.eval_opponent_policy.prep_rollout()
            logging.info(
                f" Load opponent {policy_idx} for evaluation ({total_episodes + 1}/{self.eval_episodes})"
            )

            # reset obs/rnn/mask and cumulative rewards
            if getattr(self, "direct_pool", None):
                seeds = np.random.SeedSequence([self.all_args.seed, self._current_update_version(), 412, opponent_idx])
                obs = self.eval_envs.reset(seeds=seeds.generate_state(self.n_eval_rollout_threads).tolist())
            else:
                obs = self.eval_envs.reset()
            masks = np.ones((self.n_eval_rollout_threads, *self.buffer.masks.shape[2:]), dtype=np.float32)
            rnn_states = np.zeros((self.n_eval_rollout_threads, *self.buffer.rnn_states_actor.shape[2:]), dtype=np.float32)
            opponent_obs = obs[:, self.num_agents // 2:, ...]
            obs = obs[:, :self.num_agents // 2, ...]
            opponent_masks = np.ones_like(masks, dtype=np.float32)
            opponent_rnn_states = np.zeros_like(rnn_states, dtype=np.float32)

            cumulative_rewards = np.zeros((self.n_eval_rollout_threads, *self.buffer.rewards.shape[2:]), dtype=np.float32)
            opponent_cumulative_rewards = np.zeros_like(cumulative_rewards)
            opponent_ego_rewards = []
            opponent_enm_rewards = []
            opponent_scores = []
            collected_episodes = 0

            while collected_episodes < target_episodes:
                # [Selfplay] get actions
                actions, rnn_states = self.policy.act(np.concatenate(obs),
                                                      np.concatenate(rnn_states),
                                                      np.concatenate(masks), deterministic=True)
                actions = np.array(np.split(_t2n(actions), self.n_eval_rollout_threads))
                rnn_states = np.array(np.split(_t2n(rnn_states), self.n_eval_rollout_threads))

                opponent_actions, opponent_rnn_states \
                    = self.eval_opponent_policy.act(np.concatenate(opponent_obs),
                                                    np.concatenate(opponent_rnn_states),
                                                    np.concatenate(opponent_masks), deterministic=True)
                opponent_rnn_states = np.array(np.split(_t2n(opponent_rnn_states), self.n_eval_rollout_threads))
                opponent_actions = np.array(np.split(_t2n(opponent_actions), self.n_eval_rollout_threads))
                actions = np.concatenate((actions, opponent_actions), axis=1)

                # Observe reward and next obs
                obs, eval_rewards, dones, eval_infos = self.eval_envs.step(actions)
                dones_env = np.all(dones.squeeze(axis=-1), axis=-1)

                # [Selfplay] Reset obs, masks, rnn_states
                opponent_obs = obs[:, self.num_agents // 2:, ...]
                obs = obs[:, :self.num_agents // 2, ...]
                # 仅在新回合第一帧清空历史，后续帧恢复记忆；双方分别维护 mask。
                masks.fill(1)
                opponent_masks.fill(1)
                if np.any(dones_env):
                    done_count = int(np.sum(dones_env))
                    masks[dones_env == True] = np.zeros((done_count, *masks.shape[1:]), dtype=np.float32)
                    rnn_states[dones_env == True] = np.zeros((done_count, *rnn_states.shape[1:]), dtype=np.float32)
                    opponent_masks[dones_env == True] = np.zeros((done_count, *opponent_masks.shape[1:]), dtype=np.float32)
                    opponent_rnn_states[dones_env == True] = np.zeros((done_count, *opponent_rnn_states.shape[1:]), dtype=np.float32)

                # [Selfplay] Get rewards
                opponent_rewards = eval_rewards[:, self.num_agents // 2:, ...]
                opponent_cumulative_rewards += opponent_rewards
                eval_rewards = eval_rewards[:, :self.num_agents // 2, ...]
                cumulative_rewards += eval_rewards

                if np.any(dones_env):
                    remaining = target_episodes - collected_episodes
                    done_indices = np.flatnonzero(dones_env)[:remaining]
                    finished_ego = cumulative_rewards[done_indices].copy()
                    finished_enm = opponent_cumulative_rewards[done_indices].copy()
                    opponent_ego_rewards.append(finished_ego)
                    opponent_enm_rewards.append(finished_enm)
                    if mix_pfsp:
                        batch_scores = [float(eval_infos[idx]["selfplay_result"]["score"]) for idx in done_indices]
                        opponent_scores.extend(batch_scores)
                        all_episode_scores.extend(batch_scores)
                    collected_episodes += len(done_indices)
                    total_episodes += len(done_indices)
                    cumulative_rewards[dones_env == True] = 0
                    opponent_cumulative_rewards[dones_env == True] = 0

                # Tacview real time render
                if self.render_mode == "real_time":
                    render_data = [f"#{self.timestamp:.2f}\n"]
                    for sim in self.eval_envs.envs[0]._jsbsims.values():
                        log_msg = sim.log()

                        if log_msg is not None:
                            render_data.append(log_msg + "\n")

                    render_data_str = "".join(render_data)
                    self.tacview.send_data_to_client(render_data_str)
                self.timestamp += 0.2

            ego_ep_rewards = np.concatenate(opponent_ego_rewards, axis=0).squeeze(-1).mean(axis=-1)
            enm_ep_rewards = np.concatenate(opponent_enm_rewards, axis=0).squeeze(-1).mean(axis=-1)
            eval_average_episode_rewards[opponent_idx] = float(ego_ep_rewards.mean())
            opponent_average_episode_rewards[opponent_idx] = float(enm_ep_rewards.mean())
            if mix_pfsp:
                eval_average_scores[opponent_idx] = float(np.mean(opponent_scores))

        # Update elo
        '''
        Elo Rating Algorithm:
            Players with higher ELO ratings have a higher probability of winning a game than players with lower ELO ratings.
            After each game, the ELO rating of players is updated.
            If a player with a higher ELO rating wins, only a few points are transferred from the lower-rated player.
            However if the lower-rated player wins, then the transferred points from a higher-rated player are far greater.

        ego_elo / opponent_elo: Elo scores for each agent
        expected_score: Probability of winning of `ego` agent, i.e. when ego_elo >> opponent_elo, expected_score -> 1.
        actual_score: Outcome for current match, 1: ego win, 0: ego lose, 0.5: tie.

        Update Rule:
            Ra = Ra + K * (outcome - Pa)
            Rb = Rb + K * ((1 - outcome) - Pb) = Rb + K * ((1 - outcome) - (1 - Pa)) = Rb + K * (Pa - outcome)
        '''
        #ego_elo = np.array([self.latest_elo for _ in range(self.n_eval_rollout_threads)])  # 当前策略的 Elo
        ego_elo = np.array([self.latest_elo for _ in range(self.num_opponents)])  # 当前策略的 Elo
        opponent_elo = np.array([self.policy_pool[key] for key in eval_choose_opponents])  # 对手的 Elo
        expected_score = 1 / (1 + 10 ** ((opponent_elo - ego_elo) / 400)) # 期望得分

        # 计算实际得分
        if mix_pfsp:
            actual_score = eval_average_scores
        else:
            actual_score = np.zeros_like(expected_score)
            diff = eval_average_episode_rewards - opponent_average_episode_rewards
            actual_score[diff > 100] = 1 # win
            actual_score[abs(diff) < 100] = 0.5 # tie
            actual_score[diff < -100] = 0 # lose

        K = 32  # K 因子，决定 Elo 变化的幅度
        if mix_pfsp:
            for key in dict.fromkeys(eval_choose_opponents):
                mask = np.array([candidate == key for candidate in eval_choose_opponents], dtype=bool)
                delta_elo = float((K * (expected_score[mask] - actual_score[mask])).mean())
                self.policy_pool[key] = float(self.policy_pool[key]) + delta_elo
        else:
            update_opponent_elo = opponent_elo + K * (expected_score - actual_score) # 更新对手的 Elo
            for i, key in enumerate(eval_choose_opponents):
                self.policy_pool[key] = update_opponent_elo[i]
        update_ego_elo = ego_elo + K * (actual_score - expected_score) # 更新当前策略的 Elo
        self.latest_elo = float(update_ego_elo.mean())

        # Logging
        eval_infos = {}
        eval_infos['eval_average_episode_rewards'] = eval_average_episode_rewards.mean()
        eval_infos['eval_opponent_average_episode_rewards'] = opponent_average_episode_rewards.mean()
        eval_infos['eval_elo_gain'] = (K * (actual_score - expected_score)).mean()
        eval_infos['latest_elo'] = self.latest_elo
        if mix_pfsp:
            eval_infos["eval_selfplay_score"] = float(np.mean(all_episode_scores))
            eval_infos["eval_episodes_completed"] = int(total_episodes)
        logging.info(f" eval ego elo: {ego_elo.mean()} | opponent average elo: {opponent_elo.mean()}\n"
                     f" ego average episode rewards: {eval_infos['eval_average_episode_rewards']}\n"
                     f" opponent average episode rewards: {eval_infos['eval_opponent_average_episode_rewards']}\n"
                     f" elo gain: {(K * (actual_score - expected_score)).mean()} | latest elo score: {self.latest_elo}")
        self.log_info(eval_infos, total_num_steps)
        logging.info("...End evaluation")

        # [Selfplay] Reset opponent for the following training
        if not mix_pfsp:
            self.reset_opponent()
        return float(eval_infos['eval_average_episode_rewards'])

    def update_eval_checkpoint(self, eval_reward, episode):
        if np.isfinite(getattr(self, "latest_elo", -np.inf)) and self.latest_elo > getattr(self, "best_elo", -np.inf):
            self.best_elo = float(self.latest_elo)
            self.save_checkpoint("highest_elo")
            logging.info("保存最高 ELO checkpoint：训练轮次 %d，ELO %.2f", episode + 1, self.best_elo)
        improved = super().update_eval_checkpoint(eval_reward, episode)
        if self.convergence_recorded:
            return
        if improved is not False:
            self.no_improvement_evals = 0
            return
        self.no_improvement_evals += 1
        if self.no_improvement_evals < 10:
            return

        self.save_checkpoint("converged")
        record = {
            "training_round": episode + 1,
            "total_num_steps": self.total_num_steps,
            "eval_average_episode_rewards": float(eval_reward),
            "best_eval_average_episode_rewards": self.best_eval_reward,
            "no_improvement_evals": self.no_improvement_evals,
        }
        path = Path(self.save_dir) / "selfplay_convergence.json"
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        self.convergence_recorded = True
        logging.info("记录首次收敛：训练轮次 %d，步数 %d", episode + 1, self.total_num_steps)

    def _current_update_version(self) -> int:
        if getattr(self, "mix_pfsp", False):
            return int(self.mix_version)
        batch = max(1, int(self.buffer_size) * int(self.n_rollout_threads))
        return int(getattr(self, "total_num_steps", 0) // batch)

    def record_direct_results(self, infos, dones):
        """非 Mix-PFSP 自博弈启用端到端冻结对手池时，记录目标变化与直控对局得分。"""
        if not self.direct_pool:
            return
        self.direct_pool.changes.append(np.mean([info["target_change"] for info in infos], axis=0))
        if self.direct_pool.group is None:
            return
        finished = np.all(dones.reshape(self.n_rollout_threads, -1), axis=1)
        env_indices = self.opponent_env_split[self.direct_pool.group]
        for env_index in env_indices[finished[env_indices]]:
            self.direct_pool.record.append(infos[env_index]["selfplay_result"]["score"])

    def record_mix_results(self, infos, dones):
        """仅使用在线随机探索训练对局更新 Mix-PFSP 采样统计，与确定性评估解耦。"""
        finished = np.all(dones.reshape(self.n_rollout_threads, -1), axis=1)
        if self.direct_pool:
            self.direct_pool.changes.append(np.mean([info["target_change"] for info in infos], axis=0))
        for opponent_id, env_indices in zip(self.training_opponent_ids, self.opponent_env_split):
            for env_index in env_indices[finished[env_indices]]:
                result = infos[env_index]["selfplay_result"]
                if opponent_id is None:
                    self.direct_pool.record.append(result["score"])
                    continue
                self.selfplay_algo.update(opponent_id, result["score"], self.mix_version)

    def restore_mix_state(self) -> bool:
        path = Path(self.model_dir) / "mix_pfsp_state.pt"
        if not path.exists():
            logging.info("加载已有 actor/critic 开启新的 Mix-PFSP 阶段，对手统计从空池建立")
            return False
        state = torch.load(path, map_location=self.device, weights_only=True)
        if state.get("format_version") != 1 or state.get("protocol") != self.mix_protocol:
            raise ValueError("Mix-PFSP 恢复文件的场景或计分协议与当前配置不一致")
        if self.direct_pool:
            self.policy.validate_model_config(self.model_dir)
            self.direct_pool.rotation = state["rotation"]
            self.direct_pool.rng.bit_generator.state = state["direct_rng"]
            self.policy.optimizer.load_state_dict(state["optimizer"])
            self.best_eval_reward = state["best_eval_reward"]
            self.no_improvement_evals = state.get("no_improvement_evals", 0)
            self.convergence_recorded = state.get("convergence_recorded", False)
            for name in ("actor_best.pt", "critic_best.pt", "actor_converged.pt", "critic_converged.pt",
                         "selfplay_convergence.json"):
                source = Path(self.model_dir) / name
                target = Path(self.save_dir) / name
                if source.is_file() and source.resolve() != target.resolve():
                    shutil.copy2(source, target)
            torch.set_rng_state(state["torch_rng"].cpu())
            if self.device.type == "cuda" and "cuda_rng" in state:
                torch.cuda.set_rng_state(state["cuda_rng"].cpu(), self.device)
        snapshot_ids = list(state["pool"])
        for opponent_id in snapshot_ids:
            if not str(opponent_id).isdecimal():
                raise ValueError("Mix-PFSP 快照 ID 必须为非负整数")
            source = Path(self.model_dir) / f"actor_{opponent_id}.pt"
            if not source.is_file():
                raise FileNotFoundError(f"恢复对手池缺少快照：{source}")
        self.selfplay_algo.load_state_dict(state["sampler"])
        for opponent_id in snapshot_ids:
            source = Path(self.model_dir) / f"actor_{opponent_id}.pt"
            target = Path(self.save_dir) / source.name
            if source.resolve() != target.resolve():
                if target.exists():
                    raise FileExistsError(f"恢复目录已存在同名快照：{target}")
                shutil.copy2(source, target)
        self.policy.actor.load_state_dict(state["actor"])
        self.policy.critic.load_state_dict(state["critic"])
        self.policy_pool = {str(key): float(val) for key, val in state["pool"].items()}
        self.latest_elo = float(state["latest_elo"])
        self.mix_version = int(state["version"])
        self.mix_next_id = int(state["next_id"])
        self.mix_eval_rng.bit_generator.state = state["eval_rng"]
        logging.info("恢复 Mix-PFSP 对手池 %d 项及第 %d 轮统计", len(self.policy_pool), self.mix_version)
        return True

    def save(self, episode):
        super().save(episode)
        if getattr(self, "mix_pfsp", False):
            # 单调递增编号确保恢复训练后继续追加不可变历史对手快照。
            snapshot = Path(self.save_dir) / f"actor_{self.mix_next_id}.pt"
            while snapshot.exists():
                self.mix_next_id += 1
                snapshot = Path(self.save_dir) / f"actor_{self.mix_next_id}.pt"
            temporary = snapshot.with_suffix(".tmp")
            torch.save(self.policy.actor.state_dict(), temporary)
            temporary.replace(snapshot)
            self.policy_pool[str(self.mix_next_id)] = float(self.latest_elo)
            self.mix_next_id += 1
            state = {
                "format_version": 1,
                "protocol": self.mix_protocol,
                "actor": self.policy.actor.state_dict(),
                "critic": self.policy.critic.state_dict(),
                "pool": {str(key): float(val) for key, val in self.policy_pool.items()},
                "sampler": self.selfplay_algo.state_dict(),
                "version": int(self.mix_version),
                "next_id": int(self.mix_next_id),
                "latest_elo": float(self.latest_elo),
                "eval_rng": self.mix_eval_rng.bit_generator.state,
            }
            if self.direct_pool:
                state.update(rotation=self.direct_pool.rotation, direct_rng=self.direct_pool.rng.bit_generator.state,
                             optimizer=self.policy.optimizer.state_dict(), best_eval_reward=self.best_eval_reward,
                             no_improvement_evals=self.no_improvement_evals, convergence_recorded=self.convergence_recorded,
                             torch_rng=torch.get_rng_state())
                if self.device.type == "cuda":
                    state["cuda_rng"] = torch.cuda.get_rng_state(self.device)
            # 在同一原子文件中保存学习者权重与采样器状态，避免半写入导致恢复错配。
            path = Path(self.save_dir) / "mix_pfsp_state.pt"
            temporary = path.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.replace(path)
            if getattr(self.all_args, "keep_interface", None):
                # 达到预算内最后一个完整批次时记录完训回执，兼容带/不带 --keep-opponent-dir 的 KEEP 训练。
                self._write_keep_final_receipt(state["actor"], self.mix_version)
            return
        policy_actor_state_dict = self.policy.actor.state_dict()
        # [Selfplay] save policy & performance
        torch.save(policy_actor_state_dict, str(self.save_dir) + f'/actor_{episode}.pt')
        self.policy_pool[str(episode)] = self.latest_elo
        if getattr(self.all_args, "keep_interface", None) and episode >= 0:
            self._write_keep_final_receipt(policy_actor_state_dict, episode + 1)

    def _write_keep_final_receipt(self, actor_state_dict, completed_updates: int) -> None:
        batch = self.buffer_size * self.n_rollout_threads
        if completed_updates == self.num_env_steps // batch:
            from envs.JSBSim.tasks.keep_targets import fingerprint
            receipt = dict(
                budget=self.num_env_steps,
                steps=completed_updates * batch,
                batch=batch,
                sha256=fingerprint(actor_state_dict),
            )
            (Path(self.save_dir) / "keep_final.json").write_text(
                json.dumps(receipt, indent=2), encoding="utf-8"
            )

    def reset_opponent(self):
        mix_pfsp = getattr(self, "mix_pfsp", False)
        update_version = self._current_update_version()
        count = len(self.opponent_policy)
        if self.direct_pool:
            progress = update_version * self.buffer_size * self.n_rollout_threads / self.num_env_steps
            self.direct_pool.select(progress, self.opponent_env_split)
            if self.direct_pool.group is not None:
                count -= 1
        if mix_pfsp:
            choose_opponents = self.selfplay_algo.choose_batch(
                self.policy_pool, count, self.mix_version
            )
        else:
            choose_opponents = [str(self.selfplay_algo.choose(self.policy_pool)) for _ in range(count)]
        if self.direct_pool and self.direct_pool.group is not None:
            choose_opponents.insert(self.direct_pool.group, None)
        load_kwargs = {"map_location": self.device, "weights_only": True}
        for policy, choose_idx in zip(self.opponent_policy, choose_opponents):
            if choose_idx is None:
                continue
            policy.actor.load_state_dict(
                torch.load(str(self.save_dir) + f'/actor_{choose_idx}.pt', **load_kwargs)
            )
            policy.prep_rollout()
        logging.info(f" Choose opponents {choose_opponents} for training")
        if self.direct_pool and self.direct_pool.group is not None:
            lo, hi = self.direct_pool.current_window
            snap = self.direct_pool.current_snapshot
            logging.info(
                " KEEP 端到端冻结对手：组 %d，滑窗 [%.1f%%, %.1f%%]，抽中 %s（%.1f%%）",
                self.direct_pool.group,
                lo * 100.0,
                hi * 100.0,
                snap["name"],
                snap["fraction"] * 100.0,
            )
        self.training_opponent_ids = list(choose_opponents)

        # clear buffer
        self.buffer.clear()
        self.opponent_obs = np.zeros_like(self.opponent_obs)
        self.opponent_rnn_states = np.zeros_like(self.opponent_rnn_states)
        self.opponent_masks = np.ones_like(self.opponent_masks)

        # reset env
        if self.direct_pool:
            # 每次换对手按版本派生初态随机流，使断点续训与正常换组的开局一致。
            seeds = np.random.SeedSequence([self.all_args.seed, update_version, 411]).generate_state(
                self.n_rollout_threads).tolist()
            obs = self.envs.reset(seeds=seeds)
        else:
            obs = self.envs.reset()
        if self.num_opponents > 0:
            self.opponent_obs = obs[:, self.num_agents // 2:, ...]
            obs = obs[:, :self.num_agents // 2, ...]
        self.buffer.obs[0] = obs.copy()

    @torch.no_grad()
    def render(self):
        idx = self.all_args.render_index
        opponent_idx = self.all_args.render_opponent_index
        dir_list = str(self.run_dir).split('/')
        file_path = '/'.join(dir_list[:dir_list.index('results')+1])
        self.policy.actor.load_state_dict(torch.load(str(self.model_dir)+ f'/actor_{idx}.pt'))
        self.policy.prep_rollout()
        self.eval_opponent_policy.actor.load_state_dict(torch.load(str(self.model_dir) + f'/actor_{opponent_idx}.pt',weights_only=True))
        self.eval_opponent_policy.prep_rollout()
        logging.info("\nStart render ...")
        render_episode_rewards = 0
        render_obs = self.envs.reset()
        self.envs.render(mode='txt', filepath=f'{file_path}/{self.experiment_name}.txt.acmi')
        render_masks = np.ones((1, *self.buffer.masks.shape[2:]), dtype=np.float32)
        render_rnn_states = np.zeros((1, *self.buffer.rnn_states_actor.shape[2:]), dtype=np.float32)
        render_opponent_obs = render_obs[:, self.num_agents // 2:, ...]
        render_obs = render_obs[:, :self.num_agents // 2, ...]
        render_opponent_masks = np.ones_like(render_masks, dtype=np.float32)
        render_opponent_rnn_states = np.zeros_like(render_rnn_states, dtype=np.float32)
        while True:
            self.policy.prep_rollout()
            render_actions, render_rnn_states = self.policy.act(np.concatenate(render_obs),
                                                                np.concatenate(render_rnn_states),
                                                                np.concatenate(render_masks),
                                                                deterministic=True)
            render_actions = np.expand_dims(_t2n(render_actions), axis=0)
            render_rnn_states = np.expand_dims(_t2n(render_rnn_states), axis=0)
            render_opponent_actions, render_opponent_rnn_states \
                = self.eval_opponent_policy.act(np.concatenate(render_opponent_obs),
                                                np.concatenate(render_opponent_rnn_states),
                                                np.concatenate(render_opponent_masks),
                                                deterministic=True)
            render_opponent_actions = np.expand_dims(_t2n(render_opponent_actions), axis=0)
            render_opponent_rnn_states = np.expand_dims(_t2n(render_opponent_rnn_states), axis=0)
            render_actions = np.concatenate((render_actions, render_opponent_actions), axis=1)
            # Obser reward and next obs
            render_obs, render_rewards, render_dones, render_infos = self.envs.step(render_actions)
            render_rewards = render_rewards[:, :self.num_agents // 2, ...]
            render_episode_rewards += render_rewards
            self.envs.render(mode='txt', filepath=f'{file_path}/{self.experiment_name}.txt.acmi')
            if render_dones.all():
                break
            render_opponent_obs = render_obs[:, self.num_agents // 2:, ...]
            render_obs = render_obs[:, :self.num_agents // 2, ...]
        print(render_episode_rewards)
