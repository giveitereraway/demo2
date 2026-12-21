import json
import logging
import math
import os
import sys
from numbers import Real
from pathlib import Path

import torch
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
from algorithms.utils.buffer import ReplayBuffer

def _t2n(x):
    return x.detach().cpu().numpy()


class Runner(object):
    def __init__(self, config):

        self.all_args = config['all_args']
        self.envs = config['envs']
        self.eval_envs = config['eval_envs']
        self.device = config['device']
        self.render_mode = config['render_mode']
        
        # Tacview render obj
        self.tacview = None
        if self.render_mode == "real_time":
            from runner.tacview import Tacview
            self.tacview = Tacview()

        # parameters
        self.env_name = self.all_args.env_name
        self.algorithm_name = self.all_args.algorithm_name
        self.experiment_name = self.all_args.experiment_name
        self.num_env_steps = int(self.all_args.num_env_steps)
        self.n_rollout_threads = self.all_args.n_rollout_threads
        self.n_eval_rollout_threads = self.all_args.n_eval_rollout_threads
        self.buffer_size = self.all_args.buffer_size
        self.swanlab_run = config.get("swanlab_run")
        self.latest_metrics = {}

        # interval
        self.save_interval = self.all_args.save_interval
        self.log_interval = self.all_args.log_interval
        self.use_eval = self.all_args.use_eval
        self.eval_interval = self.all_args.eval_interval
        self.eval_episodes = self.all_args.eval_episodes

        if self.use_eval and (self.eval_interval < 1 or self.eval_episodes < 1):
            raise ValueError("验证间隔和验证回合数必须大于 0")
        self.best_eval_reward = -np.inf

        # dir
        self.model_dir = self.all_args.model_dir
        self.run_dir = config["run_dir"]
        self.save_dir = str(self.run_dir)
        os.makedirs(self.save_dir, exist_ok=True)

        self.load()

    def load(self):
        # algorithm
        if self.algorithm_name == "ppo":
            from ..algorithms.ppo.ppo_trainer import PPOTrainer as Trainer
            from ..algorithms.ppo.ppo_policy import PPOPolicy as Policy
        else:
            raise NotImplementedError
        self.policy = Policy(self.all_args,
                             self.envs.observation_space,
                             self.envs.action_space,
                             device=self.device)
        self.trainer = Trainer(self.all_args, self.policy, device=self.device)

        # buffer
        self.buffer = ReplayBuffer(self.all_args,
                                   self.envs.observation_space,
                                   self.envs.action_space)

        if self.model_dir is not None:
            self.restore()

    def run(self):
        raise NotImplementedError

    def warmup(self):
        raise NotImplementedError

    def collect(self, step):
        raise NotImplementedError

    def rollout(self):
        raise NotImplementedError

    @torch.no_grad() # 使得在本函数运行的代码都不计算梯度，也不会进行反向传播
    def compute(self):
        self.policy.prep_rollout()
        next_values = self.policy.get_values(np.concatenate(self.buffer.obs[-1]),
                                             np.concatenate(self.buffer.rnn_states_critic[-1]),
                                             np.concatenate(self.buffer.masks[-1]))
        next_values = np.array(np.split(_t2n(next_values), self.buffer.n_rollout_threads))
        self.buffer.compute_returns(next_values)

    def train(self):
        self.policy.prep_training()
        train_infos = self.trainer.train(self.policy, self.buffer)
        self.buffer.after_update()
        return train_infos

    def save(self):
        self.save_checkpoint("latest")

    def save_checkpoint(self, tag):
        if hasattr(self.policy, "save_model_config"):
            self.policy.save_model_config(self.save_dir)
        torch.save(self.policy.actor.state_dict(), os.path.join(self.save_dir, f"actor_{tag}.pt"))
        torch.save(self.policy.critic.state_dict(), os.path.join(self.save_dir, f"critic_{tag}.pt"))

    def update_eval_checkpoint(self, eval_reward, episode):
        """保存验证奖励创新高的模型，返回是否创新高，无效结果返回 None。"""
        eval_reward = float(np.mean(eval_reward))
        if not np.isfinite(eval_reward):
            logging.warning("验证奖励不是有限值，跳过本次 checkpoint 更新")
            return None
        if eval_reward > self.best_eval_reward:
            self.save_checkpoint("best")
            self.best_eval_reward = eval_reward
            logging.info("保存最佳 checkpoint：训练轮次 %d，验证奖励 %.6g", episode + 1, eval_reward)
            return True
        return False

    def restore(self):
        if hasattr(self.policy, "validate_model_config"):
            self.policy.validate_model_config(self.model_dir)
        tag = str(getattr(self.all_args, "restore_tag", "latest") or "latest").strip()
        actor_file = Path(self.model_dir) / f"actor_{tag}.pt"
        critic_file = Path(self.model_dir) / f"critic_{tag}.pt"
        if not actor_file.is_file():
            raise FileNotFoundError(f"未找到指定恢复 actor 权重文件: {actor_file}")
        if not critic_file.is_file():
            for fallback_tag in ("latest", "best"):
                candidate = Path(self.model_dir) / f"critic_{fallback_tag}.pt"
                if candidate.is_file():
                    logging.info("未找到 %s，回退使用同目录 %s 恢复 critic", critic_file.name, candidate.name)
                    critic_file = candidate
                    break
        if not critic_file.is_file():
            raise FileNotFoundError(f"未找到指定恢复 critic 权重文件: {critic_file}")
        policy_actor_state_dict = torch.load(str(actor_file), map_location=self.device, weights_only=True)
        self.policy.actor.load_state_dict(policy_actor_state_dict)
        policy_critic_state_dict = torch.load(str(critic_file), map_location=self.device, weights_only=True)
        self.policy.critic.load_state_dict(policy_critic_state_dict)
        logging.info("已从 %s 恢复权重标签 '%s'", self.model_dir, tag)

    def log_info(self, infos, total_num_steps):
        metrics = {name: float(value) for name, value in infos.items()
                   if isinstance(value, Real) and math.isfinite(value)}
        if not metrics:
            return
        step = int(total_num_steps)
        self.latest_metrics.update(metrics)
        summary_path = Path(self.save_dir) / "training-summary.json"
        temp_path = summary_path.with_suffix(".tmp")
        try:
            temp_path.write_text(json.dumps({"step": step, "metrics": self.latest_metrics}), encoding="utf-8")
            temp_path.replace(summary_path)
        except OSError as exc:
            logging.warning("保存训练摘要失败：%s", exc)

        if self.swanlab_run is not None:
            try:
                self.swanlab_run.log(metrics, step=step)
            except Exception as exc:
                logging.warning("SwanLab 指标记录失败，继续训练：%s", type(exc).__name__)
        
    def render_with_tacview(self, data):
        """
        Send data to Tacview for real-time rendering.
        :param data: The data to be rendered, which can be a string or a specific structure.
        """
        if self.tacview:
            try:
                self.tacview.send_data_to_client(data)
            except Exception as e:
                logging.error(f"Tacview rendering error: {e}")
