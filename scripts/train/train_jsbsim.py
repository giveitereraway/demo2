#!/usr/bin/env python
import sys
import os
import torch
import random
import logging
import numpy as np
from contextlib import ExitStack
import setproctitle
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
from config import get_config
from runner.experiment_tracking import create_run_dir, track_swanlab
from runner.share_jsbsim_runner import ShareJSBSimRunner
from envs.JSBSim.envs import SingleCombatEnv, SingleControlEnv, MultipleCombatEnv
from envs.JSBSim.envs.selfplay_observation import (
    HIERARCHY_SELFPLAY_SCENARIO,
    JOINT_EVAL_LEVEL,
    JOINT_TRAIN_PROBABILITIES,
    OWN_SHIP_DEGRADATION_SPECS,
    OWN_SHIP_EVAL_LEVEL,
    OWN_SHIP_TRAIN_PROBABILITIES,
    TACTICAL_SELFPLAY_SCENARIO,
    UNARMED_SELFPLAY_TASKS,
    SelfplayJointDegradationEnv,
    SelfplayOwnshipDegradationEnv,
)
from envs.JSBSim.envs.singlecombat_env import (
    HIERARCHICAL_SINGLECOMBAT_TASKS,
    RADAR_DEGRADATION_SPECS,
    RADAR_TRAIN_PROBABILITIES,
    SingleCombatRadarDegradationEnv,
)
from envs.JSBSim.tasks.singlecombat_task import (
    DEFAULT_LOWLEVEL_ACTOR_PATH,
    load_lowlevel_policy,
    resolve_lowlevel_actor_path,
)
from envs.JSBSim.utils.utils import get_root_dir, parse_config
from envs.JSBSim.tasks import keep_targets
from envs.JSBSim.tasks import mt_guidance_targets
from envs.JSBSim.tasks.heading_agile_v2_task import CASES as V2_CASES, SCENARIO as V2_SCENARIO
from envs.JSBSim.tasks.heading_agile_v2_1_task import CASES_V2_1, SCENARIO_V2_1
from envs.JSBSim.tasks.heading_agile_v2_2_task import CASES_V2_2, SCENARIO_V2_2
from envs.JSBSim.envs.singlecontrol_env import (
    HEADING_MEASUREMENT_NOISE_PROBABILITIES,
    HEADING_MEASUREMENT_NOISE_STD,
    HEADING_MIXED_DEGRADATION_PROBABILITIES,
    HEADING_MIXED_DEGRADATION_SPECS,
    HeadingMeasurementNoiseEnv,
    HeadingMixedDegradationEnv,
    HeadingMixedTrackingEvalEnv,
    HeadingTrackingEvalEnv,
)
from envs.env_wrappers import SubprocVecEnv, DummyVecEnv, ShareSubprocVecEnv, ShareDummyVecEnv
from runner.tacview import Tacview

HEADING_EVAL_NOISE_LEVEL = 2
MIX_PFSP_SUPPORTED_TASKS = frozenset({
    "singlecombat",
    "hierarchical_singlecombat",
    "mt_hierarchical_singlecombat",
    "tactical_hierarchical_singlecombat",
    "singlecombat_shoot",
    "hierarchical_singlecombat_shoot",
    "mt_hierarchical_singlecombat_shoot",
    "tactical_hierarchical_singlecombat_shoot",
})
SHARED_RADAR_LEVEL_SCENARIOS = frozenset({
    keep_targets.SCENARIO,
    keep_targets.HOLD_SCENARIO,
    keep_targets.V2_SCENARIO,
    mt_guidance_targets.MT_UNARMED_SCENARIO,
    mt_guidance_targets.MT_SHOOT_SCENARIO,
    TACTICAL_SELFPLAY_SCENARIO,
    HIERARCHY_SELFPLAY_SCENARIO,
    "1v1/ShootMissile/HierarchySelfplay",
})


def _get_scenario_config(scenario_name: str):
    config_path = os.path.join(get_root_dir(), "configs", f"{scenario_name}.yaml")
    if not os.path.isfile(config_path):
        return None
    return parse_config(scenario_name)


def _get_scenario_task_name(scenario_name: str):
    scenario_cfg = _get_scenario_config(scenario_name)
    return getattr(scenario_cfg, "task", None) if scenario_cfg is not None else None


def make_train_env(all_args):
    def get_env_fn(rank):
        def init_env():
            if all_args.env_name == "SingleCombat":
                lowlevel_actor_path = getattr(all_args, "lowlevel_actor_path", None)
                if getattr(all_args, "selfplay_joint_degradation", False):
                    env = SelfplayJointDegradationEnv(
                        all_args.scenario_name,
                        lowlevel_actor_path=lowlevel_actor_path,
                    )
                elif getattr(all_args, "selfplay_ownship_degradation", False):
                    env = SelfplayOwnshipDegradationEnv(
                        all_args.scenario_name,
                        lowlevel_actor_path=lowlevel_actor_path,
                    )
                elif all_args.combat_radar_degradation:
                    env = SingleCombatRadarDegradationEnv(
                        all_args.scenario_name,
                        shared_episode_level=all_args.scenario_name in SHARED_RADAR_LEVEL_SCENARIOS,
                        lowlevel_actor_path=lowlevel_actor_path,
                    )
                else:
                    env = SingleCombatEnv(
                        all_args.scenario_name,
                        lowlevel_actor_path=lowlevel_actor_path,
                    )
            elif all_args.env_name == "SingleControl":
                if all_args.heading_mixed_degradation:
                    env_type = HeadingMixedDegradationEnv
                elif all_args.heading_measurement_noise:
                    env_type = HeadingMeasurementNoiseEnv
                else:
                    env_type = SingleControlEnv
                env = env_type(all_args.scenario_name)
                if all_args.scenario_name in {V2_SCENARIO, SCENARIO_V2_1, SCENARIO_V2_2}:
                    env.task.step_stride = all_args.n_rollout_threads
            elif all_args.env_name == "MultipleCombat":
                env = MultipleCombatEnv(all_args.scenario_name)
            else:
                logging.error("Can not support the " + all_args.env_name + "environment.")
                raise NotImplementedError
            if getattr(all_args, "keep_interface", None):
                env.set_initial_course(all_args.keep_start * all_args.buffer_size,
                                       int(all_args.num_env_steps) // all_args.n_rollout_threads)
            env.seed(all_args.seed + rank * 1000)
            return env
        return init_env
    if all_args.env_name == "MultipleCombat":
        if all_args.n_rollout_threads == 1:
            return ShareDummyVecEnv([get_env_fn(0)])
        else:
            return ShareSubprocVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])
    else:
        if all_args.n_rollout_threads == 1:
            return DummyVecEnv([get_env_fn(0)])
        else:
            return SubprocVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])

def make_eval_env(all_args):
    def get_env_fn(rank):
        def init_env():
            if all_args.env_name == "SingleCombat":
                lowlevel_actor_path = getattr(all_args, "lowlevel_actor_path", None)
                if getattr(all_args, "selfplay_joint_degradation", False):
                    env = SelfplayJointDegradationEnv(
                        all_args.scenario_name,
                        degradation_level=JOINT_EVAL_LEVEL,
                        lowlevel_actor_path=lowlevel_actor_path,
                    )
                elif getattr(all_args, "selfplay_ownship_degradation", False):
                    env = SelfplayOwnshipDegradationEnv(
                        all_args.scenario_name,
                        degradation_level=OWN_SHIP_EVAL_LEVEL,
                        lowlevel_actor_path=lowlevel_actor_path,
                    )
                elif all_args.combat_radar_degradation:
                    env = SingleCombatRadarDegradationEnv(
                        all_args.scenario_name,
                        radar_level=HEADING_EVAL_NOISE_LEVEL,
                        lowlevel_actor_path=lowlevel_actor_path,
                    )
                else:
                    env = SingleCombatEnv(
                        all_args.scenario_name,
                        lowlevel_actor_path=lowlevel_actor_path,
                    )
            elif all_args.env_name == "SingleControl":
                if all_args.scenario_name in {V2_SCENARIO, SCENARIO_V2_1, SCENARIO_V2_2}:
                    # 固定初态与指令由 V2 / V2.1 管理，避免旧验证环境逐局重置样本编号。
                    target_scn = all_args.scenario_name
                    if all_args.heading_mixed_degradation:
                        env = HeadingMixedDegradationEnv(target_scn, degradation_level=HEADING_EVAL_NOISE_LEVEL)
                    elif all_args.heading_measurement_noise:
                        env = HeadingMeasurementNoiseEnv(target_scn, noise_level=HEADING_EVAL_NOISE_LEVEL)
                    else:
                        env = SingleControlEnv(target_scn)
                    env.task.configure_evaluation(env, rank, all_args.n_eval_rollout_threads, all_args.eval_episodes)
                elif all_args.heading_mixed_degradation:
                    if all_args.heading_first_target:
                        env = HeadingMixedTrackingEvalEnv(all_args.scenario_name, degradation_level=HEADING_EVAL_NOISE_LEVEL)
                    else:
                        env = HeadingMixedDegradationEnv(all_args.scenario_name, degradation_level=HEADING_EVAL_NOISE_LEVEL)
                else:
                    noise_level = HEADING_EVAL_NOISE_LEVEL if all_args.heading_measurement_noise else 0
                    if all_args.heading_first_target:
                        env = HeadingTrackingEvalEnv(all_args.scenario_name, noise_level=noise_level)
                    elif noise_level:
                        env = HeadingMeasurementNoiseEnv(all_args.scenario_name, noise_level=noise_level)
                    else:
                        env = SingleControlEnv(all_args.scenario_name)
            elif all_args.env_name == "MultipleCombat":
                env = MultipleCombatEnv(all_args.scenario_name)
            else:
                logging.error("Can not support the " + all_args.env_name + "environment.")
                raise NotImplementedError
            if getattr(all_args, "keep_interface", None):
                env.set_initial_course(1, 1)
            env.seed(all_args.seed * 50000 + rank * 1000)
            return env
        return init_env
    if all_args.env_name == "MultipleCombat":
        if all_args.n_eval_rollout_threads == 1:
            return ShareDummyVecEnv([get_env_fn(0)])
        else:
            return ShareSubprocVecEnv([get_env_fn(i) for i in range(all_args.n_eval_rollout_threads)])
    else:
        if all_args.n_eval_rollout_threads == 1:
            return DummyVecEnv([get_env_fn(0)])
        else:
            return SubprocVecEnv([get_env_fn(i) for i in range(all_args.n_eval_rollout_threads)])


def parse_args(args, parser):
    group = parser.add_argument_group("JSBSim Env parameters")
    group.add_argument('--scenario-name', type=str, default='singlecombat_simple',
                       help="Which scenario to run on")
    group.add_argument('--render-mode', type=str, default='txt',
                       help="txt or real_time")
    group.add_argument("--heading-measurement-noise", action="store_true",
                       help="Heading 训练采样随机加测量噪声，定期评估固定使用第二档噪声")
    group.add_argument("--heading-mixed-degradation", action="store_true",
                       help="Heading 训练采样按概率混合注入高斯噪声、零阶保持丢帧与队列时延，定期评估固定使用 E2 档")
    group.add_argument("--combat-radar-degradation", action="store_true",
                       help="SingleCombat 1v1 训练采样混合注入机载火控雷达航迹退化（噪声+丢帧+时延），评估固定使用 E2 档")
    group.add_argument("--selfplay-ownship-degradation", action="store_true",
                       help="无武器 Selfplay 的策略本机观测混合退化，训练采样 E0–E2，内置评估固定使用 E2")
    group.add_argument("--selfplay-joint-degradation", action="store_true",
                       help="无武器 Selfplay 的本机观测与雷达航迹同档退化，训练采样 E0–E2，内置评估固定使用 E2")
    group.add_argument("--lowlevel-actor-path", type=str, default=None,
                       help="分层 SingleCombat 场景使用的低层 Heading 控制器 .pt 权重路径；默认使用 envs/JSBSim/model/actor_heading.pt")
    all_args = parser.parse_known_args(args)[0]
    scenario_cfg = _get_scenario_config(all_args.scenario_name) if all_args.env_name == "SingleCombat" else None
    scenario_task = getattr(scenario_cfg, "task", None) if scenario_cfg is not None else None
    if all_args.selfplay_algorithm == "mix_pfsp":
        if (
            not all_args.use_selfplay
            or all_args.env_name != "SingleCombat"
            or all_args.algorithm_name != "ppo"
            or scenario_task not in MIX_PFSP_SUPPORTED_TASKS
            or getattr(scenario_cfg, "use_baseline", False)
        ):
            parser.error(
                "mix_pfsp 仅支持 SingleCombat / PPO 的无武器与带弹 1v1 自博弈场景"
                "（Selfplay、HierarchySelfplay、TacticalHierarchySelfplay）"
            )
        if not 1 <= all_args.n_choose_opponents <= all_args.n_rollout_threads:
            parser.error("Mix-PFSP 对手数须在 1 到训练环境数之间")
        if min(all_args.eval_interval, all_args.save_interval) < 1:
            parser.error("Mix-PFSP 调度间隔和保存间隔须为正数")
    is_hierarchical_singlecombat = scenario_task in HIERARCHICAL_SINGLECOMBAT_TASKS
    if all_args.scenario_name == keep_targets.V2_SCENARIO and not all_args.lowlevel_actor_path:
        parser.error("KeepHoldV2 须通过 --lowlevel-actor-path 显式指定配套的 V2 底层权重")
    if mt_guidance_targets.is_mt_task(scenario_task) and not all_args.lowlevel_actor_path:
        parser.error("MT-SPO-IGRU 分层场景须通过 --lowlevel-actor-path 显式指定配套的底层飞控权重")
    if all_args.lowlevel_actor_path is not None:
        if not is_hierarchical_singlecombat:
            parser.error("--lowlevel-actor-path 仅支持分层 SingleCombat 场景")
        try:
            all_args.lowlevel_actor_path = str(resolve_lowlevel_actor_path(all_args.lowlevel_actor_path))
        except (ValueError, FileNotFoundError) as error:
            parser.error(str(error))
    elif is_hierarchical_singlecombat:
        all_args.lowlevel_actor_path = str(DEFAULT_LOWLEVEL_ACTOR_PATH)

    if mt_guidance_targets.is_mt_task(scenario_task):
        try:
            low = load_lowlevel_policy(all_args.lowlevel_actor_path)
            all_args.mt_interface = mt_guidance_targets.mt_metadata(scenario_cfg, low)
        except (ValueError, OSError, KeyError, RuntimeError) as error:
            parser.error(str(error))

    if keep_targets.is_keep_scenario(all_args.scenario_name):
        if all_args.use_prior:
            parser.error("KEEP 训练需要按策略概率采样，不支持 --use-prior")
        if all_args.keep_opponent_dir:
            if not all_args.use_selfplay:
                parser.error("--keep-opponent-dir 需要开启自博弈（--use-selfplay）")
            if all_args.n_choose_opponents != 4 or all_args.n_rollout_threads % 4:
                parser.error("--keep-opponent-dir 要求四组对手，训练环境数应为 4 的倍数")
            if all_args.eval_interval < 1 or all_args.save_interval % all_args.eval_interval:
                parser.error("--keep-opponent-dir 在统一换对手时保存，保存间隔须为评估间隔的整数倍")
        try:
            low = load_lowlevel_policy(all_args.lowlevel_actor_path)
            all_args.keep_interface = keep_targets.metadata(scenario_cfg, low)
            all_args.keep_start = 0
            if all_args.model_dir and all_args.selfplay_algorithm == "mix_pfsp":
                mix_state_path = os.path.join(all_args.model_dir, "mix_pfsp_state.pt")
                if os.path.isfile(mix_state_path):
                    state = torch.load(mix_state_path, map_location="cpu", weights_only=True)
                    all_args.keep_start = int(state["version"])
            if int(all_args.num_env_steps) // all_args.buffer_size // all_args.n_rollout_threads <= all_args.keep_start:
                parser.error("KEEP 总步数不足以执行下一轮更新")
        except (ValueError, OSError, KeyError, RuntimeError) as error:
            parser.error(str(error))
    elif all_args.keep_opponent_dir:
        parser.error("--keep-opponent-dir 只支持无武器 KEEP、KeepHold 或 KeepHoldV2")
    if all_args.heading_measurement_noise and all_args.heading_mixed_degradation:
        parser.error("--heading-measurement-noise 与 --heading-mixed-degradation 互斥，请只传其中之一")
    heading_scenarios = {"1/heading", "1/heading_agile", V2_SCENARIO, SCENARIO_V2_1, SCENARIO_V2_2}
    if all_args.scenario_name in {V2_SCENARIO, SCENARIO_V2_1, SCENARIO_V2_2}:
        v2_cases = CASES_V2_1 if all_args.scenario_name in {SCENARIO_V2_1, SCENARIO_V2_2} else V2_CASES
        v2_groups = 48 if all_args.scenario_name in {SCENARIO_V2_1, SCENARIO_V2_2} else 64
        if all_args.env_name != "SingleControl" or all_args.algorithm_name != "ppo" or all_args.use_selfplay:
            parser.error(f"{all_args.scenario_name} 仅支持 SingleControl 的非自博弈 PPO 训练")
        # 未启用周期验证时，训练指令统计也要用到完整三轴阈值。
        if len(all_args.heading_error_limits) != 3 or not all(
                np.isfinite(limit) and limit > 0 for limit in all_args.heading_error_limits):
            parser.error("V2/V2.1 需要三个有限正数作为航向、高度和速度误差阈值")
        if all_args.use_eval:
            all_args.heading_first_target = True
            options = sys.argv[1:] if args is None else args
            if not any(arg.split("=")[0] == "--eval-episodes" for arg in options):
                all_args.eval_episodes = v2_groups * len(v2_cases)
            if all_args.eval_episodes % len(v2_cases):
                parser.error(f"{all_args.scenario_name} 验证局数须为 {len(v2_cases)} 的倍数")
            all_args.heading_stream_eval_episodes = all_args.eval_episodes // len(v2_cases)
    if all_args.heading_measurement_noise and (
        all_args.env_name != "SingleControl" or all_args.scenario_name not in heading_scenarios
        or all_args.algorithm_name != "ppo" or all_args.use_selfplay
    ):
        parser.error("--heading-measurement-noise 仅支持 SingleControl / 1/heading(含 agile) 的 PPO 训练")
    if all_args.heading_mixed_degradation and (
        all_args.env_name != "SingleControl" or all_args.scenario_name not in heading_scenarios
        or all_args.algorithm_name != "ppo" or all_args.use_selfplay
    ):
        parser.error("--heading-mixed-degradation 仅支持 SingleControl / 1/heading(含 agile) 的 PPO 训练")
    if all_args.combat_radar_degradation and (
        all_args.env_name != "SingleCombat" or all_args.algorithm_name != "ppo"
    ):
        parser.error("--combat-radar-degradation 仅支持 SingleCombat 的 PPO 训练")
    if all_args.selfplay_ownship_degradation or all_args.selfplay_joint_degradation:
        if (
            (all_args.env_name, all_args.algorithm_name) != ("SingleCombat", "ppo")
            or all_args.scenario_name not in UNARMED_SELFPLAY_TASKS
            or not all_args.use_selfplay
        ):
            parser.error(
                "本机与联合观测退化仅支持无武器 Selfplay、HierarchySelfplay、HierarchySelfplayKeep 和 TacticalHierarchySelfplay 的 PPO 自博弈训练"
            )
    if all_args.selfplay_ownship_degradation and all_args.combat_radar_degradation:
        parser.error("本机状态退化和雷达航迹退化互斥")
    if all_args.selfplay_joint_degradation:
        if all_args.selfplay_ownship_degradation or all_args.combat_radar_degradation:
            parser.error("--selfplay-joint-degradation 与单类观测退化参数互斥，请只传其中之一")
    if all_args.policy_loss == "spo" and (all_args.algorithm_name != "ppo"
            or all_args.env_name not in {"SingleControl", "SingleCombat"}):
        parser.error("SPO 仅支持 SingleControl / SingleCombat 的 PPO 训练，暂不支持 MAPPO / MultipleCombat")
    from algorithms.utils.temporal_attention import get_memory_encoder
    try:
        encoder = get_memory_encoder(all_args)
        if encoder in {"temporal_attention", "gru_attention", "igru"} and all_args.env_name not in {"SingleControl", "SingleCombat"}:
            raise ValueError("扩展时序编码器仅支持 SingleControl 和 SingleCombat 的 PPO 场景")
    except ValueError as error:
        parser.error(str(error))
    if all_args.heading_first_target:
        if all_args.env_name != "SingleControl" or all_args.scenario_name not in heading_scenarios or all_args.use_selfplay:
            parser.error("--heading-first-target 仅支持 SingleControl / 1/heading(含 agile)")
        if not all_args.use_eval:
            parser.error("--heading-first-target 需要 --use-eval")
        if len(all_args.heading_error_limits) not in (2, 3) or not all(
                np.isfinite(limit) and limit > 0 for limit in all_args.heading_error_limits):
            parser.error("--heading-error-limits 需要两个或三个有限正数（航向、高度、可选速度）")
        if not 0 < all_args.heading_target_pass_rate <= 1 or all_args.heading_target_eval_seed < 0:
            parser.error("达标率须在 (0, 1] 内，验证种子须为非负整数")
        if min(all_args.eval_episodes, all_args.n_eval_rollout_threads, all_args.eval_interval) < 1:
            parser.error("验证回合数、线程数和间隔须为正数")
    if all_args.heading_measurement_noise and all_args.use_eval:
        all_args.heading_eval_noise_std_m_deg_mps = HEADING_MEASUREMENT_NOISE_STD[HEADING_EVAL_NOISE_LEVEL]
    return all_args


def main(args):
    parser = get_config() # 构建解析器
    all_args = parse_args(args, parser) # 解析命令行参数
    if all_args.lowlevel_actor_path is not None:
        # 启动并行环境前先校验低层模型权重与结构配置，避免在子进程中重复报错。
        lowlevel_policy = load_lowlevel_policy(all_args.lowlevel_actor_path, device=torch.device("cpu"))
        logging.info(
            "分层低层控制器: %s (encoder=%s, state_shape=%s)",
            all_args.lowlevel_actor_path,
            lowlevel_policy.memory_encoder,
            lowlevel_policy.state_shape,
        )
        del lowlevel_policy
    if all_args.heading_measurement_noise:
        logging.info("Heading 测量噪声（高度 m、航向 °、前向速度 m/s）：标准差 %s，档位概率 %s",
                     HEADING_MEASUREMENT_NOISE_STD, HEADING_MEASUREMENT_NOISE_PROBABILITIES)
        if all_args.use_eval:
            logging.info("Heading 定期评估使用第二档测量噪声，标准差 %s",
                         all_args.heading_eval_noise_std_m_deg_mps)
    if all_args.heading_mixed_degradation:
        logging.info("Heading 混合误差退化（噪声+丢帧+时延）：档位 %s，采样概率 %s",
                     HEADING_MIXED_DEGRADATION_SPECS, HEADING_MIXED_DEGRADATION_PROBABILITIES)
    if all_args.combat_radar_degradation:
        logging.info("SingleCombat 雷达航迹退化：训练档位 %s，采样概率 %s",
                     RADAR_DEGRADATION_SPECS[:len(RADAR_TRAIN_PROBABILITIES)], RADAR_TRAIN_PROBABILITIES)
    if all_args.selfplay_ownship_degradation:
        logging.info("Selfplay 本机状态混合退化：档位 %s，采样概率 %s",
                     OWN_SHIP_DEGRADATION_SPECS[:len(OWN_SHIP_TRAIN_PROBABILITIES)],
                     OWN_SHIP_TRAIN_PROBABILITIES)
    if all_args.selfplay_joint_degradation:
        logging.info("Selfplay 联合观测退化（本机 + 雷达同档同步）：本机档位 %s，雷达档位 %s，采样概率 %s",
                     OWN_SHIP_DEGRADATION_SPECS[:len(JOINT_TRAIN_PROBABILITIES)],
                     RADAR_DEGRADATION_SPECS[:len(JOINT_TRAIN_PROBABILITIES)],
                     JOINT_TRAIN_PROBABILITIES)

    # seed
    np.random.seed(all_args.seed) # 设置NumPy随机种子，all_args.seed固定时，每次生成的随机数一样
    random.seed(all_args.seed) # 设置Python内置随机种子
    torch.manual_seed(all_args.seed) # 设置PyTorch CPU随机种子
    torch.cuda.manual_seed_all(all_args.seed) # 设置PyTorch 所有GPU随机种子

    # cuda
    if all_args.cuda and torch.cuda.is_available():
        logging.info("choose to use gpu...")
        device = torch.device("cuda:0")  # use cude mask to control using which GPU
        torch.set_num_threads(all_args.n_training_threads)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True
    else:
        logging.info("choose to use cpu...")
        device = torch.device("cpu")
        torch.set_num_threads(all_args.n_training_threads)

    run_dir = create_run_dir(all_args)

    setproctitle.setproctitle(str(all_args.algorithm_name) + "-" + str(all_args.env_name)
                              + "-" + str(all_args.experiment_name) + "@" + str(all_args.user_name))

    with ExitStack() as stack:
        envs = make_train_env(all_args)
        stack.callback(envs.close)
        eval_envs = make_eval_env(all_args) if all_args.use_eval else None
        if eval_envs is not None:
            stack.callback(eval_envs.close)

        swanlab_run = stack.enter_context(track_swanlab(all_args, run_dir))

        config = {
            "all_args": all_args,
            "envs": envs,
            "eval_envs": eval_envs,
            "device": device,
            "run_dir": run_dir,
            "render_mode": all_args.render_mode,
            "swanlab_run": swanlab_run,
        }

        if all_args.env_name == "MultipleCombat":
            Runner = ShareJSBSimRunner
        elif all_args.use_selfplay:
            from runner.selfplay_jsbsim_runner import SelfplayJSBSimRunner as Runner
        else:
            from runner.jsbsim_runner import JSBSimRunner as Runner
        runner = Runner(config)
        runner.run()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main(sys.argv[1:])
    """
    sys.argv[1:]指命令行中第二个参数到最后一个参数
    sys.argv[0]指第一个参数，一般是python文件
    例如：python train.py --model CNN --size 128 ，"train.py"就是sys.argv[0]

    断点续训用法：
    1. 正常训练：
       python train_jsbsim.py ...
    2. 断点续训：
       python train_jsbsim.py --model-dir <上次训练的结果目录> ...
       只需指定--model-dir参数，程序会自动加载该目录下的actor_latest.pt和critic_latest.pt继续训练。
    """
