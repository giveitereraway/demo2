import json
from pathlib import Path
import torch
import numpy as np
from gymnasium import spaces
from typing import Literal
from types import SimpleNamespace
from .task_base import BaseTask
from ..core.simulatior import AircraftSimulator
from ..core.catalog import Catalog as c
from ..termination_conditions import ExtremeState, LowAltitude, Overload, Timeout, SafeReturn
from ..reward_functions import AltitudeReward, PostureReward, EventDrivenReward, ArtilleryCombatReward
from ..utils.utils import get_AO_TA_R, get2d_AO_TA_R, in_range_rad, LLA2NEU, get_root_dir
from ..model.baseline_actor import BaselineActor
from algorithms.ppo.ppo_actor import PPOActor
from . import keep_targets
from . import mt_guidance_targets


DEFAULT_LOWLEVEL_ACTOR_PATH = (Path(get_root_dir()) / "model" / "actor_heading.pt").resolve()
LOWLEVEL_OBS_SPACE = spaces.Box(low=-10, high=10.0, shape=(12,))
LOWLEVEL_ACT_SPACE = spaces.MultiDiscrete([41, 41, 41, 30])
DEFAULT_SUBGOAL_ALTITUDE_LEVELS = (0.1, 0.0, -0.1)
DEFAULT_SUBGOAL_HEADING_LEVELS_DEG = (-30.0, -15.0, 0.0, 15.0, 30.0)
DEFAULT_SUBGOAL_VELOCITY_LEVELS = (0.05, 0.0, -0.05)
_REPO_ROOT = Path(get_root_dir()).resolve().parents[1]


def resolve_lowlevel_actor_path(actor_path=None) -> Path:
    """解析低层 Heading 控制器 .pt 权重路径，支持绝对路径及相对当前目录/仓库根目录的路径。"""
    if actor_path is None:
        return DEFAULT_LOWLEVEL_ACTOR_PATH
    text = str(actor_path).strip().strip('"').strip("'")
    if not text:
        raise ValueError("底层模型路径不能为空")
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        cwd_candidate = Path.cwd() / candidate
        if cwd_candidate.exists():
            candidate = cwd_candidate
        else:
            repo_candidate = _REPO_ROOT / candidate
            candidate = repo_candidate if repo_candidate.exists() else cwd_candidate
    resolved = candidate.resolve()
    if resolved.is_dir():
        raise ValueError(f"底层模型路径必须指向具体的 .pt 权重文件，不能是目录: {resolved}")
    if not resolved.is_file():
        raise FileNotFoundError(f"找不到底层控制器权重文件: {resolved}")
    return resolved


def build_lowlevel_actor_args(actor_path: Path, obs_space=LOWLEVEL_OBS_SPACE) -> SimpleNamespace:
    """读取低层权重同目录的 model_config.json；缺省时回退原版 128 维 GRU 结构。"""
    heading_args = SimpleNamespace(
        gain=0.01,
        hidden_size="128 128",
        act_hidden_size="128 128",
        activation_id=1,
        use_feature_normalization=False,
        use_recurrent_policy=True,
        recurrent_hidden_size=128,
        recurrent_hidden_layers=1,
        use_prior=False,
        algorithm_name="ppo",
    )
    config_path = actor_path.with_name("model_config.json")
    if not config_path.is_file():
        return heading_args

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("observation_space") != str(obs_space) or config.get("action_space") != str(LOWLEVEL_ACT_SPACE):
        raise ValueError(f"{config_path} 的观测或动作空间与指定任务不匹配")

    heading_args.memory_encoder = config["memory_encoder"]
    heading_args.hidden_size = config["hidden_size"]
    heading_args.act_hidden_size = config["act_hidden_size"]
    heading_args.activation_id = config["activation_id"]
    heading_args.use_feature_normalization = config["use_feature_normalization"]
    heading_args.use_prior = config["use_prior"]

    if heading_args.memory_encoder in {"mlp", "gru"}:
        heading_args.use_recurrent_policy = heading_args.memory_encoder == "gru"
        heading_args.recurrent_hidden_layers, heading_args.recurrent_hidden_size = config["state_shape"]
    elif heading_args.memory_encoder == "temporal_attention":
        heading_args.history_length = config["history_length"]
        heading_args.attention_hidden_size = config["attention_hidden_size"]
        heading_args.attention_heads = config["attention_heads"]
    elif heading_args.memory_encoder == "gru_attention":
        heading_args.recurrent_hidden_size = config["recurrent_hidden_size"]
        heading_args.recurrent_hidden_layers = config["recurrent_hidden_layers"]
        heading_args.history_length = config["history_length"]
        heading_args.attention_hidden_size = config["attention_hidden_size"]
        heading_args.attention_heads = config["attention_heads"]
    elif heading_args.memory_encoder == "igru":
        heading_args.recurrent_hidden_size = config["recurrent_hidden_size"]
        heading_args.recurrent_hidden_layers = config["recurrent_hidden_layers"]
    else:
        raise ValueError(f"{config_path} 的低层编码器不受支持: {heading_args.memory_encoder}")
    return heading_args


def load_lowlevel_policy(actor_path=None, device=None) -> PPOActor:
    """加载低层 Heading 控制器权重并冻结梯度，兼容 mlp/gru/igru/temporal_attention/gru_attention。"""
    resolved_path = resolve_lowlevel_actor_path(actor_path)
    target_device = torch.device("cpu") if device is None else device
    heading_args = build_lowlevel_actor_args(resolved_path)
    policy = PPOActor(heading_args, LOWLEVEL_OBS_SPACE, LOWLEVEL_ACT_SPACE, device=target_device)
    policy.load_state_dict(torch.load(str(resolved_path), map_location=target_device, weights_only=True))
    policy.eval()
    policy.requires_grad_(False)
    return policy


def _get_enemy_radar_track(env, agent_id):
    """查询环境中针对该智能体的退化敌机雷达航迹覆盖；干净环境返回 None。"""
    overrides = getattr(env, "_radar_track_overrides", None)
    if overrides and agent_id in overrides:
        return overrides[agent_id]
    getter = getattr(env, "get_enemy_radar_track", None)
    if callable(getter):
        return getter(agent_id)
    return None



class SingleCombatTask(BaseTask):
    def __init__(self, config):
        super().__init__(config)
        self.use_baseline = getattr(self.config, 'use_baseline', False)
        self.use_artillery = getattr(self.config, 'use_artillery', False)
        if self.use_baseline:
            self.baseline_agent = self.load_agent(self.config.baseline_type)

        self.reward_functions = [
            AltitudeReward(self.config), # 高度奖励
            PostureReward(self.config), # 姿态奖励
            EventDrivenReward(self.config) # 事件奖励
        ]

        self.termination_conditions = [
            LowAltitude(self.config), # 高度过低，终止
            ExtremeState(self.config), # 极端状态，终止
            Overload(self.config), # 加速过快，终止
            SafeReturn(self.config), # 被击毁或把所有敌机击毁，终止
            Timeout(self.config), # 到了max_step，终止
        ]

    @property
    def num_agents(self) -> int:
        return 2 if not self.use_baseline else 1

    def load_variables(self):
        self.state_var = [
            c.position_long_gc_deg,             # 0. lontitude  (unit: °) 经度
            c.position_lat_geod_deg,            # 1. latitude   (unit: °) 纬度
            c.position_h_sl_m,                  # 2. altitude   (unit: m) 高度
            c.attitude_roll_rad,                # 3. roll       (unit: rad) 横滚角度
            c.attitude_pitch_rad,               # 4. pitch      (unit: rad) 俯仰角度
            c.attitude_heading_true_rad,        # 5. yaw        (unit: rad) 航向角度
            c.velocities_v_north_mps,           # 6. v_north    (unit: m/s) 北向速度
            c.velocities_v_east_mps,            # 7. v_east     (unit: m/s) 东向速度
            c.velocities_v_down_mps,            # 8. v_down     (unit: m/s) 向下速度
            c.velocities_u_mps,                 # 9. v_body_x   (unit: m/s) 机体坐标系X轴速度
            c.velocities_v_mps,                 # 10. v_body_y  (unit: m/s) 机体坐标系Y轴速度
            c.velocities_w_mps,                 # 11. v_body_z  (unit: m/s) 机体坐标系Z轴速度
            c.velocities_vc_mps,                # 12. vc        (unit: m/s) 校正空速
            c.accelerations_n_pilot_x_norm,     # 13. a_north   (unit: G) 飞行员X轴过载
            c.accelerations_n_pilot_y_norm,     # 14. a_east    (unit: G) 飞行员Y轴过载
            c.accelerations_n_pilot_z_norm,     # 15. a_down    (unit: G) 飞行员Z轴过载
        ]
        self.action_var = [
            c.fcs_aileron_cmd_norm,             # [-1., 1.]
            c.fcs_elevator_cmd_norm,            # [-1., 1.]
            c.fcs_rudder_cmd_norm,              # [-1., 1.]
            c.fcs_throttle_cmd_norm,            # [0.4, 0.9]
        ]
        self.render_var = [
            c.position_long_gc_deg,
            c.position_lat_geod_deg,
            c.position_h_sl_m,
            c.attitude_roll_rad,
            c.attitude_pitch_rad,
            c.attitude_heading_true_rad,
        ]

    def load_observation_space(self):
        self.observation_space = spaces.Box(low=-10, high=10., shape=(15,))

    def load_action_space(self):
        # aileron, elevator, rudder, throttle
        self.action_space = spaces.MultiDiscrete([41, 41, 41, 30])

    def get_obs(self, env, agent_id):
        """
        Convert simulation states into the format of observation_space

        ------
        Returns: (np.ndarray)
        - ego info
            - [0] ego altitude           (unit: 5km)
            - [1] ego_roll_sin
            - [2] ego_roll_cos
            - [3] ego_pitch_sin
            - [4] ego_pitch_cos
            - [5] ego v_body_x           (unit: mh)
            - [6] ego v_body_y           (unit: mh)
            - [7] ego v_body_z           (unit: mh)
            - [8] ego_vc                 (unit: mh)
        - relative enm info
            - [9] delta_v_body_x         (unit: mh)
            - [10] delta_altitude        (unit: km)
            - [11] ego_AO                (unit: rad) [0, pi]
            - [12] ego_TA                (unit: rad) [0, pi]
            - [13] relative distance     (unit: 10km)
            - [14] side_flag             1 or 0 or -1
        """
        norm_obs = np.zeros(15)
        ego_obs_list = np.array(env.agents[agent_id].get_property_values(self.state_var))
        enm_obs_list = np.array(env.agents[agent_id].enemies[0].get_property_values(self.state_var))
        # DEBUG: 检查原始状态是否有 NaN
        if np.isnan(ego_obs_list).any() or np.isnan(enm_obs_list).any():
            print(f"[NaN Warning] agent_id={agent_id}, step={env.current_step}")
            print(f"  ego_obs_list NaN count: {np.isnan(ego_obs_list).sum()}")
            print(f"  enm_obs_list NaN count: {np.isnan(enm_obs_list).sum()}")
            print(f"  ego_obs_list: {ego_obs_list}")
            print(f"  enm_obs_list: {enm_obs_list}")
        # (0) extract feature: [north(km), east(km), down(km), v_n(mh), v_e(mh), v_d(mh)]
        ego_cur_ned = LLA2NEU(*ego_obs_list[:3], env.center_lon, env.center_lat, env.center_alt)
        enm_cur_ned = LLA2NEU(*enm_obs_list[:3], env.center_lon, env.center_lat, env.center_alt)
        radar_track = _get_enemy_radar_track(env, agent_id)
        if radar_track is not None:
            enm_cur_ned = np.array(radar_track[:3])
            enm_obs_list = enm_obs_list.copy()
            enm_obs_list[2] = radar_track[3]
            enm_obs_list[6:9] = radar_track[4:7]
            enm_obs_list[9] = radar_track[7]
        ego_feature = np.array([*ego_cur_ned, *(ego_obs_list[6:9])])
        enm_feature = np.array([*enm_cur_ned, *(enm_obs_list[6:9])])
        enm_v_body_x = enm_obs_list[9]
        enm_alt_m = enm_obs_list[2]
        # (1) ego info normalization
        norm_obs[0] = ego_obs_list[2] / 5000            # 0. ego altitude   (unit: 5km)
        norm_obs[1] = np.sin(ego_obs_list[3])           # 1. ego_roll_sin
        norm_obs[2] = np.cos(ego_obs_list[3])           # 2. ego_roll_cos
        norm_obs[3] = np.sin(ego_obs_list[4])           # 3. ego_pitch_sin
        norm_obs[4] = np.cos(ego_obs_list[4])           # 4. ego_pitch_cos
        norm_obs[5] = ego_obs_list[9] / 340             # 5. ego v_body_x   (unit: mh)
        norm_obs[6] = ego_obs_list[10] / 340            # 6. ego v_body_y   (unit: mh)
        norm_obs[7] = ego_obs_list[11] / 340            # 7. ego v_body_z   (unit: mh)
        norm_obs[8] = ego_obs_list[12] / 340            # 8. ego vc   (unit: mh)
        # (2) relative info w.r.t enm state
        ego_AO, ego_TA, R, side_flag = get2d_AO_TA_R(ego_feature, enm_feature, return_side=True)
        norm_obs[9] = (enm_v_body_x - ego_obs_list[9]) / 340
        norm_obs[10] = (enm_alt_m - ego_obs_list[2]) / 1000
        norm_obs[11] = ego_AO
        norm_obs[12] = ego_TA
        norm_obs[13] = R / 10000
        norm_obs[14] = side_flag
        norm_obs = np.clip(norm_obs, self.observation_space.low[:15], self.observation_space.high[:15])
        return norm_obs

    def normalize_action(self, env, agent_id, action):
        """Convert discrete action index into continuous value.
        """
        if self.use_baseline and agent_id in env.enm_ids:
            action = self.baseline_agent.get_action(env.agents[agent_id])
            return action
        else:
            norm_act = np.zeros(4)
            norm_act[0] = action[0] / 20  - 1.
            norm_act[1] = action[1] / 20 - 1.
            norm_act[2] = action[2] / 20 - 1.
            norm_act[3] = action[3] / 58 + 0.4
            return norm_act

    def reset(self, env):
        """Task-specific reset, include reward function reset.
        """
        self._agent_die_flag = {}
        if self.use_baseline:
            self.baseline_agent.reset()
        return super().reset(env)

    def step(self, env):
        def _orientation_fn(AO):
            if AO >= 0 and AO <= 0.5236:  # [0, pi/6]
                return 1 - AO / 0.5236
            elif AO >= -0.5236 and AO <= 0: # [-pi/6, 0]
                return 1 + AO / 0.5236
            return 0
        def _distance_fn(R):
            if R <=1: # [0, 1km]
                return 1
            elif R > 1 and R <= 3: # [1km, 3km]
                return (3 - R) / 2.
            else:
                return 0
        if self.use_artillery:
            for agent_id in env.agents.keys():
                ego_feature = np.hstack([env.agents[agent_id].get_position(),
                                        env.agents[agent_id].get_velocity()])
                for enm in env.agents[agent_id].enemies:
                    if enm.is_alive:
                        enm_feature = np.hstack([enm.get_position(),
                                                enm.get_velocity()])
                        AO, _, R = get_AO_TA_R(ego_feature, enm_feature)
                        enm.bloods -= _orientation_fn(AO) * _distance_fn(R/1000)
                        # if agent_id == 'A0100' and enm.uid == 'B0100':
                        #     print(f"AO: {AO * 180 / np.pi}, {_orientation_fn(AO)}, dis:{R/1000}, {_distance_fn(R/1000)}")

    def get_reward(self, env, agent_id, info=...):
        if self._agent_die_flag.get(agent_id, False):
            return 0.0, info
        else:
            self._agent_die_flag[agent_id] = not env.agents[agent_id].is_alive
            return super().get_reward(env, agent_id, info=info)

    def load_agent(self, name):
        if name == 'pursue':
            return PursueAgent()
        elif name == 'maneuver':
            return ManeuverAgent(maneuver='n')
        elif name == 'dodge':
            return DodgeMissileAgent()
        elif name == 'straight':
            return StraightFlyAgent()
        else:
            raise NotImplementedError

class HierarchicalSingleCombatTask(SingleCombatTask):

    def __init__(self, config: str, lowlevel_actor_path=None):
        super().__init__(config)
        # 使用 heading 任务训练好的 PPOActor 作为低层策略，支持通过配置或参数覆盖权重路径。
        configured_path = (
            lowlevel_actor_path
            if lowlevel_actor_path is not None
            else getattr(self.config, "lowlevel_actor_path", None)
        )
        self.lowlevel_actor_path = resolve_lowlevel_actor_path(configured_path)
        # 低层控制器会在每个 rollout 子进程中各加载一份，固定放在 CPU 可避免多进程抢占显存。
        device = torch.device("cpu")
        self.lowlevel_policy = load_lowlevel_policy(self.lowlevel_actor_path, device=device)
        if not hasattr(self, "norm_delta_altitude"):
            self._init_subgoal_grid()

    def _init_subgoal_grid(self):
        """读取 YAML 可配置的三维子目标离散网格；未配置时保持历史 [3, 5, 3] 兼容刻度。"""
        alt_levels = getattr(self.config, "subgoal_altitude_levels", None)
        heading_levels_deg = getattr(self.config, "subgoal_heading_levels_deg", None)
        vel_levels = getattr(self.config, "subgoal_velocity_levels", None)

        self.norm_delta_altitude = np.asarray(
            DEFAULT_SUBGOAL_ALTITUDE_LEVELS if alt_levels is None else alt_levels,
            dtype=np.float64,
        )
        if heading_levels_deg is None:
            self.norm_delta_heading = np.array(
                [-np.pi / 6, -np.pi / 12, 0.0, np.pi / 12, np.pi / 6],
                dtype=np.float64,
            )
        else:
            self.norm_delta_heading = np.deg2rad(np.asarray(heading_levels_deg, dtype=np.float64))
        self.norm_delta_velocity = np.asarray(
            DEFAULT_SUBGOAL_VELOCITY_LEVELS if vel_levels is None else vel_levels,
            dtype=np.float64,
        )
        if (
            self.norm_delta_altitude.ndim != 1 or len(self.norm_delta_altitude) < 1
            or self.norm_delta_heading.ndim != 1 or len(self.norm_delta_heading) < 1
            or self.norm_delta_velocity.ndim != 1 or len(self.norm_delta_velocity) < 1
        ):
            raise ValueError("子目标离散网格配置必须为非空一维数组")

    def decode_subgoal_action(self, action) -> np.ndarray:
        """将高层离散子目标动作索引解码为 [delta_h, delta_heading, delta_v] 三维物理子目标。"""
        action = np.asarray(action, dtype=np.int32).reshape(-1)
        return np.array([
            self.norm_delta_altitude[action[0]],
            self.norm_delta_heading[action[1]],
            self.norm_delta_velocity[action[2]],
        ], dtype=np.float32)

    def _init_inner_rnn_states(self, env):
        # 按低层策略实际 state_shape 初始化记忆状态，兼容 GRU、IGRU、注意力及门控递归注意力。
        state_shape = self.lowlevel_policy.state_shape
        return {agent_id: np.zeros((1, *state_shape), dtype=np.float32) for agent_id in env.agents.keys()}

    def load_action_space(self):
        self._init_subgoal_grid()
        self.action_space = spaces.MultiDiscrete([
            len(self.norm_delta_altitude),
            len(self.norm_delta_heading),
            len(self.norm_delta_velocity),
        ])

    def _normalize_lowlevel_action(self, action):
        norm_act = np.zeros(4)
        norm_act[0] = action[0] / 20 - 1.
        norm_act[1] = action[1] / 20 - 1.
        norm_act[2] = action[2] / 20 - 1.
        norm_act[3] = action[3] / 58 + 0.4
        return norm_act

    def _run_lowlevel_policy(self, env, agent_id, delta_control):
        if self.use_baseline and agent_id in env.enm_ids:
            return self.baseline_agent.get_action(env.agents[agent_id])

        # 将高层指令和本机状态拼成低层航向控制器需要的 12 维输入。
        raw_obs = self.get_obs(env, agent_id)
        input_obs = np.zeros(12, dtype=np.float32)
        input_obs[0:3] = np.asarray(delta_control, dtype=np.float32)
        input_obs[3:12] = raw_obs[:9]
        input_obs = np.expand_dims(input_obs, axis=0)

        masks = np.ones((1, 1), dtype=np.float32)
        with torch.no_grad():
            _action, _, _rnn_states = self.lowlevel_policy(
                input_obs,
                self._inner_rnn_states[agent_id],
                masks,
                deterministic=True,
            )
        action = _action.detach().cpu().numpy().squeeze(0)
        self._inner_rnn_states[agent_id] = _rnn_states.detach().cpu().numpy()
        return self._normalize_lowlevel_action(action)

    def normalize_action(self, env, agent_id, action):
        """Convert high-level action into low-level action."""
        if self.use_baseline and agent_id in env.enm_ids:
            return self.baseline_agent.get_action(env.agents[agent_id])
        delta_control = self.decode_subgoal_action(action)
        return self._run_lowlevel_policy(env, agent_id, delta_control)

    def reset(self, env):
        """Task-specific reset, include reward function reset.
        """
        self._inner_rnn_states = self._init_inner_rnn_states(env)
        return super().reset(env)


class KeepSingleCombatTask(HierarchicalSingleCombatTask):
    """无武器专用。目标状态只在 reset 和执行动作时更新。"""

    def __init__(self, config):
        self.altitude_hold_s = keep_targets.altitude_hold_seconds(config)
        self.target_limits = keep_targets.target_limits(config)
        super().__init__(config)
        self.levels = keep_targets.grid(config)
        self.interface = keep_targets.metadata(config, self.lowlevel_policy)

    def load_observation_space(self):
        self.observation_space = spaces.Box(-10., 10., shape=(keep_targets.obs_dim(self.config),))

    def load_action_space(self):
        self._init_subgoal_grid()
        self.action_space = spaces.MultiDiscrete(np.add(keep_targets.KEEP, 1))

    def reset(self, env):
        self.targets = {
            uid: keep_targets.TargetState(self.levels, sim, altitude_hold_s=self.altitude_hold_s,
                                          limits=self.target_limits)
            for uid, sim in env.agents.items()
        }
        return super().reset(env)

    def get_obs(self, env, agent_id):
        obs = super().get_obs(env, agent_id)
        return self.targets[agent_id].observation(obs, env.agents[agent_id])

    def normalize_action(self, env, agent_id, action):
        # 混合对手的传输包为 [类别, 索引0, 索引1, 索引2, 索引3]，高层原生动作仍为三维。
        if len(action) == 5:
            if action[0] == 1 and agent_id in env.enm_ids:
                return SingleCombatTask.normalize_action(self, env, agent_id, action[1:])
            if action[0] != 0:
                raise ValueError("无效的混合对手类别")
            action = action[1:4]
        if len(action) != 3:
            raise ValueError("KEEP 动作必须包含三个索引")
        delta = self.targets[agent_id].update(action, env.agents[agent_id])
        return self._run_lowlevel_policy(env, agent_id, delta)


class MTSingleCombatTask(HierarchicalSingleCombatTask):
    """第四章双时间尺度制导-飞控分层任务（MT-SPO-IGRU，无武器 1v1）。"""

    def __init__(self, config, lowlevel_actor_path=None):
        self.mt_spec = mt_guidance_targets.parse_mt_spec(config)
        self.macro_steps = int(self.mt_spec["macro_steps"])
        self.smdp_step_gamma = float(self.mt_spec.get("smdp_gamma", 1.0))
        self._latched_this_macro = False
        super().__init__(config, lowlevel_actor_path=lowlevel_actor_path)
        if self.use_artillery:
            self.reward_functions.append(ArtilleryCombatReward(self.config))
        self.mt_interface = mt_guidance_targets.mt_metadata(config, self.lowlevel_policy)

    def load_observation_space(self):
        # 15 维原版外部观测 + 3 维层间闭环剩余跟踪误差 [e_h, e_ψ, e_u] = 18 维
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(18,), dtype=np.float32)

    def load_action_space(self):
        spec = mt_guidance_targets.parse_mt_spec(self.config)
        self.action_space = spaces.MultiDiscrete([
            len(spec["altitude_levels_m"]),
            len(spec["heading_levels_deg"]),
            len(spec["speed_levels_mps"]),
        ])

    def reset(self, env):
        self.mt_targets = {
            uid: mt_guidance_targets.MTGuidanceTargetState(self.mt_spec, sim)
            for uid, sim in env.agents.items()
        }
        self._latched_this_macro = False
        return super().reset(env)

    def get_obs(self, env, agent_id):
        base_obs = SingleCombatTask.get_obs(self, env, agent_id)
        return self.mt_targets[agent_id].observation(base_obs, env.agents[agent_id])

    def latch_macro_action(self, env, unpacked_action):
        """在宏步起点为所有 RL 智能体锁存新的惯性系三维参考目标。"""
        for agent_id, act in unpacked_action.items():
            if self.use_baseline and agent_id in env.enm_ids:
                continue
            self.mt_targets[agent_id].latch(act[:3], env.agents[agent_id], env=env, agent_id=agent_id)
        self._latched_this_macro = True

    def _run_mt_lowlevel_policy(self, env, agent_id, delta_control):
        if self.use_baseline and agent_id in env.enm_ids:
            return self.baseline_agent.get_action(env.agents[agent_id])

        input_obs = np.zeros(12, dtype=np.float32)
        input_obs[0:3] = np.asarray(delta_control, dtype=np.float32)
        input_obs[3:12] = mt_guidance_targets.clean_lowlevel_ownship_obs(env.agents[agent_id])
        input_obs = np.expand_dims(input_obs, axis=0)

        masks = np.ones((1, 1), dtype=np.float32)
        with torch.no_grad():
            _action, _, _rnn_states = self.lowlevel_policy(
                input_obs,
                self._inner_rnn_states[agent_id],
                masks,
                deterministic=True,
            )
        action = _action.detach().cpu().numpy().squeeze(0)
        self._inner_rnn_states[agent_id] = _rnn_states.detach().cpu().numpy()
        return self._normalize_lowlevel_action(action)

    def normalize_action(self, env, agent_id, action):
        if self.use_baseline and agent_id in env.enm_ids:
            return self.baseline_agent.get_action(env.agents[agent_id])
        if not self._latched_this_macro:
            self.mt_targets[agent_id].latch(
                np.asarray(action).reshape(-1)[:3], env.agents[agent_id], env=env, agent_id=agent_id
            )
        else:
            self.mt_targets[agent_id].refresh_live_los(env.agents[agent_id], env=env, agent_id=agent_id)
        delta = self.mt_targets[agent_id].normalized_error(env.agents[agent_id])
        return self._run_mt_lowlevel_policy(env, agent_id, delta)


class TacticalActionTranslator:
    """无状态战术机动几何解算与全包线安全兜底转换器，供训练任务与离线评估共用。"""

    PURE_PURSUIT = 0
    LEAD_PURSUIT = 1
    LAG_PURSUIT = 2
    DISENGAGE = 3
    CLIMB_POSITION = 4
    DIVE_ACCELERATE = 5
    LEVEL_ACCELERATE = 6
    LEVEL_DECELERATE = 7
    DEFENSIVE_TURN_LEFT = 8
    DEFENSIVE_TURN_RIGHT = 9
    HIGH_YOYO = 10
    LOW_YOYO = 11
    # 实测底层 actor_heading.pt 在 ±90° 航向阶跃下会出现 >115° 过滚转倒扣，将最大急转上限收敛至 60°。
    MAX_TURN_HEADING_RAD = np.pi / 3
    # 实测 actor_heading.pt 在 +0.15 Mach 子目标下才能拉满推力实现正加速。
    MAX_ACCEL_DELTA_V = 0.15

    def _get_tactical_config(self, env):
        config = getattr(self, "config", None)
        return config if config is not None else getattr(env, "config", None)

    def _safe_unit_vector(self, vector, fallback=None):
        vector = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(vector)
        if norm > 1e-6:
            return vector / norm
        if fallback is None:
            return np.zeros_like(vector, dtype=np.float32)
        fallback = np.asarray(fallback, dtype=np.float32)
        fallback_norm = np.linalg.norm(fallback)
        if fallback_norm > 1e-6:
            return fallback / fallback_norm
        return np.zeros_like(vector, dtype=np.float32)

    def _ego_heading_vector(self, env, agent_id):
        ego = env.agents[agent_id]
        ego_xy = np.asarray(ego.get_velocity()[:2], dtype=np.float32)
        if np.linalg.norm(ego_xy) > 1e-6:
            return self._safe_unit_vector(ego_xy)

        # 低速或速度向量异常时，回退到 JSBSim 当前航向，避免战术动作方向抖动。
        heading = ego.get_property_value(c.attitude_heading_true_rad)
        return np.array([np.cos(heading), np.sin(heading)], dtype=np.float32)

    def _rotate_vector(self, vector, angle):
        """在 NEU [North, East] 水平坐标系下旋转向量：angle > 0 为顺时针右转，angle < 0 为逆时针左转。"""
        cos_angle = np.cos(angle)
        sin_angle = np.sin(angle)
        return np.array([
            vector[0] * cos_angle - vector[1] * sin_angle,
            vector[0] * sin_angle + vector[1] * cos_angle,
        ], dtype=np.float32)

    def _combat_geometry(self, env, agent_id):
        ego = env.agents[agent_id]
        enm = ego.enemies[0]
        ego_pos = np.asarray(ego.get_position(), dtype=np.float32)
        ego_vel = np.asarray(ego.get_velocity(), dtype=np.float32)
        ego_alt = float(ego.get_property_value(c.position_h_sl_m))
        ego_u = float(ego.get_property_value(c.velocities_u_mps))

        radar_track = _get_enemy_radar_track(env, agent_id)
        if radar_track is not None:
            enm_pos = np.asarray(radar_track[:3], dtype=np.float32)
            enm_alt = float(radar_track[3])
            enm_vel = np.array([radar_track[4], radar_track[5], -radar_track[6]], dtype=np.float32)
            enm_u = float(radar_track[7])
        else:
            enm_pos = np.asarray(enm.get_position(), dtype=np.float32)
            enm_alt = float(enm.get_property_value(c.position_h_sl_m))
            enm_vel = np.asarray(enm.get_velocity(), dtype=np.float32)
            enm_u = float(enm.get_property_value(c.velocities_u_mps))

        ego_heading_xy = self._ego_heading_vector(env, agent_id)
        relative = enm_pos - ego_pos
        relative_xy = relative[:2]
        distance_xy = float(np.linalg.norm(relative_xy))
        if distance_xy < 1e-6:
            relative_xy = ego_heading_xy.copy()
            distance_xy = 0.0

        return {
            "ego": ego,
            "enm": enm,
            "ego_pos": ego_pos,
            "enm_pos": enm_pos,
            "ego_vel": ego_vel,
            "enm_vel": enm_vel,
            "ego_vel_xy": ego_vel[:2],
            "enm_vel_xy": enm_vel[:2],
            "ego_alt": ego_alt,
            "enm_alt": enm_alt,
            "delta_alt": enm_alt - ego_alt,
            "ego_u": ego_u,
            "enm_u": enm_u,
            "delta_u": enm_u - ego_u,
            "relative_xy": relative_xy.astype(np.float32),
            "distance_xy": distance_xy,
            "ego_heading_xy": ego_heading_xy,
            "enm_heading_xy": self._safe_unit_vector(enm_vel[:2], fallback=relative_xy),
        }

    def _heading_error_to_vector(self, env, agent_id, target_xy, max_heading=None):
        """解算当前水平速度方向到目标向量的连续航向误差（右转为正，左转为负），按 max_heading 连续限幅。"""
        if max_heading is None:
            max_heading = self.MAX_TURN_HEADING_RAD
        if max_heading <= 0.0:
            return 0.0
        target_xy = np.asarray(target_xy, dtype=np.float32)
        if np.linalg.norm(target_xy) < 1e-6:
            return 0.0

        ego_xy = self._ego_heading_vector(env, agent_id)
        target_xy = self._safe_unit_vector(target_xy, fallback=ego_xy)
        dot = np.clip(np.dot(ego_xy, target_xy), -1.0, 1.0)
        # NEU 下 x=North, y=East：cross_z > 0 表示目标在当前航向顺时针右侧（对应正 delta_heading）。
        cross_z = ego_xy[0] * target_xy[1] - ego_xy[1] * target_xy[0]
        heading_error = np.arctan2(cross_z, dot)
        return float(np.clip(heading_error, -max_heading, max_heading))

    def _altitude_track(self, delta_alt_m, max_step):
        return float(np.clip(delta_alt_m / 1000.0, -max_step, max_step))

    def _pursue_velocity_delta(self, distance_xy, delta_u_mps):
        if distance_xy > 2500.0:
            return 0.12
        closure_bias = 0.03 * (distance_xy - 1200.0) / 1300.0
        return float(np.clip(delta_u_mps / 340.0 + 0.04 + closure_bias, -0.08, 0.12))

    def _compute_lead_time(self, geometry):
        rel_xy = geometry["relative_xy"]
        dist_xy = geometry["distance_xy"]
        if dist_xy < 1e-6:
            return 0.4
        ego_vel_xy = geometry["ego_vel_xy"]
        enm_vel_xy = geometry["enm_vel_xy"]
        ego_speed = float(np.linalg.norm(ego_vel_xy))
        rel_vel_xy = enm_vel_xy - ego_vel_xy
        radial_closing = -float(np.dot(rel_xy, rel_vel_xy)) / (dist_xy + 1e-6)
        v_close = max(radial_closing, 0.5 * ego_speed, 80.0)
        lead_time = float(np.clip(dist_xy / v_close, 0.4, 3.5))

        # 防止敌机高速迎头时线性外推点越过本机位置导致机头反向掉头。
        rel_unit = self._safe_unit_vector(rel_xy, fallback=geometry["ego_heading_xy"])
        enm_toward_ego = max(0.0, -float(np.dot(rel_unit, enm_vel_xy)))
        if enm_toward_ego > 1e-6:
            lead_time = min(lead_time, 0.8 * dist_xy / enm_toward_ego)
        return float(lead_time)

    def _lead_target_vector(self, geometry, lead_time=None):
        # 提前量追击：基于闭合速度外推截获点，切入敌机转弯内圈。
        if lead_time is None:
            lead_time = self._compute_lead_time(geometry)
        return geometry["relative_xy"] + geometry["enm_vel_xy"] * lead_time

    def _lag_target_vector(self, geometry):
        # 滞后追击：瞄准敌尾后方控制点；对头高进入角时向冷侧偏置，避免纯直线对冲或极近距越过本机。
        rel_xy = geometry["relative_xy"]
        dist_xy = geometry["distance_xy"]
        enm_heading_xy = geometry["enm_heading_xy"]
        ego_heading_xy = geometry["ego_heading_xy"]
        lag_distance = min(float(np.clip(0.30 * dist_xy, 250.0, 1000.0)), 0.75 * dist_xy)
        target_lag = rel_xy - enm_heading_xy * lag_distance

        rel_unit = self._safe_unit_vector(rel_xy, fallback=ego_heading_xy)
        headon_alignment = -float(np.dot(rel_unit, enm_heading_xy))
        if headon_alignment > 0.7 and lag_distance > 1e-6:
            alpha_headon = (headon_alignment - 0.7) / 0.3
            left_normal = self._rotate_vector(enm_heading_xy, -np.pi / 2)
            right_normal = self._rotate_vector(enm_heading_xy, np.pi / 2)
            cold_normal = (
                left_normal
                if np.dot(ego_heading_xy, left_normal) >= np.dot(ego_heading_xy, right_normal)
                else right_normal
            )
            target_lag = target_lag + cold_normal * (alpha_headon * 0.35 * lag_distance)
        return target_lag

    def _apply_tactical_safety(
        self, env, agent_id, action_id, delta_altitude, delta_heading, delta_velocity, geometry
    ):
        config = self._get_tactical_config(env)
        altitude = geometry["ego_alt"]
        ego_vz = float(geometry["ego_vel"][2])
        ego_u = geometry["ego_u"]
        delta_u = geometry["delta_u"]
        distance_xy = geometry["distance_xy"]

        altitude_limit = float(getattr(config, "altitude_limit", 2500.0))
        safe_alt_m = float(getattr(config, "AltitudeReward_safe_altitude", 4.0)) * 1000.0
        critical_altitude = altitude_limit + 700.0
        caution_altitude = max(altitude_limit + 1300.0, safe_alt_m - 200.0)

        # 1. 低空两级防撞地兜底：危险区对含平飞急转在内的全部动作强制拉起并限制极端滚转角。
        if altitude <= critical_altitude:
            delta_altitude = max(delta_altitude, 0.18)
            delta_heading = float(np.clip(delta_heading, -np.pi / 4, np.pi / 4))
        elif altitude <= caution_altitude:
            delta_altitude = max(delta_altitude, 0.0)
            if ego_vz < -15.0:
                delta_altitude = max(delta_altitude, 0.08)

        # 2. 高空升限封顶：防止稀薄大气持续爬升引发失速或极端状态。
        if altitude >= 12500.0:
            delta_altitude = min(delta_altitude, -0.10)
        elif altitude >= 11500.0:
            delta_altitude = min(delta_altitude, 0.0)

        # 3. 低速防失速补油：空速过低时禁止减速并主动加推力，非低空救命区限制大仰角爬升。
        if ego_u <= 155.0:
            delta_velocity = max(delta_velocity, 0.12)
            if altitude > critical_altitude:
                delta_altitude = min(delta_altitude, 0.05)

        # 4. 近距离防冲前控速：贴近敌机后追击动作不再盲目加速。
        target_dist_km = float(getattr(config, "PostureReward_target_dist", 3.0))
        close_distance = min(target_dist_km * 1000.0 * 0.35, 1050.0)
        if action_id in (self.PURE_PURSUIT, self.LEAD_PURSUIT) and distance_xy < close_distance and ego_u > 155.0:
            match_dv = float(np.clip(delta_u / 340.0, -0.06, 0.0))
            delta_velocity = min(delta_velocity, match_dv)

        return float(delta_altitude), float(delta_heading), float(delta_velocity)

    def _tactical_action_to_delta_control(self, env, agent_id, action_id, apply_safety=True):
        geometry = self._combat_geometry(env, agent_id)
        relative_xy = geometry["relative_xy"]
        ego_heading_xy = geometry["ego_heading_xy"]
        distance_xy = geometry["distance_xy"]
        delta_alt = geometry["delta_alt"]
        delta_u = geometry["delta_u"]

        delta_altitude = 0.0
        delta_velocity = 0.0
        max_heading = self.MAX_TURN_HEADING_RAD

        if action_id == self.PURE_PURSUIT:
            # 纯追击：视线直接跟踪，连续高度与距离自适应速度控制。
            target_xy = relative_xy
            max_heading = np.pi / 4
            delta_altitude = self._altitude_track(delta_alt, 0.18)
            delta_velocity = self._pursue_velocity_delta(distance_xy, delta_u)
        elif action_id == self.LEAD_PURSUIT:
            # 提前量截击：按闭合速度外推截获点，切入敌机转弯内圈。
            lead_time = self._compute_lead_time(geometry)
            target_xy = self._lead_target_vector(geometry, lead_time=lead_time)
            max_heading = self.MAX_TURN_HEADING_RAD
            delta_altitude = self._altitude_track(delta_alt + float(geometry["enm_vel"][2]) * lead_time, 0.20)
            delta_velocity = 0.12 if distance_xy > 1500.0 else self._pursue_velocity_delta(distance_xy, delta_u)
        elif action_id == self.LAG_PURSUIT:
            # 滞后占位：瞄准敌尾后上方冷侧控制点并控速防止过冲。
            target_xy = self._lag_target_vector(geometry)
            max_heading = 5.0 * np.pi / 18.0
            delta_altitude = self._altitude_track(delta_alt + 120.0, 0.16)
            delta_velocity = -0.06 if distance_xy < 2000.0 else float(np.clip(delta_u / 340.0, -0.05, 0.08))
        elif action_id == self.DISENGAGE:
            # 脱离拉开：最大稳定转率背离敌机置尾，微降高度减阻并全推力拉开空间。
            target_xy = -relative_xy
            max_heading = self.MAX_TURN_HEADING_RAD
            delta_altitude = -0.05
            delta_velocity = self.MAX_ACCEL_DELTA_V
        elif action_id == self.CLIMB_POSITION:
            # 卸荷爬升占位：限制小坡度减小诱导阻力，高效换取高度势能。
            target_xy = relative_xy
            max_heading = 5.0 * np.pi / 36.0
            delta_altitude = 0.22
            delta_velocity = 0.08
        elif action_id == self.DIVE_ACCELERATE:
            # 卸荷俯冲蓄能：限制小坡度卸除过载，全推力快速恢复速度。
            target_xy = relative_xy
            max_heading = 5.0 * np.pi / 36.0
            delta_altitude = -0.22
            delta_velocity = self.MAX_ACCEL_DELTA_V
        elif action_id == self.LEVEL_ACCELERATE:
            # 平飞直线加速：零转角最小阻力全推力平飞冲刺。
            target_xy = ego_heading_xy
            max_heading = 0.0
            delta_altitude = 0.0
            delta_velocity = self.MAX_ACCEL_DELTA_V
        elif action_id == self.LEVEL_DECELERATE:
            # 平飞减速控距：保持当前航迹收油减速。
            target_xy = ego_heading_xy
            max_heading = 0.0
            delta_altitude = 0.0
            delta_velocity = -0.10
        elif action_id == self.DEFENSIVE_TURN_LEFT:
            # 左防御急转：NEU 下逆时针左转，收敛至 60° 上限避免过滚转并补油维持盘旋能量。
            target_xy = self._rotate_vector(ego_heading_xy, -np.pi / 2)
            max_heading = self.MAX_TURN_HEADING_RAD
            delta_altitude = 0.0
            delta_velocity = 0.10
        elif action_id == self.DEFENSIVE_TURN_RIGHT:
            # 右防御急转：NEU 下顺时针右转，收敛至 60° 上限避免过滚转并补油维持盘旋能量。
            target_xy = self._rotate_vector(ego_heading_xy, np.pi / 2)
            max_heading = self.MAX_TURN_HEADING_RAD
            delta_altitude = 0.0
            delta_velocity = 0.10
        elif action_id == self.HIGH_YOYO:
            # 高悠悠：带坡度向滞后点拉起并减速，将过剩接近率转化为高度与角度优势。
            target_xy = self._lag_target_vector(geometry)
            max_heading = 11.0 * np.pi / 36.0
            delta_altitude = 0.16
            delta_velocity = -0.06
        elif action_id == self.LOW_YOYO:
            # 低悠悠：带大坡度向提前点俯冲加速，用势能换动能切入敌机转弯内圈。
            target_xy = self._lead_target_vector(geometry)
            max_heading = self.MAX_TURN_HEADING_RAD
            delta_altitude = -0.16
            delta_velocity = 0.12
        else:
            raise ValueError(f"Unknown tactical action id: {action_id}")

        delta_heading = self._heading_error_to_vector(env, agent_id, target_xy, max_heading=max_heading)
        if apply_safety:
            delta_altitude, delta_heading, delta_velocity = self._apply_tactical_safety(
                env, agent_id, action_id, delta_altitude, delta_heading, delta_velocity, geometry
            )
        return np.array([delta_altitude, delta_heading, delta_velocity], dtype=np.float32)


class TacticalHierarchicalSingleCombatTask(TacticalActionTranslator, HierarchicalSingleCombatTask):
    def load_action_space(self):
        self.action_space = spaces.Discrete(12)

    def normalize_action(self, env, agent_id, action):
        """将战术动作编号转换为低层飞控动作。"""
        if self.use_baseline and agent_id in env.enm_ids:
            return self.baseline_agent.get_action(env.agents[agent_id])
        action_id = int(np.asarray(action).reshape(-1)[0])
        delta_control = self._tactical_action_to_delta_control(env, agent_id, action_id)
        return self._run_lowlevel_policy(env, agent_id, delta_control)


class StraightFlyAgent:

    def normalize_action(self, action):
        norm_act = np.zeros(4)
        norm_act[0] = action[0] / 20 - 1.   # 0~40 => -1~1
        norm_act[1] = action[1] / 20 - 1.   # 0~40 => -1~1
        norm_act[2] = action[2] / 20 - 1.   # 0~40 => -1~1
        norm_act[3] = action[3] / 58 + 0.4  # 0~29 => 0.4~0.9
        return norm_act

    def get_action(self, sim: AircraftSimulator):
        action = np.array([20, 18.6, 20, 0])
        return self.normalize_action(action)

    def reset(self):
        pass


class BaselineAgent:
    def __init__(self) -> None:
        self.model_path = get_root_dir() + '/model/baseline_model.pt'
        self.actor = BaselineActor()
        self.actor.load_state_dict(torch.load(self.model_path, map_location=torch.device('cpu'), weights_only=True))
        self.actor.eval()
        self.state_var = [
            c.delta_altitude,                   #  0. delta_h   (unit: m)
            c.delta_heading,                    #  1. delta_heading  (unit: °)
            c.delta_velocities_u,               #  2. delta_v   (unit: m/s)
            c.attitude_roll_rad,                #  3. roll      (unit: rad)
            c.attitude_pitch_rad,               #  4. pitch     (unit: rad)
            c.velocities_u_mps,                 #  5. v_body_x   (unit: m/s)
            c.velocities_v_mps,                 #  6. v_body_y   (unit: m/s)
            c.velocities_w_mps,                 #  7. v_body_z   (unit: m/s)
            c.velocities_vc_mps,                #  8. vc        (unit: m/s)
            c.position_h_sl_m                   #  9. altitude  (unit: m)
        ]
        self.reset()

    def normalize_action(self, action):
        norm_act = np.zeros(4)
        norm_act[0] = action[0] / 20 - 1.   # 0~40 => -1~1
        norm_act[1] = action[1] / 20 - 1.   # 0~40 => -1~1
        norm_act[2] = action[2] / 20 - 1.   # 0~40 => -1~1
        norm_act[3] = action[3] / 58 + 0.4  # 0~29 => 0.4~0.9
        return norm_act

    def reset(self):
        self.rnn_states = np.zeros((1, 1, 128))

    def set_delta_value(self, sim: AircraftSimulator):
        raise NotImplementedError

    def get_observation(self, sim: AircraftSimulator, delta_value):
        obs = sim.get_property_values(self.state_var)
        norm_obs = np.zeros(12)
        norm_obs[0] = delta_value[0] / 1000          #  0. ego delta altitude  (unit: 1km)
        norm_obs[1] = in_range_rad(delta_value[1])   #  1. ego delta heading   (unit rad)
        norm_obs[2] = delta_value[2] / 340           #  2. ego delta velocities_u  (unit: mh)
        norm_obs[3] = obs[9] / 5000                  #  3. ego_altitude (unit: km)
        norm_obs[4] = np.sin(obs[3])                 #  4. ego_roll_sin
        norm_obs[5] = np.cos(obs[3])                 #  5. ego_roll_cos
        norm_obs[6] = np.sin(obs[4])                 #  6. ego_pitch_sin
        norm_obs[7] = np.cos(obs[4])                 #  7. ego_pitch_cos
        norm_obs[8] = obs[5] / 340                   #  8. ego_v_x   (unit: mh)
        norm_obs[9] = obs[6] / 340                   #  9. ego_v_y    (unit: mh)
        norm_obs[10] = obs[7] / 340                  #  10. ego_v_z    (unit: mh)
        norm_obs[11] = obs[8] / 340                  #  11. ego_vc        (unit: mh)
        norm_obs = np.expand_dims(norm_obs, axis=0)  # dim: (1,12)
        return norm_obs

    def get_action(self, sim: AircraftSimulator):
        delta_value = self.set_delta_value(sim)
        observation = self.get_observation(sim, delta_value)
        _action, self.rnn_states = self.actor(observation, self.rnn_states)
        action = _action.detach().cpu().numpy().squeeze()
        return self.normalize_action(action)


class PursueAgent(BaselineAgent):
    def __init__(self) -> None:
        super().__init__()

    def set_delta_value(self, sim: AircraftSimulator):
        # NOTE: only adapt for 1v1
        ego_x, ego_y, ego_z = sim.get_position()
        ego_vx, ego_vy, ego_vz = sim.get_velocity()
        enm_x, enm_y, enm_z = sim.enemies[0].get_position()
        # delta altitude
        delta_altitude = enm_z - ego_z
        # delta heading
        ego_v = np.linalg.norm([ego_vx, ego_vy])
        delta_x, delta_y = enm_x - ego_x, enm_y - ego_y
        R = np.linalg.norm([delta_x, delta_y])
        proj_dist = delta_x * ego_vx + delta_y * ego_vy
        ego_AO = np.arccos(np.clip(proj_dist / (R * ego_v + 1e-8), -1, 1))
        side_flag = np.sign(np.cross([ego_vx, ego_vy], [delta_x, delta_y]))
        delta_heading = ego_AO * side_flag
        # delta velocity
        delta_velocity = sim.enemies[0].get_property_value(c.velocities_u_mps) - \
                         sim.get_property_value(c.velocities_u_mps)
        return np.array([delta_altitude, delta_heading, delta_velocity])


class ManeuverAgent(BaselineAgent):
    def __init__(self, maneuver: Literal['l', 'r', 'n']) -> None:
        super().__init__()
        self.turn_interval = 30
        self.dodge_missile = True # if set true, start turn when missile is detected
        if maneuver == 'l':
            self.target_heading_list = [0]
        elif maneuver == 'r':
            self.target_heading_list = [np.pi/2, np.pi/2, np.pi/2, np.pi/2]
        elif maneuver == 'n':
            self.target_heading_list = [np.pi, np.pi, np.pi, np.pi]
        # self.target_altitude_list = [8000, 7000, 7500, 5500, 6000, 6000]
        # self.target_velocity_list = [340, 340, 340, 340, 243, 243]
        self.target_altitude_list = [6096] * 4
        self.target_velocity_list = [243] * 4

    def reset(self):
        self.step = 0
        self.rnn_states = np.zeros((1, 1, 128))
        self.init_heading = None

    def set_delta_value(self, sim: AircraftSimulator):
        step_list = np.arange(1, len(self.target_heading_list)+1) * self.turn_interval / 0.2
        cur_heading = sim.get_property_value(c.attitude_heading_true_rad)
        if self.init_heading is None:
            self.init_heading = cur_heading
        if not self.dodge_missile or len(sim.under_missiles) != 0:
            for i, interval in enumerate(step_list):
                if self.step <= interval:
                    break
            delta_heading = self.init_heading + self.target_heading_list[i] - cur_heading
            delta_altitude = self.target_altitude_list[i] - sim.get_property_value(c.position_h_sl_m)
            delta_velocity = self.target_velocity_list[i] - sim.get_property_value(c.velocities_u_mps)
            self.step += 1
        else:
            delta_heading = self.init_heading  - cur_heading
            delta_altitude = 6096 - sim.get_property_value(c.position_h_sl_m)
            delta_velocity = 243 - sim.get_property_value(c.velocities_u_mps)

        return np.array([delta_altitude, delta_heading, delta_velocity])


class DodgeMissileAgent:
    def __init__(self) -> None:
        self.model_path = get_root_dir() + '/model/dodge_missile_model.pt'
        self.actor = BaselineActor(input_dim=21, use_mlp_actlayer=True)
        self.actor.load_state_dict(torch.load(self.model_path, map_location=torch.device('cpu'), weights_only=True))
        self.state_var = [
            c.position_long_gc_deg,             # 0. lontitude  (unit: °)
            c.position_lat_geod_deg,            # 1. latitude   (unit: °)
            c.position_h_sl_m,                  # 2. altitude   (unit: m)
            c.attitude_roll_rad,                # 3. roll       (unit: rad)
            c.attitude_pitch_rad,               # 4. pitch      (unit: rad)
            c.attitude_heading_true_rad,        # 5. yaw        (unit: rad)
            c.velocities_v_north_mps,           # 6. v_north    (unit: m/s)
            c.velocities_v_east_mps,            # 7. v_east     (unit: m/s)
            c.velocities_v_down_mps,            # 8. v_down     (unit: m/s)
            c.velocities_u_mps,                 # 9. v_body_x   (unit: m/s)
            c.velocities_v_mps,                 # 10. v_body_y  (unit: m/s)
            c.velocities_w_mps,                 # 11. v_body_z  (unit: m/s)
            c.velocities_vc_mps,                # 12. vc        (unit: m/s)
        ]
        self.reset()

    def get_observation(self, sim: AircraftSimulator):
        norm_obs = np.zeros(21)
        ego_obs_list = np.array(sim.get_property_values(self.state_var))
        enm_obs_list = np.array(sim.enemies[0].get_property_values(self.state_var))
        # (0) extract feature: [north(km), east(km), down(km), v_n(mh), v_e(mh), v_d(mh)]
        ego_cur_ned = LLA2NEU(*ego_obs_list[:3], 120.0, 60.0, 0.0)
        enm_cur_ned = LLA2NEU(*enm_obs_list[:3], 120.0, 60.0, 0.0)
        ego_feature = np.array([*ego_cur_ned, *(ego_obs_list[6:9])])
        enm_feature = np.array([*enm_cur_ned, *(enm_obs_list[6:9])])
        enm_v_body_x = enm_obs_list[9]
        enm_alt_m = enm_obs_list[2]
        # (1) ego info normalization
        norm_obs[0] = ego_obs_list[2] / 5000            # 0. ego altitude   (unit: 5km)
        norm_obs[1] = np.sin(ego_obs_list[3])           # 1. ego_roll_sin
        norm_obs[2] = np.cos(ego_obs_list[3])           # 2. ego_roll_cos
        norm_obs[3] = np.sin(ego_obs_list[4])           # 3. ego_pitch_sin
        norm_obs[4] = np.cos(ego_obs_list[4])           # 4. ego_pitch_cos
        norm_obs[5] = ego_obs_list[9] / 340             # 5. ego v_body_x   (unit: mh)
        norm_obs[6] = ego_obs_list[10] / 340            # 6. ego v_body_y   (unit: mh)
        norm_obs[7] = ego_obs_list[11] / 340            # 7. ego v_body_z   (unit: mh)
        norm_obs[8] = ego_obs_list[12] / 340            # 8. ego vc   (unit: mh)
        # (2) relative info w.r.t enm state
        ego_AO, ego_TA, R, side_flag = get2d_AO_TA_R(ego_feature, enm_feature, return_side=True)
        norm_obs[9] = (enm_v_body_x - ego_obs_list[9]) / 340
        norm_obs[10] = (enm_alt_m - ego_obs_list[2]) / 1000
        norm_obs[11] = ego_AO
        norm_obs[12] = ego_TA
        norm_obs[13] = R / 10000
        norm_obs[14] = side_flag
        # (3) relative missile info
        if len(sim.under_missiles) != 0 and sim.under_missiles[0].is_alive:
            missile_sim = sim.under_missiles[0]
        else:
            missile_sim = None
        if missile_sim is not None:
            missile_feature = np.concatenate((missile_sim.get_position(), missile_sim.get_velocity()))
            ego_AO, ego_TA, R, side_flag = get2d_AO_TA_R(ego_feature, missile_feature, return_side=True)
            norm_obs[15] = (np.linalg.norm(missile_sim.get_velocity()) - ego_obs_list[9]) / 340
            norm_obs[16] = (missile_feature[2] - ego_obs_list[2]) / 1000
            norm_obs[17] = ego_AO
            norm_obs[18] = ego_TA
            norm_obs[19] = R / 10000
            norm_obs[20] = side_flag
        norm_obs = np.expand_dims(norm_obs, axis=0)
        return norm_obs

    def get_action(self, sim: AircraftSimulator):
        obs = self.get_observation(sim)
        _action, self.rnn_states = self.actor(obs, self.rnn_states)
        action = _action.squeeze().detach().cpu().numpy().squeeze()
        return action

    def reset(self):
        self.rnn_states = np.zeros((1, 1, 128))
