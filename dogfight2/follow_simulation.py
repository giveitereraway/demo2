"""在 JSBSim 中运行 60 Hz 经典 PID 领机航线和模型跟飞。"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib import import_module
import json
from pathlib import Path

import numpy as np
import torch

from dogfight2.dogfight_client import Pose, dogfight_quaternion
from dogfight2.leader_pid import LEADER_ACTION_VARS, LeaderPIDController, route_reference
from envs.JSBSim.envs import SingleCombatEnv
from envs.JSBSim.tasks import keep_targets
from envs.JSBSim.utils.utils import NEU2LLA


SCENARIOS = (
    "1v1/NoWeapon/Selfplay",
    "1v1/NoWeapon/HierarchySelfplay",
    "1v1/NoWeapon/TacticalHierarchySelfplay",
    keep_targets.SCENARIO,
    keep_targets.HOLD_SCENARIO,
)
ORIGIN = (120.0, 60.0, 0.0)
PHYSICS_HZ = 60
DECISION_STEPS = 12
DURATION_SEC = 120
TARGET_GAP_M = 3000.0
INITIAL_GAP_M = 3800.0
INITIAL_RIGHT_M = 450.0
FORMATION_TOLERANCES_M = (500.0, 400.0, 200.0)
FORMATION_DWELL_SEC = 5.0
LEADER_ALTITUDE_FT = 20000.0
LEADER_SPEED_MPS = 252.0
# 非 KEEP 分层跟随机未显式传入低层权重时使用的默认低层飞控；领机不依赖该模型。
DEFAULT_LOWLEVEL_MODEL = Path(__file__).resolve().parents[1] / "envs/JSBSim/model/actor_heading.pt"
# 时间（秒）、真航向（度）、海拔（米）。节点间线性过渡，避免突然下发 180 度航向误差。
ROUTE = (
    (0, 0.0, LEADER_ALTITUDE_FT * 0.3048),
    (20, 0.0, 7200.0),
    (21, 0.0, 7200.0),
    (67, 180.0, 7200.0),
    (76, 180.0, 7200.0),
    (104, 180.0, 5000.0),
    (DURATION_SEC, 180.0, 5000.0),
)


@dataclass(frozen=True)
class Frame:
    tick: int
    poses: tuple[Pose, Pose]

    @property
    def time(self) -> float:
        return self.tick / PHYSICS_HZ


def model_scenario(model_path: Path) -> str:
    """识别仓库的无武器 PPO 动作头。场景语义仍可由调用者明确指定。"""
    weights = torch.load(model_path, map_location="cpu", weights_only=True)
    prefix = "act.action_outs."
    heads = sorted((key, value) for key, value in weights.items()
                   if key.startswith(prefix) and key.endswith(".logits_net.weight"))
    dimensions = tuple(value.shape[0] for _, value in heads)
    if dimensions == (41, 41, 41, 30):
        return SCENARIOS[0]
    if dimensions in {tuple(n + 1 for n in keep_targets.KEEP), (8, 10, 6)}:
        cfg_path = Path(model_path).with_name("model_config.json")
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            interface = cfg.get("keep_interface") or {}
            if float(interface.get("altitude_hold_seconds", 0.0)) > 0.0:
                return keep_targets.HOLD_SCENARIO
        return keep_targets.SCENARIO
    if dimensions in {(3, 5, 3), (3, 7, 5), (7, 9, 5)}:
        return SCENARIOS[1]
    if not heads and getattr(weights.get("act.action_out.logits_net.weight"), "shape", (0,))[0] == 12:
        return SCENARIOS[2]
    raise ValueError("无法识别该权重的无武器跟飞接口，请用 --model-scenario 指定训练场景")


def aircraft_pose(aircraft) -> Pose:
    north, east, _ = aircraft.get_position()
    return Pose(np.array([east, aircraft.get_geodetic()[2], north]),
                dogfight_quaternion(aircraft.get_rpy()), aircraft.get_velocity()[[1, 2, 0]])


def formation_errors(leader: Pose, follower: Pose) -> tuple[float, float, float]:
    """返回沿领机地速方向的后距、向右的横向偏差、跟随机海拔差。"""
    forward = leader.velocity[[2, 0]]
    forward = forward / np.linalg.norm(forward)
    north, east = (follower.position - leader.position)[[2, 0]]
    return (-float(forward[0] * north + forward[1] * east),
            float(-forward[1] * north + forward[0] * east),
            float(follower.position[1] - leader.position[1]))


def leader_targets(time_sec: float, route=ROUTE) -> tuple[float, float]:
    times, headings, altitudes = zip(*route)
    return float(np.interp(time_sec, times, headings)), float(np.interp(time_sec, times, altitudes))


def _normalize_discrete_controls(action) -> np.ndarray:
    """将 4 维离散飞控索引 [41, 41, 41, 30] 转为 JSBSim 连续舵面与油门指令。"""
    return np.array([
        action[0] / 20.0 - 1.0,
        action[1] / 20.0 - 1.0,
        action[2] / 20.0 - 1.0,
        action[3] / 58.0 + 0.4,
    ], dtype=np.float64)


class FollowSimulation:
    route = ROUTE
    gap_m = INITIAL_GAP_M
    right_m = INITIAL_RIGHT_M

    def __init__(self, model_path: Path, scenario: str, lowlevel_path: Path | None):
        self.scenario = scenario
        self.model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
        self.device = torch.device("cpu")
        if keep_targets.is_keep_scenario(scenario) and not lowlevel_path:
            raise ValueError("KEEP 需要显式指定配套的低层飞控")
        if scenario == SCENARIOS[0] and lowlevel_path is not None:
            raise ValueError("端到端模型无需传入 --lowlevel-actor-path")
        self.lowlevel_path = (lowlevel_path or DEFAULT_LOWLEVEL_MODEL) if scenario != SCENARIOS[0] else None
        self.env = SingleCombatEnv(scenario, lowlevel_actor_path=self.lowlevel_path)
        try:
            self.follower_id = self.env.ego_ids[0]
            self.leader_id = self.env.enm_ids[0]
            self.leader = self.env.agents[self.leader_id]
            self.follower = self.env.agents[self.follower_id]
            if (self.env.sim_freq, self.env.agent_interaction_steps) != (PHYSICS_HZ, DECISION_STEPS):
                raise ValueError("训练场景的物理频率或动作周期与标准演示不匹配")
            if keep_targets.is_keep_scenario(scenario):
                from agent_system.flight_control import KeepPilot
                self.controller = KeepPilot(model_path, self.env)
            else:
                self.controller = import_module("experiments.1v1").load_controller(
                    "跟随机", model_path, scenario, getattr(self.env.task, "lowlevel_policy", None), self.device
                )
            self.leader_controller = LeaderPIDController(dt=1.0 / PHYSICS_HZ)
            self.env.center_lon, self.env.center_lat, self.env.center_alt = ORIGIN
            self.env.current_step = 0
            self.leader.reload(self.initial_state(*ORIGIN[:2], LEADER_SPEED_MPS), ORIGIN)
            lon, lat, _ = NEU2LLA(-self.gap_m, self.right_m, 0, *ORIGIN)
            self.follower.reload(self.initial_state(lon, lat, 244.0), ORIGIN)
            self.env.task.reset(self.env)
            self.tick = 0
        except BaseException:
            self.env.close()
            raise

    @staticmethod
    def initial_state(lon: float, lat: float, speed: float) -> dict[str, float]:
        return {"ic_long_gc_deg": lon, "ic_lat_geod_deg": lat,
                "ic_h_sl_ft": LEADER_ALTITUDE_FT, "ic_psi_true_deg": 0.0,
                "ic_u_fps": speed / 0.3048}

    def close(self) -> None:
        self.env.close()

    def frame(self) -> Frame:
        poses = (aircraft_pose(self.leader), aircraft_pose(self.follower))
        if not all(np.isfinite(part).all() for pose in poses
                   for part in (pose.position, pose.rotation, pose.velocity)):
            raise RuntimeError("JSBSim 返回了非有限的位姿或速度")
        return Frame(self.tick, poses)

    def update_leader_controls(self) -> None:
        """在 60 Hz 物理步内由连续 PID 独立驱动领机 F-16 沿固定航线飞行。"""
        target_heading, target_altitude_m, ff_heading_rate, ff_climb_rate = route_reference(
            self.tick / PHYSICS_HZ, self.route
        )
        controls = self.leader_controller.compute(
            self.leader,
            target_heading,
            target_altitude_m,
            LEADER_SPEED_MPS,
            ff_heading_rate_dps=ff_heading_rate,
            ff_climb_rate_mps=ff_climb_rate,
        )
        self.leader.set_property_values(LEADER_ACTION_VARS, controls)

    @torch.inference_mode()
    def set_controls(self) -> None:
        # 输入的训练权重只控制跟随机；领机在每个 60 Hz 物理步由 PID 独立更新。
        if keep_targets.is_keep_scenario(self.scenario):
            controls = self.controller.controls(self.env, self.follower_id, self.leader)
        else:
            follow_obs = self.env.task.get_obs(self.env, self.follower_id).astype(np.float32)
            follow_action = self.controller.act(follow_obs, self.env, self.follower_id)
            controls = _normalize_discrete_controls(follow_action)
        self.follower.set_property_values(LEADER_ACTION_VARS, controls)

    def step(self) -> list[Frame]:
        self.set_controls()
        self.env.current_step += 1
        frames = []
        for _ in range(DECISION_STEPS):
            self.update_leader_controls()
            self.leader.run()
            self.follower.run()
            self.tick += 1
            frames.append(self.frame())
        return frames
