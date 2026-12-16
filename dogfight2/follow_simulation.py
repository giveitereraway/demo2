"""在 JSBSim 中运行固定领机航线和模型跟飞。"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

from dogfight2.dogfight_client import Pose, dogfight_quaternion
from envs.JSBSim.core.catalog import Catalog as c
from envs.JSBSim.envs import SingleCombatEnv
from envs.JSBSim.tasks.heading_task import HeadingTask
from envs.JSBSim.tasks import keep_targets
from envs.JSBSim.utils.utils import NEU2LLA, parse_config
from experiments import evaluate_lowlevel_controller as heading


SCENARIOS = (
    "1v1/NoWeapon/Selfplay",
    "1v1/NoWeapon/HierarchySelfplay",
    "1v1/NoWeapon/TacticalHierarchySelfplay",
    keep_targets.SCENARIO,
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
LEADER_MODEL = heading.REPO_ROOT / "envs/JSBSim/model/actor_heading.pt"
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
    if dimensions == (8, 10, 6):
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


class FollowSimulation:
    route = ROUTE
    gap_m = INITIAL_GAP_M
    right_m = INITIAL_RIGHT_M

    def __init__(self, model_path: Path, scenario: str, lowlevel_path: Path | None):
        self.scenario = scenario
        self.model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
        self.device = torch.device("cpu")
        if scenario == keep_targets.SCENARIO and not lowlevel_path:
            raise ValueError("KEEP 需要显式指定配套的低层飞控")
        if scenario == SCENARIOS[0] and lowlevel_path is not None:
            raise ValueError("端到端模型无需传入 --lowlevel-actor-path")
        self.lowlevel_path = (lowlevel_path or LEADER_MODEL) if scenario != SCENARIOS[0] else None
        self.env = SingleCombatEnv(scenario, lowlevel_actor_path=self.lowlevel_path)
        try:
            self.follower_id = self.env.ego_ids[0]
            self.leader_id = self.env.enm_ids[0]
            self.leader = self.env.agents[self.leader_id]
            self.follower = self.env.agents[self.follower_id]
            if (self.env.sim_freq, self.env.agent_interaction_steps) != (PHYSICS_HZ, DECISION_STEPS):
                raise ValueError("训练场景的物理频率或动作周期与标准演示不匹配")
            if scenario == keep_targets.SCENARIO:
                from agent_system.flight_control import KeepPilot
                self.controller = KeepPilot(model_path, self.env)
            else:
                self.controller = import_module("experiments.1v1").load_controller(
                    "跟随机", model_path, scenario, getattr(self.env.task, "lowlevel_policy", None), self.device
                )
            self.leader_policy = heading.build_actor(LEADER_MODEL, self.device)
            self.heading_task = HeadingTask(parse_config(heading.SCENARIO_NAME))
            self.leader_state = torch.zeros((1, *self.leader_policy.state_shape), device=self.device)
            self.mask = torch.ones((1, 1), device=self.device)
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

    @torch.inference_mode()
    def set_controls(self) -> None:
        # 领机独立执行固定航线，输入的训练权重只影响跟随机。
        target_heading, target_altitude_m = leader_targets(self.tick / PHYSICS_HZ, self.route)
        self.leader.set_property_values(
            (c.target_heading_deg, c.target_altitude_ft, c.target_velocities_u_mps),
            (target_heading, target_altitude_m / 0.3048, LEADER_SPEED_MPS),
        )
        lead_obs = self.heading_task.get_obs(self.env, self.leader_id).astype(np.float32)
        lead_action, _, self.leader_state = self.leader_policy(
            lead_obs[None, :], self.leader_state, self.mask, deterministic=True
        )
        controls = self.heading_task.normalize_action(self.env, self.leader_id, lead_action[0].cpu().numpy())
        self.leader.set_property_values(self.heading_task.action_var, controls)
        if self.scenario == keep_targets.SCENARIO:
            controls = self.controller.controls(self.env, self.follower_id, self.leader)
        else:
            follow_obs = self.env.task.get_obs(self.env, self.follower_id).astype(np.float32)
            follow_action = self.controller.act(follow_obs, self.env, self.follower_id)
            controls = self.heading_task.normalize_action(self.env, self.follower_id, follow_action)
        self.follower.set_property_values(self.heading_task.action_var, controls)

    def step(self) -> list[Frame]:
        self.set_controls()
        self.env.current_step += 1
        frames = []
        for _ in range(DECISION_STEPS):
            self.leader.run()
            self.follower.run()
            self.tick += 1
            frames.append(self.frame())
        return frames
