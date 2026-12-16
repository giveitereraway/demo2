import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from dogfight2.dogfight_client import Pose
from dogfight2.follow_simulation import (
    FollowSimulation, Frame, LEADER_ALTITUDE_FT, LEADER_SPEED_MPS, ORIGIN,
    PHYSICS_HZ, ROUTE, formation_errors, leader_targets, model_scenario,
)
from dogfight2.leader_pid import LEADER_ACTION_VARS, LeaderPIDController, route_reference
from dogfight2.run_follow_dogfight import PoseBuffer, display, parse_args
from envs.JSBSim.core.catalog import Catalog as c
from envs.JSBSim.core.simulatior import AircraftSimulator
from envs.JSBSim.utils.utils import in_range_deg
from scripts.run_agent_app import GENTLE, LEVEL


def test_leader_climbs_before_turn_and_descends_after_it():
    assert leader_targets(0) == (0.0, 6096.0)
    assert leader_targets(20) == (0.0, 7200.0)
    assert leader_targets(44) == (90.0, 7200.0)
    assert leader_targets(76) == (180.0, 7200.0)
    assert leader_targets(90) == (180.0, 6100.0)
    assert leader_targets(120) == (180.0, 5000.0)


def test_route_reference_returns_piecewise_slopes():
    h, a, hr, cr = route_reference(10.0, ROUTE)
    assert (h, a) == pytest.approx((0.0, (6096.0 + 7200.0) / 2))
    assert hr == pytest.approx(0.0)
    assert cr == pytest.approx((7200.0 - 6096.0) / 20.0)

    h, a, hr, cr = route_reference(44.0, ROUTE)
    assert (h, a) == pytest.approx((90.0, 7200.0))
    assert hr == pytest.approx(180.0 / 46.0)
    assert cr == pytest.approx(0.0)

    assert route_reference(0.0, LEVEL) == (0.0, 6096.0, 0.0, 0.0)
    assert route_reference(240.0, ROUTE)[2:] == (0.0, 0.0)


def test_follow_models_share_the_same_leader_trajectory():
    model_dir = Path(__file__).resolve().parents[1] / "envs/JSBSim/model"
    positions = []
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for filename in ("actor_close.pt", "actor_follow.pt"):
            path = model_dir / filename
            sim = FollowSimulation(path, model_scenario(path), None)
            try:
                assert isinstance(sim.leader_controller, LeaderPIDController)
                assert not hasattr(sim, "leader_policy")
                initial = sim.frame()
                gap, lateral, altitude = formation_errors(*initial.poses)
                assert gap > 3500 and lateral > 400 and abs(altitude) < 1
                frames = [initial, *sim.step()]
                assert [frame.tick for frame in frames] == list(range(13))
                positions.append([frame.poses[0].position for frame in frames])
            finally:
                sim.close()
    finally:
        torch.set_num_threads(threads)
    np.testing.assert_array_equal(*positions)


def _simulate_pid_route(route, duration_sec):
    sim = AircraftSimulator(
        uid="B0100",
        color="Blue",
        model="f16",
        init_state={
            "ic_long_gc_deg": ORIGIN[0],
            "ic_lat_geod_deg": ORIGIN[1],
            "ic_h_sl_ft": LEADER_ALTITUDE_FT,
            "ic_psi_true_deg": 0.0,
            "ic_u_fps": LEADER_SPEED_MPS / 0.3048,
        },
        origin=ORIGIN,
        sim_freq=PHYSICS_HZ,
        num_missiles=0,
    )
    controller = LeaderPIDController(dt=1.0 / PHYSICS_HZ)
    alt_errs, hdg_errs, spd_errs, rolls, altitudes = [], [], [], [], []
    try:
        for tick in range(duration_sec * PHYSICS_HZ):
            th, ta, fhr, fcr = route_reference(tick / PHYSICS_HZ, route)
            controls = controller.compute(sim, th, ta, LEADER_SPEED_MPS, fhr, fcr)
            assert np.isfinite(controls).all()
            sim.set_property_values(LEADER_ACTION_VARS, controls)
            sim.run()
            alt, psi, roll, u = sim.get_property_values(
                [c.position_h_sl_m, c.attitude_psi_deg, c.attitude_roll_rad, c.velocities_u_mps]
            )
            altitudes.append(alt)
            alt_errs.append(ta - alt)
            hdg_errs.append(in_range_deg(th - psi))
            spd_errs.append(LEADER_SPEED_MPS - u)
            rolls.append(math.degrees(roll))
    finally:
        sim.close()
    return (
        np.asarray(alt_errs),
        np.asarray(hdg_errs),
        np.asarray(spd_errs),
        np.asarray(rolls),
        np.asarray(altitudes),
    )


def test_pid_leader_tracks_route_level_and_gentle_without_rl_model():
    # 1. 标准跟飞 120 秒航线（爬升 -> 180° 掉头 -> 下降）。
    ae, he, se, rolls, alts = _simulate_pid_route(ROUTE, 120)
    assert np.sqrt(np.mean(ae**2)) < 55.0 and abs(ae[-1]) < 25.0
    assert np.sqrt(np.mean(he**2)) < 3.5 and abs(he[-1]) < 0.5
    assert np.sqrt(np.mean(se**2)) < 4.5
    assert alts.min() > 4500.0 and rolls.min() > -12.0

    # 2. Astra 默认平飞 240 秒航线。
    ae, he, se, rolls, _ = _simulate_pid_route(LEVEL, 240)
    assert np.max(np.abs(ae)) < 5.0 and np.sqrt(np.mean(ae**2)) < 1.0
    assert np.max(np.abs(he)) < 0.2
    assert np.sqrt(np.mean(se**2)) < 1.5
    assert np.max(np.abs(rolls)) < 1.0

    # 3. Astra 缓转升降 240 秒航线（验证过 6200 米条件与回平稳定性）。
    ae, he, se, _, alts = _simulate_pid_route(GENTLE, 240)
    assert np.max(np.abs(ae)) < 20.0 and np.sqrt(np.mean(ae**2)) < 3.0
    assert np.max(np.abs(he)) < 2.5 and np.sqrt(np.mean(he**2)) < 0.5
    assert np.sqrt(np.mean(se**2)) < 1.5
    assert alts.max() > 6350.0 and abs(ae[-1]) < 1.0 and abs(he[-1]) < 0.2


def test_offline_follow_summary_records_pid_leader(tmp_path, monkeypatch):
    model_path = Path(__file__).resolve().parents[1] / "envs/JSBSim/model/actor_follow.pt"
    output = tmp_path / "offline_pid"
    output.mkdir()
    monkeypatch.setattr(
        "sys.argv",
        ["run_follow_dogfight.py", "--model-path", str(model_path), "--offline", "--duration-sec", "2"],
    )
    args = parse_args()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        sim = FollowSimulation(args.model_path, model_scenario(args.model_path), args.lowlevel_actor_path)
        try:
            display(sim, args, output)
        finally:
            sim.close()
    finally:
        torch.set_num_threads(threads)
    summary = json.loads((output / "follow_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["leader_controller"] == "pid"


def test_buffer_uses_one_simulation_timestamp_for_both_aircraft():
    def pose(north):
        return Pose(np.array([0., 6000., north]), np.array([1., 0., 0., 0.]), np.zeros(3))

    buffer = PoseBuffer(Frame(0, (pose(3010), pose(10))))
    buffer.add([Frame(1, (pose(3014), pose(12)))])
    tick, (leader, follower), at_end = buffer.sample(0.5)
    assert (tick, leader.position[2], follower.position[2], at_end) == (0.5, 3012, 11, False)
    tick, (_, follower), at_end = buffer.sample(3.0)
    assert (tick, follower.position[2], at_end) == (1, 12, True)
