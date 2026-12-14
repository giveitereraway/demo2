from pathlib import Path

import numpy as np
import torch

from dogfight2.follow_simulation import FollowSimulation, Frame, formation_errors, leader_targets, model_scenario
from dogfight2.dogfight_client import Pose
from dogfight2.run_follow_dogfight import PoseBuffer


def test_leader_climbs_before_turn_and_descends_after_it():
    assert leader_targets(0) == (0.0, 6096.0)
    assert leader_targets(20) == (0.0, 7200.0)
    assert leader_targets(44) == (90.0, 7200.0)
    assert leader_targets(76) == (180.0, 7200.0)
    assert leader_targets(90) == (180.0, 6100.0)
    assert leader_targets(120) == (180.0, 5000.0)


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


def test_buffer_uses_one_simulation_timestamp_for_both_aircraft():
    def pose(north):
        return Pose(np.array([0., 6000., north]), np.array([1., 0., 0., 0.]), np.zeros(3))

    buffer = PoseBuffer(Frame(0, (pose(3010), pose(10))))
    buffer.add([Frame(1, (pose(3014), pose(12)))])
    tick, (leader, follower), at_end = buffer.sample(0.5)
    assert (tick, leader.position[2], follower.position[2], at_end) == (0.5, 3012, 11, False)
    tick, (_, follower), at_end = buffer.sample(3.0)
    assert (tick, follower.position[2], at_end) == (1, 12, True)
