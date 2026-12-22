import csv
from io import StringIO

import numpy as np
import pytest

from dogfight2.dual_live import (
    BASELINE_SCENARIO, MODEL_SCENARIO, DualFlight, FixedStartEnv, PresetRouteEnv, PresetRouteFlight, publish,
)
from dogfight2.follow_simulation import DURATION_SEC, LEADER_SPEED_MPS, ROUTE
from dogfight2.replay_acmi_dogfight import load_tracks


class NeutralActor:
    def act(self, observation):
        return np.array([20, 20, 20, 15])


@pytest.mark.parametrize("scenario,controller_count", [(MODEL_SCENARIO, 2), (BASELINE_SCENARIO, 1)])
def test_dual_live_records_both_aircraft_at_fixed_start(tmp_path, scenario, controller_count):
    env = FixedStartEnv(scenario)
    try:
        flight = DualFlight(env, [NeutralActor() for _ in range(controller_count)], tmp_path / "flight.txt.acmi")
        initial = flight.snapshot()
        assert [plane["heading"] for plane in initial["aircraft"]] == pytest.approx([0, 180])
        assert initial["distance"] == pytest.approx(5576, abs=1)
        writer = csv.writer(StringIO())
        publish(flight, writer)
        flight.step()
        publish(flight, writer)
        red, blue = load_tracks(flight.recording)
        assert (red.color, blue.color) == ("Red", "Blue")
        assert red.times.tolist() == blue.times.tolist() == [0.0, env.time_interval]
    finally:
        env.close()


def test_dual_live_preset_starts_on_route_and_finishes_at_deadline(tmp_path):
    env = PresetRouteEnv()
    try:
        flight = PresetRouteFlight(env, [NeutralActor()], tmp_path / "flight.txt.acmi")
        initial = flight.snapshot()
        blue = initial["aircraft"][1]
        assert initial["distance"] == pytest.approx(5576, abs=1)
        assert (blue["heading"], blue["altitude"], blue["speed"]) == pytest.approx(
            (*ROUTE[0][1:], LEADER_SPEED_MPS), abs=0.2,
        )
        assert initial["blue_target"] == {"heading": ROUTE[0][1], "altitude": ROUTE[0][2], "speed": LEADER_SPEED_MPS}
        writer = csv.writer(StringIO())
        publish(flight, writer)
        flight.step()
        assert flight.snapshot()["blue_target"]["altitude"] > initial["blue_target"]["altitude"]
        assert not flight.done
        publish(flight, writer)

        # 将时钟推进到预设结束前一个决策步，独立验证最后一帧和录制边界。
        env.physics_ticks = DURATION_SEC * env.sim_freq - env.agent_interaction_steps
        env.current_step = env.physics_ticks // env.agent_interaction_steps
        flight.step()
        publish(flight, writer)
        final = flight.snapshot()
        assert flight.done and final["end_reason"] == "finished"
        assert final["time"] == DURATION_SEC
        assert final["blue_target"]["heading"] == ROUTE[-1][1]
        red, blue = load_tracks(flight.recording)
        assert red.times.tolist() == blue.times.tolist() == [0.0, env.time_interval, DURATION_SEC]
    finally:
        env.close()
