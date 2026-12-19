import csv
from io import StringIO

import numpy as np
import pytest

from dogfight2.dual_live import BASELINE_SCENARIO, MODEL_SCENARIO, DualFlight, FixedStartEnv, publish
from dogfight2.replay_acmi_dogfight import load_tracks


@pytest.mark.parametrize("scenario,controller_count", [(MODEL_SCENARIO, 2), (BASELINE_SCENARIO, 1)])
def test_dual_live_records_both_aircraft_at_fixed_start(tmp_path, scenario, controller_count):
    class NeutralActor:
        def act(self, observation):
            return np.array([20, 20, 20, 15])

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
