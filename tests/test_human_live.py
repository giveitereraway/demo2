import csv
from io import StringIO

import numpy as np
import pytest

from dogfight2.dual_live import publish
from dogfight2.human_live import HumanFlight, HumanFlightEnv, NEUTRAL_KEYS
from dogfight2.replay_acmi_dogfight import load_tracks


def test_human_pilot_updates_each_substep_and_records_both_aircraft(tmp_path):
    class Keyboard:
        keys = (1, -1, 1, 1)
        calls = 0
        clear = False

        def sample(self, deadline):
            self.calls += 1
            clear, self.clear = self.clear, False
            return self.keys, clear, deadline

    class BlueActor:
        calls = 0

        def act(self, observation):
            self.calls += 1
            return np.array([20, 20, 20, 15])

    keyboard, blue = Keyboard(), BlueActor()
    env = HumanFlightEnv(keyboard)
    try:
        flight = HumanFlight(env, [blue], tmp_path / "flight.txt.acmi")
        frames = []
        env.after_substep = lambda: frames.append(flight.snapshot())
        writer = csv.writer(StringIO())
        publish(flight, writer)
        flight.step()
        publish(flight, writer)

        assert keyboard.calls == env.agent_interaction_steps
        assert blue.calls == 1
        assert not env.task.use_artillery
        assert frames[0]["pilot"][:3] == pytest.approx([1 / 24, -1 / 24, 1 / 24])
        assert frames[-1]["pilot"] == pytest.approx([0.5, -0.5, 0.5, 0.72])
        assert len(env.agents) == 2

        keyboard.keys = NEUTRAL_KEYS
        flight.step()
        publish(flight, writer)
        assert frames[env.agent_interaction_steps]["pilot"][0] == pytest.approx(0.5 - 4 / 60)
        assert frames[-1]["pilot"] == pytest.approx([0.0, 0.0, 0.0, 0.72])

        red, blue_track = load_tracks(flight.recording)
        assert (red.color, blue_track.color) == ("Red", "Blue")
        assert red.times.tolist() == blue_track.times.tolist() == [0.0, 0.2, 0.4]
        assert flight.snapshot()["time"] == 0.4
    finally:
        env.close()
