import csv
from io import StringIO
import json
import math

import numpy as np
import pytest
import torch

from dogfight2.heading_live import HeadingFlight, heading, record_flight
from dogfight2.live_flight_client import LiveFlightClient
from dogfight2.replay_acmi_dogfight import load_tracks
from dogfight2.run_heading_dogfight import DogfightClient, Pose, dogfight_quaternion


@pytest.mark.parametrize(("rpy_deg", "axis", "expected"), [
    ((0, 0, 0), 2, (0, 0, 1)),
    ((0, 0, 90), 2, (1, 0, 0)),
    ((0, 30, 0), 2, (0, 0.5, math.sqrt(0.75))),
    ((30, 0, 0), 0, (math.sqrt(0.75), -0.5, 0)),
])
def test_dogfight_matrix_uses_local_axes_as_columns(rpy_deg, axis, expected):
    pose = Pose(np.array([1, 2, 3]), dogfight_quaternion(np.deg2rad(rpy_deg)), np.zeros(3))
    packet = pose.matrix()
    np.testing.assert_allclose(packet[axis * 3:axis * 3 + 3], expected, atol=1e-12)
    assert packet[9:] == [1, 2, 3]


def test_dogfight_pose_interpolation_crosses_north_without_a_full_turn():
    first = Pose(np.zeros(3), dogfight_quaternion(np.deg2rad([0, 0, 350])), np.zeros(3))
    second = Pose(np.array([2, 4, 6]), dogfight_quaternion(np.deg2rad([0, 0, 10])), np.ones(3))
    midpoint = first.interpolate(second, 0.5)
    np.testing.assert_allclose(midpoint.matrix()[6:9], [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(midpoint.position, [1, 2, 3])
    np.testing.assert_allclose(midpoint.velocity, [0.5, 0.5, 0.5])


class FragmentedSocket:
    def __init__(self, reply):
        self.reply = reply
        self.request = b""

    def sendall(self, data):
        self.request += data

    def recv(self, size):
        # 模拟 TCP 将长度头和消息体拆成多个片段。
        length = min(size, 2)
        fragment, self.reply = self.reply[:length], self.reply[length:]
        return fragment


def test_dogfight_client_reads_fragmented_json_reply():
    reply = b'["ally_2"]'
    connection = FragmentedSocket(len(reply).to_bytes(4, "big") + reply)
    assert DogfightClient(connection).planes() == ["ally_2"]
    header, request = connection.request[:4], connection.request[4:]
    assert int.from_bytes(header, "big") == len(request)
    assert json.loads(request) == {"command": "GET_PLANESLIST", "args": {}}


def test_dogfight_disconnect_mid_reply_reports_connection_error():
    connection = FragmentedSocket((12).to_bytes(4, "big") + b'["')
    with pytest.raises(ConnectionError, match="断开连接"):
        DogfightClient(connection).planes()


def test_dogfight_disconnect_sends_server_close_marker():
    connection = FragmentedSocket(b"")
    DogfightClient(connection).disconnect()
    assert int.from_bytes(connection.request[:4], "big") == len(connection.request[4:])
    assert json.loads(connection.request[4:]) == ""


def test_dogfight_timeout_identifies_command():
    class UnresponsiveSocket(FragmentedSocket):
        def recv(self, size):
            raise TimeoutError("timed out")

    with pytest.raises(TimeoutError, match="GET_PLANESLIST"):
        DogfightClient(UnresponsiveSocket(b"")).planes()


def test_heading_demo_manual_targets_feed_next_decision_and_pause_preset():
    class RecordingActor:
        state_shape = (1, 1)

        def __call__(self, obs, state, masks, *, deterministic):
            self.obs = obs.copy()
            return torch.tensor([[20, 20, 20, 15]]), None, state + 1

    env = heading.SingleControlEnv(heading.SCENARIO_NAME)
    try:
        actor = RecordingActor()
        flight = HeadingFlight(env, actor, seed=1)
        preset = flight.step({})
        yaw, altitude, speed = preset["current"]
        targets = [yaw + 10.0, altitude + 25.0, speed + 2.0]
        manual = flight.step({"targets": targets})
        np.testing.assert_allclose(actor.obs[0, :3], [0.025, math.radians(10), 2.0 / 340.0])
        assert manual["stage"] == "manual"
        assert manual["target"] == pytest.approx(targets)
        assert flight.preset_steps == 1

        invalid = flight.step({"targets": [45, 0, 100]})
        assert invalid["notice"] and invalid["target"] == pytest.approx(targets)
        resumed = flight.step({"resume_preset": True})
        assert resumed["stage"] == "level_hold"
        assert resumed["target"] == pytest.approx(preset["target"])
        assert flight.preset_steps == 2
        assert flight.policy_state.item() == 4
    finally:
        env.close()


@pytest.mark.parametrize("end_reason", ["stopped", "preset_complete"])
def test_heading_live_recording_can_replay_after_stop_or_completion(tmp_path, monkeypatch, end_reason):
    class NeutralActor:
        state_shape = (1, 1)

        def __call__(self, obs, state, masks, *, deterministic):
            return torch.tensor([[20, 20, 20, 15]]), None, state

    env = heading.SingleControlEnv(heading.SCENARIO_NAME)
    frames = []
    monkeypatch.setattr("dogfight2.heading_live.write_message", frames.append)
    model = tmp_path / "actor.pt"
    model.write_bytes(b"test model")
    flight = HeadingFlight(env, NeutralActor(), seed=1)
    if end_reason == "preset_complete":
        flight.preset_horizon = 1

    def commands():
        assert frames[0]["time"] == 0.0
        assert (tmp_path / "flight.txt.acmi").is_file()
        yield "{}"

    try:
        record_flight(flight, tmp_path, model, commands())
    finally:
        env.close()

    summary = json.loads((tmp_path / "session.json").read_text(encoding="utf-8"))
    with (tmp_path / "telemetry.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    track, = load_tracks(tmp_path / summary["recording"])
    assert track.times.tolist() == [float(row["time_sec"]) for row in rows] == [0.0, env.time_interval]
    assert [sample[0] for sample in track.throttle_samples] == track.times.tolist()
    assert [sample[1] for sample in track.throttle_samples] == pytest.approx(
        [frames[0]["throttle"], frames[-1]["throttle"]], abs=1e-6,
    )
    assert summary["simulation_sec"] == env.time_interval
    assert summary["end_reason"] == frames[-1]["end_reason"] == end_reason
    assert frames[-1]["recording"] == str(tmp_path / summary["recording"])


@pytest.mark.parametrize("returncode", [0, 1])
def test_live_client_preserves_recording_when_worker_exits_after_finish(returncode):
    class Worker:
        def __init__(self):
            self.stdin = StringIO()
            self.returncode = None

        def wait(self, timeout):
            self.returncode = returncode
            return self.returncode

    client = LiveFlightClient(None, "worker")
    process = client.process = Worker()
    client.finish(1.0)
    assert process.stdin.closed
    assert not client.send({})

    frame = {"type": "frame", "time": 2.0, "interval": 0.2, "notice": None,
             "end_reason": None, "recording": "flight.txt.acmi"}
    client.messages.put(frame)
    client.messages.put(None)
    client.poll(1.1)

    assert not client.active
    assert client.frame == frame
    assert bool(client.notice) == bool(returncode)
