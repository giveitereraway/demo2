import json
from math import sqrt
import sys

import numpy as np
import pytest

from dogfight2 import acmi_replay_data
from dogfight2 import replay_acmi_dogfight as player
from dogfight2.replay_camera import DRAG_SENSITIVITY, MAX_ELEVATION, MIN_DISTANCE, ReplayOrbit
from dogfight2.replay_clock import ReplayClock


ACMI_HEADER = "FileType=text/acmi/tacview\nFileVersion=2.1\n0,ReferenceTime=2020-04-01T00:00:00Z\n"


def test_single_track_preserves_height_and_interpolates_across_north(tmp_path):
    path = tmp_path / "单机.txt.acmi"
    path.write_text(
        ACMI_HEADER + "#5\nA0100,T=120|60|5000|0|0|350,Name=F16,Color=Red\n"
        "#7\nA0100,T=120|60.01|5020|0|0|10,Name=F16,Color=Red\n",
        encoding="utf-8-sig",
    )

    track, = player.load_tracks(path)
    np.testing.assert_allclose(track.times, [0, 2])
    assert track.throttle_samples == []
    midpoint = track.pose_at(1.0)
    np.testing.assert_allclose(midpoint.matrix()[6:9], [0, 0, 1], atol=1e-12)
    assert midpoint.position[1] == 5010.0
    assert midpoint.velocity[1] == 10.0
    assert 550 < midpoint.position[2] < 560


def test_two_tracks_share_origin_and_skip_non_aircraft_records(tmp_path):
    path = tmp_path / "duel.acmi"
    path.write_text(
        ACMI_HEADER + "#0\nB0100,T=120|60|6000|0|0|180,Name=F16,Color=Blue\n"
        "A0100,T=120|59.95|6000|0|0|0,Name=F16,Color=Red\n"
        "B01001,T=120|60|6000|0|0|180,Name=AIM-9L,Color=Blue\n"
        "#1\n-B01001\nB01001F,T=120|60|6000|0|0|180,Type=Misc+Explosion\n",
        encoding="utf-8",
    )

    tracks = player.load_tracks(path)
    assert [track.object_id for track in tracks] == ["B0100", "A0100"]
    assert player.assign_planes(tracks, ["ally_1", "ally_2", "ennemy_1"]) == ["ennemy_1", "ally_2"]
    first, second = [track.pose_at(0).position for track in tracks]
    np.testing.assert_allclose(first[:2], second[:2], atol=1e-8)
    assert 5500 < first[2] - second[2] < 5600


def test_workbench_exports_missile_tracks_without_using_aircraft_slots(tmp_path, monkeypatch, capsys):
    path = tmp_path / "missiles.acmi"
    path.write_text(
        ACMI_HEADER + "#5\nA0100,T=120|60|6000|0|0|0,Color=Red\n"
        "B0100,T=120|60.01|6000|0|0|180,Color=Blue\n"
        "#6\nM1,T=120|60.01|6000|0|0|180,Name=AIM-9L,Color=Blue\n"
        "#7\nM1,T=120|60.005|6100|0|0|180\n"
        "M2,T=120|60|6000|0|0|0,Type=Weapon+Missile,Color=Red\n"
        "#8\n-M1\nM1F,T=120|60.005|6100|0|0|180,Type=Misc+Explosion,Radius=47.5\n"
        "M2,T=120|60.005|6050|0|0|0\n"
        "#9\nA0100,T=120|60|6000|0|0|0\n"
        "M1F,T=120|60.005|6200,Type=Misc+Explosion,Radius=99\n"
        "#0\nA0100,T=120|60|6000|0|0|0\n"
        "M1,T=120|60|6000|0|0|180,Name=AIM-9L,Color=Blue\n"
        "#1\n-M1\nM1F,T=120|60|6200,Type=Misc+Explosion\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["acmi_replay_data", str(path)])

    assert acmi_replay_data.main() == 0
    first, second = json.loads(capsys.readouterr().out)
    assert [track["id"] for track in first] == ["A0100", "B0100", "M1", "M2", "M1F"]
    assert [track["is_missile"] for track in first] == [False, False, True, True, False]
    blue, red, explosion = first[2:]
    assert blue["times"] == [1.0, 2.0]
    assert blue["removed_at"] == 3.0
    assert red["times"] == [2.0, 3.0]
    assert red["removed_at"] is None
    assert blue["positions"][0] == first[1]["positions"][0]
    assert red["positions"][0] == first[0]["positions"][0]
    assert explosion["is_explosion"] and explosion["times"] == [blue["removed_at"]]
    assert explosion["explosion_radius"] == 47.5
    np.testing.assert_allclose(explosion["positions"][0], blue["positions"][-1], atol=1e-8)
    assert second[1]["id"] == "M1" and second[1]["removed_at"] == 1.0
    assert second[2]["is_explosion"] and second[2]["times"] == [1.0]
    assert second[2]["explosion_radius"] is None
    assert second[2]["positions"][0][1] == 6200


def test_report_invalid_pose_with_line_number(tmp_path):
    path = tmp_path / "invalid.acmi"
    path.write_text(ACMI_HEADER + "#0\nA0100,T=120|60|NaN|0|0|0,Name=F16\n", encoding="utf-8")
    with pytest.raises(ValueError, match="第 5 行.*6 个有限数值"):
        player.load_tracks(path)


def test_workbench_separates_recordings_appended_by_legacy_exporter(tmp_path):
    path = tmp_path / "recordings.acmi"
    path.write_text(
        ACMI_HEADER + "#0\nA0100,T=120|60|5000|0|0|0\n"
        "#2\nA0100,T=120|60|5200|0|0|0\n"
        "#0\nA0100,T=120|60|6000|0|0|0\n"
        "#1\nA0100,T=120|60|6100|0|0|0\n",
        encoding="utf-8",
    )
    first, second = player.load_recordings(path)
    assert first[0].times.tolist() == [0.0, 2.0]
    assert second[0].times.tolist() == [0.0, 1.0]
    assert second[0].pose_at(0.5).position[1] == 6050.0
    with pytest.raises(ValueError, match="时间戳"):
        player.load_tracks(path)


def test_acmi_throttle_samples_follow_their_own_time_and_reset_between_recordings(tmp_path):
    path = tmp_path / "throttle.acmi"
    path.write_text(
        ACMI_HEADER + "#5\nA0100,T=120|60|5000|0|0|0,Throttle=0.4\n"
        "#6\nA0100,Throttle=0.9\n"
        "#7\nA0100,T=120|60|5200|0|0|0,Throttle=NaN\n"
        "#0\nA0100,T=120|60|6000|0|0|0\n",
        encoding="utf-8",
    )
    first, second = player.load_recordings(path)
    assert first[0].times.tolist() == [0.0, 2.0]
    assert first[0].throttle_samples == [(0.0, 0.4), (1.0, 0.9)]
    assert second[0].throttle_samples == []


def test_workbench_clock_seeks_while_paused_then_resumes_at_selected_speed():
    clock = ReplayClock(10.0)
    clock.toggle()
    clock.advance(2.0)
    clock.toggle()
    clock.seek(5.0)
    clock.advance(20.0)
    assert clock.position == 5.0
    clock.speed = 2.0
    clock.toggle()
    clock.advance(1.0)
    assert clock.position == 7.0
    clock.advance(3.0)
    assert (clock.position, clock.playing) == (10.0, False)
    clock.toggle()
    assert (clock.position, clock.playing) == (0.0, True)


def test_replay_orbit_keeps_world_angle_and_ignores_drag_started_on_controls():
    orbit = ReplayOrbit()
    initial = orbit.offset(0.25)
    assert orbit.offset(2.0) == initial

    orbit.update_mouse((100, 100), pressed=True, held=True, over_scene=False, wheel=2)
    orbit.update_mouse((300, 180), pressed=False, held=True, over_scene=True, wheel=0)
    assert orbit.offset(2.0) == initial

    orbit.update_mouse((300, 180), pressed=True, held=True, over_scene=True, wheel=0)
    assert orbit.offset(2.0) == initial
    orbit.update_mouse((500, 300), pressed=False, held=True, over_scene=True, wheel=1)
    moved = orbit.offset(2.0)
    assert moved != initial and moved[1] > initial[1]
    assert orbit.azimuth == pytest.approx(200 * DRAG_SENSITIVITY)
    assert sqrt(sum(value**2 for value in moved)) == pytest.approx(110 / 1.17)

    orbit.update_mouse((500, 300), pressed=False, held=False, over_scene=True, wheel=0)
    orbit.update_mouse((0, 0), pressed=False, held=True, over_scene=True, wheel=0)
    assert orbit.offset(2.0) == moved


def test_replay_orbit_clamps_zoom_and_stops_before_the_vertical_pole():
    orbit = ReplayOrbit()
    orbit.update_mouse((200, 0), pressed=True, held=True, over_scene=True, wheel=10)
    orbit.update_mouse((200, 800), pressed=False, held=True, over_scene=True, wheel=10)
    assert orbit.distance == MIN_DISTANCE
    assert orbit.elevation == MAX_ELEVATION


def test_replay_sends_both_poses_and_labels_before_updating_scene(tmp_path, monkeypatch):
    path = tmp_path / "duel.acmi"
    path.write_text(
        ACMI_HEADER + "#0\nA0100,T=120|60|6000|0|0|0,Color=Red\n"
        "B0100,T=120|60.01|6000|0|0|180,Color=Blue\n"
        "#0.10\nA0100,T=120|60|6020|0|0|0\nB0100,T=120|60.01|6100|0|0|180\n",
        encoding="utf-8",
    )
    now = 0.0
    sent = []

    def sleep(delay):
        nonlocal now
        now += delay

    class Client:
        def planes(self):
            return ["ally_2", "ennemy_1"]

        def plane_state(self, plane_id):
            pass

        def use_external_pose(self, plane_id):
            pass

        def send_pose(self, plane_id, pose):
            sent.append((plane_id, pose.position[1]))

        def confirm_pose(self, plane_id, pose):
            pass

        def command(self, name, **args):
            if name == "DISPLAY_VECTOR":
                sent.append((args["label"], args["position"][1], args["color"]))
            else:
                sent.append((name, args))

    monkeypatch.setattr(player.time, "perf_counter", lambda: now)
    monkeypatch.setattr(player.time, "sleep", sleep)
    player.replay(Client(), player.load_tracks(path), speed=3.0)

    assert now == pytest.approx(1 / 30)
    assert sent == [
        ("ally_2", 6000), ("ennemy_1", 6000),
        ("SET_CLIENT_UPDATE_MODE", {"flag": True}),
        ("[RED] A0100", 6000, player.LABEL_COLORS["red"]),
        ("[BLUE] B0100", 6000, player.LABEL_COLORS["blue"]), ("UPDATE_SCENE", {}),
        ("ally_2", 6010), ("ennemy_1", 6050),
        ("[RED] A0100", 6010, player.LABEL_COLORS["red"]),
        ("[BLUE] B0100", 6050, player.LABEL_COLORS["blue"]), ("UPDATE_SCENE", {}),
        ("SET_CLIENT_UPDATE_MODE", {"flag": False}),
        ("ally_2", 6020), ("ennemy_1", 6100),
    ]
