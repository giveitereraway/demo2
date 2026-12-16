"""第五章无武器飞行指令和双机仿真回归。所有权重均在临时目录生成。"""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gymnasium import spaces

from agent_system.commands import VisualizeConfig, build_visualize_command
from agent_system.flight_control import FlightTasks
from agent_system.flight_plan import parse_plan
from agent_system.routing import keyword_route
from algorithms.ppo.ppo_policy import PPOPolicy
from config import get_config
from dogfight2.follow_simulation import model_scenario
from dogfight2.replay_acmi_dogfight import load_tracks
from dogfight2.run_follow_dogfight import run_live
from envs.JSBSim.tasks import keep_targets as keep
from envs.JSBSim.tasks.singlecombat_task import LOWLEVEL_ACT_SPACE
from envs.JSBSim.utils.utils import parse_config
from scripts import run_agent_app as app


def test_plan():
    assert parse_plan("先爬升到6000米，同时右转30度，然后跟随 A 飞行10秒，最后超过目标A") == [
        dict(altitude_m=6000, turn_deg=30), dict(follow="A", seconds=10), dict(overtake="A")]
    assert parse_plan("下降50米，再减速10米每秒") == [dict(climb_m=-50), dict(accelerate_mps=-10)]
    assert parse_plan("恢复自主") == []
    assert keyword_route("回放1v1轨迹").route == "visualize"
    assert keyword_route("人机交互1v1").route == "human_loop"
    model = SimpleNamespace(chat=lambda *a, **k: '[{"follow":"A","seconds":10},{"overtake":"A"}]')
    assert parse_plan("先跟着 A 飞十秒再超过它", model) == parse_plan("跟随A10秒再超过A")
    for text in ("先左转20度然后随便飞", "跟随B10秒", "爬升200度", "左转30度同时右转20度"):
        with pytest.raises(ValueError):
            parse_plan(text)
    for reply in ("[]", '[{"follow":"B","seconds":10}]', '[{"turn_deg":NaN}]', '[{"turn_deg":true}]',
                  '[{"turn_deg":20},{"unknown":1}]'):
        with pytest.raises(ValueError):
            parse_plan("无效", SimpleNamespace(chat=lambda *a, **k: reply))


class Aircraft:
    now = 0
    is_alive = True

    def __init__(self, north=0, east=0):
        self.values = [6000., 350., 240.]
        self.position = np.array([north, east])

    def get_property_values(self, keys):
        return self.values

    def get_sim_time(self):
        return self.now

    def get_position(self):
        return self.position

    def get_velocity(self):
        return np.array([240., 0.])


def test_fixed_target_replacement_and_handover():
    own, tasks = Aircraft(), FlightTasks()
    target = keep.TargetState(None, own)
    tasks.update(own, None, target, parse_plan("爬升300米再左转20度"))
    own.now, own.values[0] = 3, 6100.
    tasks.update(own, None, target)
    np.testing.assert_equal(target.target, [6300, 350, 240])
    np.testing.assert_equal(target.written, [0, 0, 0])
    tasks.update(own, None, target, parse_plan("右转20度"))
    np.testing.assert_equal(target.target, [6100, 10, 240])
    own.now, own.values[1] = 4, 359.
    tasks.update(own, None, target, [])
    np.testing.assert_equal(target.target, own.values)
    np.testing.assert_equal(target.written, [4, 4, 4])
    tasks.update(own, None, target, parse_plan("加速30米每秒再下降20米"))
    own.now += 91
    assert "超时" in tasks.update(own, None, target)
    assert not tasks.steps


def test_consecutive_follow_overtake_and_failure():
    own, leader, tasks = Aircraft(-1000, 10), Aircraft(), FlightTasks()
    target = keep.TargetState(None, own)
    chain = parse_plan("跟随A 10秒再超过A")
    tasks.update(own, leader, target, chain)
    for now, east in [(8, 300), (9, 10), (18, 10)]:
        own.now, own.position[1] = now, east
        tasks.update(own, leader, target)
    assert len(tasks.steps) == 2
    own.now = 19
    tasks.update(own, leader, target)
    assert len(tasks.steps) == 1 and target.target[2] > 240
    own.position[:] = (350, 450)
    own.now = 30
    tasks.update(own, leader, target)
    assert tasks.steps
    own.now = 33
    assert "完成" in tasks.update(own, leader, target)
    assert "同向" in tasks.update(own, leader, target, parse_plan("超过A"))
    assert "找不到" in tasks.update(own, None, target, chain)
    assert not tasks.steps


@pytest.fixture
def models(tmp_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        def make(name, width, space, interface=None):
            folder = tmp_path / name
            folder.mkdir()
            args = get_config().parse_args("--hidden-size 16 --act-hidden-size 16 --recurrent-hidden-size 16 --memory-encoder igru".split())
            args.keep_interface = interface
            policy = PPOPolicy(args, spaces.Box(-10., 10., (width,)), space)
            policy.save_model_config(folder)
            path = folder / "actor_latest.pt"
            torch.save(policy.actor.state_dict(), path)
            return path, policy.actor

        low, pilot = make("low", 12, LOWLEVEL_ACT_SPACE)
        interface = keep.metadata(parse_config(keep.SCENARIO), pilot)
        high, _ = make("high", 21, spaces.MultiDiscrete([8, 10, 6]), interface)
        yield high, low
    finally:
        torch.set_num_threads(threads)


def test_astra_with_keep(models, tmp_path):
    high, low = models
    assert model_scenario(high) == keep.SCENARIO
    spec = build_visualize_command(VisualizeConfig(
        scenario_name=keep.SCENARIO, model_dir=str(high.parent),
        lowlevel_actor_path=str(low), instruction="跟随 A 10秒"))
    assert isinstance(spec.command, list) and not spec.validation_errors
    assert spec.command[-1] == "跟随 A 10秒"
    args = spec.command[2:] + ["--offline", "--duration-sec", "1"]
    sim = app.Astra(app.parse_args(args))
    try:
        pilot = sim.controller
        pilot.plan = parse_plan("爬升300米")
        sim.step()
        assert pilot.record["source"] == "manual"
        assert pilot.policy._step_count == 1 and np.linalg.norm(pilot.policy.rnn_states) > 0
        assert pilot.record["target"][0] == pytest.approx(pilot.record["state"][0] + 300)
        pilot.plan = []
        sim.step()
        assert pilot.record["source"] == "keep" and pilot.policy._step_count == 2
        assert pilot.record["actor"] == [7, 9, 5]
        np.testing.assert_allclose(pilot.record["target"], pilot.record["state"])
    finally:
        sim.close()
    output = tmp_path / "offline"
    assert app.main(args + ["--output-dir", str(output)]) == 0
    assert len(load_tracks(output / "flight.txt.acmi")) == 2
    assert len((output / "steps.jsonl").read_text(encoding="utf-8").splitlines()) == 5
    config = high.with_name("model_config.json")
    data = json.loads(config.read_text(encoding="utf-8"))
    data["keep_interface"]["lowlevel_sha256"] = "wrong"
    config.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="指纹"):
        app.Astra(app.parse_args(args))


def test_live_stream(models, tmp_path, monkeypatch):
    high, low = models
    args = app.parse_args(["--actor-path", str(high), "--lowlevel-actor-path", str(low),
                           "--duration-sec", "1", "--route", "gentle"])
    # 只模拟游戏端，保留真实的 JSBSim、指令线程、显示计时和双机位姿发送。
    slots = [args.leader_plane_id, args.follower_plane_id]
    sent, modes = [], []
    client = SimpleNamespace(
        planes=lambda: slots, use_external_pose=lambda slot: None, confirm_pose=lambda *a: None,
        send_pose=lambda slot, pose: sent.append(slot),
        command=lambda name, **kw: modes.append(kw["flag"]) if name == "SET_CLIENT_UPDATE_MODE" else None,
    )
    commands = iter(["跟随A10秒"])

    def read():
        try:
            return next(commands)
        except StopIteration:
            raise EOFError

    monkeypatch.setattr("builtins.input", read)
    sim = app.Astra(args)
    try:
        run_live(sim, tmp_path, args, client, app.produce)
        assert sim.controller.record["source"] == "manual"
    finally:
        sim.close()
    assert modes == [True, False] and len(sent) >= 4
    assert sent == slots * (len(sent) // 2)
    assert (tmp_path / "display_timing.json").is_file()
