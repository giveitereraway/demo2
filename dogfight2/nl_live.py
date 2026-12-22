"""人机协同训练仿真平台的自然语言 JSBSim 实时工作进程。

由 DogFight 2（Python 3.8）通过 LiveFlightClient 以 stdin/stdout JSON Lines 协议调度；
同时在本地回环端口拉起 Python 3.10 Tkinter 中文伴随控制窗，实现原生中文指令输入、
异步规则–LLM 协同解析、任务队列与状态查询播报，以及无指令时的 RL 自主飞行。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import socket
import subprocess
import sys
from threading import Lock, Thread
import time
from typing import Any

import torch

from agent_system.flight_plan import RESUME, _local_command, check_targets, parse_command, validate_command
from agent_system.nl_sim_engine import NLJSBSimSession, NLSimConfig, OPPONENT_MODES
from dogfight2.flight_recording import REPO_ROOT, checkpoint_info, create_recording_dir


OUTPUT_ROOT = REPO_ROOT / "experiments" / "results" / "dogfight_nl_live"
TELEMETRY_FIELDS = (
    "time_sec", "mode", "source", "guardrail",
    "red_heading_deg", "red_altitude_m", "red_speed_mps", "red_roll_deg", "red_pitch_deg", "red_nz_g", "red_alive",
    "blue_heading_deg", "blue_altitude_m", "blue_speed_mps", "blue_alive",
    "distance_m", "ao_deg", "ta_deg", "hidden_norm", "queue_len",
)


def _send_stdout(message: dict[str, Any]) -> None:
    print(json.dumps(message, ensure_ascii=False, allow_nan=False), flush=True)


class ConsoleBridge:
    """本地回环 TCP JSON Lines 桥接器：对接伴随中文控制窗与后台异步解析线程。"""

    def __init__(self, session: NLJSBSimSession) -> None:
        self.session = session
        self.inbox: SimpleQueue[tuple[str, dict[str, Any]]] = SimpleQueue()
        self._lock = Lock()
        self._clients: list[socket.socket] = []
        self._serial = 0
        self._paused = False
        self._closed = False
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind(("127.0.0.1", 0))
        self.port: int = int(self._server.getsockname()[1])
        self._server.listen(4)
        self._server.settimeout(0.5)
        self._accept_thread = Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    def set_paused(self, flag: bool) -> None:
        with self._lock:
            self._paused = bool(flag)

    def toggle_paused(self) -> bool:
        with self._lock:
            self._paused = not self._paused
            return self._paused

    def _accept_loop(self) -> None:
        while not self._closed:
            try:
                conn, _ = self._server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.settimeout(None)
            with self._lock:
                self._clients.append(conn)
            Thread(target=self._client_loop, args=(conn,), daemon=True).start()
            # 新连接建立时立即推送当前状态与配置信息。
            self._send_one(conn, {
                "type": "hello",
                "policy_mode": self.session.autopilot.policy_mode,
                "opponent_mode": self.session.config.opponent_mode,
                "use_llm": self.session.llm_client is not None,
                "paused": self.paused,
                "state": self.session.snapshot(),
            })

    def _client_loop(self, conn: socket.socket) -> None:
        try:
            with conn.makefile("r", encoding="utf-8", errors="replace") as reader:
                for raw_line in reader:
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self._handle_console_message(msg)
        except OSError:
            pass
        finally:
            with self._lock:
                if conn in self._clients:
                    self._clients.remove(conn)
            try:
                conn.close()
            except OSError:
                pass

    def _handle_console_message(self, msg: dict[str, Any]) -> None:
        action = msg.get("action")
        if action == "toggle_pause":
            paused = self.toggle_paused()
            self.broadcast({"type": "pause_state", "paused": paused})
            return
        if action == "set_pause":
            self.set_paused(bool(msg.get("paused", False)))
            self.broadcast({"type": "pause_state", "paused": self.paused})
            return
        if action == "resume_autonomous":
            with self._lock:
                self._serial += 1
            self.inbox.put(("恢复自主", {"op": "replace", "steps": []}))
            self.broadcast({
                "type": "ack",
                "text": "恢复自主",
                "ok": True,
                "via": "local",
                "latency_ms": 0.0,
                "summary": "已请求交还 RL 自主决策",
            })
            return
        if action == "instruction":
            text = str(msg.get("text", "")).strip()
            if not text:
                return
            with self._lock:
                self._serial += 1
                serial = self._serial
            self.broadcast({"type": "parsing", "text": text})
            Thread(target=self._resolve_instruction, args=(text, serial), daemon=True).start()

    def _resolve_instruction(self, text: str, serial: int) -> None:
        t0 = time.perf_counter()
        via = "local"
        try:
            norm = "".join(text.split()).strip("。！!").upper()
            if norm not in RESUME:
                try:
                    validate_command(_local_command(norm))
                except ValueError:
                    if self.session.llm_client is not None:
                        via = "llm"
            cmd = self.session.parse_instruction(text)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                is_latest = serial == self._serial
            if is_latest:
                self.inbox.put((text, cmd))
                self.broadcast({
                    "type": "ack",
                    "text": text,
                    "ok": True,
                    "via": via,
                    "latency_ms": round(latency_ms, 1),
                    "parsed": cmd,
                })
        except (ValueError, RuntimeError, OSError) as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                is_latest = serial == self._serial
            if is_latest:
                self.broadcast({
                    "type": "ack",
                    "text": text,
                    "ok": False,
                    "via": via,
                    "latency_ms": round(latency_ms, 1),
                    "error": str(exc),
                })

    def drain_commands(self) -> list[tuple[str, dict[str, Any]]]:
        items = []
        while True:
            try:
                items.append(self.inbox.get_nowait())
            except Empty:
                break
        return items

    @staticmethod
    def _send_one(conn: socket.socket, payload: dict[str, Any]) -> bool:
        try:
            conn.sendall((json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
            return True
        except OSError:
            return False

    def broadcast(self, payload: dict[str, Any]) -> None:
        with self._lock:
            clients = list(self._clients)
        dead = []
        for conn in clients:
            if not self._send_one(conn, payload):
                dead.append(conn)
        if dead:
            with self._lock:
                for conn in dead:
                    if conn in self._clients:
                        self._clients.remove(conn)

    def close(self) -> None:
        self._closed = True
        self.broadcast({"type": "shutdown"})
        with self._lock:
            clients, self._clients = self._clients, []
        for conn in clients:
            try:
                conn.close()
            except OSError:
                pass
        try:
            self._server.close()
        except OSError:
            pass


def _launch_console_window(port: int) -> subprocess.Popen | None:
    try:
        return subprocess.Popen(
            [sys.executable, "-B", "-X", "utf8", "-m", "dogfight2.nl_console_tk", "--port", str(port)],
            cwd=REPO_ROOT,
            shell=False,
        )
    except OSError as exc:
        print(f"无法启动中文伴随控制窗：{exc}", file=sys.stderr, flush=True)
        return None


def _terminate_console(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=1.0)
    except (OSError, subprocess.TimeoutExpired):
        try:
            proc.kill()
            proc.wait(timeout=1.0)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _write_telemetry_row(writer: csv.writer, snap: dict[str, Any]) -> None:
    own_p, opp_p = snap["aircraft"]
    writer.writerow([
        f"{snap['time']:.2f}",
        snap["mode"],
        snap["source"],
        int(snap["guardrail_triggered"]),
        f"{own_p['heading']:.2f}", f"{own_p['altitude']:.2f}", f"{own_p['speed']:.2f}",
        f"{own_p['roll_deg']:.2f}", f"{own_p['pitch_deg']:.2f}", f"{own_p['nz_g']:.3f}", int(own_p["alive"]),
        f"{opp_p['heading']:.2f}", f"{opp_p['altitude']:.2f}", f"{opp_p['speed']:.2f}", int(opp_p["alive"]),
        f"{snap['distance']:.2f}", f"{snap['ao_deg']:.2f}", f"{snap['ta_deg']:.2f}",
        f"{snap['hidden_norm']:.4f}", len(snap["queue"]),
    ])


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(1)
    cfg = NLSimConfig(
        actor_path=args.actor_path,
        lowlevel_actor_path=args.lowlevel_actor_path,
        opponent_mode=args.opponent_mode,
        opponent_model_path=args.opponent_model,
        baseline_type=args.baseline_type,
        duration_sec=float(args.duration_sec),
        use_llm=bool(args.llm),
        warm_hidden_state=True,
        enable_guardrail=True,
    )

    session = NLJSBSimSession(cfg)
    bridge = ConsoleBridge(session)
    console_proc = None if args.no_console else _launch_console_window(bridge.port)
    output = create_recording_dir(args.output_root)
    acmi_path = output / "flight.txt.acmi"
    csv_path = output / "telemetry.csv"
    jsonl_path = output / "steps.jsonl"
    reason = "interrupted"
    last_frame = session.snapshot(recording=str(acmi_path))
    last_frame["paused"] = bridge.paused
    last_frame["console_port"] = bridge.port

    try:
        with acmi_path.open("x", encoding="utf-8") as acmi, \
                csv_path.open("x", encoding="utf-8", newline="") as csv_f, \
                jsonl_path.open("x", encoding="utf-8") as log_f:
            acmi.write("FileType=text/acmi/tacview\nFileVersion=2.1\n0,ReferenceTime=2020-04-01T00:00:00Z\n")
            acmi.write(session.acmi_frame_text(include_throttle=True))
            writer = csv.writer(csv_f)
            writer.writerow(TELEMETRY_FIELDS)
            _write_telemetry_row(writer, last_frame)
            _send_stdout(last_frame)
            bridge.broadcast({"type": "state", "paused": bridge.paused, "state": last_frame})

            for raw_req in sys.stdin:
                req: dict[str, Any] = {}
                stripped = raw_req.strip()
                if stripped:
                    try:
                        req = json.loads(stripped)
                    except json.JSONDecodeError:
                        req = {}

                if "paused" in req:
                    bridge.set_paused(bool(req["paused"]))
                    bridge.broadcast({"type": "pause_state", "paused": bridge.paused})
                if req.get("resume_auto"):
                    bridge.inbox.put(("恢复自主", {"op": "replace", "steps": []}))
                if "instruction" in req and isinstance(req["instruction"], str):
                    text = req["instruction"].strip()
                    if text:
                        try:
                            cmd = session.parse_instruction(text)
                            bridge.inbox.put((text, cmd))
                        except ValueError as exc:
                            last_frame = session.snapshot(notice=str(exc), recording=str(acmi_path))
                            last_frame["paused"] = bridge.paused
                            _send_stdout(last_frame)
                            bridge.broadcast({"type": "ack", "text": text, "ok": False, "error": str(exc)})
                            continue

                # 暂停时保持响应主进程心跳但不推进物理仿真，避免 LiveFlightClient 超时。
                if bridge.paused:
                    last_frame = session.snapshot(recording=str(acmi_path))
                    last_frame["paused"] = True
                    _send_stdout(last_frame)
                    bridge.broadcast({"type": "state", "paused": True, "state": last_frame})
                    continue

                applied_cmds = []
                for text, cmd in bridge.drain_commands():
                    session.submit_command(cmd)
                    applied_cmds.append({"instruction": text, "cmd": cmd})

                last_frame = session.step(recording=str(acmi_path))
                last_frame["paused"] = False
                acmi.write(session.acmi_frame_text(include_throttle=True))
                _write_telemetry_row(writer, last_frame)
                log_f.write(json.dumps({
                    "time": last_frame["time"],
                    "mode": last_frame["mode"],
                    "source": last_frame["source"],
                    "event": last_frame["event"],
                    "queue": last_frame["queue"],
                    "guardrail_triggered": last_frame["guardrail_triggered"],
                    "corrections": last_frame["corrections"],
                    "commands": applied_cmds,
                }, ensure_ascii=False) + "\n")
                if session.tick % 60 == 0:
                    acmi.flush()
                    csv_f.flush()
                    log_f.flush()

                bridge.broadcast({"type": "state", "paused": False, "state": last_frame})
                if session.done:
                    break
                _send_stdout(last_frame)

        reason = session.end_reason or "stopped"
    finally:
        summary = {
            "scenario": session.scenario,
            "policy_mode": session.autopilot.policy_mode,
            "opponent_mode": cfg.opponent_mode,
            "use_llm": session.llm_client is not None,
            "actor_model": checkpoint_info(session.actor_path),
            "lowlevel_model": checkpoint_info(session.lowlevel_path) if session.lowlevel_path else None,
            "opponent_model": checkpoint_info(cfg.opponent_model_path) if cfg.opponent_model_path else None,
            "simulation_sec": session.sim_time,
            "end_reason": reason,
            "recording": acmi_path.name,
        }
        (output / "session.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        bridge.close()
        _terminate_console(console_proc)
        session.close()

    # 轨迹与会话元数据落盘完成后，向 3D 窗口发送终帧以显示“Replay this flight”。
    last_frame["end_reason"] = reason
    last_frame["paused"] = False
    _send_stdout(last_frame)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor_path", type=Path, help="本机自主 RL 模型权重")
    parser.add_argument("--lowlevel-actor-path", type=Path, help="配套第三章低层飞控权重")
    parser.add_argument("--opponent-mode", choices=OPPONENT_MODES, default="pid_gentle")
    parser.add_argument("--opponent-model", type=Path, help="对手模式为 rl 时的蓝机模型权重")
    parser.add_argument("--baseline-type", choices=("pursue", "maneuver", "straight"), default="pursue")
    parser.add_argument("--duration-sec", type=int, default=240)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--llm", action="store_true", help="启用规则–LLM 协同解析")
    mode.add_argument("--local", dest="llm", action="store_false", help="仅使用本地规则解析")
    parser.add_argument("--no-console", action="store_true", help="不弹出 Tkinter 控制窗（测试/无头模式）")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.set_defaults(llm=True)
    args = parser.parse_args(argv)
    args.output_root = args.output_root.resolve()
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run(args)
    except BrokenPipeError:
        return 1
    except Exception as error:
        print(f"自然语言实时仿真失败：{error}", file=sys.stderr, flush=True)
        _send_stdout({"type": "error", "message": str(error)})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
