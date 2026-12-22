"""自然语言人机协同仿真伴随中文控制窗（Python 3.10 标准库 Tkinter）。

配合 DogFight 2 3D 视景窗口并行使用，提供 Windows 原生中文输入：
- 支持原生 Windows 中文输入法输入指令与历史翻阅；
- 实时显示当前模式（RL 自主 / 等待条件 / 人工接管 / 护栏告警 / 暂停）、双机遥测与任务队列；
- 展示规则–LLM 协同解析回执、耗时、状态查询播报与安全拦截提示；
- 提供一键“暂停/继续”与“恢复 RL 自主”按钮。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from queue import Empty, SimpleQueue
import socket
import sys
from threading import Thread
import tkinter as tk
from tkinter import scrolledtext

from dogfight2.workbench_labels import NL_OPPONENTS, NL_POLICIES


QUICK_COMMANDS = (
    ("汇报状态", "汇报当前状态"),
    ("爬升300m保持10s", "爬升300米保持10秒"),
    ("稍微左转加速", "稍微左转，同时稍微加速"),
    ("跟随A 10s", "跟随A飞行10秒"),
    ("左侧超越A", "从左侧超过A"),
    ("远离A至3km", "远离A到3公里"),
    ("跳过当前步", "跳过当前步骤"),
)

MODE_STYLES = {
    "autonomous": ("RL 自主决策", "#1F7A4C", "#E9F9F0"),
    "waiting": ("等待条件触发", "#B36B00", "#FFF6E5"),
    "manual": ("自然语言接管", "#1A5F9C", "#EAF4FF"),
    "guardrail": ("航电护栏介入", "#B42318", "#FEECEB"),
    "paused": ("仿真已暂停", "#4A5568", "#EDF2F7"),
}


class NLConsoleApp:
    def __init__(self, root: tk.Tk, host: str, port: int) -> None:
        self.root = root
        self.host = host
        self.port = port
        self.sock: socket.socket | None = None
        self.incoming: SimpleQueue[dict] = SimpleQueue()
        self.history: list[str] = []
        self.history_idx = 0
        self.paused = False
        self.last_event = ""

        self._build_ui()
        self._connect_async()
        self.root.after(50, self._poll_messages)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        self.root.title("自然语言飞行指令控制台 — 人机协同训练仿真平台")
        self.root.geometry("680x620")
        self.root.minsize(560, 480)
        self.root.configure(bg="#0E1A2B")
        self.root.columnconfigure(0, weight=1)
        # 调整窗口高度时只伸缩日志行，为快捷按钮和输入栏留出空间。
        self.root.rowconfigure(2, weight=1)

        font_title = ("Microsoft YaHei UI", 11, "bold")
        font_body = ("Microsoft YaHei UI", 9)
        font_mono = ("Consolas", 9)

        # 1. 顶栏状态与控制按钮
        top = tk.Frame(self.root, bg="#14263D", padx=10, pady=8)
        top.grid(row=0, column=0, sticky="ew")

        self.mode_badge = tk.Label(
            top, text="连接仿真中...", font=font_title, bg="#4A5568", fg="#FFFFFF", padx=10, pady=4
        )
        self.mode_badge.pack(side=tk.LEFT)

        self.meta_var = tk.StringVar(value="时间 0.0 s  |  等待仿真帧")
        tk.Label(top, textvariable=self.meta_var, font=font_body, bg="#14263D", fg="#CFE3F5", padx=10).pack(
            side=tk.LEFT
        )

        tk.Button(
            top, text="恢复 RL 自主", font=font_body, bg="#2B8A3E", fg="#FFFFFF",
            activebackground="#237032", activeforeground="#FFFFFF", relief=tk.FLAT, padx=10, pady=4,
            command=self._send_resume,
        ).pack(side=tk.RIGHT, padx=(6, 0))

        self.pause_btn = tk.Button(
            top, text="暂停仿真", font=font_body, bg="#364FC7", fg="#FFFFFF",
            activebackground="#2B40A0", activeforeground="#FFFFFF", relief=tk.FLAT, padx=10, pady=4,
            command=self._send_toggle_pause,
        )
        self.pause_btn.pack(side=tk.RIGHT)

        # 2. 实时遥测与任务队列双栏
        mid = tk.Frame(self.root, bg="#0E1A2B", padx=10, pady=8)
        mid.grid(row=1, column=0, sticky="ew")

        left_box = tk.LabelFrame(mid, text="双机实时态势", font=font_body, bg="#132338", fg="#8ECAE6", padx=8, pady=6)
        left_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))
        self.telem_var = tk.StringVar(value="本机（红）：等待数据...\n目标 A（蓝）：等待数据...\n相对态势：—")
        tk.Label(
            left_box, textvariable=self.telem_var, justify=tk.LEFT, anchor="w",
            font=font_body, bg="#132338", fg="#E6F1FA",
        ).pack(fill=tk.BOTH, expand=True)

        right_box = tk.LabelFrame(mid, text="当前任务队列", font=font_body, bg="#132338", fg="#8ECAE6", padx=8, pady=6)
        right_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.queue_list = tk.Listbox(
            right_box, height=5, font=font_body, bg="#0B1624", fg="#E6F1FA",
            selectbackground="#1F4E79", relief=tk.FLAT, highlightthickness=0,
        )
        self.queue_list.pack(fill=tk.BOTH, expand=True)

        # 3. 交互与事件日志区
        log_box = tk.LabelFrame(
            self.root, text="指令解析回执与仿真播报", font=font_body, bg="#132338", fg="#8ECAE6", padx=8, pady=6
        )
        log_box.grid(row=2, column=0, sticky="nsew", padx=10, pady=(0, 8))
        self.log = scrolledtext.ScrolledText(
            log_box, state=tk.DISABLED, wrap=tk.WORD, font=font_body,
            bg="#0A1421", fg="#E6F1FA", insertbackground="#FFFFFF", relief=tk.FLAT,
        )
        self.log.pack(fill=tk.BOTH, expand=True)
        self.log.tag_configure("user", foreground="#63B3ED", font=("Microsoft YaHei UI", 9, "bold"))
        self.log.tag_configure("ok", foreground="#68D391")
        self.log.tag_configure("err", foreground="#FC8181")
        self.log.tag_configure("event", foreground="#F6E05E")
        self.log.tag_configure("guard", foreground="#F56565", font=("Microsoft YaHei UI", 9, "bold"))
        self.log.tag_configure("sys", foreground="#A0AEC0", font=font_mono)

        # 4. 快捷指令按钮栏
        quick_frame = tk.Frame(self.root, bg="#0E1A2B", padx=10, pady=2)
        quick_frame.grid(row=3, column=0, sticky="ew")
        tk.Label(quick_frame, text="快捷：", font=font_body, bg="#0E1A2B", fg="#94A3B8").pack(side=tk.LEFT)
        for label, cmd_text in QUICK_COMMANDS:
            tk.Button(
                quick_frame, text=label, font=("Microsoft YaHei UI", 8),
                bg="#1C334E", fg="#DCEEFF", activebackground="#27476B", activeforeground="#FFFFFF",
                relief=tk.FLAT, padx=6, pady=2,
                command=lambda t=cmd_text: self._submit_text(t),
            ).pack(side=tk.LEFT, padx=2)

        # 5. 中文指令输入栏
        bottom = tk.Frame(self.root, bg="#14263D", padx=10, pady=10)
        bottom.grid(row=4, column=0, sticky="ew")
        tk.Button(
            bottom, text="发送指令", font=font_title, bg="#1971C2", fg="#FFFFFF",
            activebackground="#1864AB", activeforeground="#FFFFFF", relief=tk.FLAT, padx=14, pady=4,
            command=self._on_enter,
        ).pack(side=tk.RIGHT)

        self.entry = tk.Entry(
            bottom, font=("Microsoft YaHei UI", 10), bg="#0A1421", fg="#FFFFFF",
            insertbackground="#FFFFFF", relief=tk.FLAT,
        )
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6, padx=(0, 8))
        self.entry.bind("<Return>", self._on_enter)
        self.entry.bind("<Up>", self._history_prev)
        self.entry.bind("<Down>", self._history_next)
        self.entry.focus_set()

        self._append_log("系统就绪：无指令时由 RL 模型自主决策，输入中文自然语言即可实时干预。", "sys")

    def _connect_async(self) -> None:
        Thread(target=self._reader_loop, daemon=True).start()

    def _reader_loop(self) -> None:
        try:
            sock = socket.create_connection((self.host, self.port), timeout=5.0)
            sock.settimeout(None)
            self.sock = sock
            with sock.makefile("r", encoding="utf-8", errors="replace") as reader:
                for line in reader:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        self.incoming.put(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except OSError as exc:
            self.incoming.put({"type": "disconnected", "reason": str(exc)})
        else:
            self.incoming.put({"type": "disconnected", "reason": "仿真已结束"})

    def _send_json(self, payload: dict) -> None:
        if self.sock is None:
            self._append_log("尚未连接到仿真进程，无法发送指令。", "err")
            return
        try:
            self.sock.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        except OSError as exc:
            self._append_log(f"发送失败：{exc}", "err")

    def _on_enter(self, _event=None) -> None:
        text = self.entry.get().strip()
        if not text:
            return
        self.entry.delete(0, tk.END)
        self._submit_text(text)

    def _submit_text(self, text: str) -> None:
        if not self.history or self.history[-1] != text:
            self.history.append(text)
        self.history_idx = len(self.history)
        self._append_log(f"我 > {text}", "user")
        self._send_json({"action": "instruction", "text": text})

    def _history_prev(self, _event=None):
        if self.history and self.history_idx > 0:
            self.history_idx -= 1
            self.entry.delete(0, tk.END)
            self.entry.insert(0, self.history[self.history_idx])
        return "break"

    def _history_next(self, _event=None):
        if self.history and self.history_idx < len(self.history) - 1:
            self.history_idx += 1
            self.entry.delete(0, tk.END)
            self.entry.insert(0, self.history[self.history_idx])
        else:
            self.history_idx = len(self.history)
            self.entry.delete(0, tk.END)
        return "break"

    def _send_resume(self) -> None:
        self._append_log("我 > 恢复自主", "user")
        self._send_json({"action": "resume_autonomous"})

    def _send_toggle_pause(self) -> None:
        self._send_json({"action": "toggle_pause"})

    def _append_log(self, text: str, tag: str = "sys") -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log.configure(state=tk.NORMAL)
        self.log.insert(tk.END, f"[{stamp}] {text}\n", tag)
        self.log.see(tk.END)
        self.log.configure(state=tk.DISABLED)

    def _update_mode_badge(self, mode_key: str) -> None:
        label, bg, fg = MODE_STYLES.get(mode_key, MODE_STYLES["autonomous"])
        self.mode_badge.configure(text=label, bg=bg, fg=fg)

    def _apply_state(self, state: dict, paused: bool) -> None:
        self.paused = paused
        self.pause_btn.configure(text="继续仿真" if paused else "暂停仿真")
        if paused:
            self._update_mode_badge("paused")
        elif state.get("guardrail_triggered"):
            self._update_mode_badge("guardrail")
        else:
            self._update_mode_badge(state.get("mode", "autonomous"))

        own_p, opp_p = state["aircraft"]
        policy = NL_POLICIES.get(state.get("policy_mode"), "未识别")
        opponent = NL_OPPONENTS.get(state.get("opponent_mode"), "未识别")
        self.meta_var.set(
            f"时间 {state['time']:.1f} s  |  距离 {state['distance'] / 1000:.2f} km  |  "
            f"策略 {policy}  |  对手 {opponent}"
        )
        tgt = state.get("target", [own_p["altitude"], own_p["heading"], own_p["speed"]])
        self.telem_var.set(
            f"本机（红）：高度 {own_p['altitude']:.0f} m (目标 {tgt[0]:.0f})  "
            f"航向 {own_p['heading']:.1f}°  速度 {own_p['speed']:.1f} m/s  过载 {own_p['nz_g']:+.2f}g\n"
            f"目标 A（蓝）：高度 {opp_p['altitude']:.0f} m ({opp_p['altitude'] - own_p['altitude']:+.0f})  "
            f"航向 {opp_p['heading']:.1f}°  速度 {opp_p['speed']:.1f} m/s\n"
            f"相对态势：距离 {state['distance']:.0f} m  |  AO {state.get('ao_deg', 0.0):.1f}°  |  TA {state.get('ta_deg', 0.0):.1f}°"
        )

        self.queue_list.delete(0, tk.END)
        queue = state.get("queue") or []
        if not queue:
            self.queue_list.insert(tk.END, "（队列空闲 — RL 模型自主决策中）")
        else:
            for idx, item in enumerate(queue):
                prefix = "▶ " if idx == 0 else f"  {idx + 1}. "
                self.queue_list.insert(tk.END, f"{prefix}{item}")

        event = state.get("event") or ""
        if event and event != self.last_event:
            self.last_event = event
            self._append_log(f"t={state['time']:.1f}s  {event}", "event")
        elif not event:
            self.last_event = ""

        corrections = state.get("corrections") or []
        if state.get("guardrail_triggered") and corrections:
            self._append_log(f"t={state['time']:.1f}s 航电护栏修正：{'；'.join(corrections)}", "guard")

    def _poll_messages(self) -> None:
        while True:
            try:
                msg = self.incoming.get_nowait()
            except Empty:
                break
            mtype = msg.get("type")
            if mtype == "hello":
                parser_label = "规则–LLM 协同解析" if msg.get("use_llm") else "本地规则解析"
                policy = NL_POLICIES.get(msg.get("policy_mode"), "未识别")
                opponent = NL_OPPONENTS.get(msg.get("opponent_mode"), "未识别")
                self._append_log(
                    f"已连接 JSBSim 仿真（本机 {policy}，对手 {opponent}，{parser_label}）",
                    "ok",
                )
                if "state" in msg:
                    self._apply_state(msg["state"], bool(msg.get("paused", False)))
            elif mtype == "state":
                self._apply_state(msg["state"], bool(msg.get("paused", False)))
            elif mtype == "pause_state":
                self.paused = bool(msg.get("paused", False))
                self.pause_btn.configure(text="继续仿真" if self.paused else "暂停仿真")
                if self.paused:
                    self._update_mode_badge("paused")
                self._append_log("仿真已暂停（可输入长指令后再恢复）" if self.paused else "仿真已继续运行", "sys")
            elif mtype == "parsing":
                self._append_log(f"正在解析：{msg.get('text', '')} ...", "sys")
            elif mtype == "ack":
                via = "LLM" if msg.get("via") == "llm" else "本地规则"
                ms = msg.get("latency_ms", 0.0)
                if msg.get("ok"):
                    detail = msg.get("summary") or json.dumps(msg.get("parsed"), ensure_ascii=False)
                    self._append_log(f"解析生效 [{via} {ms:.0f}ms]：{detail}", "ok")
                else:
                    self._append_log(f"指令被拦截 [{via} {ms:.0f}ms]：{msg.get('error', '未知错误')}（已保留原任务）", "err")
            elif mtype in ("shutdown", "disconnected"):
                self._on_close()
                return
        self.root.after(50, self._poll_messages)

    def _on_close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args(argv)

    root = tk.Tk()
    NLConsoleApp(root, args.host, args.port)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
