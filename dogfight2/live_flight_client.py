"""在 DogFight 2 的 Python 3.8 进程中调度实时飞行工作进程。"""

import json
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
from threading import Thread


REPO_ROOT = Path(__file__).resolve().parents[1]
REPLY_TIMEOUT_SEC = 30.0


def read_messages(stream, messages):
    try:
        with stream:
            for line in stream:
                try:
                    message = json.loads(line)
                except ValueError:
                    # JSBSim 发行版可能把启动信息写到标准输出。
                    print(line.rstrip(), flush=True)
                    continue
                if isinstance(message, dict) and message.get("type") in ("frame", "error"):
                    messages.put(message)
    finally:
        messages.put(None)


class LiveFlightClient:
    def __init__(self, python, module, streaming=False):
        self.python = python
        self.module = module
        self.streaming = streaming
        self.process = None
        self.messages = SimpleQueue()
        self.frame = None
        self.previous = None
        self.received_at = 0.0
        self.next_step = 0.0
        self.awaiting_since = None
        self.finishing = False
        self.pending = None
        self.notice = None

    @property
    def active(self):
        return self.process is not None

    def start(self, arguments, now):
        self.stop()
        self.frame = self.previous = self.pending = self.notice = None
        self.messages = SimpleQueue()
        self.process = subprocess.Popen(
            [self.python, "-B", "-X", "utf8", "-u", "-m", self.module, *map(str, arguments)],
            cwd=REPO_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            encoding="utf-8", errors="replace", creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self.awaiting_since = now
        Thread(target=read_messages, args=(self.process.stdout, self.messages), daemon=True).start()

    def stop(self):
        self.awaiting_since = self.pending = None
        self.finishing = False
        if not self.active:
            return
        process, self.process = self.process, None
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=0.4)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        return process.returncode

    def finish(self, now):
        if not self.active or self.finishing:
            return
        self.finishing = True
        self.awaiting_since = now
        self.pending = None
        try:
            self.process.stdin.close()
        except OSError:
            self.notice = "未能保存轨迹。"
            self.stop()

    def poll(self, now):
        while self.active:
            try:
                message = self.messages.get_nowait()
            except Empty:
                break
            if message is None:
                finishing = self.finishing
                code = self.stop()
                if not finishing or code != 0:
                    self.notice = "仿真进程提前退出。"
                return
            if message["type"] == "error":
                self.notice = message["message"]
                self.stop()
                return
            if self.frame is None:
                self.next_step = now + message["interval"]
            self.previous, self.frame = self.frame, message
            self.received_at = now
            if not self.finishing:
                self.awaiting_since = None
            if message["notice"] is not None:
                self.notice = message["notice"]
            if message["end_reason"] is not None:
                self.stop()
                return

        if not self.active:
            return
        if self.awaiting_since is not None:
            if now - self.awaiting_since >= REPLY_TIMEOUT_SEC:
                self.notice = "仿真进程响应超时。"
                self.stop()
        elif not self.streaming and now >= self.next_step:
            request = self.pending or {}
            self.pending = None
            if self.send(request):
                self.awaiting_since = now
                self.next_step = max(self.next_step + self.frame["interval"], now)

    def send(self, request):
        if not self.active or self.finishing:
            return False
        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
        except OSError:
            self.notice = "仿真进程提前退出。"
            self.stop()
            return False
        return True

    def on_next_step(self, request):
        self.notice = None
        self.pending = request
