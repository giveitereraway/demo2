"""Windows 实时发送和游戏刷新用的临时定时器精度。"""

from contextlib import contextmanager
import ctypes
import sys


@contextmanager
def precise_timer(enabled=True):
    timer = ctypes.windll.winmm if enabled and sys.platform == "win32" else None
    active = timer is not None and timer.timeBeginPeriod(1) == 0
    try:
        yield
    finally:
        if active:
            timer.timeEndPeriod(1)
