"""回放时间控制。保持与 DogFight 2 自带的 Python 3.8 兼容。"""

from dataclasses import dataclass


@dataclass
class ReplayClock:
    duration: float
    position: float = 0.0
    speed: float = 1.0
    playing: bool = False

    def seek(self, position: float) -> None:
        self.position = max(0.0, min(position, self.duration))

    def toggle(self) -> None:
        if self.playing:
            self.playing = False
        elif self.duration > 0.0:
            if self.position >= self.duration:
                self.seek(0.0)
            self.playing = True

    def advance(self, elapsed: float) -> None:
        if self.playing:
            self.seek(self.position + elapsed * self.speed)
            if self.position >= self.duration:
                self.playing = False
