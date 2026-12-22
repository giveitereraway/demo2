"""ACMI 跟随镜头的环绕角度、距离和拖动状态。"""

from math import cos, pi, radians, sin


MIN_DISTANCE = 52.0
MAX_DISTANCE = 20000.0
MAX_ELEVATION = radians(84.0)
DRAG_SENSITIVITY = radians(0.32)


class ReplayOrbit:
    def __init__(self):
        self.distance = 110.0
        self.elevation = radians(16.0)
        self.azimuth = 0.0
        self.initial_azimuth = None
        self.drag_pointer = None

    def stop_drag(self):
        self.drag_pointer = None

    def update_mouse(self, pointer, *, pressed, held, over_scene, wheel):
        if over_scene and wheel:
            # 滚轮按比例改变距离，限制单帧步数以兼容高频滚轮。
            steps = max(-8, min(8, wheel))
            distance = self.distance * 1.17 ** -steps
            self.distance = max(MIN_DISTANCE, min(MAX_DISTANCE, distance))

        if pressed:
            self.drag_pointer = pointer if over_scene else None
        elif not held:
            self.stop_drag()
        elif self.drag_pointer is not None:
            dx = pointer[0] - self.drag_pointer[0]
            dy = pointer[1] - self.drag_pointer[1]
            self.azimuth = (self.azimuth + dx * DRAG_SENSITIVITY) % (2 * pi)
            elevation = self.elevation + dy * DRAG_SENSITIVITY
            self.elevation = max(-MAX_ELEVATION, min(MAX_ELEVATION, elevation))
            self.drag_pointer = pointer

    def offset(self, initial_azimuth):
        # 只在首次跟随时用机头方向确定初始镜头。之后固定在用户选择的世界方位。
        if self.initial_azimuth is None:
            self.initial_azimuth = initial_azimuth
        azimuth = self.initial_azimuth + self.azimuth
        horizontal = self.distance * cos(self.elevation)
        return horizontal * sin(azimuth), self.distance * sin(self.elevation), horizontal * cos(azimuth)
