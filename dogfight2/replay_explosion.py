"""用 DogFight 2 的特效素材播放 ACMI 爆炸事件。"""

from math import cos, sin, tau

import harfang as hg


EXPLOSION_DURATION = 1.3
FLASH_DURATION = 0.30
SMOKE_MAX_SIZE = 42.0
SMOKE_RISE = 7.0
RANGE_CIRCLE_SEGMENTS = 48


class ReplayExplosion:
    def __init__(self, scene, resources, track):
        template = scene.GetNode("feed_back_explode")
        if not template.IsValid() or not template.HasObject():
            raise ValueError("无法加载 DogFight 2 爆炸特效素材。")
        source = template.GetObject()
        material = source.GetMaterial(0)
        hg.SetMaterialBlendMode(material, hg.BM_Alpha)
        hg.SetMaterialFaceCulling(material, hg.FC_Disabled)
        hg.SetMaterialWriteZ(material, False)
        hg.UpdateMaterialPipelineProgramVariant(material, resources)

        self.started_at = track.times[0]
        self.position = hg.Vec3(*track.positions[0])
        self.scale = 1.0
        self.boundary = ()
        if track.explosion_radius is not None:
            radius = track.explosion_radius
            valid, bounds = source.GetMinMax(resources)
            if not valid:
                raise ValueError("无法读取 DogFight 2 爆炸特效模型的尺寸。")
            minimum, maximum = bounds.mn, bounds.mx
            extent = hg.Len(hg.Vec3(
                max(abs(minimum.x), abs(maximum.x)),
                max(abs(minimum.y), abs(maximum.y)),
                max(abs(minimum.z), abs(maximum.z)),
            ))
            # 把模型包围盒和烟雾上移量都计入，整个动画留在记录半径内。
            self.scale = radius / (SMOKE_MAX_SIZE * extent + SMOKE_RISE)
            self.boundary = self.radius_outline(radius)
        self.flash = hg.CreateObject(scene, hg.Mat4.Identity, source.GetModelRef(), [material])
        self.smoke = hg.CreateObject(scene, hg.Mat4.Identity, source.GetModelRef(), [material])
        self.flash.SetName(track.label + " / 爆炸闪光")
        self.smoke.SetName(track.label + " / 爆炸烟雾")
        self.flash.Disable()
        self.smoke.Disable()

    def destroy(self, scene):
        scene.DestroyNode(self.flash)
        scene.DestroyNode(self.smoke)

    def update(self, timestamp):
        # 从回放时间直接计算外观，倒拖和暂停时也能复现同一帧。
        if not self.started_at <= timestamp < self.started_at + EXPLOSION_DURATION:
            self.flash.Disable()
            self.smoke.Disable()
            return

        age = timestamp - self.started_at
        flash = min(1.0, age / FLASH_DURATION)
        progress = age / EXPLOSION_DURATION
        self.place(self.flash, self.position, (8 + 24 * flash) * self.scale, (1.65, 0.82, 0.28), (1 - flash) ** 1.4)
        smoke_position = self.position + hg.Vec3(0, SMOKE_RISE * progress * self.scale, 0)
        smoke_alpha = 0.78 * min(1.0, age / 0.18) * (1 - progress)
        smoke_size = (12 + (SMOKE_MAX_SIZE - 12) * progress) * self.scale
        self.place(self.smoke, smoke_position, smoke_size, (0.48, 0.44, 0.41), smoke_alpha)
        if self.boundary:
            from overlays import Overlays

            tint = hg.Color(0.88, 0.60, 0.28, 0.45 * (1 - progress))
            for start, end in self.boundary:
                Overlays.add_line(start, end, tint, tint)

    def radius_outline(self, radius):
        # 三个相互垂直的大圆标示同一个球形范围。
        circles = ([], [], [])
        for index in range(RANGE_CIRCLE_SEGMENTS + 1):
            angle = tau * index / RANGE_CIRCLE_SEGMENTS
            x, y = radius * cos(angle), radius * sin(angle)
            for circle, offset in zip(circles, (hg.Vec3(x, y, 0), hg.Vec3(x, 0, y), hg.Vec3(0, x, y))):
                circle.append(self.position + offset)
        return tuple((start, end) for circle in circles for start, end in zip(circle, circle[1:]))

    @staticmethod
    def place(node, position, size, tint, alpha):
        if alpha <= 0.0:
            node.Disable()
            return
        transform = node.GetTransform()
        transform.SetPos(position)
        transform.SetScale(hg.Vec3(size, size, size))
        obj = node.GetObject()
        material = obj.GetMaterial(0)
        hg.SetMaterialValue(material, "uColor", hg.Vec4(*tint, alpha))
        obj.SetMaterial(0, material)
        node.Enable()
