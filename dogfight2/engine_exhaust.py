"""为飞机的喷口节点绘制随油门变化的短尾焰。"""

import ctypes
from math import exp, isfinite, pi, sin

import harfang as hg


TEXTURE_SIZE = 64


class ExhaustAssets:
    def __init__(self, resources):
        self.resources = resources
        self.program = hg.LoadPipelineProgramRefFromAssets("shaders/smoke.hps", resources, hg.GetForwardPipelineInfo())
        layout = hg.VertexLayoutPosFloatNormUInt8TexCoord0UInt8()
        builder = hg.ModelBuilder()
        for x, z, u, v in ((-1, 1, 0, 0), (1, 1, 1, 0), (1, -1, 1, 1), (-1, -1, 0, 1)):
            builder.AddVertex(hg.MakeVertex(hg.Vec3(x, 0, z), hg.Vec3(0, 1, 0), hg.Vec2(u, v)))
        builder.AddQuad(0, 1, 2, 3)
        builder.EndList(0)
        self.model = resources.AddModel("workbench/exhaust_quad", builder.MakeModel(layout))
        self.pictures = []
        self.flame = self.make_texture("exhaust_flame", plume=True)
        self.glow = self.make_texture("exhaust_glow", plume=False)

    def make_texture(self, name, plume):
        pixels = bytearray()
        for row in range(TEXTURE_SIZE):
            y = row / (TEXTURE_SIZE - 1)
            for column in range(TEXTURE_SIZE):
                x = 2 * column / (TEXTURE_SIZE - 1) - 1
                if plume:
                    across = x / (0.88 - 0.65 * y)
                    opacity = exp(-4.0 * across**2) * sin(pi * y)**0.65 * (1 - y)**1.5 * 2
                    core = exp(-12 * across**2 - 27 * (y - 0.21)**2)
                else:
                    radius_sq = x**2 + (2 * y - 1)**2
                    opacity = exp(-4.5 * radius_sq) * max(0.0, 1 - radius_sq)
                    core = exp(-11 * radius_sq)
                pixels.extend((255, int(96 + 154 * core), int(13 + 192 * core), int(255 * min(1, opacity))))

        buffer = (ctypes.c_ubyte * len(pixels)).from_buffer(pixels)
        picture = hg.Picture()
        picture.CopyData(ctypes.addressof(buffer), TEXTURE_SIZE, TEXTURE_SIZE, hg.PF_RGBA32)
        # Harfang 可以在渲染线程中延迟读取上传的像素。
        self.pictures.append(picture)
        texture = hg.CreateTextureFromPicture(picture, name, hg.TF_UClamp | hg.TF_VClamp, hg.TF_RGBA8)
        return self.resources.AddTexture("workbench/" + name, texture)

    def create_layer(self, scene, parent, texture, rotation):
        material = hg.CreateMaterial(self.program)
        hg.SetMaterialTexture(material, "uColorMap", texture, 0)
        hg.SetMaterialValue(material, "uColor", hg.Vec4(1, 1, 1, 0))
        hg.SetMaterialBlendMode(material, hg.BM_Alpha)
        hg.SetMaterialDepthTest(material, hg.DT_Less)
        hg.SetMaterialFaceCulling(material, hg.FC_Disabled)
        hg.SetMaterialWriteZ(material, False)
        hg.UpdateMaterialPipelineProgramVariant(material, self.resources)
        node = hg.CreateObject(scene, hg.Mat4.Identity, self.model, [material])
        node.SetName("尾喷效果")
        transform = node.GetTransform()
        transform.SetParent(parent)
        transform.SetRot(rotation)
        return node


class EngineExhaust:
    def __init__(self, scene, slot, assets):
        self.flames = (
            assets.create_layer(scene, slot, assets.flame, hg.Vec3(0, 0, 0)),
            assets.create_layer(scene, slot, assets.flame, hg.Vec3(0, 0, pi / 2)),
        )
        self.glow = assets.create_layer(scene, slot, assets.glow, hg.Vec3(pi / 2, 0, 0))

    def destroy(self, scene):
        for node in (*self.flames, self.glow):
            scene.DestroyNode(node)

    def update(self, throttle, timestamp):
        # 仿真和回放均以飞行时间驱动轻微闪动，暂停时保持当前外观。
        if throttle is None or not isfinite(throttle):
            power = 0.08
        else:
            fraction = max(0.0, min(1.0, (throttle - 0.35) / 0.55))
            power = fraction**1.4
        pulse = 0.95 + 0.035 * sin(timestamp * 61) + 0.015 * sin(timestamp * 103)
        length = (0.46 + 1.70 * power) * pulse
        for flame in self.flames:
            transform = flame.GetTransform()
            transform.SetPos(hg.Vec3(0, 0, -0.18 - length / 2))
            transform.SetScale(hg.Vec3(0.68 + 0.27 * power, 1, length / 2))
            self.shade(flame, 0.15 + 0.68 * power)

        transform = self.glow.GetTransform()
        transform.SetPos(hg.Vec3(0, 0, -0.27))
        radius = 0.82 + 0.50 * power
        transform.SetScale(hg.Vec3(radius, 1, radius))
        self.shade(self.glow, (0.27 + 0.69 * power) * pulse)

    @staticmethod
    def shade(node, alpha):
        obj = node.GetObject()
        material = obj.GetMaterial(0)
        hg.SetMaterialValue(material, "uColor", hg.Vec4(1.55, 1.30, 1.0, alpha))
        obj.SetMaterial(0, material)
