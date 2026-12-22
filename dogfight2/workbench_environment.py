"""管理工作台的内陆和海岛渲染环境。"""

import ctypes
from math import exp, floor, sin
from random import Random

import harfang as hg


ENVIRONMENTS = ("海岛", "内陆")
ISLAND, INLAND = range(len(ENVIRONMENTS))
MESH_STEPS = 160
MESH_RADIUS = 58_000
TEXTURE_SIZE = 768
RIDGES = (
    # 山脊中心和宽度以千米计，峰顶高差以米计。
    (-22, 6, 5, 13, 800), (-15, 17, 9, 4, 1060), (4, 23, 13, 5, 1320),
    (23, 14, 5, 14, 1190), (21, -11, 7, 10, 1080), (0, -23, 17, 5, 1140),
    (-22, -16, 6, 12, 890),
)


class TerrainNoise:
    def __init__(self):
        random = Random(301)
        self.values = [random.random() for _ in range(64 * 64)]

    def sample(self, x, z):
        col, row = floor(x), floor(z)
        u, v = x - col, z - row
        u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
        first, second = (row % 64) * 64, ((row + 1) % 64) * 64
        left, right = col % 64, (col + 1) % 64
        a = self.values[first + left] * (1 - u) + self.values[first + right] * u
        b = self.values[second + left] * (1 - u) + self.values[second + right] * u
        return a * (1 - v) + b * v

    def height(self, x, z):
        # 将草地丘陵和外围山脊放在同一个连续地形上。
        x, z = x / 1000, z / 1000
        coarse = self.sample(x / 4.6, z / 4.6)
        detail = self.sample(x / 1.4 + 23, z / 1.4 + 11)
        ridges = sum(peak * exp(-((x - cx) / wx)**2 - ((z - cz) / wz)**2)
                     for cx, cz, wx, wz, peak in RIDGES)
        return 45 + 115 * coarse + 45 * detail + ridges * (0.53 + 0.41 * coarse + 0.28 * detail)


def make_color_map(noise):
    pixels = bytearray()
    for row in range(TEXTURE_SIZE):
        z = (2 * row / (TEXTURE_SIZE - 1) - 1) * MESH_RADIUS / 1000
        for column in range(TEXTURE_SIZE):
            x = (2 * column / (TEXTURE_SIZE - 1) - 1) * MESH_RADIUS / 1000
            terrain = noise.sample(x / 2.8 + 8, z / 2.8 + 4)
            cover = noise.sample(x * 1.15, z * 1.15 + 16)
            grain = noise.sample(x * 5.2 + 19, z * 5.2)
            # 草地和深绿植被混合，叠加不规则的浅色地块。
            shade = 0.46 * terrain + 0.31 * cover + 0.23 * grain
            patches = noise.sample(x * 0.64 + 9 + 0.26 * sin(z), z * 0.85 + 13)
            dry_grass = max(0.0, min(1.0, (patches - 0.58) * 4.6))
            pixels.extend((
                int(42 + 104 * shade + 42 * dry_grass),
                int(67 + 97 * shade + 19 * dry_grass),
                int(34 + 62 * shade + 22 * dry_grass),
                255,
            ))
    return pixels


def make_terrain_model(noise):
    step = 2 * MESH_RADIUS / MESH_STEPS
    width = MESH_STEPS + 1
    coordinates = [step * index - MESH_RADIUS for index in range(width)]
    heights = [[noise.height(x, z) for x in coordinates] for z in coordinates]
    builder = hg.ModelBuilder()
    for row, z in enumerate(coordinates):
        for column, x in enumerate(coordinates):
            west = heights[row][max(column - 1, 0)]
            east = heights[row][min(column + 1, MESH_STEPS)]
            south = heights[max(row - 1, 0)][column]
            north = heights[min(row + 1, MESH_STEPS)][column]
            normal = hg.Normalize(hg.Vec3(west - east, 2 * step, south - north))
            builder.AddVertex(hg.MakeVertex(
                hg.Vec3(x, heights[row][column], z), normal,
                hg.Vec2(column / MESH_STEPS, row / MESH_STEPS),
            ))

    for row in range(MESH_STEPS):
        for column in range(MESH_STEPS):
            southwest = row * width + column
            builder.AddQuad(southwest, southwest + width, southwest + width + 1, southwest + 1)
    builder.EndList(0)
    return builder.MakeModel(hg.VertexLayoutPosFloatNormUInt8TexCoord0UInt8())


class WorkbenchEnvironment:
    def __init__(self, main):
        self.main = main
        self.current = ISLAND
        self.land_node = None
        self.pictures = []
        self.island_nodes = [
            node for node in (main.scene.GetNode("island_clipped"), main.scene.GetNode("platform.S400"))
            if node and node.IsItselfEnabled()
        ]
        self.inland_background = {
            "tex_terrain": None,
            "terrain_position": hg.Vec3(-1_000_000, 0, 1_000_000),
            "terrain_scale": hg.Vec3(2_000_000, 1000, 2_000_000),
            "scene_reflect": 0,
            "horizon_low_line_size": 0.012,
        }
        self.island_background = {name: getattr(main.sea_render, name) for name in self.inland_background}
        self.island_fog_near = main.scene.environment.fog_near
        self.update_planet_uniforms = main.sea_render.update_shader
        # 地形材质对雾色做伽马校正，远景着色器使用传入的雾色。
        fog = main.scene.environment.fog_color
        self.horizon_fog = tuple(channel**(1 / 2.2) for channel in (fog.r, fog.g, fog.b))
        self.horizon_fog_uniform = hg.MakeUniformSetValue("uFogColor", hg.Vec4(*self.horizon_fog, 1))

    def make_texture(self, name, pixels, size):
        buffer = (ctypes.c_ubyte * len(pixels)).from_buffer(pixels)
        picture = hg.Picture()
        picture.CopyData(ctypes.addressof(buffer), size, size, hg.PF_RGBA32)
        # 保留像素，直到 Harfang 渲染线程完成纹理上传。
        self.pictures.append(picture)
        return hg.CreateTextureFromPicture(picture, name, hg.TF_UClamp | hg.TF_VClamp, hg.TF_RGBA8)

    def create_inland(self):
        scene, resources = self.main.scene, self.main.pl_resources
        noise = TerrainNoise()
        program = hg.LoadPipelineProgramRefFromAssets("shaders/pbropaque.hps", resources, hg.GetForwardPipelineInfo())
        color_map = self.make_texture("inland_ground", make_color_map(noise), TEXTURE_SIZE)
        material = hg.CreateMaterial(program)
        ground = resources.AddTexture("workbench/inland_ground", color_map)
        hg.SetMaterialTexture(material, "uBaseOpacityMap", ground, 0)
        hg.SetMaterialValue(material, "uOcclusionRoughnessMetalnessColor", hg.Vec4(0.9, 1, 0, 1))
        hg.SetMaterialValue(material, "uSelfColor", hg.Vec4(0, 0, 0, 0))
        hg.SetMaterialValue(material, "base_texel_range", hg.Vec4(-2, -1, 0, 0))
        hg.SetMaterialFaceCulling(material, hg.FC_Disabled)
        hg.UpdateMaterialPipelineProgramVariant(material, resources)
        model = resources.AddModel("workbench/inland", make_terrain_model(noise))
        self.land_node = hg.CreateObject(scene, hg.Mat4.Identity, model, [material])
        self.land_node.SetName("内陆丘陵与平原")
        fog_pixel = bytearray([round(255 * channel) for channel in self.horizon_fog] + [255])
        self.inland_background["tex_terrain"] = self.make_texture(
            "inland_horizon", fog_pixel * 4, 2,
        )

    def update_inland_uniforms(self, *args):
        self.update_planet_uniforms(*args)
        self.main.sea_render.uniforms_list.push_back(self.horizon_fog_uniform)

    def select(self, environment):
        if environment == self.current:
            return
        if self.land_node is None:
            self.create_inland()
        if environment == INLAND:
            self.land_node.Enable()
            for node in self.island_nodes:
                node.Disable()
            background = self.inland_background
            update_shader = self.update_inland_uniforms
            fog_near = 3000
        else:
            self.land_node.Disable()
            for node in self.island_nodes:
                node.Enable()
            background = self.island_background
            update_shader = self.update_planet_uniforms
            fog_near = self.island_fog_near
        for name, value in background.items():
            setattr(self.main.sea_render, name, value)
        self.main.sea_render.update_shader = update_shader
        self.main.scene.environment.fog_near = fog_near
        self.current = environment
