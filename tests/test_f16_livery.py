"""验证 F-16 极简中性涂装资产、阵营映射与运行时材质替换逻辑。"""

import sys
import types

import numpy as np
from PIL import Image

from dogfight2 import f16_livery


def test_livery_assets_exist_and_remove_flag_decals():
    for key in ("blue", "red"):
        path = f16_livery.LIVERY_TEXTURES[key]
        assert path.is_file(), f"缺少涂装贴图：{path}"
        arr = np.array(Image.open(path).convert("RGB"))
        assert arr.shape == (2048, 2048, 3)

        # 检查原垂尾国旗区、左右机翼红白红小圆徽区不再有高饱和红旗像素
        r, g, b = arr[:, :, 0].astype(int), arr[:, :, 1].astype(int), arr[:, :, 2].astype(int)
        bright_red = (r - np.maximum(g, b) > 80) & (r > 160)
        # 左下垂尾原土耳其国旗区 (180..260, 1860..1920) 与右下垂尾原土耳其国旗区 (1675..1755, 1755..1815)
        assert int(bright_red[1860:1920, 180:260].sum()) == 0
        assert int(bright_red[1755:1815, 1675:1755].sum()) == 0
        # 机翼上表面原两枚红白红圆徽区
        assert int(bright_red[1495:1535, 1125:1165].sum()) == 0
        assert int(bright_red[1490:1530, 1615:1655].sum()) == 0

    assert f16_livery.PILOT_TEXTURE.is_file()
    pilot = np.array(Image.open(f16_livery.PILOT_TEXTURE).convert("RGB"))
    assert pilot.shape == (512, 512, 3)
    pr, pg, pb = pilot[:, :, 0].astype(int), pilot[:, :, 1].astype(int), pilot[:, :, 2].astype(int)
    pilot_red = (pr - np.maximum(pg, pb) > 60) & (pr > 140)
    # 右下角原土耳其国旗区 (340..505, 290..405) 不再有红色像素
    assert int(pilot_red[290:405, 340:505].sum()) == 0


def test_resolve_track_liveries_rules():
    assert f16_livery.resolve_track_liveries([]) == []
    # 单机默认使用蓝方冷灰涂装
    assert f16_livery.resolve_track_liveries([""]) == ["blue"]
    assert f16_livery.resolve_track_liveries(["Blue"]) == ["blue"]
    assert f16_livery.resolve_track_liveries(["Red"]) == ["blue"]

    # 双机按 ACMI 阵营色自动匹配，缺色或同色时自动兜底区分
    assert f16_livery.resolve_track_liveries(["Blue", "Red"]) == ["blue", "red"]
    assert f16_livery.resolve_track_liveries(["Red", "Blue"]) == ["red", "blue"]
    assert f16_livery.resolve_track_liveries(["", "Blue"]) == ["red", "blue"]
    assert f16_livery.resolve_track_liveries(["Red", ""]) == ["red", "blue"]
    assert f16_livery.resolve_track_liveries(["Blue", ""]) == ["blue", "red"]
    assert f16_livery.resolve_track_liveries(["", "Red"]) == ["blue", "red"]
    assert f16_livery.resolve_track_liveries(["", ""]) == ["blue", "red"]
    assert f16_livery.resolve_track_liveries(["Blue", "Blue"]) == ["blue", "red"]
    assert f16_livery.resolve_track_liveries(["Red", "Red"]) == ["blue", "red"]
    assert f16_livery.resolve_track_liveries(["Green", "Yellow"]) == ["blue", "red"]


def test_resolve_network_livery_rules():
    assert f16_livery.resolve_network_livery(1, "ally_2") == "blue"
    assert f16_livery.resolve_network_livery(2, "ennemy_1") == "red"
    assert f16_livery.resolve_network_livery(None, "ennemy_2") == "red"
    assert f16_livery.resolve_network_livery(None, "ally_1") == "blue"


def test_apply_f16_livery_replaces_only_body_and_pilot_materials():
    class FakeHg:
        InvalidTextureRef = -1
        TF_SamplerMagAnisotropic = 128
        TF_SamplerMinAnisotropic = 512

        def LoadTextureFlagsFromAssets(self, _asset):
            return 640

        def LoadTextureFromFile(self, path, _flags, resources):
            return resources.register(path)

        def GetMaterialTexture(self, mat, slot):
            return mat.get(slot, self.InvalidTextureRef)

        def SetMaterialTextureRef(self, mat, slot, ref):
            mat[slot] = ref

    class FakeResources:
        def __init__(self):
            self.id_to_name = {
                1: "machines/f16/f16_albedo.png",
                2: "machines/f16/pilot_albedo.png",
                3: "machines/f16/cocpit_albedo.png",
            }
            self.name_to_id = {v: k for k, v in self.id_to_name.items()}

        def register(self, name):
            if name not in self.name_to_id:
                new_id = len(self.id_to_name) + 1
                self.id_to_name[new_id] = name
                self.name_to_id[name] = new_id
            return self.name_to_id[name]

        def GetTextureName(self, ref):
            return self.id_to_name[ref]

    class FakeObject:
        def __init__(self, materials):
            self.materials = materials

        def GetMaterialCount(self):
            return len(self.materials)

        def GetMaterial(self, index):
            return dict(self.materials[index])

        def SetMaterial(self, index, mat):
            self.materials[index] = mat

    class FakeNode:
        def __init__(self, obj=None):
            self._obj = obj

        def HasObject(self):
            return self._obj is not None

        def GetObject(self):
            return self._obj

    class FakeNodeList:
        def __init__(self, items):
            self._items = items

        def size(self):
            return len(self._items)

        def at(self, index):
            return self._items[index]

    class FakeRoot:
        def __init__(self, nodes):
            self._nodes = nodes

        def GetInstanceSceneView(self):
            return self

        def GetNodes(self, _scene):
            return FakeNodeList(self._nodes)

    fuselage = FakeObject([{"uBaseOpacityMap": 1}, {}])
    pilot = FakeObject([{"uBaseOpacityMap": 2}])
    cockpit = FakeObject([{"uBaseOpacityMap": 3}])
    root = FakeRoot([FakeNode(None), FakeNode(fuselage), FakeNode(pilot), FakeNode(cockpit)])
    res = FakeResources()

    replaced = f16_livery.apply_f16_livery(object(), root, res, livery="red", hg_module=FakeHg())
    assert replaced == 2
    assert res.GetTextureName(fuselage.materials[0]["uBaseOpacityMap"]).endswith("f16_red.png")
    assert res.GetTextureName(pilot.materials[0]["uBaseOpacityMap"]).endswith("pilot_neutral.png")
    # 座舱仪表贴图不受影响
    assert res.GetTextureName(cockpit.materials[0]["uBaseOpacityMap"]) == "machines/f16/cocpit_albedo.png"
    assert f16_livery.apply_f16_livery(object(), None, res, livery="blue", hg_module=FakeHg()) == 0


def test_install_network_f16_livery_hooks_once_and_passes_side(monkeypatch):
    calls = []

    class DummyF16:
        def __init__(self, name, scene, scene_physics, pipeline_ressource, nationality, start_pos, start_rot):
            self.name = name
            self.nationality = nationality
            self.parent_node = f"node:{name}"

    fake_module = types.ModuleType("aircraft_f16")
    fake_module.F16 = DummyF16
    monkeypatch.setitem(sys.modules, "aircraft_f16", fake_module)
    monkeypatch.setattr(
        f16_livery,
        "apply_f16_livery",
        lambda scene, node, res, livery: calls.append((node, livery)) or 1,
    )

    f16_livery.install_network_f16_livery()
    f16_livery.install_network_f16_livery()  # 重复调用应幂等

    DummyF16("ally_2", "sc", "ph", "res", 1, None, None)
    DummyF16("ennemy_1", "sc", "ph", "res", 2, None, None)
    assert calls == [("node:ally_2", "blue"), ("node:ennemy_1", "red")]
