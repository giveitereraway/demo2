"""为 DogFight 2 中的 F-16 动态替换无标志极简中性涂装。保持与 Python 3.8 兼容。"""

from pathlib import Path


LIVERY_DIR = Path(__file__).resolve().parent / "assets" / "f16"
LIVERY_TEXTURES = {
    "blue": LIVERY_DIR / "f16_blue.png",
    "red": LIVERY_DIR / "f16_red.png",
}
PILOT_TEXTURE = LIVERY_DIR / "pilot_neutral.png"

F16_ALBEDO_ASSET = "machines/f16/f16_albedo.png"
PILOT_ALBEDO_ASSET = "machines/f16/pilot_albedo.png"
F16_ALBEDO_KEY = "f16_albedo"
PILOT_ALBEDO_KEY = "pilot_albedo"


def _parse_side(color):
    """从颜色或阵营文本中识别蓝方或红方，无法识别时返回 None。"""
    text = (color or "").strip().lower()
    has_blue = "blue" in text
    has_red = "red" in text
    if has_blue and not has_red:
        return "blue"
    if has_red and not has_blue:
        return "red"
    return None


def resolve_track_liveries(colors):
    """按轨迹阵营颜色分配蓝/红中性涂装。

    单机默认使用蓝方冷灰涂装；双机优先匹配 ACMI 阵营色，
    若缺少阵营色或两机同色，则兜底区分蓝方与红方。
    """
    count = len(colors)
    if count == 0:
        return []
    if count == 1:
        return ["blue"]
    if count == 2:
        first, second = _parse_side(colors[0]), _parse_side(colors[1])
        if first is not None and second is not None and first != second:
            return [first, second]
        if first is not None and second is None:
            return [first, "red" if first == "blue" else "blue"]
        if first is None and second is not None:
            return ["red" if second == "blue" else "blue", second]
        return ["blue", "red"]
    return [_parse_side(color) or ("blue" if index % 2 == 0 else "red") for index, color in enumerate(colors)]


def resolve_network_livery(nationality, name=""):
    """在 DogFight 2 原版/Network mode 中根据阵营编号与名称选择 F-16 涂装。"""
    if nationality == 2:
        return "red"
    if nationality == 1:
        return "blue"
    lowered = (name or "").lower()
    if "ennemy" in lowered or "enemy" in lowered or "red" in lowered:
        return "red"
    return "blue"


def _texture_flags(hg, asset_hint):
    try:
        return hg.LoadTextureFlagsFromAssets(asset_hint)
    except Exception:
        return hg.TF_SamplerMagAnisotropic | hg.TF_SamplerMinAnisotropic


def _load_texture_ref(hg, resources, path, asset_hint):
    if not path.is_file():
        print(f"未找到 F-16 中性涂装贴图：{path}", flush=True)
        return None
    flags = _texture_flags(hg, asset_hint)
    tex_ref = hg.LoadTextureFromFile(str(path), flags, resources)
    if tex_ref == hg.InvalidTextureRef:
        print(f"无法加载 F-16 中性涂装贴图：{path}", flush=True)
        return None
    return tex_ref


def apply_f16_livery(scene, root_node, resources, livery="blue", hg_module=None):
    """将指定 F-16 实例的机身与飞行员材质替换为本仓库的无标志贴图。"""
    if root_node is None:
        return 0
    if hg_module is None:
        import harfang as hg_module
    hg = hg_module

    key = livery if livery in LIVERY_TEXTURES else "blue"
    body_ref = _load_texture_ref(hg, resources, LIVERY_TEXTURES[key], F16_ALBEDO_ASSET)
    pilot_ref = _load_texture_ref(hg, resources, PILOT_TEXTURE, PILOT_ALBEDO_ASSET)
    if body_ref is None and pilot_ref is None:
        return 0

    replaced = 0
    parts = root_node.GetInstanceSceneView().GetNodes(scene)
    for part_index in range(parts.size()):
        part = parts.at(part_index)
        if not part.HasObject():
            continue
        obj = part.GetObject()
        for material_index in range(obj.GetMaterialCount()):
            material = obj.GetMaterial(material_index)
            tex_ref = hg.GetMaterialTexture(material, "uBaseOpacityMap")
            if tex_ref == hg.InvalidTextureRef:
                continue
            tex_name = str(resources.GetTextureName(tex_ref)).replace("\\", "/").lower()
            target_ref = None
            if body_ref is not None and F16_ALBEDO_KEY in tex_name:
                target_ref = body_ref
            elif pilot_ref is not None and PILOT_ALBEDO_KEY in tex_name:
                target_ref = pilot_ref
            if target_ref is not None:
                hg.SetMaterialTextureRef(material, "uBaseOpacityMap", target_ref)
                obj.SetMaterial(material_index, material)
                replaced += 1
    return replaced


def install_network_f16_livery():
    """挂钩 DogFight 2 的 F16 初始化流程，在 Network mode 等模式下自动换装中性涂装。"""
    import aircraft_f16

    f16_cls = aircraft_f16.F16
    if getattr(f16_cls, "_demo2_livery_installed", False):
        return

    original_init = f16_cls.__init__

    def init_with_neutral_livery(self, name, scene, scene_physics, pipeline_ressource, nationality, start_pos, start_rot):
        original_init(self, name, scene, scene_physics, pipeline_ressource, nationality, start_pos, start_rot)
        livery = resolve_network_livery(nationality, name)
        apply_f16_livery(scene, getattr(self, "parent_node", None), pipeline_ressource, livery)

    f16_cls.__init__ = init_with_neutral_livery
    f16_cls._demo2_livery_installed = True
