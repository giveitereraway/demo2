"""仿真窗口内的中文模式选择页。"""

import harfang as hg


CARD_WIDTH = 342
CARD_HEIGHT = 116
CARD_GAP = 16
GRID_WIDTH = 2 * CARD_WIDTH + CARD_GAP
GRID_TOP = 110
MODE_NOTES = (
    "打开飞行轨迹，拖动时间轴回看",
    "运行预设飞行，实时调整跟踪目标",
    "观察两个模型或模型与规则基线的对局",
    "键盘操纵红机，与 AI 蓝机对局",
    "在仿真中使用自然语言下达指令",
)


def color(r, g, b, a=1.0):
    # ImGui 将透明度放在 32 位颜色值的高字节。
    return hg.ColorToRGBA32(hg.Color(r, g, b, a))


class WorkbenchHome:
    def __init__(self, ui):
        self.ui = ui

    def draw(self, resolution, modes, error):
        rows = max(1, (len(modes) + 1) // 2)
        page_height = GRID_TOP + rows * CARD_HEIGHT + (rows - 1) * CARD_GAP
        width, height = float(resolution.x), float(resolution.y)
        scale = min(1.2, (width - 48) / GRID_WIDTH, (height - 48) / page_height)
        scale = max(0.25, scale)
        left = min(width * 0.08, width - GRID_WIDTH * scale - 24)
        top = (height - page_height * scale) * 0.47
        flags = (
            hg.ImGuiWindowFlags_NoTitleBar | hg.ImGuiWindowFlags_NoMove | hg.ImGuiWindowFlags_NoResize
            | hg.ImGuiWindowFlags_NoSavedSettings | hg.ImGuiWindowFlags_NoScrollbar
        )
        hg.ImGuiSetNextWindowPos(hg.Vec2(0, 0), hg.ImGuiCond_Always)
        hg.ImGuiSetNextWindowSize(hg.Vec2(width, height), hg.ImGuiCond_Always)
        hg.ImGuiPushStyleColor(hg.ImGuiCol_WindowBg, hg.Color(0, 0, 0, 0))
        visible, _ = hg.ImGuiBegin("Workbench home", True, flags)
        selected = None
        try:
            if visible:
                art = hg.ImGuiGetWindowDrawList()
                art.AddRectFilledMultiColor(
                    hg.Vec2(0, 0), hg.Vec2(width, height),
                    color(0.03, 0.08, 0.15, 0.95), color(0.02, 0.05, 0.1, 0.12),
                    color(0.02, 0.05, 0.1, 0.24), color(0.03, 0.08, 0.15, 0.98),
                )
                self.ui.draw(art, hg.Vec2(left, top), "人机协同训练仿真平台", 36 * scale)
                for index, (mode, note) in enumerate(zip(modes, MODE_NOTES)):
                    row, column = divmod(index, 2)
                    x = left + column * (CARD_WIDTH + CARD_GAP) * scale
                    y = top + (GRID_TOP + row * (CARD_HEIGHT + CARD_GAP)) * scale
                    if self.draw_card(art, mode, note, x, y, scale):
                        selected = index
                if error:
                    hg.ImGuiSetCursorScreenPos(hg.Vec2(left, top + (page_height + 12) * scale))
                    self.ui.text(error, wrap=True)
        finally:
            hg.ImGuiEnd()
            hg.ImGuiPopStyleColor()
        return selected

    def draw_card(self, art, mode, note, x, y, scale):
        size = hg.Vec2(CARD_WIDTH * scale, CARD_HEIGHT * scale)
        hg.ImGuiSetCursorScreenPos(hg.Vec2(x, y))
        pressed = hg.ImGuiInvisibleButton(mode, size)
        hovered = hg.ImGuiIsItemHovered()
        start, end = hg.Vec2(x, y), hg.Vec2(x + size.x, y + size.y)
        background = color(0.10, 0.22, 0.35, 0.98) if hovered else color(0.07, 0.14, 0.23, 0.95)
        border = color(0.36, 0.73, 0.99) if hovered else color(0.26, 0.47, 0.64, 0.65)
        art.AddRectFilled(start, end, background, 8 * scale)
        art.AddRect(start, end, border, 8 * scale)
        self.ui.draw(art, hg.Vec2(x + 18 * scale, y + 24 * scale), mode, 25 * scale)
        self.ui.draw(art, hg.Vec2(x + 18 * scale, y + 64 * scale), note, 15 * scale, color(0.73, 0.84, 0.94))
        arrow_x, arrow_y = end.x - 20 * scale, y + size.y / 2
        tip = hg.Vec2(arrow_x, arrow_y)
        art.AddLine(hg.Vec2(arrow_x - 5 * scale, arrow_y - 5 * scale), tip, border, 2 * scale)
        art.AddLine(tip, hg.Vec2(arrow_x - 5 * scale, arrow_y + 5 * scale), border, 2 * scale)
        return pressed

