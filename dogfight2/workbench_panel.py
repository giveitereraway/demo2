"""飞行面板共用的控件样式、状态条和遥测表。"""

from contextlib import contextmanager

import harfang as hg

from dogfight2.workbench_ui import FRAME_PADDING, WorkbenchUI


def color(r, g, b, a=1.0):
    return hg.ColorToRGBA32(hg.Color(r, g, b, a))


MUTED = color(0.65, 0.75, 0.84)
LINE = color(0.34, 0.49, 0.63, 0.47)
ACCENT = color(1.0, 0.78, 0.46)
RED = color(1.0, 0.53, 0.53)
BLUE = color(0.56, 0.83, 1.0)
GREEN = color(0.40, 0.91, 0.73)

BUTTON_STYLES = {
    "primary": ((0.90, 0.69, 0.39), (1.0, 0.79, 0.50), (0.81, 0.57, 0.28), color(0.08, 0.10, 0.14)),
    "stop": ((0.26, 0.14, 0.20), (0.37, 0.19, 0.23), (0.48, 0.22, 0.27), RED),
}


@contextmanager
def panel_style():
    colors = (
        (hg.ImGuiCol_WindowBg, (0.038, 0.075, 0.128, 0.94)),
        (hg.ImGuiCol_PopupBg, (0.065, 0.119, 0.195, 0.99)),
        (hg.ImGuiCol_Border, (0.29, 0.43, 0.57, 0.68)),
        (hg.ImGuiCol_Text, (0.95, 0.98, 1.0, 1.0)),
        (hg.ImGuiCol_FrameBg, (0.11, 0.19, 0.28, 1.0)),
        (hg.ImGuiCol_FrameBgHovered, (0.17, 0.28, 0.39, 1.0)),
        (hg.ImGuiCol_FrameBgActive, (0.22, 0.35, 0.46, 1.0)),
        (hg.ImGuiCol_Button, (0.12, 0.21, 0.31, 1.0)),
        (hg.ImGuiCol_ButtonHovered, (0.20, 0.33, 0.44, 1.0)),
        (hg.ImGuiCol_ButtonActive, (0.27, 0.41, 0.53, 1.0)),
        (hg.ImGuiCol_Header, (0.18, 0.30, 0.42, 1.0)),
        (hg.ImGuiCol_HeaderHovered, (0.21, 0.37, 0.50, 1.0)),
        (hg.ImGuiCol_HeaderActive, (0.28, 0.45, 0.58, 1.0)),
        (hg.ImGuiCol_Separator, (0.28, 0.41, 0.55, 0.58)),
    )
    for key, rgba in colors:
        hg.ImGuiPushStyleColor(key, hg.Color(*rgba))
    hg.ImGuiPushStyleVar(hg.ImGuiStyleVar_WindowPadding, hg.Vec2(14, 12))
    hg.ImGuiPushStyleVar(hg.ImGuiStyleVar_ItemSpacing, hg.Vec2(9, 6))
    hg.ImGuiPushStyleVar(hg.ImGuiStyleVar_WindowRounding, 7.0)
    hg.ImGuiPushStyleVar(hg.ImGuiStyleVar_FrameRounding, 4.0)
    try:
        yield
    finally:
        hg.ImGuiPopStyleVar(4)
        hg.ImGuiPopStyleColor(len(colors))


class FlightPanel(WorkbenchUI):
    def button(self, label, width=0, *, tone=None):
        if tone is None:
            return super().button(label, width)
        normal, hover, active, text_color = BUTTON_STYLES[tone]
        hg.ImGuiPushStyleColor(hg.ImGuiCol_Button, hg.Color(*normal, 1))
        hg.ImGuiPushStyleColor(hg.ImGuiCol_ButtonHovered, hg.Color(*hover, 1))
        hg.ImGuiPushStyleColor(hg.ImGuiCol_ButtonActive, hg.Color(*active, 1))
        try:
            return super().button(label, width, tint=text_color)
        finally:
            hg.ImGuiPopStyleColor(3)

    def section(self, label):
        pos = hg.ImGuiGetCursorScreenPos()
        width = hg.ImGuiGetContentRegionAvail().x
        size = hg.ImGuiGetFontSize() * 0.83
        art = hg.ImGuiGetWindowDrawList()
        y = pos.y + size * 0.56
        self.draw(art, pos, label, size, BLUE)
        art.AddLine(hg.Vec2(pos.x + self.width(label, size) + 11, y), hg.Vec2(pos.x + width, y), LINE)
        hg.ImGuiDummy(hg.Vec2(1, size))

    def field(self, label, current, choices):
        pos = hg.ImGuiGetCursorScreenPos()
        size = hg.ImGuiGetFontSize()
        available = hg.ImGuiGetContentRegionAvail().x
        offset = min(132.0, available * 0.4)
        hg.ImGuiSetCursorScreenPos(hg.Vec2(pos.x + offset, pos.y))
        hg.ImGuiPushItemWidth(-1)
        try:
            changed, current = self.combo(label, current, choices, show_label=False)
        finally:
            hg.ImGuiPopItemWidth()
        self.draw(hg.ImGuiGetWindowDrawList(), hg.Vec2(pos.x, pos.y + FRAME_PADDING), label, size * 0.94, MUTED)
        return changed, current

    def model_note(self, label):
        # 较长的文件名换行，给文件选择按钮保留完整的点击区域。
        pos, item = hg.ImGuiGetItemRectMin(), hg.ImGuiGetItemRectSize()
        x = pos.x + item.x + 10
        size = hg.ImGuiGetFontSize() * 0.9
        right = hg.ImGuiGetCursorScreenPos().x + hg.ImGuiGetContentRegionAvail().x
        if x + self.width(label, size) <= right:
            self.draw(hg.ImGuiGetWindowDrawList(), hg.Vec2(x, pos.y + (item.y - size) / 2), label, size, MUTED)
        else:
            self.text(label, wrap=True, tint=MUTED)

    def status(self, label, details, tint=MUTED):
        offset = 16
        pos = hg.ImGuiGetCursorScreenPos()
        size = hg.ImGuiGetFontSize()
        width = hg.ImGuiGetContentRegionAvail().x
        art = hg.ImGuiGetWindowDrawList()
        art.AddCircleFilled(hg.Vec2(pos.x + 4, pos.y + size * 0.55), 3.4, tint)
        self.draw(art, hg.Vec2(pos.x + offset, pos.y), label, size, tint)
        details_width = self.width(details, size)
        if offset + self.width(label, size) + details_width + 9 <= width:
            self.draw(art, hg.Vec2(pos.x + width - details_width, pos.y), details, size)
            hg.ImGuiDummy(hg.Vec2(1, size))
        else:
            hg.ImGuiDummy(hg.Vec2(1, size))
            self.text(details, wrap=True)

    def table(self, titles, rows, proportions, label_tints=()):
        pos = hg.ImGuiGetCursorScreenPos()
        width = hg.ImGuiGetContentRegionAvail().x
        art = hg.ImGuiGetWindowDrawList()
        size = hg.ImGuiGetFontSize()
        row_height = size + 8
        total = sum(proportions)
        for row, values in enumerate((titles, *rows)):
            y = pos.y + row * row_height
            header = row == 0
            background = color(0.15, 0.24, 0.34, 0.85) if header else color(0.12, 0.19, 0.28, 0.71 if row % 2 else 0.37)
            art.AddRectFilled(hg.Vec2(pos.x, y), hg.Vec2(pos.x + width, y + row_height), background)
            art.AddLine(hg.Vec2(pos.x, y + row_height), hg.Vec2(pos.x + width, y + row_height), LINE)
            x = pos.x
            for column, (value, proportion) in enumerate(zip(values, proportions)):
                cell = proportion / total * width
                font = size * (0.83 if header else 1.0)
                value_width = self.width(value, font)
                if value_width > cell - 12:
                    font *= max(0.1, cell - 12) / value_width
                    value_width = self.width(value, font)
                align_right = 1 <= column <= 3
                text_x = x + (cell - value_width - 6 if align_right else 6)
                tint = MUTED if header else 0xFFFFFFFF
                if column == 0 and 0 < row <= len(label_tints):
                    tint = label_tints[row - 1]
                self.draw(art, hg.Vec2(text_x, y + (row_height - font) * 0.5), value, font, tint)
                x += cell
        hg.ImGuiDummy(hg.Vec2(1, (len(rows) + 1) * row_height))
