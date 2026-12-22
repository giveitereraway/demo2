"""在三维场景上绘制中文首页与模式列表。"""

import os
from pathlib import Path

import harfang as hg

from dogfight2.workbench_environment import ENVIRONMENTS
from dogfight2.workbench_ui import WorkbenchUI


APP_NAME = "人机协同训练仿真平台"
REALTIME = None
MENU_WIDTH = 520
DEMO_ROWS = ((1, "单机", "运行预设飞行，实时调整跟踪目标"), (2, "双机", "观摩模型对局"))


def color(r, g, b, a=1.0):
    return hg.ColorToRGBA32(hg.Color(r, g, b, a))


class WorkbenchHome:
    def __init__(self):
        rounded_font = Path(os.environ["WINDIR"]) / "Fonts" / "SIMYOU.TTF"
        face = "YouYuan" if rounded_font.is_file() else "Microsoft YaHei UI"
        self.ui = WorkbenchUI(face, height=30)
        self.title_font = WorkbenchUI(weight=700, height=42)
        self.focus = 0
        self.expanded = False

    def close(self):
        self.ui.close()
        self.title_font.close()

    def upload(self):
        self.ui.upload()
        self.title_font.upload()

    def rows(self, modes):
        demos = DEMO_ROWS if self.expanded else ()
        return (
            (0, modes[0], "拖动时间轴回看已录制的飞行轨迹"),
            (REALTIME, "实时演示", "选择单机飞行或双机演示"),
            *demos,
            (3, "人机对抗训练", "使用键盘操纵红机"),
            (4, modes[4], "通过自然语言下达飞行指令"),
        )

    def draw(self, resolution, modes, environment, error, commands):
        width, height = float(resolution.x), float(resolution.y)
        scale = max(0.20, min(1.5, width / 880, height / 900))
        left = max(16, width * 0.04)
        top = 149 * scale
        rows = self.rows(modes)
        pressed = False

        flags = (
            hg.ImGuiWindowFlags_NoTitleBar | hg.ImGuiWindowFlags_NoMove | hg.ImGuiWindowFlags_NoResize
            | hg.ImGuiWindowFlags_NoSavedSettings | hg.ImGuiWindowFlags_NoScrollbar
        )
        hg.ImGuiSetNextWindowPos(hg.Vec2(0, 0), hg.ImGuiCond_Always)
        hg.ImGuiSetNextWindowSize(hg.Vec2(width, height), hg.ImGuiCond_Always)
        hg.ImGuiPushStyleColor(hg.ImGuiCol_WindowBg, hg.Color(0, 0, 0, 0))
        visible, _ = hg.ImGuiBegin("Workbench home", True, flags)
        try:
            if visible:
                if hg.ImGuiIsWindowFocused():
                    choices = [row[0] for row in rows]
                    for command in commands:
                        if command == "enter":
                            pressed = True
                            break
                        direction = 1 if command == "down" else -1
                        self.focus = choices[(choices.index(self.focus) + direction) % len(choices)]
                art = hg.ImGuiGetWindowDrawList()
                self.draw_frame(art, width, height, left, scale)
                self.title_font.draw(art, hg.Vec2(left, top), APP_NAME, 42 * scale)

                y = top + 96 * scale
                art.AddLine(hg.Vec2(left, y), hg.Vec2(left + MENU_WIDTH * scale, y), color(1, 1, 1, 0.29))
                for mode, name, note in rows:
                    child = mode in (1, 2)
                    row_height = (42 if child else 76) * scale
                    if self.draw_row(art, mode, name, note, left, y, row_height, child, scale):
                        self.focus = mode
                        pressed = True
                    y += row_height

                environment = self.draw_scene_choice(environment, left, y + 23 * scale, scale)
                if error:
                    hg.ImGuiSetCursorScreenPos(hg.Vec2(left, y + 58 * scale))
                    hg.ImGuiSetWindowFontScale(1.15 * scale)
                    self.ui.text(error, wrap=True)
        finally:
            hg.ImGuiEnd()
            hg.ImGuiPopStyleColor()

        if pressed and self.focus is REALTIME:
            self.expanded = not self.expanded
            return None, environment
        return (self.focus if pressed else None), environment

    def draw_frame(self, art, width, height, left, scale):
        dark = color(0.035, 0.061, 0.082, 0.81)
        clear = color(0.035, 0.061, 0.082, 0.0)
        art.AddRectFilledMultiColor(hg.Vec2(0, 0), hg.Vec2(width * 0.73, height), dark, clear, clear, dark)
        bottom = color(0.025, 0.045, 0.059, 0.72)
        art.AddRectFilledMultiColor(hg.Vec2(0, height * 0.79), hg.Vec2(width, height), clear, clear, bottom, bottom)
        top = color(0.035, 0.061, 0.082, 0.44)
        art.AddRectFilledMultiColor(hg.Vec2(0, 0), hg.Vec2(width, 98 * scale), top, top, clear, clear)

        right = width - left
        tint = color(0.88, 0.92, 0.94)
        line = color(1, 1, 1, 0.22)
        small = 12 * scale
        self.ui.draw(art, hg.Vec2(left, 35 * scale), "HRL · FLIGHT SIMULATION WORKBENCH", small, tint)
        engine = "JSBSim 6-DOF  |  F-16"
        self.ui.draw(art, hg.Vec2(right - self.ui.width(engine, small), 35 * scale), engine, small, tint)
        art.AddLine(hg.Vec2(left, 64 * scale), hg.Vec2(right, 64 * scale), line)

        footer = height - 62 * scale
        art.AddLine(hg.Vec2(left, footer), hg.Vec2(right, footer), line)
        keys = "↑↓ 切换  ·  Enter 进入  ·  Esc 退出"
        self.ui.draw(art, hg.Vec2(right - self.ui.width(keys, 13 * scale), footer + 15 * scale),
                     keys, 13 * scale, tint)

    def draw_row(self, art, mode, name, note, x, y, height, child, scale):
        width = MENU_WIDTH * scale
        indent = (26 if child else 0) * scale
        hg.ImGuiSetCursorScreenPos(hg.Vec2(x + indent, y))
        pressed = hg.ImGuiInvisibleButton(f"##home_{mode}", hg.Vec2(width - indent, height))
        hovered = hg.ImGuiIsItemHovered()
        focused = self.focus == mode
        start, end = hg.Vec2(x + indent, y), hg.Vec2(x + width, y + height)
        accent = color(0.97, 0.73, 0.38)
        if focused or hovered:
            art.AddRectFilled(start, end, color(0.90, 0.81, 0.68, 0.12 if focused else 0.06))
        if focused:
            art.AddLine(hg.Vec2(start.x + 1, start.y + 9 * scale),
                        hg.Vec2(start.x + 1, end.y - 9 * scale), accent, max(1.0, 2 * scale))
        art.AddLine(hg.Vec2(start.x, end.y), end, accent if focused else color(1, 1, 1, 0.20))

        label_size = (20 if child else 25) * scale
        show_note = focused and not child
        label_y = y + (14 * scale if show_note else (height - label_size) * 0.5)
        text_x = start.x + 18 * scale
        tint = color(1, 1, 1) if focused or hovered else color(0.84, 0.90, 0.92)
        self.ui.draw(art, hg.Vec2(text_x, label_y), name, label_size, tint)
        if show_note:
            self.ui.draw(art, hg.Vec2(text_x, y + 46 * scale), note, 14 * scale, color(0.82, 0.88, 0.91))
        elif child:
            self.ui.draw(art, hg.Vec2(text_x + 59 * scale, y + 13 * scale), note,
                         13 * scale, color(0.75, 0.83, 0.85))
        if focused or hovered or mode is REALTIME:
            action = ("收起 ↑" if self.expanded else "展开 ↓") if mode is REALTIME else "进入 →"
            size = 14 * scale
            self.ui.draw(art, hg.Vec2(end.x - 10 * scale - self.ui.width(action, size),
                                      y + (height - size) * 0.5), action, size, accent)
        return pressed

    def draw_scene_choice(self, environment, left, y, scale):
        label = "场景"
        hg.ImGuiSetCursorScreenPos(hg.Vec2(left, y))
        hg.ImGuiSetWindowFontScale(1.15 * scale)
        hg.ImGuiPushItemWidth(146 * scale)
        hg.ImGuiPushStyleColor(hg.ImGuiCol_FrameBg, hg.Color(0.09, 0.16, 0.22, 0.88))
        hg.ImGuiPushStyleColor(hg.ImGuiCol_PopupBg, hg.Color(0.06, 0.11, 0.16, 0.98))
        try:
            _, environment = self.ui.combo(label, environment, ENVIRONMENTS, show_label=False, preview_label=label)
        finally:
            hg.ImGuiPopStyleColor(2)
            hg.ImGuiPopItemWidth()
        return environment
