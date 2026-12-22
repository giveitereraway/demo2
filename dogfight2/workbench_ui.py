"""在 Harfang 的原生 ImGui 控件上绘制 Windows Unicode 字体。"""

from collections import deque
import ctypes
from ctypes import wintypes

import harfang as hg


FONT_HEIGHT = 24
GLYPH_PADDING = 8
ATLAS_SIZE = 512
FRAME_PADDING = 4


class HomeKeys:
    """接收首页的按键消息，避免漏掉两个渲染帧之间的短按。"""

    WM_KEYDOWN = 0x0100
    WM_KILLFOCUS = 0x0008
    WM_NCDESTROY = 0x0082
    KEY_COMMANDS = {0x26: "up", 0x28: "down", 0x0D: "enter", 0x1B: "exit"}
    SUBCLASS_PROC = ctypes.WINFUNCTYPE(
        ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM,
        wintypes.LPARAM, ctypes.c_size_t, ctypes.c_size_t,
    )

    def __init__(self, window, home_active):
        self.handle = hg.GetWindowHandle(window)
        self.home_active = home_active
        self.commands = deque()
        self.controls = ctypes.WinDLL("comctl32")
        self.controls.SetWindowSubclass.argtypes = [
            wintypes.HWND, self.SUBCLASS_PROC, ctypes.c_size_t, ctypes.c_size_t,
        ]
        self.controls.SetWindowSubclass.restype = wintypes.BOOL
        self.controls.RemoveWindowSubclass.argtypes = [wintypes.HWND, self.SUBCLASS_PROC, ctypes.c_size_t]
        self.controls.RemoveWindowSubclass.restype = wintypes.BOOL
        self.controls.DefSubclassProc.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        self.controls.DefSubclassProc.restype = ctypes.c_ssize_t
        self.callback = self.SUBCLASS_PROC(self.on_message)
        self.installed = bool(self.controls.SetWindowSubclass(self.handle, self.callback, 1, 0))

    def on_message(self, window, message, key, flags, _subclass, _data):
        if message == self.WM_NCDESTROY:
            self.close()
        elif message == self.WM_KILLFOCUS:
            self.commands.clear()
        elif message == self.WM_KEYDOWN and self.home_active() and key in self.KEY_COMMANDS:
            # 第 30 位表示按键已处于按下状态，避免按住回车时反复开合。
            if not flags & (1 << 30):
                self.commands.append(self.KEY_COMMANDS[key])
        return self.controls.DefSubclassProc(window, message, key, flags)

    def read(self):
        commands = tuple(self.commands)
        self.commands.clear()
        return commands

    def close(self):
        if self.installed:
            self.controls.RemoveWindowSubclass(self.handle, self.callback, 1)
            self.installed = False


class BitmapInfo(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD), ("width", wintypes.LONG), ("height", wintypes.LONG),
        ("planes", wintypes.WORD), ("bits", wintypes.WORD), ("compression", wintypes.DWORD),
        ("image_size", wintypes.DWORD), ("x_resolution", wintypes.LONG), ("y_resolution", wintypes.LONG),
        ("colors_used", wintypes.DWORD), ("colors_important", wintypes.DWORD),
    ]


class WindowsGlyphs:
    def __init__(self, face, weight, height):
        self.height = height
        self.cell = height + max(GLYPH_PADDING, height // 3)
        gdi = self.gdi = ctypes.WinDLL("gdi32")
        gdi.CreateCompatibleDC.argtypes = [wintypes.HDC]
        gdi.CreateCompatibleDC.restype = wintypes.HDC
        gdi.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.POINTER(BitmapInfo), wintypes.UINT,
                                        ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD]
        gdi.CreateDIBSection.restype = wintypes.HBITMAP
        gdi.CreateFontW.argtypes = [ctypes.c_int] * 5 + [wintypes.DWORD] * 8 + [wintypes.LPCWSTR]
        gdi.CreateFontW.restype = wintypes.HFONT
        gdi.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
        gdi.SelectObject.restype = wintypes.HGDIOBJ
        gdi.SetTextColor.argtypes = [wintypes.HDC, wintypes.DWORD]
        gdi.SetBkMode.argtypes = [wintypes.HDC, ctypes.c_int]
        gdi.TextOutW.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.LPCWSTR, ctypes.c_int]
        gdi.GetTextExtentPoint32W.argtypes = [wintypes.HDC, wintypes.LPCWSTR, ctypes.c_int,
                                              ctypes.POINTER(wintypes.SIZE)]
        gdi.DeleteObject.argtypes = [wintypes.HGDIOBJ]
        gdi.DeleteDC.argtypes = [wintypes.HDC]

        self.dc = gdi.CreateCompatibleDC(None)
        self.bits = ctypes.c_void_p()
        info = BitmapInfo(ctypes.sizeof(BitmapInfo), self.cell, -self.cell, 1, 32)
        self.bitmap = gdi.CreateDIBSection(self.dc, ctypes.byref(info), 0, ctypes.byref(self.bits), None, 0)
        self.font = gdi.CreateFontW(-height, 0, 0, 0, weight, 0, 0, 0, 1, 0, 0, 4, 0, face)
        self.original_bitmap = self.original_font = None
        if not self.dc or not self.bitmap or not self.font:
            self.close()
            raise OSError("无法创建 Windows 中文字体绘制资源。")
        self.original_bitmap = gdi.SelectObject(self.dc, self.bitmap)
        self.original_font = gdi.SelectObject(self.dc, self.font)
        gdi.SetTextColor(self.dc, 0xFFFFFF)
        gdi.SetBkMode(self.dc, 1)

    def render(self, character):
        length = 2 if ord(character) > 0xFFFF else 1
        size = wintypes.SIZE()
        self.gdi.GetTextExtentPoint32W(self.dc, character, length, ctypes.byref(size))
        ctypes.memset(self.bits, 0, self.cell * self.cell * 4)
        self.gdi.TextOutW(self.dc, 2, 0, character, length)
        # 等待 GDI 完成写入，再从白字黑底的位图提取透明度。
        self.gdi.GdiFlush()
        bitmap = ctypes.string_at(self.bits, self.cell * self.cell * 4)
        return min(self.cell - 4, max(1, size.cx)), bitmap[1::4]

    def close(self):
        if self.original_bitmap:
            self.gdi.SelectObject(self.dc, self.original_bitmap)
        if self.original_font:
            self.gdi.SelectObject(self.dc, self.original_font)
        if self.bitmap:
            self.gdi.DeleteObject(self.bitmap)
        if self.font:
            self.gdi.DeleteObject(self.font)
        if self.dc:
            self.gdi.DeleteDC(self.dc)


class GlyphPage:
    def __init__(self, cell):
        self.cell = cell
        self.columns = ATLAS_SIZE // cell
        self.texture = hg.CreateTexture(ATLAS_SIZE, ATLAS_SIZE, "工作台字体", 0, hg.TF_RGBA8)
        self.alpha = bytearray(ATLAS_SIZE * ATLAS_SIZE)
        self.count = 0
        self.dirty = False
        self.uploads = deque(maxlen=3)

    def add(self, bitmap):
        cell = self.cell
        row, column = divmod(self.count, self.columns)
        x, y = column * cell, row * cell
        for line in range(cell):
            dest = (y + line) * ATLAS_SIZE + x
            self.alpha[dest:dest + cell] = bitmap[line * cell:(line + 1) * cell]
        self.count += 1
        self.dirty = True
        return x, y

    def upload(self):
        if self.dirty:
            pixels = bytearray(b"\xff") * (ATLAS_SIZE * ATLAS_SIZE * 4)
            pixels[3::4] = self.alpha
            buffer = (ctypes.c_ubyte * len(pixels)).from_buffer(pixels)
            picture = hg.Picture()
            picture.CopyData(ctypes.addressof(buffer), ATLAS_SIZE, ATLAS_SIZE, hg.PF_RGBA32)
            # Harfang 在渲染线程中读取图像，上传后仍须保留像素内存。
            self.uploads.append(picture)
            hg.UpdateTextureFromPicture(self.texture, picture)
            self.dirty = False


class WorkbenchUI:
    def __init__(self, face="Microsoft YaHei UI", *, weight=400, height=FONT_HEIGHT):
        self.rasterizer = WindowsGlyphs(face, weight, height)
        self.pages = []
        self.glyphs = {}

    def close(self):
        self.rasterizer.close()

    def upload(self):
        for page in self.pages:
            page.upload()

    def glyph(self, character):
        if character not in self.glyphs:
            if not self.pages or self.pages[-1].count == self.pages[-1].columns**2:
                self.pages.append(GlyphPage(self.rasterizer.cell))
            advance, bitmap = self.rasterizer.render(character)
            page = self.pages[-1]
            x, y = page.add(bitmap)
            self.glyphs[character] = (advance, page.texture, x, y)
        return self.glyphs[character]

    def width(self, label, size):
        return sum(self.glyph(character)[0] for character in label) * size / self.rasterizer.height

    def draw(self, art, pos, label, size, tint=0xFFFFFFFF):
        scale = size / self.rasterizer.height
        cell = self.rasterizer.cell
        x, y = pos.x, pos.y
        for character in label:
            advance, texture, u, v = self.glyph(character)
            if not character.isspace():
                art.AddImage(texture, hg.Vec2(x - 2 * scale, y - 3 * scale),
                             hg.Vec2(x + (advance + 2) * scale, y + (cell - 3) * scale),
                             hg.Vec2(u / ATLAS_SIZE, v / ATLAS_SIZE),
                             hg.Vec2((u + advance + 4) / ATLAS_SIZE, (v + cell) / ATLAS_SIZE), tint)
            x += advance * scale

    def text(self, label, wrap=False, *, tint=0xFFFFFFFF):
        size = hg.ImGuiGetFontSize()
        available = max(1, hg.ImGuiGetContentRegionAvail().x) if wrap else float("inf")
        for paragraph in label.split("\n"):
            start, width = 0, 0.0
            for index, character in enumerate(paragraph):
                advance = self.glyph(character)[0] * size / self.rasterizer.height
                if width + advance > available and index > start:
                    self.text_line(paragraph[start:index], size, width, tint)
                    start, width = index, 0.0
                width += advance
            self.text_line(paragraph[start:], size, width, tint)

    def text_line(self, label, size, width, tint):
        self.draw(hg.ImGuiGetWindowDrawList(), hg.ImGuiGetCursorScreenPos(), label, size, tint)
        hg.ImGuiDummy(hg.Vec2(width, size))

    def button(self, label, width=0, *, tint=0xFFFFFFFF):
        size = hg.ImGuiGetFontSize()
        label_width = self.width(label, size)
        pressed = hg.ImGuiButton("##" + label, hg.Vec2(max(width, label_width + 16), size + 2 * FRAME_PADDING))
        pos, item = hg.ImGuiGetItemRectMin(), hg.ImGuiGetItemRectSize()
        self.draw(hg.ImGuiGetWindowDrawList(), hg.Vec2(pos.x + (item.x - label_width) / 2, pos.y + FRAME_PADDING),
                  label, size, tint)
        return pressed

    def combo(self, label, current, choices, *, show_label=True, preview_label=None):
        size = hg.ImGuiGetFontSize()
        art, pos = hg.ImGuiGetWindowDrawList(), hg.ImGuiGetCursorScreenPos()
        field_width = hg.ImGuiCalcItemWidth()
        changed = False
        hg.ImGuiPushStyleVar(hg.ImGuiStyleVar_FramePadding, hg.Vec2(6, FRAME_PADDING))
        try:
            if hg.ImGuiBeginCombo("##" + label, ""):
                try:
                    for index, option in enumerate(choices):
                        if hg.ImGuiSelectable(f"##{index}", current == index, 0, hg.Vec2(0, size + 4)):
                            changed = True
                        start = hg.ImGuiGetItemRectMin()
                        self.draw(hg.ImGuiGetWindowDrawList(), hg.Vec2(start.x + 4, start.y + 4), option, size)
                        if current == index:
                            hg.ImGuiSetItemDefaultFocus()
                        if changed:
                            current = index
                            break
                finally:
                    hg.ImGuiEndCombo()
        finally:
            hg.ImGuiPopStyleVar()
        art.PushClipRect(pos, hg.Vec2(pos.x + max(0, field_width - size - 2 * FRAME_PADDING),
                                     pos.y + size + 2 * FRAME_PADDING), True)
        preview = choices[current] if preview_label is None else preview_label
        self.draw(art, hg.Vec2(pos.x + 6, pos.y + FRAME_PADDING), preview, size)
        art.PopClipRect()
        if show_label:
            hg.ImGuiSameLine()
            self.text(label)
        return changed, current
