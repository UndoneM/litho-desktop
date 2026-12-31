"""Use the OS caption and hit testing so snap, resize and keyboard commands stay native."""
import sys
from PySide6 import QtCore as C, QtWidgets as W, QtGui as G

CAPTION = "#112d43"
TEXT = "#f0f8ff"


def colorref(hex_color):
    color = G.QColor(hex_color)
    return color.red() | (color.green() << 8) | (color.blue() << 16)


class NativeCaptions(C.QObject):
    """Apply only to our own top-level Qt windows. Keep system colors in high contrast."""

    def __init__(self, app):
        import ctypes as ct
        from ctypes import wintypes as win
        super().__init__(app)
        self.dwm = ct.WinDLL("dwmapi").DwmSetWindowAttribute
        self.dwm.argtypes = [win.HWND, win.DWORD, ct.c_void_p, win.DWORD]
        self.dwm.restype = ct.c_long
        self.spi = ct.WinDLL("user32").SystemParametersInfoW
        self.spi.argtypes = [win.UINT, win.UINT, ct.c_void_p, win.UINT]
        self.spi.restype = win.BOOL

    def apply(self, widget):
        import ctypes as ct

        class HighContrast(ct.Structure):
            _fields_ = [("size", ct.c_uint), ("flags", ct.c_uint), ("scheme", ct.c_void_p)]

        contrast = HighContrast()
        contrast.size = ct.sizeof(contrast)
        if not self.spi(0x0042, contrast.size, ct.byref(contrast), 0):
            return
        hwnd = int(widget.winId())
        # DWMWA_CAPTION_COLOR / DWMWA_TEXT_COLOR / DWMWA_BORDER_COLOR
        for key, color in ((35, CAPTION), (36, TEXT), (34, "#365468")):
            value = ct.c_uint32(0xffffffff if contrast.flags & 1 else colorref(color))
            if self.dwm(hwnd, key, ct.byref(value), ct.sizeof(value)) != 0:
                return

    def eventFilter(self, obj, event):
        if (event.type() in (C.QEvent.Show, C.QEvent.WindowActivate, C.QEvent.ThemeChange)
                and isinstance(obj, (W.QMainWindow, W.QDialog)) and obj.isWindow()
                and obj.windowHandle() is not None
                and not obj.testAttribute(C.Qt.WA_DontShowOnScreen)):
            self.apply(obj)
        return False


def install(app):
    if (sys.platform != "win32" or app.platformName() != "windows"
            or sys.getwindowsversion().build < 22000 or hasattr(app, "_captions")):
        return
    try:
        app._captions = NativeCaptions(app)
        app.installEventFilter(app._captions)
    except (OSError, AttributeError):
        # A system without DWM should still launch with ordinary window frames.
        return
