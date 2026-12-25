from __future__ import annotations

import ctypes
import os
from ctypes import wintypes

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_ABSOLUTE = 0x8000
LEFT_DOWN = MOUSEEVENTF_LEFTDOWN
LEFT_UP = MOUSEEVENTF_LEFTUP
_MOUSE_FLAGS = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE
_ULONG_PTR = ctypes.c_size_t


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("mi", _MOUSEINPUT)]


_user32: ctypes.WinDLL | None = None
if os.name == "nt":
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
    _user32.SendInput.restype = wintypes.UINT
    _user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    _user32.GetCursorPos.restype = wintypes.BOOL
    _user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    _user32.GetSystemMetrics.restype = ctypes.c_int


def enable_dpi_awareness() -> None:
    """Make screen coordinates physical pixels before creating any window."""
    if os.name != "nt":
        return
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except (AttributeError, OSError):
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except (AttributeError, OSError):
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except (AttributeError, OSError):
        pass


def to_absolute(value: float, extent: int) -> int:
    if extent <= 1:
        return 0
    bounded = min(max(float(value), 0.0), float(extent - 1))
    return int(round(bounded * 65535.0 / (extent - 1)))


class WinMouse:
    def __init__(self) -> None:
        if os.name != "nt" or _user32 is None:
            raise OSError("当前输入后端仅支持 Windows")
        self._user32 = _user32

    def size(self) -> tuple[int, int]:
        width = int(self._user32.GetSystemMetrics(0))
        height = int(self._user32.GetSystemMetrics(1))
        if width <= 1 or height <= 1:
            raise OSError("无法读取主显示器尺寸")
        return width, height

    def position(self) -> tuple[int, int]:
        point = wintypes.POINT()
        if not self._user32.GetCursorPos(ctypes.byref(point)):
            raise OSError(f"无法读取当前光标位置 (WinError {ctypes.get_last_error()})")
        return int(point.x), int(point.y)

    def _send_input(self, dx: int, dy: int, flags: int) -> None:
        event = _INPUT(type=0, mi=_MOUSEINPUT(dx=dx, dy=dy, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=0))
        sent = self._user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(_INPUT))
        if sent != 1:
            raise OSError(f"SendInput 失败 (WinError {ctypes.get_last_error()})")

    def _send_flags(self, flags: int) -> None:
        self._send_input(0, 0, flags)

    def move_to(self, x: float, y: float) -> None:
        width, height = self.size()
        self._send_input(to_absolute(x, width), to_absolute(y, height), _MOUSE_FLAGS)

    def button_down(self) -> None:
        self._send_flags(LEFT_DOWN)

    def button_up(self) -> None:
        self._send_flags(LEFT_UP)

    def click(self) -> None:
        try:
            self.button_down()
        finally:
            self.button_up()

    def release(self) -> None:
        self.button_up()
