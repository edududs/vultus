"""Keeps our window out of screen captures (FR-02): `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`.

Windows 10 2004+ only; everywhere else each function reports why it cannot, and nothing raises (NFR-08).
"""

import ctypes
import os
import sys
from ctypes import wintypes
from functools import cache

WDA_NONE = 0x00
WDA_EXCLUDEFROMCAPTURE = 0x11
_MIN_BUILD = 19041  # Windows 10 2004, the first build that knows WDA_EXCLUDEFROMCAPTURE


def exclusion_support() -> str | None:
    """`None` when this system can exclude a window from capture, otherwise why not."""
    if sys.platform != "win32":
        return "not Windows"
    if sys.getwindowsversion().build < _MIN_BUILD:
        return f"needs Windows 10 2004 (build {_MIN_BUILD}) or later"
    return None


def find_own_window(title: str) -> int | None:
    """The top-level window of this process titled exactly `title`; another process's is never returned."""
    if exclusion_support() is not None:
        return None
    user32 = _user32()
    pid = os.getpid()
    found: list[int] = []

    def visit(hwnd: int | None, _: int) -> bool:
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if hwnd is None or owner.value != pid:
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        text = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, text, length + 1)
        if text.value != title:
            return True
        found.append(hwnd)
        return False  # stop enumerating

    user32.EnumWindows(_ENUM_WINDOWS_PROC(visit), 0)
    return found[0] if found else None


def exclude_from_capture(title: str) -> str | None:
    """Exclude our window `title` from screen captures. `None` on success, otherwise why it failed."""
    if (reason := exclusion_support()) is not None:
        return reason
    hwnd = find_own_window(title)
    if hwnd is None:
        return f"window {title!r} not found"
    if not _user32().SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE):
        return f"SetWindowDisplayAffinity failed: Windows error {ctypes.get_last_error()}"
    return None


def display_affinity(title: str) -> int | None:
    """The display affinity of our window `title`, or `None` when it cannot be read."""
    hwnd = find_own_window(title)
    if hwnd is None:
        return None
    affinity = wintypes.DWORD()
    if not _user32().GetWindowDisplayAffinity(hwnd, ctypes.byref(affinity)):
        return None
    return affinity.value


if sys.platform == "win32":
    _ENUM_WINDOWS_PROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    @cache
    def _user32() -> ctypes.WinDLL:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.EnumWindows.argtypes = [_ENUM_WINDOWS_PROC, wintypes.LPARAM]
        user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
        user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
        user32.GetWindowDisplayAffinity.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user32.GetWindowDisplayAffinity.restype = wintypes.BOOL
        return user32
