"""Cheap change stamps for immutable inputs and their cached content digests."""

from __future__ import annotations

import os
from pathlib import Path


if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    class _FileBasicInfo(ctypes.Structure):
        _fields_ = [
            ("CreationTime", ctypes.c_int64),
            ("LastAccessTime", ctypes.c_int64),
            ("LastWriteTime", ctypes.c_int64),
            ("ChangeTime", ctypes.c_int64),
            ("FileAttributes", wintypes.DWORD),
        ]

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel.CreateFileW.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
    _kernel.CreateFileW.restype = wintypes.HANDLE
    _kernel.GetFileInformationByHandleEx.argtypes = (
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
    )
    _kernel.GetFileInformationByHandleEx.restype = wintypes.BOOL
    _kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    _kernel.CloseHandle.restype = wintypes.BOOL
    _INVALID_HANDLE = wintypes.HANDLE(-1).value
    _FILE_READ_ATTRIBUTES = 0x80
    _SHARE_READ_WRITE_DELETE = 0x07
    _OPEN_EXISTING = 3
    _FILE_BASIC_INFO = 0


def change_stamp(path: Path, stat: os.stat_result) -> int | None:
    """Return the filesystem's metadata change time, or None if unavailable.

    Windows Python versions can expose creation time as st_ctime. The native
    change time advances even when a correction restores the last-write time.
    The handle requests attributes only and permits concurrent replace/delete.
    """
    if os.name != "nt":
        return stat.st_ctime_ns
    handle = _kernel.CreateFileW(str(path), _FILE_READ_ATTRIBUTES, _SHARE_READ_WRITE_DELETE,
                                 None, _OPEN_EXISTING, 0, None)
    if handle == _INVALID_HANDLE:
        return None
    try:
        info = _FileBasicInfo()
        if _kernel.GetFileInformationByHandleEx(handle, _FILE_BASIC_INFO, ctypes.byref(info), ctypes.sizeof(info)):
            return int(info.ChangeTime) or None
        return None
    finally:
        _kernel.CloseHandle(handle)
