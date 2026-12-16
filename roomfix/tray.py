"""The supervisor's face on Windows: an icon in the notification area with a menu, the
volume keys of the keyboard, and a small on-screen volume display. Plain Win32, no extra
packages. Runs in its own thread of the supervisor process (`roomfix --engine`)."""
import ctypes
import logging
import os
import struct
import subprocess
import threading
import time
import zlib

from pathlib import Path

from . import __version__, config, corrections

log = logging.getLogger("roomfix.engine")
COLORS = {"on": (62, 206, 150), "muted": (245, 172, 54), "waiting": (240, 92, 92), "off": (192, 198, 204)}
STATE_INDEX = {"on": 0, "muted": 1, "waiting": 2, "off": 3}



def source_name(status):
    """The chosen source, when there is more than one to choose from: "TV App", or ""."""
    sources = status.get("sources") or {}
    return sources.get(status.get("source"), "") if len(sources) > 1 else ""


def summary(status):
    """(icon, text) for the state of the correction: icon is a key of COLORS."""
    if not status["enabled"]:
        return "off", "roomfix: correction switched off"
    name = "roomfix" + (f" ({source_name(status)})" if source_name(status) else "")
    waiting = [e["detail"] or e["device"] for e in status["engines"] if e["status"] == "waiting"]
    if waiting:
        return "waiting", f"{name}: waiting, " + "; ".join(waiting)
    silent = [e["detail"] for e in status["engines"] if e.get("signal") is False]
    if silent:
        return "waiting", f"{name}: " + "; ".join(silent)
    if status["mute"]:
        return "muted", f"{name}: muted ({status['volume']:.1f} dB)"
    return "on", f"{name}: {status['volume']:.1f} dB"


def correction_label(cid):
    try:
        name = corrections.get(cid).get("name")
    except ValueError:
        name = ""
    return "Correction: " + (name or "unnamed")


# ---- icons ---------------------------------------------------------------
def _picture(state, size):
    """A rounded loudspeaker as RGBA [size, size, 4] with a dark outline and soft shadow
    so every state reads clearly on both light and dark Windows taskbars."""
    import numpy as np
    from . import logo
    outline = np.array((12.,17.,20.))
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size
    px = 1.0 / size

    # Rounded loudspeaker filling the notification-area icon height (like Windows' own speaker),
    # leaving just enough margin for the crisp dark outline.
    body = logo._sd_round_box(x, y, 0.17, 0.50, 0.105, 0.165, 0.042)
    cone = logo._sd_polygon(x, y, [(0.22, 0.34), (0.48, 0.13), (0.48, 0.87), (0.22, 0.66)]) - 0.032
    shape = np.minimum(body, cone)

    if state in ("on", "waiting"):
        ang = np.abs(np.arctan2(y - 0.50, x - 0.47))
        arc_max = 0.78
        for rad in (0.22, 0.40):
            a = np.clip(ang, 0.0, arc_max)
            cx = 0.47 + rad * np.cos(a)
            cy = 0.50 + rad * np.sin(a) * np.where(y >= 0.50, 1.0, -1.0)
            shape = np.minimum(shape, np.hypot(x - cx, y - cy) - 0.044)
    else:
        d1 = logo._sd_segment(x, y, 0.62, 0.32, 0.90, 0.68) - 0.048
        d2 = logo._sd_segment(x, y, 0.62, 0.68, 0.90, 0.32) - 0.048
        shape = np.minimum(shape, np.minimum(d1, d2))

    # Crisp dark outline + subtle drop shadow for contrast on both light and dark taskbars
    outline_w = max(0.038, 1.05 * px)
    fill_a = logo._aa(shape, px)
    rim_a = logo._aa(shape - outline_w, px)
    sh_body = logo._sd_round_box(x - 0.015, y - 0.03, 0.17, 0.50, 0.105, 0.165, 0.042)
    sh_cone = logo._sd_polygon(x - 0.015, y - 0.03, [(0.22, 0.34), (0.48, 0.13), (0.48, 0.87), (0.22, 0.66)]) - 0.032
    sh_d = np.minimum(sh_body, sh_cone) - outline_w
    shadow_a = 0.32 * np.clip(1.0 - np.maximum(sh_d, 0.0) / max(0.06, 1.5 * px), 0.0, 1.0)

    # Subtle top-to-bottom shading on the colored fill
    base = np.array(COLORS[state], float)
    top_col = np.minimum(base * 1.12 + 12.0, 255.0)
    bot_col = base * 0.86
    shade = np.clip((y - 0.20) / 0.60, 0.0, 1.0)[..., None]
    fill_col = top_col * (1.0 - shade) + bot_col * shade

    # Composite in premultiplied alpha: shadow -> dark outline -> colored fill
    out_a = shadow_a
    out_rgb = outline * shadow_a[..., None]
    out_rgb = outline * rim_a[..., None] + out_rgb * (1.0 - rim_a[..., None])
    out_a = rim_a + out_a * (1.0 - rim_a)
    out_rgb = fill_col * fill_a[..., None] + out_rgb * (1.0 - fill_a[..., None])
    out_a = fill_a + out_a * (1.0 - fill_a)

    rgb = np.where(out_a[..., None] > 1e-6, out_rgb / np.maximum(out_a[..., None], 1e-6), 0.0)
    return np.concatenate([rgb, (out_a * 255.0)[..., None]], axis=-1).round().clip(0, 255).astype(np.uint8)


def _picture_bytes(state, size):
    """Straight RGBA bytes `[size * size * 4]` for a tray state, rendered in Rust when available."""
    from . import monitor
    raw = monitor.tray_icon_rgba(STATE_INDEX[state], size)
    if raw is not None:
        return raw
    return _picture(state, size).tobytes()


def _png_bytes(rgba, size):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    stride = size * 4
    rows = b"".join(b"\0" + rgba[y * stride:(y + 1) * stride] for y in range(size))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def _png(img):
    return _png_bytes(img.tobytes(), img.shape[0])


def icon_file(state, sizes=(16, 20, 24, 32, 48)):
    """Windows .ico data of the icon for a state."""
    images = [_png_bytes(_picture_bytes(state, s), s) for s in sizes]
    head, offset = struct.pack("<HHH", 0, 1, len(images)), 6 + 16 * len(images)
    for size, data in zip(sizes, images):
        head += struct.pack("<BBBBHHII", size, size, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    return head + b"".join(images)


# ---- Win32 ---------------------------------------------------------------
WM_DESTROY, WM_PAINT, WM_CLOSE, WM_TIMER, WM_COMMAND, WM_HOTKEY = 0x02, 0x0F, 0x10, 0x113, 0x111, 0x312
WM_LBUTTONUP, WM_RBUTTONUP, WM_APP = 0x202, 0x205, 0x8000
WM_ICON, WM_OSD = WM_APP + 1, WM_APP + 2
KEYS = {1: (0, 0xAF, 1.0), 2: (0, 0xAE, -1.0), 3: (0, 0xAD, None),  # id: (modifier, key, steps)
        4: (4, 0xAF, 0.5), 5: (4, 0xAE, -0.5)}                      # 4 = Shift
SOURCE_ITEMS = {"pc": "PC: what Windows plays", "tv_app": "TV App: what the TV's own apps play"}
MF_STRING, MF_GRAYED, MF_CHECKED, MF_POPUP, MF_SEPARATOR = 0, 1, 8, 0x10, 0x800


def _win32():
    from ctypes import wintypes as w
    u, s, g, k = (ctypes.WinDLL(n, use_last_error=True) for n in ("user32", "shell32", "gdi32", "kernel32"))
    lresult = ctypes.c_ssize_t
    proc = ctypes.WINFUNCTYPE(lresult, w.HWND, w.UINT, w.WPARAM, w.LPARAM)

    class WndClass(ctypes.Structure):
        _fields_ = [("style", w.UINT), ("proc", proc), ("cls_extra", ctypes.c_int), ("wnd_extra", ctypes.c_int),
                    ("instance", w.HINSTANCE), ("icon", w.HICON), ("cursor", w.HANDLE), ("background", w.HBRUSH),
                    ("menu", w.LPCWSTR), ("name", w.LPCWSTR)]

    class IconData(ctypes.Structure):
        _fields_ = [("size", w.DWORD), ("hwnd", w.HWND), ("id", w.UINT), ("flags", w.UINT), ("message", w.UINT),
                    ("icon", w.HICON), ("tip", w.WCHAR * 128), ("state", w.DWORD), ("state_mask", w.DWORD),
                    ("info", w.WCHAR * 256), ("version", w.UINT), ("info_title", w.WCHAR * 64),
                    ("info_flags", w.DWORD), ("guid", ctypes.c_byte * 16), ("balloon_icon", w.HICON)]

    class BitmapInfoHeader(ctypes.Structure):
        _fields_ = [("size", w.DWORD), ("width", w.LONG), ("height", w.LONG), ("planes", w.WORD),
                    ("bit_count", w.WORD), ("compression", w.DWORD), ("size_image", w.DWORD),
                    ("x_ppm", w.LONG), ("y_ppm", w.LONG), ("clr_used", w.DWORD), ("clr_important", w.DWORD)]

    class BlendFunction(ctypes.Structure):
        _fields_ = [("op", ctypes.c_ubyte), ("flags", ctypes.c_ubyte),
                    ("alpha", ctypes.c_ubyte), ("format", ctypes.c_ubyte)]

    def sig(lib, name, res, *args):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args

    P = ctypes.POINTER
    sig(k, "GetModuleHandleW", w.HMODULE, w.LPCWSTR)
    sig(u, "RegisterClassW", w.ATOM, P(WndClass))
    sig(u, "UnregisterClassW", w.BOOL, w.LPCWSTR, w.HINSTANCE)
    sig(u, "CreateWindowExW", w.HWND, w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID)
    sig(u, "DefWindowProcW", lresult, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
    sig(u, "DestroyWindow", w.BOOL, w.HWND)
    sig(u, "PostMessageW", w.BOOL, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
    sig(u, "GetMessageW", w.BOOL, P(w.MSG), w.HWND, w.UINT, w.UINT)
    sig(u, "TranslateMessage", w.BOOL, P(w.MSG))
    sig(u, "DispatchMessageW", lresult, P(w.MSG))
    sig(u, "PostQuitMessage", None, ctypes.c_int)
    sig(u, "RegisterWindowMessageW", w.UINT, w.LPCWSTR)
    sig(u, "SetTimer", ctypes.c_size_t, w.HWND, ctypes.c_size_t, w.UINT, w.LPVOID)
    sig(u, "KillTimer", w.BOOL, w.HWND, ctypes.c_size_t)
    sig(u, "RegisterHotKey", w.BOOL, w.HWND, ctypes.c_int, w.UINT, w.UINT)
    sig(u, "UnregisterHotKey", w.BOOL, w.HWND, ctypes.c_int)
    sig(u, "LoadImageW", w.HANDLE, w.HINSTANCE, w.LPCWSTR, w.UINT, ctypes.c_int, ctypes.c_int, w.UINT)
    sig(u, "DestroyIcon", w.BOOL, w.HICON)
    sig(u, "GetSystemMetrics", ctypes.c_int, ctypes.c_int)
    sig(u, "CreatePopupMenu", w.HMENU)
    sig(u, "AppendMenuW", w.BOOL, w.HMENU, w.UINT, ctypes.c_size_t, w.LPCWSTR)
    sig(u, "DestroyMenu", w.BOOL, w.HMENU)
    sig(u, "TrackPopupMenu", ctypes.c_int, w.HMENU, w.UINT, ctypes.c_int, ctypes.c_int, ctypes.c_int, w.HWND,
        w.LPVOID)
    sig(u, "SetForegroundWindow", w.BOOL, w.HWND)
    sig(u, "GetCursorPos", w.BOOL, P(w.POINT))
    sig(u, "SetWindowPos", w.BOOL, w.HWND, w.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, w.UINT)
    sig(u, "ShowWindow", w.BOOL, w.HWND, ctypes.c_int)
    sig(u, "GetDC", w.HDC, w.HWND)
    sig(u, "ReleaseDC", ctypes.c_int, w.HWND, w.HDC)
    sig(u, "UpdateLayeredWindow", w.BOOL, w.HWND, w.HDC, P(w.POINT), P(w.SIZE), w.HDC, P(w.POINT),
        w.DWORD, P(BlendFunction), w.DWORD)
    sig(u, "DrawTextW", ctypes.c_int, w.HDC, w.LPCWSTR, ctypes.c_int, P(w.RECT), w.UINT)
    sig(u, "GetDpiForSystem", w.UINT)
    try:  # Windows 10 1703 and later
        sig(u, "SetProcessDpiAwarenessContext", w.BOOL, w.HANDLE)
    except AttributeError:
        pass
    sig(g, "CreateCompatibleDC", w.HDC, w.HDC)
    sig(g, "DeleteDC", w.BOOL, w.HDC)
    sig(g, "CreateDIBSection", w.HBITMAP, w.HDC, P(BitmapInfoHeader), w.UINT, P(ctypes.c_void_p), w.HANDLE, w.DWORD)
    sig(g, "DeleteObject", w.BOOL, w.HANDLE)
    sig(g, "SelectObject", w.HANDLE, w.HDC, w.HANDLE)
    sig(g, "SetTextColor", w.DWORD, w.HDC, w.DWORD)
    sig(g, "SetBkMode", ctypes.c_int, w.HDC, ctypes.c_int)
    sig(g, "CreateFontW", w.HANDLE, *([ctypes.c_int] * 5), *([w.DWORD] * 8), w.LPCWSTR)
    sig(s, "Shell_NotifyIconW", w.BOOL, w.DWORD, P(IconData))
    return u, s, g, k, w, proc, WndClass, IconData, BitmapInfoHeader, BlendFunction


def _sharp(u):
    """Draw in the screen's own pixels. Python does not say that it can, so on a scaled
    screen (150 %, 250 %) Windows would draw the icon and the volume display at 100 % and
    enlarge them: blurred. Before the process makes its first window."""
    try:
        if u.SetProcessDpiAwarenessContext(ctypes.c_void_p(-2)):  # system aware
            return
    except AttributeError:
        pass
    try:
        u.SetProcessDPIAware()  # older Windows
    except AttributeError:
        pass


class Tray:
    def __init__(self, sup):
        self.sup, self.hwnd, self.ready = sup, None, threading.Event()
        self.osd = self.taskbar_created = self._osd_error = None
        self.thread = threading.Thread(target=self._guarded, daemon=True)
        sup.listeners.append(self._changed_elsewhere)

    def start(self):
        self.thread.start()

    def _changed_elsewhere(self):
        """The volume, mute or power was changed through the API (the phone page, a hotkey
        script): show it like a volume key does. Runs in the server's thread; the window's
        own thread draws."""
        if self.hwnd:
            self.u.PostMessageW(self.hwnd, WM_OSD, 0, 0)

    def close(self):
        """Remove the icon and give the volume keys back to Windows."""
        if self._changed_elsewhere in self.sup.listeners:
            self.sup.listeners.remove(self._changed_elsewhere)
        if self.ready.wait(5) and self.hwnd:
            self.u.PostMessageW(self.hwnd, WM_CLOSE, 0, 0)
            self.thread.join(3)

    def _guarded(self):
        try:
            self._run()
        except Exception:  # the correction must run even if the icon cannot be shown
            log.exception("tray icon failed")
        finally:
            self.ready.set()

    # ---- window thread -----------------------------------------------------
    def _run(self):
        (self.u, self.s, self.g, k, w, proc, WndClass, self.IconData,
         self.BitmapInfoHeader, self.BlendFunction) = _win32()
        u, self.w = self.u, w
        _sharp(u)
        self.instance = k.GetModuleHandleW(None)
        self.proc = proc(self._message)  # keep a reference: Windows calls it
        for name in ("roomfix-tray", "roomfix-osd"):
            cls = WndClass(proc=self.proc, instance=self.instance, name=name)
            u.RegisterClassW(ctypes.byref(cls))
        self.hwnd = u.CreateWindowExW(0, "roomfix-tray", "roomfix", 0, 0, 0, 0, 0, None, None, self.instance, None)
        # the volume display: layered per-pixel alpha, topmost, never takes focus, clicks pass through
        self.scale = (u.GetDpiForSystem() or 96) / 96
        self.osd = u.CreateWindowExW(0x08000000 | 0x80000 | 0x80 | 0x20 | 0x8, "roomfix-osd", "", 0x80000000,
                                     0, 0, 10, 10, None, None, self.instance, None)
        # ANTIALIASED_QUALITY (4): pure grayscale AA so luminance is exact alpha on a black DIB
        self.font = self.g.CreateFontW(int(-16.5 * self.scale), 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 4, 0, "Segoe UI")
        self.osd_text, self.osd_bar = "", None
        self._osd_label, self._osd_muted, self._osd_shown_bar = "", False, None
        self._osd_phase, self._osd_t0, self._osd_alpha = "hidden", 0.0, 0.0
        self._osd_last_show, self._osd_last_icon, self._osd_timer_on = 0.0, 0.0, False
        self._osd_surf = self._osd_mask_key = self._osd_mask = self._osd_rendered = None
        self.icons, self.shown, self.hot = {}, None, False
        self.source_seen = self.sup.status().get("source")
        self.switch_seen = self.sup.switched
        self.taskbar_created = u.RegisterWindowMessageW("TaskbarCreated")
        self._icon(add=True)
        self._refresh()
        u.SetTimer(self.hwnd, 1, 1000, None)
        self.ready.set()
        msg = w.MSG()
        while u.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            u.TranslateMessage(ctypes.byref(msg))
            u.DispatchMessageW(ctypes.byref(msg))
        self._osd_free_surface()
        if self.font:
            self.g.DeleteObject(self.font)
            self.font = None
        for hicon in self.icons.values():
            if hicon:
                u.DestroyIcon(hicon)
        self.icons.clear()
        # the classes point to this object's window procedure: an icon made later in the same
        # process must register its own, not call this one once it is gone
        for name in ("roomfix-tray", "roomfix-osd"):
            u.UnregisterClassW(name, self.instance)

    def _message(self, hwnd, msg, wparam, lparam):
        try:
            if hwnd == self.osd:
                return self.u.DefWindowProcW(hwnd, msg, wparam, lparam)
            elif msg == WM_ICON and lparam in (WM_LBUTTONUP, WM_RBUTTONUP):
                self._menu()
            elif msg == WM_HOTKEY and wparam in KEYS:
                steps = KEYS[wparam][2]
                self._act(lambda: self.sup.set_mute(sync=False) if steps is None
                          else self.sup.set_volume(delta=steps * self.sup.status()["step_db"], sync=False),
                          fast=steps is not None)
            elif msg == WM_OSD:
                err, self._osd_error = self._osd_error, None
                if err:
                    self._refresh()
                    self._show(err, None)
                else:
                    self._act(lambda: None)
            elif msg == WM_TIMER and wparam == 1:
                self._refresh()
            elif msg == WM_TIMER and wparam == 2:
                self._osd_tick()
            elif msg == self.taskbar_created:  # Explorer restarted: the icon is gone
                self.shown = None
                self._icon(add=True)
                self._refresh()
            elif msg == WM_CLOSE:
                self.u.KillTimer(hwnd, 2)
                self._keys(False)
                self.s.Shell_NotifyIconW(2, ctypes.byref(self._data()))
                self.u.DestroyWindow(self.osd)
                self.u.DestroyWindow(hwnd)
                return 0
            elif msg == WM_DESTROY:
                self.u.PostQuitMessage(0)
                return 0
        except Exception:
            log.exception("tray icon")
        return self.u.DefWindowProcW(hwnd, msg, wparam, lparam)

    # ---- icon ----------------------------------------------------------------
    def _data(self):
        data = self.IconData(hwnd=self.hwnd, id=1)
        data.size = ctypes.sizeof(data)
        return data

    def _icon(self, add=False):
        state, text = summary(self.sup.status())
        if (state, text) == self.shown and not add:
            return
        if state not in self.icons:
            size = self.u.GetSystemMetrics(49)  # small icon, in pixels of this screen (40 at 250 %)
            path = Path(__file__).with_name("icons") / f"icon_{state}.ico"
            if not path.is_file():
                path = config.data_dir() / path.name
                path.write_bytes(icon_file(state, sizes=(size,)))
            self.icons[state] = self.u.LoadImageW(None, str(path), 1, size, size, 0x10)
        data = self._data()
        data.flags, data.message, data.icon, data.tip = 1 | 2 | 4, WM_ICON, self.icons[state], text[:127]
        ok = self.s.Shell_NotifyIconW(0 if add else 1, ctypes.byref(data))
        if not ok and not add:
            ok = self.s.Shell_NotifyIconW(0, ctypes.byref(data))
        if ok:
            self.shown = (state, text)

    def _keys(self, want):
        """Take the volume keys of the keyboard, or give them back to Windows."""
        if want == self.hot:
            return
        self.hot = want
        for ident, (mod, key, _) in KEYS.items():
            if not want:
                self.u.UnregisterHotKey(self.hwnd, ident)
            elif not self.u.RegisterHotKey(self.hwnd, ident, mod, key):
                log.warning("volume key %#x is taken by another program", key)

    def _refresh(self):
        status = self.sup.status()
        self._keys(status["enabled"] and status["keys"])
        if self.shown is None:
            self._icon(add=True)  # the notification area was not ready before
        else:
            self._icon()

    def _act(self, action, show=True, fast=False):
        """Do something the user asked for, and show the new state."""
        action()
        now = time.monotonic()
        if not fast or now - self._osd_last_icon >= 0.25:
            self._osd_last_icon = now
            self._refresh()
        if show:
            status = self.sup.status()
            if status.get("source") != self.source_seen:  # switched: say to what
                self.source_seen = status.get("source")
                return self._show(f"Source: {source_name(status) or 'PC'}", None)
            if self.sup.switched != self.switch_seen:  # to a saved correction: say which
                self.switch_seen = self.sup.switched
                return self._show(correction_label(self.switch_seen[0]), None)
            if not status["enabled"]:
                return self._show("Correction switched off", None)
            level = (status["volume"] - status["min_db"]) / (status["max_db"] - status["min_db"])
            text = f"{status['volume']:.1f} dB"
            self._show(f"Muted ({text})" if status["mute"] else text, 0.0 if status["mute"] else level)

    def _use(self, cid):
        def work():
            try:
                self.sup.use_correction(cid)
            except (OSError, ValueError) as exc:
                log.warning("could not switch to the saved correction %s: %s", cid, exc)
                self._osd_error = "Could not switch the correction"
            if self.hwnd:
                self.u.PostMessageW(self.hwnd, WM_OSD, 0, 0)
        threading.Thread(target=work, daemon=True).start()

    # ---- menu ------------------------------------------------------------------
    def _menu(self):
        u, status = self.u, self.sup.status()
        on, step = status["enabled"], status["step_db"]
        actions, menus = {}, []

        def menu():
            menus.append(u.CreatePopupMenu())
            return menus[-1]

        def item(m, text, action=None, checked=False, enabled=True):
            ident = len(actions) + 1
            actions[ident] = action
            flags = MF_STRING | (MF_CHECKED if checked else 0) | (0 if enabled and action else MF_GRAYED)
            u.AppendMenuW(m, flags, ident, text)

        top, vol = menu(), menu()
        item(top, summary(status)[1])
        for eng in status["engines"] if on else []:
            item(top, f"    {eng['device'] or 'engine'}: {eng['detail'] or eng['status']}")
        u.AppendMenuW(top, MF_SEPARATOR, 0, None)
        sources = status.get("sources") or {}
        if len(sources) > 1:  # the TV App source is set up
            for name in sources:
                item(top, SOURCE_ITEMS.get(name, sources[name]),
                     lambda name=name: self._act(lambda: self.sup.set_source(name)), checked=status["source"] == name)
            u.AppendMenuW(top, MF_SEPARATOR, 0, None)
        saved = [e for e in corrections.presets() if config.is_pipeline_backend(e["backend"])]
        if any(e["name"] for e in saved):  # presets to choose from
            pick = menu()
            for e in saved:
                item(pick, e["name"] or "Unnamed (in use)", lambda cid=e["id"]: self._use(cid), checked=e["active"])
            u.AppendMenuW(top, MF_POPUP, pick, "Saved corrections")
        item(top, "Mute", lambda: self._act(self.sup.set_mute), checked=on and status["mute"], enabled=on)
        for db in (-10, -20, -30, -40):
            item(vol, f"{db} dB", lambda db=db: self._act(lambda: self.sup.set_volume(value=db)))
        u.AppendMenuW(vol, MF_SEPARATOR, 0, None)
        item(vol, f"+{step:g} dB", lambda: self._act(lambda: self.sup.set_volume(delta=step)))
        item(vol, f"−{step:g} dB", lambda: self._act(lambda: self.sup.set_volume(delta=-step)))
        u.AppendMenuW(top, MF_POPUP | (0 if on else MF_GRAYED), vol, "Volume")
        u.AppendMenuW(top, MF_SEPARATOR, 0, None)
        item(top, "Open roomfix", self._open_page)
        item(top, "Restart engines", lambda: self._act(self.sup.restart, show=False), enabled=on)
        u.AppendMenuW(top, MF_SEPARATOR, 0, None)
        item(top, "Correction on", lambda: self._act(self.sup.set_enabled), checked=on)
        item(top, "Volume keys set this volume", lambda: self._act(self.sup.set_keys, show=False),
             checked=status["keys"])
        item(top, "Start correction with Windows", self._toggle_autostart,
             checked=config.load().get("autostart", True))
        u.AppendMenuW(top, MF_SEPARATOR, 0, None)
        item(top, "Open log folder", lambda: os.startfile(config.data_dir()))
        item(top, f"Version {__version__}")
        item(top, "Stop correction and close", self._quit)
        point = self.w.POINT()
        u.GetCursorPos(ctypes.byref(point))
        u.SetForegroundWindow(self.hwnd)  # or the menu stays open when clicking elsewhere
        chosen = u.TrackPopupMenu(top, 0x100 | 0x20, point.x, point.y, 0, self.hwnd, None)  # returns the choice
        u.PostMessageW(self.hwnd, 0, 0, 0)
        u.DestroyMenu(top)
        if actions.get(chosen):
            actions[chosen]()

    def _toggle_autostart(self):
        from . import engine
        cfg = config.load()
        cfg["autostart"] = not cfg.get("autostart", True)
        config.save(cfg)
        try:
            engine.sync_autostart(cfg)
        except Exception:
            log.exception("could not update startup shortcut")
            return self._show("Could not update startup", None)
        self._show("Starts with Windows" if cfg["autostart"] else "Won't start with Windows", None)

    def _quit(self):
        """Stop the correction, close the tray icon, and shut down any background roomfix page."""
        self.sup.quit.set()
        from . import server
        threading.Thread(target=server.stop_page, daemon=True).start()

    @staticmethod
    def _open_page():
        """Open the roomfix page: starts roomfix, which points to a running one if there is."""
        from . import supervisor
        subprocess.Popen(supervisor.command(page=True), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=0x08000000, close_fds=True)  # no window

    # ---- on-screen display ---------------------------------------------------
    def _osd_free_surface(self):
        if self._osd_surf:
            _, _, hdc, hbmp, old_bmp, _ = self._osd_surf
            self.g.SelectObject(hdc, old_bmp)
            self.g.DeleteObject(hbmp)
            self.g.DeleteDC(hdc)
            self._osd_surf = None

    def _osd_surface(self, width, height):
        """Return a reusable top-down 32-bit BGRA DIB section `(w, h, hdc, hbmp, old, ptr)`."""
        if self._osd_surf and self._osd_surf[0] == width and self._osd_surf[1] == height:
            return self._osd_surf
        self._osd_free_surface()
        screen = self.u.GetDC(None)
        hdc = self.g.CreateCompatibleDC(screen)
        self.u.ReleaseDC(None, screen)
        bmi = self.BitmapInfoHeader(size=ctypes.sizeof(self.BitmapInfoHeader),
                                    width=width, height=-height, planes=1, bit_count=32, compression=0)
        bits = ctypes.c_void_p()
        hbmp = self.g.CreateDIBSection(hdc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
        old_bmp = self.g.SelectObject(hdc, hbmp)
        self._osd_surf = (width, height, hdc, hbmp, old_bmp, bits.value)
        return self._osd_surf

    def _osd_text_mask(self, label, lay):
        """Render `label` with grayscale GDI anti-aliasing into 1-byte-per-pixel mask bytes."""
        w, h = lay["w"], lay["h"]
        key = (label, w, h, lay["has_bar"])
        if self._osd_mask_key == key and self._osd_mask is not None:
            return self._osd_mask
        _, _, hdc, _, _, ptr = self._osd_surface(w, h)
        ctypes.memset(ptr, 0, h * w * 4)
        old = self.g.SelectObject(hdc, self.font)
        self.g.SetBkMode(hdc, 1)
        self.g.SetTextColor(hdc, 0xFFFFFF)
        l, t, r, b = lay["text_rect"]
        # DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS, right-aligned for volume readout, left for toast
        flags = 0x4 | 0x20 | 0x8000 | (0x2 if lay["has_bar"] else 0x0)
        self.u.DrawTextW(hdc, label, -1, ctypes.byref(self.w.RECT(l, t, r, b)), flags)
        self.g.SelectObject(hdc, old)
        mask = ctypes.string_at(ptr, h * w * 4)[1::4]
        self._osd_mask_key, self._osd_mask = key, mask
        return mask

    def _osd_measure_text(self, label):
        """Measure pixel width of `label` in the OSD font via `DrawTextW(DT_CALCRECT)`."""
        screen = self.u.GetDC(None)
        hdc = self.g.CreateCompatibleDC(screen)
        self.u.ReleaseDC(None, screen)
        old = self.g.SelectObject(hdc, self.font)
        rect = self.w.RECT(0, 0, 0, 0)
        self.u.DrawTextW(hdc, label, -1, ctypes.byref(rect), 0x400 | 0x20)  # DT_CALCRECT | DT_SINGLELINE
        self.g.SelectObject(hdc, old)
        self.g.DeleteDC(hdc)
        return rect.right - rect.left

    def _osd_present(self, alpha, y_offset):
        """Composite (only when content changed) and push to DWM via `UpdateLayeredWindow`."""
        from . import osd
        has_bar = self._osd_shown_bar is not None
        tw = None if has_bar else self._osd_measure_text(self._osd_label)
        lay = osd.layout(self._osd_label, has_bar, self.scale, text_width=tw)
        w, h = lay["w"], lay["h"]
        bar_key = None if not has_bar else round(self._osd_shown_bar, 4)
        render_key = (self._osd_label, bar_key, self._osd_muted, w, h)
        if self._osd_rendered != render_key:
            mask = self._osd_text_mask(self._osd_label, lay)
            bgra, _ = osd.render_osd_bytes(self._osd_label, self._osd_shown_bar, scale=self.scale,
                                           muted=self._osd_muted, text_mask=mask, text_width=tw)
            _, _, hdc, _, _, ptr = self._osd_surface(w, h)
            ctypes.memmove(ptr, bgra, len(bgra))
            self._osd_rendered = render_key
        else:
            _, _, hdc, _, _, _ = self._osd_surface(w, h)

        x = (self.u.GetSystemMetrics(0) - w) // 2
        base_y = self.u.GetSystemMetrics(1) - lay["card_h"] - lay["pad"] - int(round(92 * self.scale))
        y = int(round(base_y + y_offset))
        pt_dst = self.w.POINT(x, y)
        pt_src = self.w.POINT(0, 0)
        sz = self.w.SIZE(w, h)
        blend = self.BlendFunction(op=0, flags=0, alpha=int(round(max(0.0, min(1.0, alpha)) * 255)), format=1)
        screen = self.u.GetDC(None)
        self.u.UpdateLayeredWindow(self.osd, screen, ctypes.byref(pt_dst), ctypes.byref(sz),
                                   hdc, ctypes.byref(pt_src), 0, ctypes.byref(blend), 2)
        self.u.ReleaseDC(None, screen)
        self.u.SetWindowPos(self.osd, -1, 0, 0, 0, 0, 0x1 | 0x2 | 0x10 | 0x40)  # topmost, shown, no activate

    def _show(self, text, bar):
        self.osd_text, self.osd_bar = text, bar
        self._osd_muted = bar is not None and text.startswith("Muted")
        self._osd_label = "Muted" if self._osd_muted else text
        now = time.monotonic()
        rapid = (now - self._osd_last_show) < 0.16
        self._osd_last_show = now
        if bar is None:
            self._osd_shown_bar = None
        elif self._osd_shown_bar is None or self._osd_phase == "hidden" or rapid:
            # Immediate 1:1 tracking while holding a volume key; smooth glide on single taps
            self._osd_shown_bar = float(bar)

        if self._osd_phase == "hidden":
            self._osd_phase, self._osd_t0, self._osd_alpha = "in", now, 0.0
        elif self._osd_phase == "out":
            self._osd_phase = "in"
            self._osd_t0 = now - self._osd_alpha * 0.14
        elif self._osd_phase == "in":
            # Advance fade-in even if WM_TIMER is starved during continuous key auto-repeat
            t = min(1.0, (now - self._osd_t0) / 0.14)
            self._osd_alpha = 1.0 - (1.0 - t) ** 3
            if t >= 1.0:
                self._osd_phase, self._osd_t0, self._osd_alpha = "hold", now, 1.0
        elif self._osd_phase == "hold":
            self._osd_t0 = now
            self._osd_alpha = 1.0

        self._osd_present(max(self._osd_alpha, 0.12), (1.0 - self._osd_alpha) * 7.0 * self.scale)
        if not self._osd_timer_on:
            self._osd_timer_on = True
            self.u.SetTimer(self.hwnd, 2, 16, None)

    def _osd_tick(self):
        now = time.monotonic()
        # Smoothly glide the volume bar toward the target level
        if self.osd_bar is not None and self._osd_shown_bar is not None:
            diff = self.osd_bar - self._osd_shown_bar
            self._osd_shown_bar = self.osd_bar if abs(diff) < 0.002 else self._osd_shown_bar + diff * 0.38

        if self._osd_phase == "in":
            t = min(1.0, (now - self._osd_t0) / 0.14)
            eased = 1.0 - (1.0 - t) ** 3
            self._osd_alpha = eased
            self._osd_present(eased, (1.0 - eased) * 7.0 * self.scale)
            if t >= 1.0:
                self._osd_phase, self._osd_t0 = "hold", now
        elif self._osd_phase == "hold":
            self._osd_present(1.0, 0.0)
            if now - self._osd_t0 >= 1.45:
                self._osd_phase, self._osd_t0 = "out", now
        elif self._osd_phase == "out":
            t = min(1.0, (now - self._osd_t0) / 0.24)
            eased = 1.0 - t * t * (3.0 - 2.0 * t)
            self._osd_alpha = eased
            if t >= 1.0:
                self._osd_phase, self._osd_alpha, self._osd_timer_on = "hidden", 0.0, False
                self.u.KillTimer(self.hwnd, 2)
                self.u.ShowWindow(self.osd, 0)
            else:
                self._osd_present(eased, (1.0 - eased) * 4.0 * self.scale)
        else:
            self._osd_timer_on = False
            self.u.KillTimer(self.hwnd, 2)
