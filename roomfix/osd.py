"""Apple-inspired translucent glass on-screen display (OSD) for roomfix.

Delegates rasterization and caching to native Rust (`osd_render_v1` in `roomfix_monitor.dll`)
when available so `--engine` never imports NumPy or OpenBLAS (~500 MB commit saved), with
an analytical NumPy fallback when running without the compiled DLL.
"""
from functools import lru_cache


def layout(text, has_bar, scale=1.0, text_width=None):
    """Compute pixel geometry for the floating pill HUD at the given DPI `scale`."""
    k = float(scale)
    pad = int(round(18 * k))
    if has_bar:
        card_w = int(round(328 * k))
        card_h = int(round(62 * k))
    else:
        if text_width is not None:
            est_w = text_width / k + 66.0
        else:
            est_w = 84.0 + len(text) * 8.6
        card_w = int(round(max(168.0, min(420.0, est_w)) * k))
        card_h = int(round(48 * k))
    w, h = card_w + 2 * pad, card_h + 2 * pad
    cy = pad + card_h * 0.5
    if has_bar:
        track_l = pad + 64.0 * k
        track_r = pad + 230.0 * k
        track_r_px = 5.0 * k
        text_rect = (int(round(pad + 234.0 * k)), pad, int(round(pad + card_w - 20.0 * k)), pad + card_h)
        icon_cx = pad + 35.0 * k
    else:
        track_l = track_r = track_r_px = 0.0
        text_rect = (int(round(pad + 42.0 * k)), pad, int(round(pad + card_w - 22.0 * k)), pad + card_h)
        icon_cx = pad + 26.0 * k
    return {
        "w": w, "h": h, "pad": pad, "card_w": card_w, "card_h": card_h, "cy": cy,
        "radius": card_h * 0.5, "scale": k, "has_bar": has_bar,
        "icon_cx": icon_cx, "track_l": track_l, "track_r": track_r, "track_r_px": track_r_px,
        "text_rect": text_rect,
    }


def _accent_kind(text):
    low = text.lower()
    if "could not" in low or "error" in low or "fail" in low:
        return 1
    if "switched off" in low or "won't" in low:
        return 2
    return 0


def _mask_to_bytes(text_mask):
    if text_mask is None:
        return None
    if isinstance(text_mask, (bytes, bytearray, memoryview)):
        return bytes(text_mask)
    import numpy as np
    return np.clip(np.asarray(text_mask, dtype=np.float32) * 255.0, 0.0, 255.0).round().astype(np.uint8).tobytes()


def render_osd_bytes(text, bar, scale=1.0, muted=False, text_mask=None, text_width=None):
    """Render premultiplied BGRA pill into `(bytes, layout_dict)` without requiring NumPy."""
    from . import monitor
    has_bar = bar is not None
    lay = layout(text, has_bar, scale, text_width=text_width)
    mask_bytes = _mask_to_bytes(text_mask)
    raw = monitor.osd_render(
        bar, lay["scale"], muted, _accent_kind(text),
        lay["w"], lay["h"], lay["pad"], lay["card_w"], lay["card_h"],
        mask_bytes, lay["text_rect"],
    )
    if raw is not None:
        return raw, lay
    arr = _render_osd_numpy(text, bar, scale=scale, muted=muted, text_mask=text_mask, text_width=text_width)
    return arr.tobytes(), lay


def render_osd(text, bar, scale=1.0, muted=False, text_mask=None, text_width=None):
    """Render the Apple-style OSD pill as premultiplied BGRA `uint8 [h, w, 4]`."""
    import numpy as np
    raw, lay = render_osd_bytes(text, bar, scale=scale, muted=muted, text_mask=text_mask, text_width=text_width)
    return np.frombuffer(raw, dtype=np.uint8).reshape(lay["h"], lay["w"], 4).copy()


# ---- NumPy fallback (used only if roomfix_monitor.dll is absent) -------------
@lru_cache(maxsize=12)
def _glass_base(w, h, pad, card_w, card_h, has_bar, scale_key):
    import numpy as np
    from . import logo
    k = scale_key / 100.0
    y, x = np.mgrid[0:h, 0:w].astype(np.float64) + 0.5
    cx, cy, r = pad + card_w * 0.5, pad + card_h * 0.5, card_h * 0.5
    card_sd = logo._sd_round_box(x, y, cx, cy, card_w * 0.5, card_h * 0.5, r)
    sh_amb = logo._sd_round_box(x, y, cx, cy + 5.0 * k, card_w * 0.5, card_h * 0.5, r)
    sh_con = logo._sd_round_box(x, y, cx, cy + 1.5 * k, card_w * 0.5, card_h * 0.5, r)
    amb_a = 0.38 * np.exp(-((np.maximum(sh_amb, 0.0) / max(10.5 * k, 1.0)) ** 1.75))
    con_a = 0.28 * np.exp(-((np.maximum(sh_con, 0.0) / max(3.2 * k, 1.0)) ** 1.6))
    sh_a = np.clip(amb_a + con_a * (1.0 - amb_a), 0.0, 0.58)
    card_a = logo._aa(card_sd, 1.0)
    dst_a = sh_a * (1.0 - card_a)
    dst_rgb = np.zeros((h, w, 3), dtype=np.float64)
    t_y = np.clip((y - pad) / max(card_h, 1.0), 0.0, 1.0)
    top, bot = np.array((34.0, 41.0, 44.0)), np.array((18.0, 22.0, 25.0))
    body_rgb = top * (1.0 - t_y[..., None]) + bot * t_y[..., None]
    sheen = (np.clip(1.0 - t_y * 2.1, 0.0, 1.0) ** 1.8 * 0.055)[..., None]
    body_rgb = body_rgb * (1.0 - sheen) + 255.0 * sheen
    rim_s = ((0.26 * np.clip(1.15 - t_y * 1.45, 0.0, 1.0) + 0.07)
             * logo._aa(np.abs(card_sd + 0.75 * k) - 0.55 * k, 1.0))[..., None]
    body_rgb = body_rgb * (1.0 - rim_s) + 255.0 * rim_s
    outer = np.clip(logo._aa(np.abs(card_sd - 0.35 * k) - 0.45 * k, 1.0) * 0.22, 0.0, 1.0)
    dst_rgb = dst_rgb * (1.0 - outer[..., None])
    dst_a = outer + dst_a * (1.0 - outer)
    ca = np.clip(card_a * 0.87, 0.0, 1.0)
    dst_rgb = body_rgb * ca[..., None] + dst_rgb * (1.0 - ca[..., None])
    dst_a = ca + dst_a * (1.0 - ca)
    track_sd = None
    if has_bar:
        tl, tr, tr_r = pad + 64.0 * k, pad + 230.0 * k, 5.0 * k
        track_sd = np.hypot(x - np.clip(x, tl + tr_r, tr - tr_r), y - cy) - tr_r
        ta = np.clip(logo._aa(track_sd, 1.0) * (0.12 - 0.03 * np.clip((cy - y) / max(tr_r, 1.0), 0.0, 1.0)), 0.0, 1.0)
        dst_rgb = 255.0 * ta[..., None] + dst_rgb * (1.0 - ta[..., None])
        dst_a = ta + dst_a * (1.0 - ta)
        tr_rim = np.clip(logo._aa(np.abs(track_sd + 0.4 * k) - 0.4 * k, 1.0) * 0.07, 0.0, 1.0)
        dst_rgb = 255.0 * tr_rim[..., None] + dst_rgb * (1.0 - tr_rim[..., None])
        dst_a = tr_rim + dst_a * (1.0 - tr_rim)
    return dst_rgb.astype(np.float32), dst_a.astype(np.float32), card_a.astype(np.float32), (
        None if track_sd is None else track_sd.astype(np.float32)), x.astype(np.float32), y.astype(np.float32)


def _render_osd_numpy(text, bar, scale=1.0, muted=False, text_mask=None, text_width=None):
    import numpy as np
    from . import logo
    has_bar = bar is not None
    lay = layout(text, has_bar, scale, text_width=text_width)
    w, h, pad, card_w, card_h, cy, k = (
        lay["w"], lay["h"], lay["pad"], lay["card_w"], lay["card_h"], lay["cy"], lay["scale"]
    )
    dst_rgb, dst_a, card_mask, track_sd, x, y = _glass_base(w, h, pad, card_w, card_h, has_bar, int(round(k * 100)))
    dst_rgb, dst_a = dst_rgb.copy(), dst_a.copy()

    def over(dr, da, sr, sa):
        a = np.clip(sa, 0.0, 1.0)
        return sr * a[..., None] + dr * (1.0 - a[..., None]), a + da * (1.0 - a)

    if has_bar:
        level = float(np.clip(bar, 0.0, 1.0))
        tl, tr, tr_r = lay["track_l"], lay["track_r"], lay["track_r_px"]
        span = max(tr - tl, 1.0)
        if not muted and level > 0.002:
            fill_end = tl + tr_r + level * max(span - 2.0 * tr_r, 0.0)
            fill_sd = np.maximum(track_sd, x - (tl + level * span) if level * span < 2.0 * tr_r
                                 else np.hypot(x - np.clip(x, tl + tr_r, fill_end), y - cy) - tr_r)
            fill_a = logo._aa(fill_sd, 1.0)
            t_x = np.clip((x - tl) / max(level * span, 1.0), 0.0, 1.0)[..., None]
            lo, mid, hi = np.array((34., 184., 126.), np.float32), np.array((62., 214., 154.), np.float32), np.array((122., 244., 192.), np.float32)
            grad = np.where(t_x < 0.65, lo + (mid - lo) * (t_x / 0.65), mid + (hi - mid) * ((t_x - 0.65) / 0.35))
            dst_rgb, dst_a = over(dst_rgb, dst_a, grad, fill_a)
    else:
        cols = (np.array((62., 214., 154.), np.float32), np.array((242., 108., 96.), np.float32), np.array((168., 180., 186.), np.float32))
        dot_a = logo._aa(np.hypot(x - lay["icon_cx"], y - cy) - 4.6 * k, 1.0)
        dst_rgb, dst_a = over(dst_rgb, dst_a, cols[_accent_kind(text)], dot_a)

    if text_mask is not None:
        m = np.frombuffer(text_mask, dtype=np.uint8).reshape(h, w).astype(np.float32) / 255.0 if isinstance(text_mask, (bytes, bytearray)) else np.asarray(text_mask, np.float32)
        l, t, r, b = [max(0, min(lim, v)) for v, lim in zip(lay["text_rect"], (w, h, w, h))]
        t_col = np.array((246., 178., 62.) if (has_bar and muted) else (244., 248., 246.), np.float32)
        dst_rgb[t:b, l:r], dst_a[t:b, l:r] = over(dst_rgb[t:b, l:r], dst_a[t:b, l:r], t_col, np.clip(m[t:b, l:r], 0.0, 1.0))

    bgra = np.empty((h, w, 4), dtype=np.uint8)
    for ci, ch in enumerate((2, 1, 0)):
        bgra[..., ci] = np.clip(dst_rgb[..., ch], 0.0, 255.0).round().astype(np.uint8)
    bgra[..., 3] = np.clip(dst_a * 255.0, 0.0, 255.0).round().astype(np.uint8)
    bgra[..., :3] = np.minimum(bgra[..., :3], bgra[..., 3:4])
    return bgra
