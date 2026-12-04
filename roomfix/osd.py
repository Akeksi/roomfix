"""Apple-inspired translucent glass on-screen display (OSD) for roomfix.

Rendered analytically with numpy signed distance fields (zero external GUI or image
dependencies) into premultiplied 32-bit BGRA bitmaps suitable for Win32
`UpdateLayeredWindow`. Static glass card layers are cached by `(size, mode)` so
volume-key animation frames composite in a few milliseconds.
"""
from functools import lru_cache

import numpy as np

from . import logo

# Luminous emerald accent (matching roomfix's brand palette) on dark frosted glass
GLASS_TOP = np.array((34.0, 41.0, 44.0))
GLASS_BOT = np.array((18.0, 22.0, 25.0))
GLASS_ALPHA = 0.87

EMERALD_LO = np.array((34.0, 184.0, 126.0))
EMERALD_MID = np.array((62.0, 214.0, 154.0))
EMERALD_HI = np.array((122.0, 244.0, 192.0))
EMERALD_GLOW = np.array((56.0, 210.0, 150.0))

AMBER = np.array((246.0, 178.0, 62.0))
AMBER_GLOW = np.array((245.0, 172.0, 54.0))
CORAL = np.array((242.0, 108.0, 96.0))
MUTED_SLATE = np.array((168.0, 180.0, 186.0))
SPEAKER_COL = np.array((236.0, 244.0, 240.0))
TEXT_COL = np.array((244.0, 248.0, 246.0))


def _over(dst_rgb, dst_a, src_rgb, src_a):
    """Porter-Duff `src over dst` in premultiplied alpha."""
    a = np.clip(src_a, 0.0, 1.0)
    a3 = a[..., None]
    out_rgb = src_rgb * a3 + dst_rgb * (1.0 - a3)
    out_a = a + dst_a * (1.0 - a)
    return out_rgb, out_a


def _sd_capsule(x, y, x0, x1, cy, r):
    """Signed distance to a horizontal capsule (pill) from x0 to x1 with radius r."""
    cx = np.clip(x, x0, x1)
    return np.hypot(x - cx, y - cy) - r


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


@lru_cache(maxsize=12)
def _glass_base(w, h, pad, card_w, card_h, has_bar, scale_key):
    """Cached premultiplied `(rgb, alpha, card_sd, track_sd)` of the dark frosted glass pill."""
    k = scale_key / 100.0
    y, x = np.mgrid[0:h, 0:w].astype(np.float64) + 0.5
    cx = pad + card_w * 0.5
    cy = pad + card_h * 0.5
    r = card_h * 0.5

    card_sd = logo._sd_round_box(x, y, cx, cy, card_w * 0.5, card_h * 0.5, r)

    # 1. Two-layer Apple-style drop shadow (soft ambient + tight contact)
    sh_amb_sd = logo._sd_round_box(x, y, cx, cy + 5.0 * k, card_w * 0.5, card_h * 0.5, r)
    sh_con_sd = logo._sd_round_box(x, y, cx, cy + 1.5 * k, card_w * 0.5, card_h * 0.5, r)
    amb_a = 0.38 * np.exp(-((np.maximum(sh_amb_sd, 0.0) / max(10.5 * k, 1.0)) ** 1.75))
    con_a = 0.28 * np.exp(-((np.maximum(sh_con_sd, 0.0) / max(3.2 * k, 1.0)) ** 1.6))
    sh_a = np.clip(amb_a + con_a * (1.0 - amb_a), 0.0, 0.58)
    # Only render shadow outside the glass body so translucent glass stays crisp and clean
    outside = 1.0 - logo._aa(card_sd, 1.0)
    dst_a = sh_a * outside
    dst_rgb = np.zeros((h, w, 3), dtype=np.float64)

    # 2. Translucent obsidian-slate glass body with vertical gradient
    card_a = logo._aa(card_sd, 1.0)
    t_y = np.clip((y - pad) / max(card_h, 1.0), 0.0, 1.0)
    body_rgb = GLASS_TOP * (1.0 - t_y[..., None]) + GLASS_BOT * t_y[..., None]

    # Delicate upper-half frosted glass sheen
    sheen = np.clip(1.0 - t_y * 2.1, 0.0, 1.0) ** 1.8 * 0.055
    body_rgb = body_rgb * (1.0 - sheen[..., None]) + 255.0 * sheen[..., None]

    # 3. Crisp 1px Apple-style specular glass rim (brighter along top curve)
    rim_band = logo._aa(np.abs(card_sd + 0.75 * k) - 0.55 * k, 1.0)
    rim_strength = (0.26 * np.clip(1.15 - t_y * 1.45, 0.0, 1.0) + 0.07) * rim_band
    body_rgb = body_rgb * (1.0 - rim_strength[..., None]) + 255.0 * rim_strength[..., None]

    # Subtle outer dark hairline for contrast on very light wallpapers
    outer_line = logo._aa(np.abs(card_sd - 0.35 * k) - 0.45 * k, 1.0) * 0.22
    dst_rgb, dst_a = _over(dst_rgb, dst_a, np.zeros((h, w, 3)), outer_line)
    dst_rgb, dst_a = _over(dst_rgb, dst_a, body_rgb, card_a * GLASS_ALPHA)

    track_sd = None
    if has_bar:
        tl, tr, tr_r = pad + 64.0 * k, pad + 230.0 * k, 5.0 * k
        track_sd = _sd_capsule(x, y, tl + tr_r, tr - tr_r, cy, tr_r)
        track_a = logo._aa(track_sd, 1.0)
        # Recessed translucent track with subtle inner shadow at top
        inner_top = np.clip((cy - y) / max(tr_r, 1.0), 0.0, 1.0)
        trough_rgb = np.full((h, w, 3), 255.0)
        trough_a = track_a * (0.12 - 0.03 * inner_top)
        dst_rgb, dst_a = _over(dst_rgb, dst_a, trough_rgb, trough_a)
        # Hairline rim around the track
        t_rim = logo._aa(np.abs(track_sd + 0.4 * k) - 0.4 * k, 1.0) * 0.07
        dst_rgb, dst_a = _over(dst_rgb, dst_a, np.full((h, w, 3), 255.0), t_rim)

    return (dst_rgb.astype(np.float32), dst_a.astype(np.float32),
            logo._aa(card_sd, 1.0).astype(np.float32),
            None if track_sd is None else track_sd.astype(np.float32),
            x.astype(np.float32), y.astype(np.float32))


def _draw_speaker(x, y, cx, cy, k, level, muted):
    """Return `(speaker_rgb, speaker_a)` for a crisp Apple-style rounded loudspeaker."""
    # Normalize into local icon space [-0.5, 0.5] of a 24*k box
    s = 24.0 * k
    ux = (x - cx) / s + 0.5
    uy = (y - cy) / s + 0.5
    px = 1.0 / s

    # Slightly shifted left to leave room for 3 concentric sound-wave arcs
    body = logo._sd_round_box(ux, uy, 0.21, 0.50, 0.095, 0.145, 0.042)
    cone = logo._sd_polygon(ux, uy, [(0.25, 0.355), (0.48, 0.17), (0.48, 0.83), (0.25, 0.645)]) - 0.030
    spk_sd = np.minimum(body, cone)
    spk_a = logo._aa(spk_sd, px)

    if muted:
        # Clean rounded cross beside the speaker cone
        d1 = logo._sd_segment(ux, uy, 0.62, 0.35, 0.88, 0.65) - 0.040
        d2 = logo._sd_segment(ux, uy, 0.62, 0.65, 0.88, 0.35) - 0.040
        cross_a = logo._aa(np.minimum(d1, d2), px)
        out_rgb = np.zeros(x.shape + (3,), dtype=np.float64)
        out_a = np.zeros(x.shape, dtype=np.float64)
        out_rgb, out_a = _over(out_rgb, out_a, AMBER * 0.92, spk_a * 0.88)
        out_rgb, out_a = _over(out_rgb, out_a, AMBER, cross_a)
        return out_rgb, out_a

    # Dynamic arcs: 0 at silence, 1 low, 2 mid, 3 high
    n_arcs = 0 if level <= 0.01 else (1 if level <= 0.34 else (2 if level <= 0.68 else 3))
    ang = np.abs(np.arctan2(uy - 0.50, ux - 0.47))
    arc_radii = (0.17, 0.30, 0.43)
    arc_spans = (0.64, 0.70, 0.74)

    out_rgb = np.zeros(x.shape + (3,), dtype=np.float64)
    out_a = np.zeros(x.shape, dtype=np.float64)
    out_rgb, out_a = _over(out_rgb, out_a, SPEAKER_COL, spk_a)

    for idx, (rad, span) in enumerate(zip(arc_radii, arc_spans)):
        a_clamped = np.clip(ang, 0.0, span)
        ax = 0.47 + rad * np.cos(a_clamped)
        ay = 0.50 + rad * np.sin(a_clamped) * np.where(uy >= 0.50, 1.0, -1.0)
        arc_d = np.hypot(ux - ax, uy - ay) - 0.036
        arc_a = logo._aa(arc_d, px)
        if idx < n_arcs:
            out_rgb, out_a = _over(out_rgb, out_a, EMERALD_HI, arc_a * 0.96)
        else:
            out_rgb, out_a = _over(out_rgb, out_a, SPEAKER_COL, arc_a * 0.20)
    return out_rgb, out_a


def _status_accent(text):
    low = text.lower()
    if "could not" in low or "error" in low or "fail" in low:
        return CORAL
    if "switched off" in low or "won't" in low:
        return MUTED_SLATE
    return EMERALD_MID


def render_osd(text, bar, scale=1.0, muted=False, text_mask=None, text_width=None):
    """Render the Apple-style OSD pill as premultiplied BGRA `uint8 [h, w, 4]`.

    `bar`: float in `[0.0, 1.0]` for volume mode, or `None` for status toast mode.
    `text_mask`: optional `float32/float64 [h, w]` anti-aliased coverage mask in `[0, 1]`
    for the label text (produced by GDI on Windows or left `None` in headless tests).
    """
    has_bar = bar is not None
    lay = layout(text, has_bar, scale, text_width=text_width)
    w, h, pad, card_w, card_h, cy, k = (
        lay["w"], lay["h"], lay["pad"], lay["card_w"], lay["card_h"], lay["cy"], lay["scale"]
    )
    scale_key = int(round(k * 100))
    base_rgb, base_a, card_mask, track_sd, x, y = _glass_base(w, h, pad, card_w, card_h, has_bar, scale_key)
    dst_rgb = base_rgb.copy()
    dst_a = base_a.copy()

    if has_bar:
        level = float(np.clip(bar, 0.0, 1.0))
        tl, tr, tr_r = lay["track_l"], lay["track_r"], lay["track_r_px"]
        span = max(tr - tl, 1.0)

        # Soft ambient glow inside the dark glass card (emerald when active, warm amber when muted)
        if muted:
            glow_r = np.hypot((x - lay["icon_cx"]) / (55.0 * k), (y - cy) / (34.0 * k))
            dst_rgb, dst_a = _over(dst_rgb, dst_a, AMBER_GLOW, card_mask * 0.10 * np.exp(-(glow_r ** 2)))
        else:
            tip_x = tl + level * span
            glow_cx = tl + max(0.25, level) * span * 0.55
            glow_r = np.hypot((x - glow_cx) / (95.0 * k), (y - cy) / (36.0 * k))
            ambient = 0.08 + 0.07 * level
            dst_rgb, dst_a = _over(dst_rgb, dst_a, EMERALD_GLOW, card_mask * ambient * np.exp(-(glow_r ** 2)))

            if level > 0.002:
                # Active emerald capsule fill clipped cleanly inside the rounded track
                fill_end = tl + tr_r + level * max(span - 2.0 * tr_r, 0.0)
                if level * span < 2.0 * tr_r:
                    fill_sd = np.maximum(track_sd, x - (tl + level * span))
                else:
                    fill_sd = np.maximum(track_sd, _sd_capsule(x, y, tl + tr_r, fill_end, cy, tr_r))
                fill_a = logo._aa(fill_sd, 1.0)

                # Soft luminous emerald bloom around the active bar & tip
                bar_bloom = np.exp(-((np.maximum(fill_sd, 0.0) / max(9.0 * k, 1.0)) ** 1.8)) * 0.24
                tip_bloom = np.exp(-(((x - tip_x) ** 2 + (y - cy) ** 2) / max((14.0 * k) ** 2, 1.0))) * 0.20
                dst_rgb, dst_a = _over(dst_rgb, dst_a, EMERALD_GLOW, card_mask * (bar_bloom + tip_bloom))

                # Rich horizontal emerald gradient + glossy upper sheen
                t_x = np.clip((x - tl) / max(level * span, 1.0), 0.0, 1.0)
                grad = np.where(
                    t_x[..., None] < 0.65,
                    EMERALD_LO + (EMERALD_MID - EMERALD_LO) * (t_x[..., None] / 0.65),
                    EMERALD_MID + (EMERALD_HI - EMERALD_MID) * ((t_x[..., None] - 0.65) / 0.35),
                )
                t_bar_y = np.clip((y - (cy - tr_r)) / max(2.0 * tr_r, 1.0), 0.0, 1.0)
                gloss = np.clip(1.0 - t_bar_y * 2.2, 0.0, 1.0) ** 1.6 * 0.26
                fill_rgb = grad * (1.0 - gloss[..., None]) + 255.0 * gloss[..., None]
                dst_rgb, dst_a = _over(dst_rgb, dst_a, fill_rgb, fill_a)

        # Crisp speaker icon on the left (evaluated only inside its tight bounding box)
        half = int(round(16.0 * k))
        ix0, ix1 = max(0, int(round(lay["icon_cx"])) - half), min(w, int(round(lay["icon_cx"])) + half)
        iy0, iy1 = max(0, int(round(cy)) - half), min(h, int(round(cy)) + half)
        spk_rgb, spk_a = _draw_speaker(x[iy0:iy1, ix0:ix1], y[iy0:iy1, ix0:ix1], lay["icon_cx"], cy, k, level, muted)
        a3 = spk_a[..., None]
        dst_rgb[iy0:iy1, ix0:ix1] = spk_rgb + dst_rgb[iy0:iy1, ix0:ix1] * (1.0 - a3)
        dst_a[iy0:iy1, ix0:ix1] = spk_a + dst_a[iy0:iy1, ix0:ix1] * (1.0 - spk_a)
    else:
        # Status toast pill: glowing accent dot on the left
        accent = _status_accent(text)
        dot_x = lay["icon_cx"]
        dot_r = 4.6 * k
        dot_d = np.hypot(x - dot_x, y - cy) - dot_r
        # Soft ambient halo around dot
        halo = np.exp(-((np.maximum(dot_d, 0.0) / max(11.0 * k, 1.0)) ** 1.7)) * 0.32
        dst_rgb, dst_a = _over(dst_rgb, dst_a, accent, card_mask * halo)
        # Glossy dot
        dot_a = logo._aa(dot_d, 1.0)
        dot_hi = np.clip(1.0 - np.hypot(x - (dot_x - 1.2 * k), y - (cy - 1.4 * k)) / max(dot_r * 1.4, 1.0), 0.0, 1.0)
        dot_rgb = accent * (1.0 - 0.35 * dot_hi[..., None]) + 255.0 * (0.35 * dot_hi[..., None])
        dst_rgb, dst_a = _over(dst_rgb, dst_a, dot_rgb, dot_a)

    # Composite crisp anti-aliased text mask if supplied
    if text_mask is not None:
        t_col = AMBER if (has_bar and muted) else TEXT_COL
        dst_rgb, dst_a = _over(dst_rgb, dst_a, t_col, np.clip(text_mask, 0.0, 1.0))

    # Convert premultiplied RGB + A -> premultiplied BGRA uint8 for Win32 UpdateLayeredWindow
    bgra = np.empty((h, w, 4), dtype=np.uint8)
    bgra[..., 0] = np.clip(dst_rgb[..., 2], 0.0, 255.0).round().astype(np.uint8)
    bgra[..., 1] = np.clip(dst_rgb[..., 1], 0.0, 255.0).round().astype(np.uint8)
    bgra[..., 2] = np.clip(dst_rgb[..., 0], 0.0, 255.0).round().astype(np.uint8)
    bgra[..., 3] = np.clip(dst_a * 255.0, 0.0, 255.0).round().astype(np.uint8)
    return bgra
