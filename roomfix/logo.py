"""The roomfix logo: a modern loudspeaker on a dark acoustic tile, with an uneven room
response (subtle ghost curve) tamed into a smooth emerald-green target curve. At 24 pixels
and below, where the dual curves would blur together, the loudspeaker sends two crisp
emerald sound waves instead.

Drawn with numpy using analytic signed distance fields (no image library).
`python -m roomfix.logo <folder>` writes roomfix.ico (for roomfix.exe and the installer)
and logo.png."""
import struct
import sys
from pathlib import Path

import numpy as np

# Palette: deep charcoal-slate tile, crisp white speaker, luminous emerald correction,
# and a soft warm-amber ghost of the uncorrected room modes.
BG_TOP = np.array((28.0, 36.0, 40.0))
BG_BOTTOM = np.array((14.0, 19.0, 22.0))
GLOW = np.array((46.0, 196.0, 142.0))
RIM = np.array((120.0, 215.0, 180.0))
SPEAKER_TOP = np.array((206.0, 216.0, 212.0))
SPEAKER_BOT = np.array((148.0, 162.0, 158.0))
CURVE_LO = np.array((42.0, 196.0, 140.0))
CURVE_HI = np.array((110.0, 238.0, 188.0))
BEFORE = np.array((255.0, 128.0, 98.0))
GRID_COL = np.array((175.0, 200.0, 192.0))

ICO_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)


def _aa(sd, px):
    """Smooth anti-aliased coverage (0..1) from a signed distance field `sd` (<= 0 inside)."""
    t = np.clip(0.5 - sd / (1.15 * px), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _sd_round_box(x, y, cx, cy, hx, hy, r):
    dx = np.abs(x - cx) - (hx - r)
    dy = np.abs(y - cy) - (hy - r)
    return np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0)) + np.minimum(np.maximum(dx, dy), 0.0) - r


def _sd_segment(x, y, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    s = np.clip(((x - ax) * vx + (y - ay) * vy) / (vx * vx + vy * vy), 0.0, 1.0)
    return np.hypot(x - ax - s * vx, y - ay - s * vy)


def _sd_polygon(x, y, pts):
    """Exact signed distance to a convex/simple closed polygon (negative inside)."""
    d2 = np.full(x.shape, np.inf)
    inside = np.zeros(x.shape, bool)
    n = len(pts)
    for i in range(n):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % n]
        vx, vy = bx - ax, by - ay
        s = np.clip(((x - ax) * vx + (y - ay) * vy) / (vx * vx + vy * vy), 0.0, 1.0)
        d2 = np.minimum(d2, (x - ax - s * vx) ** 2 + (y - ay - s * vy) ** 2)
        cond = (ay > y) != (by > y)
        cross = (bx - ax) * (y - ay) / np.where(by == ay, 1e-12, by - ay) + ax
        inside ^= cond & (x < cross)
    return np.where(inside, -np.sqrt(d2), np.sqrt(d2))


def _sd_polyline(x, y, xs, ys, margin):
    """Unsigned distance to a polyline, evaluated only inside its bounding box."""
    box = ((x > xs.min() - margin) & (x < xs.max() + margin)
           & (y > ys.min() - margin) & (y < ys.max() + margin))
    px, py = x[box], y[box]
    d = np.full(px.shape, np.inf)
    for ax, ay, bx, by in zip(xs[:-1], ys[:-1], xs[1:], ys[1:]):
        vx, vy = bx - ax, by - ay
        s = np.clip(((px - ax) * vx + (py - ay) * vy) / (vx * vx + vy * vy), 0.0, 1.0)
        d = np.minimum(d, np.hypot(px - ax - s * vx, py - ay - s * vy))
    out = np.full(x.shape, np.inf)
    out[box] = d
    return out


def _blend(dst, color, alpha):
    a = np.clip(alpha, 0.0, 1.0)[..., None]
    return dst * (1.0 - a) + color * a


def _speaker_sd(x, y, small=False):
    """Signed distance to a clean rounded loudspeaker silhouette."""
    if small:
        # Slightly larger and bolder for 16-24 px legibility
        body = _sd_round_box(x, y, 0.21, 0.50, 0.10, 0.135, 0.042)
        cone = _sd_polygon(x, y, [(0.26, 0.365), (0.49, 0.21), (0.49, 0.79), (0.26, 0.635)]) - 0.036
    else:
        body = _sd_round_box(x, y, 0.205, 0.50, 0.075, 0.115, 0.032)
        cone = _sd_polygon(x, y, [(0.245, 0.39), (0.42, 0.25), (0.42, 0.75), (0.245, 0.61)]) - 0.026
    return np.minimum(body, cone)


def picture(size, full=False):
    """The logo as RGBA [size, size, 4] (uint8). full: the tile fills the square, for a
    phone's home screen, which rounds the corners itself."""
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size
    px = 1.0 / size
    small = size <= 24
    inset = 0.0 if small or full else 0.04
    radius = 0.0 if full else 0.22

    # 1. Tile background: dark slate gradient + subtle emerald studio glow + delicate rim
    if full:
        tile_sd = np.full(x.shape, -1.0)
        tile_a = np.ones(x.shape)
    else:
        tile_sd = _sd_round_box(x, y, 0.5, 0.5, 0.5 - inset, 0.5 - inset, radius)
        tile_a = _aa(tile_sd, px)

    shade = np.clip((y - inset) / max(1.0 - 2 * inset, 1e-6), 0.0, 1.0)[..., None]
    rgb = BG_TOP * (1.0 - shade) + BG_BOTTOM * shade

    # Soft emerald radial glow behind the corrected curve / waves
    glow_r = np.hypot((x - 0.66) * 1.15, (y - 0.50) * 1.15)
    rgb = _blend(rgb, GLOW, 0.20 * np.exp(-(glow_r / 0.42) ** 2))

    # Subtle inner top-edge rim highlight for tactile depth
    if not full and not small:
        rim = _aa(np.abs(tile_sd + 0.009) - 0.004, px) * np.clip(1.15 - y * 1.4, 0.14, 0.60)
        rgb = _blend(rgb, RIM, 0.38 * rim)

    # 2. Motif
    if small:
        # Loudspeaker + two crisp emerald sound-wave arcs
        spk_a = _aa(_speaker_sd(x, y, small=True), px)
        spk_col = SPEAKER_TOP * (1.0 - shade) + SPEAKER_BOT * shade
        rgb = _blend(rgb, spk_col, spk_a)

        ang = np.abs(np.arctan2(y - 0.50, x - 0.48))
        r = np.hypot(x - 0.48, y - 0.50)
        arc_max = 0.72
        for rad in (0.19, 0.35):
            # Rounded-cap arc distance
            a_clamped = np.clip(ang, 0.0, arc_max)
            cx = 0.48 + rad * np.cos(a_clamped)
            cy = 0.50 + rad * np.sin(a_clamped) * np.where(y >= 0.50, 1.0, -1.0)
            arc_d = np.hypot(x - cx, y - cy) - 0.044
            rgb = _blend(rgb, CURVE_HI, _aa(arc_d, px))
    else:
        # Subtle acoustic reference baseline (target 0 dB axis)
        axis_d = _sd_segment(x, y, 0.49, 0.50, 0.87, 0.50) - 0.006
        rgb = _blend(rgb, GRID_COL, 0.16 * _aa(axis_d, px))

        # Ghosted "before" room-mode curve (peaks & dips in warm coral)
        t = np.linspace(0.0, 1.0, 112)
        xs = 0.51 + 0.35 * t
        env = np.sin(np.pi * t) ** 0.65
        ys_before = 0.50 - 0.175 * np.sin(2.0 * np.pi * 1.5 * t) * env
        d_before = _sd_polyline(x, y, xs, ys_before, 0.04) - 0.016
        rgb = _blend(rgb, BEFORE, 0.56 * _aa(d_before, px))

        # Luminous emerald "after" (corrected) curve: gentle bass lift gliding smoothly flat
        ys_after = 0.50 - 0.042 * np.exp(-((t / 0.34) ** 2)) + 0.020 * t
        d_after = _sd_polyline(x, y, xs, ys_after, 0.09)
        # Soft emerald bloom under the corrected curve
        rgb = _blend(rgb, GLOW, 0.32 * np.exp(-((d_after / 0.050) ** 2)))
        curve_t = np.clip((x - 0.51) / 0.35, 0.0, 1.0)[..., None]
        curve_col = CURVE_LO * (1.0 - curve_t) + CURVE_HI * curve_t
        rgb = _blend(rgb, curve_col, _aa(d_after - 0.023, px))

        # Subtle soft drop shadow under the speaker
        sh_sd = _speaker_sd(x - 0.012, y - 0.018, small=False)
        rgb = _blend(rgb, np.array((4.0, 7.0, 8.0)), 0.40 * np.clip(1.0 - np.maximum(sh_sd, 0.0) / 0.045, 0.0, 1.0))

        # Crisp rounded white loudspeaker
        spk_sd = _speaker_sd(x, y, small=False)
        spk_shade = np.clip((y - 0.22) / 0.56, 0.0, 1.0)[..., None]
        spk_col = SPEAKER_TOP * (1.0 - spk_shade) + SPEAKER_BOT * spk_shade
        rgb = _blend(rgb, spk_col, _aa(spk_sd, px))

    rgb = np.clip(rgb, 0.0, 255.0)
    rgba = np.concatenate([rgb, (tile_a * 255.0)[..., None]], axis=-1)
    return rgba.round().clip(0, 255).astype(np.uint8)


def png(size, full=False):
    from .tray import _png
    return _png(picture(size, full))


def ico(sizes=ICO_SIZES):
    """Windows .ico with the logo in several sizes (PNG inside, as Windows Vista and later read)."""
    images = [png(s) for s in sizes]
    head, offset = struct.pack("<HHH", 0, 1, len(images)), 6 + 16 * len(images)
    for size, data in zip(sizes, images):
        head += struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    return head + b"".join(images)


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "roomfix.ico").write_bytes(ico())
    (folder / "logo.png").write_bytes(png(256))
    print("wrote", folder / "roomfix.ico", "and", folder / "logo.png")
