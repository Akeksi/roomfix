//! Native SDF glass OSD and tray icon rasterizer (zero NumPy/OpenBLAS footprint in tray/engine).
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

const GLASS_TOP: [f32; 3] = [34.0, 41.0, 44.0];
const GLASS_BOT: [f32; 3] = [18.0, 22.0, 25.0];
const GLASS_ALPHA: f64 = 0.87;

const EMERALD_LO: [f32; 3] = [34.0, 184.0, 126.0];
const EMERALD_MID: [f32; 3] = [62.0, 214.0, 154.0];
const EMERALD_HI: [f32; 3] = [122.0, 244.0, 192.0];
const EMERALD_GLOW: [f32; 3] = [56.0, 210.0, 150.0];

const AMBER: [f32; 3] = [246.0, 178.0, 62.0];
const AMBER_GLOW: [f32; 3] = [245.0, 172.0, 54.0];
const CORAL: [f32; 3] = [242.0, 108.0, 96.0];
const MUTED_SLATE: [f32; 3] = [168.0, 180.0, 186.0];
const SPEAKER_COL: [f32; 3] = [236.0, 244.0, 240.0];
const TEXT_COL: [f32; 3] = [244.0, 248.0, 246.0];

#[inline]
fn aa(sd: f64, px: f64) -> f64 {
    let t = (0.5 - sd / (1.15 * px)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn sd_round_box(x: f64, y: f64, cx: f64, cy: f64, hx: f64, hy: f64, r: f64) -> f64 {
    let dx = (x - cx).abs() - (hx - r);
    let dy = (y - cy).abs() - (hy - r);
    dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0) - r
}

#[inline]
fn sd_segment(x: f64, y: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let vx = bx - ax;
    let vy = by - ay;
    let s = (((x - ax) * vx + (y - ay) * vy) / (vx * vx + vy * vy)).clamp(0.0, 1.0);
    (x - ax - s * vx).hypot(y - ay - s * vy)
}

#[inline]
fn sd_capsule(x: f64, y: f64, x0: f64, x1: f64, cy: f64, r: f64) -> f64 {
    let cx = x.clamp(x0, x1);
    (x - cx).hypot(y - cy) - r
}

fn sd_polygon(x: f64, y: f64, pts: &[(f64, f64)]) -> f64 {
    let mut d2 = f64::INFINITY;
    let mut inside = false;
    let n = pts.len();
    for i in 0..n {
        let (ax, ay) = pts[i];
        let (bx, by) = pts[(i + 1) % n];
        let vx = bx - ax;
        let vy = by - ay;
        let s = (((x - ax) * vx + (y - ay) * vy) / (vx * vx + vy * vy)).clamp(0.0, 1.0);
        let dx = x - ax - s * vx;
        let dy = y - ay - s * vy;
        let seg_d2 = dx * dx + dy * dy;
        if seg_d2 < d2 {
            d2 = seg_d2;
        }
        let cond = (ay > y) != (by > y);
        if cond {
            let denom = if (by - ay).abs() < 1e-12 { 1e-12 } else { by - ay };
            let cross = (bx - ax) * (y - ay) / denom + ax;
            if x < cross {
                inside = !inside;
            }
        }
    }
    let d = d2.sqrt();
    if inside { -d } else { d }
}

#[inline]
fn over(dst_rgb: [f32; 3], dst_a: f32, src_rgb: [f32; 3], src_a: f32) -> ([f32; 3], f32) {
    let a = src_a.clamp(0.0, 1.0);
    let inv = 1.0 - a;
    (
        [
            src_rgb[0] * a + dst_rgb[0] * inv,
            src_rgb[1] * a + dst_rgb[1] * inv,
            src_rgb[2] * a + dst_rgb[2] * inv,
        ],
        a + dst_a * inv,
    )
}

#[derive(Clone)]
struct CachedBase {
    rgb: Vec<[f32; 3]>,
    alpha: Vec<f32>,
    card_mask: Vec<f32>,
    track_sd: Vec<f32>,
}

#[derive(Clone)]
struct CachedSprite {
    rgb: Vec<[f32; 3]>,
    alpha: Vec<f32>,
}

#[derive(Default)]
struct OsdCache {
    bases: HashMap<(usize, usize, usize, usize, usize, bool, i32), CachedBase>,
    sprites: HashMap<(usize, i32, u32, bool), CachedSprite>,
}

fn cache() -> &'static Mutex<OsdCache> {
    static CACHE: OnceLock<Mutex<OsdCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(OsdCache::default()))
}

fn build_base(
    w: usize,
    h: usize,
    pad: usize,
    card_w: usize,
    card_h: usize,
    has_bar: bool,
    scale_key: i32,
) -> CachedBase {
    let k = scale_key as f64 / 100.0;
    let cy = pad as f64 + card_h as f64 * 0.5;
    let cx = pad as f64 + card_w as f64 * 0.5;
    let r = card_h as f64 * 0.5;
    let tl = pad as f64 + 64.0 * k;
    let tr = pad as f64 + 230.0 * k;
    let tr_r = 5.0 * k;

    let n = w * h;
    let mut rgb = vec![[0.0_f32; 3]; n];
    let mut alpha = vec![0.0_f32; n];
    let mut card_mask = vec![0.0_f32; n];
    let mut track_sd = if has_bar { vec![0.0_f32; n] } else { Vec::new() };

    for row in 0..h {
        let y = row as f64 + 0.5;
        let t_y = ((y - pad as f64) / (card_h.max(1) as f64)).clamp(0.0, 1.0);
        let sheen = (1.0 - t_y * 2.1).clamp(0.0, 1.0).powf(1.8) * 0.055;
        let rim_coeff = 0.26 * (1.15 - t_y * 1.45).clamp(0.0, 1.0) + 0.07;
        let base_r = GLASS_TOP[0] as f64 * (1.0 - t_y) + GLASS_BOT[0] as f64 * t_y;
        let base_g = GLASS_TOP[1] as f64 * (1.0 - t_y) + GLASS_BOT[1] as f64 * t_y;
        let base_b = GLASS_TOP[2] as f64 * (1.0 - t_y) + GLASS_BOT[2] as f64 * t_y;
        let sheened_r = base_r * (1.0 - sheen) + 255.0 * sheen;
        let sheened_g = base_g * (1.0 - sheen) + 255.0 * sheen;
        let sheened_b = base_b * (1.0 - sheen) + 255.0 * sheen;
        let inner_top = if has_bar {
            ((cy - y) / tr_r.max(1.0)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        for col in 0..w {
            let x = col as f64 + 0.5;
            let idx = row * w + col;
            let card_sd = sd_round_box(x, y, cx, cy, card_w as f64 * 0.5, card_h as f64 * 0.5, r);
            let card_a = aa(card_sd, 1.0);
            card_mask[idx] = card_a as f32;

            let sh_amb_sd = sd_round_box(
                x,
                y,
                cx,
                cy + 5.0 * k,
                card_w as f64 * 0.5,
                card_h as f64 * 0.5,
                r,
            );
            let sh_con_sd = sd_round_box(
                x,
                y,
                cx,
                cy + 1.5 * k,
                card_w as f64 * 0.5,
                card_h as f64 * 0.5,
                r,
            );
            let amb_a = 0.38 * (-((sh_amb_sd.max(0.0) / (10.5 * k).max(1.0)).powf(1.75))).exp();
            let con_a = 0.28 * (-((sh_con_sd.max(0.0) / (3.2 * k).max(1.0)).powf(1.6))).exp();
            let sh_a = (amb_a + con_a * (1.0 - amb_a)).clamp(0.0, 0.58);

            let mut dst_a = (sh_a * (1.0 - card_a)) as f32;
            let mut dst_rgb = [0.0_f32; 3];

            let outer_line = (aa((card_sd - 0.35 * k).abs() - 0.45 * k, 1.0) * 0.22) as f32;
            (dst_rgb, dst_a) = over(dst_rgb, dst_a, [0.0, 0.0, 0.0], outer_line);

            let rim_band = aa((card_sd + 0.75 * k).abs() - 0.55 * k, 1.0);
            let rim_s = rim_coeff * rim_band;
            let body_rgb = [
                (sheened_r * (1.0 - rim_s) + 255.0 * rim_s) as f32,
                (sheened_g * (1.0 - rim_s) + 255.0 * rim_s) as f32,
                (sheened_b * (1.0 - rim_s) + 255.0 * rim_s) as f32,
            ];
            (dst_rgb, dst_a) = over(dst_rgb, dst_a, body_rgb, (card_a * GLASS_ALPHA) as f32);

            if has_bar {
                let tsd = sd_capsule(x, y, tl + tr_r, tr - tr_r, cy, tr_r);
                track_sd[idx] = tsd as f32;
                let ta = aa(tsd, 1.0);
                let trough_a = (ta * (0.12 - 0.03 * inner_top)) as f32;
                (dst_rgb, dst_a) = over(dst_rgb, dst_a, [255.0, 255.0, 255.0], trough_a);
                let t_rim = (aa((tsd + 0.4 * k).abs() - 0.4 * k, 1.0) * 0.07) as f32;
                (dst_rgb, dst_a) = over(dst_rgb, dst_a, [255.0, 255.0, 255.0], t_rim);
            }
            rgb[idx] = dst_rgb;
            alpha[idx] = dst_a;
        }
    }

    CachedBase {
        rgb,
        alpha,
        card_mask,
        track_sd,
    }
}

fn build_sprite(box_size: usize, scale_key: i32, n_arcs: u32, muted: bool) -> CachedSprite {
    let k = scale_key as f64 / 100.0;
    let s = 24.0 * k;
    let half = box_size as f64 * 0.5;
    let px = 1.0 / s;
    let cone_pts = [(0.25, 0.355), (0.48, 0.17), (0.48, 0.83), (0.25, 0.645)];
    let arc_radii = [0.17_f64, 0.30, 0.43];
    let arc_spans = [0.64_f64, 0.70, 0.74];

    let n = box_size * box_size;
    let mut rgb = vec![[0.0_f32; 3]; n];
    let mut alpha = vec![0.0_f32; n];

    for row in 0..box_size {
        let y = row as f64 + 0.5;
        let uy = (y - half) / s + 0.5;
        for col in 0..box_size {
            let x = col as f64 + 0.5;
            let ux = (x - half) / s + 0.5;
            let idx = row * box_size + col;

            let body = sd_round_box(ux, uy, 0.21, 0.50, 0.095, 0.145, 0.042);
            let cone = sd_polygon(ux, uy, &cone_pts) - 0.030;
            let spk_a = aa(body.min(cone), px) as f32;

            let mut out_rgb = [0.0_f32; 3];
            let mut out_a = 0.0_f32;

            if muted {
                let d1 = sd_segment(ux, uy, 0.62, 0.35, 0.88, 0.65) - 0.040;
                let d2 = sd_segment(ux, uy, 0.62, 0.65, 0.88, 0.35) - 0.040;
                let cross_a = aa(d1.min(d2), px) as f32;
                let amber_dim = [AMBER[0] * 0.92, AMBER[1] * 0.92, AMBER[2] * 0.92];
                (out_rgb, out_a) = over(out_rgb, out_a, amber_dim, spk_a * 0.88);
                (out_rgb, out_a) = over(out_rgb, out_a, AMBER, cross_a);
            } else {
                (out_rgb, out_a) = over(out_rgb, out_a, SPEAKER_COL, spk_a);
                let ang = (uy - 0.50).atan2(ux - 0.47).abs();
                let sgn = if uy >= 0.50 { 1.0 } else { -1.0 };
                for (i, (&rad, &span)) in arc_radii.iter().zip(arc_spans.iter()).enumerate() {
                    let ac = ang.clamp(0.0, span);
                    let ax = 0.47 + rad * ac.cos();
                    let ay = 0.50 + rad * ac.sin() * sgn;
                    let arc_a = aa((ux - ax).hypot(uy - ay) - 0.036, px) as f32;
                    if (i as u32) < n_arcs {
                        (out_rgb, out_a) = over(out_rgb, out_a, EMERALD_HI, arc_a * 0.96);
                    } else {
                        (out_rgb, out_a) = over(out_rgb, out_a, SPEAKER_COL, arc_a * 0.20);
                    }
                }
            }
            rgb[idx] = out_rgb;
            alpha[idx] = out_a;
        }
    }
    CachedSprite { rgb, alpha }
}

/// Render Apple-style glass OSD pill as premultiplied BGRA bytes `[h * w * 4]`.
/// Pass `bar < 0.0` for status toast mode; otherwise `bar` in `[0.0, 1.0]` for volume mode.
/// `accent_kind`: `0 = emerald, 1 = coral, 2 = muted_slate` (status mode only).
#[export_name = "osd_render_v1"]
pub extern "C" fn osd_render_v1(
    bar: f64,
    scale: f64,
    muted: u32,
    accent_kind: u32,
    w: usize,
    h: usize,
    pad: usize,
    card_w: usize,
    card_h: usize,
    text_mask_ptr: *const u8,
    text_mask_len: usize,
    text_l: i32,
    text_t: i32,
    text_r: i32,
    text_b: i32,
    out_bgra_ptr: *mut u8,
    out_bgra_len: usize,
) -> i32 {
    if out_bgra_ptr.is_null() || w == 0 || h == 0 || out_bgra_len < w * h * 4 {
        return -1;
    }
    let has_bar = bar >= 0.0;
    let is_muted = muted != 0;
    let scale_key = (scale * 100.0).round() as i32;
    let cy = pad as f64 + card_h as f64 * 0.5;
    let k = scale;
    let icon_cx = if has_bar {
        pad as f64 + 35.0 * k
    } else {
        pad as f64 + 26.0 * k
    };

    let mut box_size = (32.0 * k).round() as usize;
    if box_size % 2 == 1 {
        box_size += 1;
    }
    let level = if has_bar { bar.clamp(0.0, 1.0) } else { 0.0 };
    let n_arcs = if is_muted || level <= 0.01 {
        0
    } else if level <= 0.34 {
        1
    } else if level <= 0.68 {
        2
    } else {
        3
    };

    let (base, sprite_opt) = {
        let mut c = cache().lock().unwrap();
        if c.bases.len() > 12 {
            c.bases.clear();
        }
        let bkey = (w, h, pad, card_w, card_h, has_bar, scale_key);
        let base = c
            .bases
            .entry(bkey)
            .or_insert_with(|| build_base(w, h, pad, card_w, card_h, has_bar, scale_key))
            .clone();
        let spr = if has_bar {
            if c.sprites.len() > 16 {
                c.sprites.clear();
            }
            let skey = (box_size, scale_key, n_arcs, is_muted);
            Some(
                c.sprites
                    .entry(skey)
                    .or_insert_with(|| build_sprite(box_size, scale_key, n_arcs, is_muted))
                    .clone(),
            )
        } else {
            None
        };
        (base, spr)
    };

    let mut dst_rgb = base.rgb;
    let mut dst_a = base.alpha;
    let card_mask = &base.card_mask;

    if has_bar {
        let tl = pad as f64 + 64.0 * k;
        let tr = pad as f64 + 230.0 * k;
        let tr_r = 5.0 * k;
        let span = (tr - tl).max(1.0);

        if is_muted {
            let gx0 = ((icon_cx - 64.0 * k).max(0.0)) as usize;
            let gx1 = ((icon_cx + 64.0 * k) as usize).min(w);
            let gy0 = pad.min(h);
            let gy1 = (pad + card_h).min(h);
            for row in gy0..gy1 {
                let dy = (row as f64 + 0.5 - cy) / (34.0 * k);
                for col in gx0..gx1 {
                    let dx = (col as f64 + 0.5 - icon_cx) / (55.0 * k);
                    let idx = row * w + col;
                    let ga = card_mask[idx] * 0.10 * (-((dx * dx + dy * dy) as f32)).exp();
                    (dst_rgb[idx], dst_a[idx]) = over(dst_rgb[idx], dst_a[idx], AMBER_GLOW, ga);
                }
            }
        } else if level > 0.002 {
            let margin = 20.0 * k;
            let rx0 = ((tl - margin).max(0.0)) as usize;
            let rx1 = ((tr + margin) as usize).min(w);
            let ry0 = ((cy - margin).max(0.0)) as usize;
            let ry1 = ((cy + margin) as usize).min(h);
            let tip_x = tl + level * span;
            let fill_end = tl + tr_r + level * (span - 2.0 * tr_r).max(0.0);
            let short_bar = level * span < 2.0 * tr_r;

            for row in ry0..ry1 {
                let y = row as f64 + 0.5;
                let t_bar_y = ((y - (cy - tr_r)) / (2.0 * tr_r).max(1.0)).clamp(0.0, 1.0);
                let gloss = ((1.0 - t_bar_y * 2.2).clamp(0.0, 1.0).powf(1.6) * 0.26) as f32;
                for col in rx0..rx1 {
                    let x = col as f64 + 0.5;
                    let idx = row * w + col;
                    let rtsd = base.track_sd[idx] as f64;
                    let fill_sd = if short_bar {
                        rtsd.max(x - tip_x)
                    } else {
                        rtsd.max(sd_capsule(x, y, tl + tr_r, fill_end, cy, tr_r))
                    };
                    let fill_a = aa(fill_sd, 1.0) as f32;
                    let bar_bloom = (-((fill_sd.max(0.0) / (9.5 * k).max(1.0)).powf(1.8)) as f32).exp() * 0.25;
                    let tip_d2 = ((x - tip_x) * (x - tip_x) + (y - cy) * (y - cy)) / (15.0 * k).max(1.0).powi(2);
                    let tip_bloom = (-(tip_d2 as f32)).exp() * 0.22;
                    let (r_rgb, r_a) = over(dst_rgb[idx], dst_a[idx], EMERALD_GLOW, card_mask[idx] * (bar_bloom + tip_bloom));

                    let tx = ((x - tl) / (level * span).max(1.0)).clamp(0.0, 1.0) as f32;
                    let grad = if tx < 0.65 {
                        let f = tx / 0.65;
                        [
                            EMERALD_LO[0] + (EMERALD_MID[0] - EMERALD_LO[0]) * f,
                            EMERALD_LO[1] + (EMERALD_MID[1] - EMERALD_LO[1]) * f,
                            EMERALD_LO[2] + (EMERALD_MID[2] - EMERALD_LO[2]) * f,
                        ]
                    } else {
                        let f = (tx - 0.65) / 0.35;
                        [
                            EMERALD_MID[0] + (EMERALD_HI[0] - EMERALD_MID[0]) * f,
                            EMERALD_MID[1] + (EMERALD_HI[1] - EMERALD_MID[1]) * f,
                            EMERALD_MID[2] + (EMERALD_HI[2] - EMERALD_MID[2]) * f,
                        ]
                    };
                    let fill_rgb = [
                        grad[0] * (1.0 - gloss) + 255.0 * gloss,
                        grad[1] * (1.0 - gloss) + 255.0 * gloss,
                        grad[2] * (1.0 - gloss) + 255.0 * gloss,
                    ];
                    (dst_rgb[idx], dst_a[idx]) = over(r_rgb, r_a, fill_rgb, fill_a);
                }
            }
        }

        if let Some(spr) = sprite_opt {
            let half = (box_size / 2) as isize;
            let ix0 = icon_cx.round() as isize - half;
            let iy0 = cy.round() as isize - half;
            for sr in 0..box_size {
                let dr = iy0 + sr as isize;
                if dr < 0 || dr >= h as isize {
                    continue;
                }
                for sc in 0..box_size {
                    let dc = ix0 + sc as isize;
                    if dc < 0 || dc >= w as isize {
                        continue;
                    }
                    let didx = dr as usize * w + dc as usize;
                    let sidx = sr * box_size + sc;
                    let sa = spr.alpha[sidx];
                    let inv = 1.0 - sa;
                    let srgb = spr.rgb[sidx];
                    dst_rgb[didx][0] = srgb[0] + dst_rgb[didx][0] * inv;
                    dst_rgb[didx][1] = srgb[1] + dst_rgb[didx][1] * inv;
                    dst_rgb[didx][2] = srgb[2] + dst_rgb[didx][2] * inv;
                    dst_a[didx] = sa + dst_a[didx] * inv;
                }
            }
        }
    } else {
        let accent = match accent_kind {
            1 => CORAL,
            2 => MUTED_SLATE,
            _ => EMERALD_MID,
        };
        let dot_r = 4.6 * k;
        let margin = (18.0 * k).round() as isize;
        let dx0 = (icon_cx as isize - margin).max(0) as usize;
        let dx1 = ((icon_cx as isize + margin).max(0) as usize).min(w);
        let dy0 = (cy as isize - margin).max(0) as usize;
        let dy1 = ((cy as isize + margin).max(0) as usize).min(h);
        for row in dy0..dy1 {
            let y = row as f64 + 0.5;
            for col in dx0..dx1 {
                let x = col as f64 + 0.5;
                let idx = row * w + col;
                let dot_d = (x - icon_cx).hypot(y - cy) - dot_r;
                let halo = (-((dot_d.max(0.0) / (11.0 * k).max(1.0)).powf(1.7)) as f32).exp() * 0.32;
                let (d_rgb, d_a) = over(dst_rgb[idx], dst_a[idx], accent, card_mask[idx] * halo);
                let dot_a = aa(dot_d, 1.0) as f32;
                let dot_hi = (1.0 - (x - (icon_cx - 1.2 * k)).hypot(y - (cy - 1.4 * k)) / (dot_r * 1.4).max(1.0)).clamp(0.0, 1.0) as f32;
                let hi_w = 0.35 * dot_hi;
                let dot_rgb = [
                    accent[0] * (1.0 - hi_w) + 255.0 * hi_w,
                    accent[1] * (1.0 - hi_w) + 255.0 * hi_w,
                    accent[2] * (1.0 - hi_w) + 255.0 * hi_w,
                ];
                (dst_rgb[idx], dst_a[idx]) = over(d_rgb, d_a, dot_rgb, dot_a);
            }
        }
    }

    if !text_mask_ptr.is_null() && text_mask_len >= w * h {
        let mask = unsafe { std::slice::from_raw_parts(text_mask_ptr, w * h) };
        let l = text_l.max(0).min(w as i32) as usize;
        let t = text_t.max(0).min(h as i32) as usize;
        let r = text_r.max(0).min(w as i32) as usize;
        let b = text_b.max(0).min(h as i32) as usize;
        let t_col = if has_bar && is_muted { AMBER } else { TEXT_COL };
        for row in t..b {
            for col in l..r {
                let idx = row * w + col;
                let ma = mask[idx] as f32 / 255.0;
                if ma > 0.0 {
                    (dst_rgb[idx], dst_a[idx]) = over(dst_rgb[idx], dst_a[idx], t_col, ma);
                }
            }
        }
    }

    let out = unsafe { std::slice::from_raw_parts_mut(out_bgra_ptr, w * h * 4) };
    for idx in 0..(w * h) {
        let a_byte = (dst_a[idx] * 255.0).clamp(0.0, 255.0).round() as u8;
        let b_byte = dst_rgb[idx][2].clamp(0.0, 255.0).round() as u8;
        let g_byte = dst_rgb[idx][1].clamp(0.0, 255.0).round() as u8;
        let r_byte = dst_rgb[idx][0].clamp(0.0, 255.0).round() as u8;
        let p = idx * 4;
        out[p] = b_byte.min(a_byte);
        out[p + 1] = g_byte.min(a_byte);
        out[p + 2] = r_byte.min(a_byte);
        out[p + 3] = a_byte;
    }
    0
}

/// Render tray loudspeaker icon (`state`: 0=on, 1=muted, 2=waiting, 3=off) as straight RGBA bytes.
#[export_name = "tray_icon_rgba_v1"]
pub extern "C" fn tray_icon_rgba_v1(
    state: u32,
    size: usize,
    out_rgba_ptr: *mut u8,
    out_rgba_len: usize,
) -> i32 {
    if out_rgba_ptr.is_null() || size == 0 || out_rgba_len < size * size * 4 {
        return -1;
    }
    let base = match state {
        0 => [62.0_f64, 206.0, 150.0],
        1 => [245.0, 172.0, 54.0],
        2 => [240.0, 92.0, 92.0],
        _ => [192.0, 198.0, 204.0],
    };
    let outline = [12.0_f64, 17.0, 20.0];
    let top_col = [
        (base[0] * 1.12 + 12.0).min(255.0),
        (base[1] * 1.12 + 12.0).min(255.0),
        (base[2] * 1.12 + 12.0).min(255.0),
    ];
    let bot_col = [base[0] * 0.86, base[1] * 0.86, base[2] * 0.86];
    let cone_pts = [(0.22, 0.34), (0.48, 0.13), (0.48, 0.87), (0.22, 0.66)];
    let px = 1.0 / size as f64;
    let outline_w = (0.038_f64).max(1.05 * px);
    let waves = state == 0 || state == 2;
    let out = unsafe { std::slice::from_raw_parts_mut(out_rgba_ptr, size * size * 4) };

    for row in 0..size {
        let y = (row as f64 + 0.5) / size as f64;
        let shade = ((y - 0.20) / 0.60).clamp(0.0, 1.0);
        let fill_col = [
            top_col[0] * (1.0 - shade) + bot_col[0] * shade,
            top_col[1] * (1.0 - shade) + bot_col[1] * shade,
            top_col[2] * (1.0 - shade) + bot_col[2] * shade,
        ];
        for col in 0..size {
            let x = (col as f64 + 0.5) / size as f64;
            let body = sd_round_box(x, y, 0.17, 0.50, 0.105, 0.165, 0.042);
            let cone = sd_polygon(x, y, &cone_pts) - 0.032;
            let mut shape = body.min(cone);
            if waves {
                let ang = (y - 0.50).atan2(x - 0.47).abs().clamp(0.0, 0.78);
                let sgn = if y >= 0.50 { 1.0 } else { -1.0 };
                for rad in [0.22_f64, 0.40] {
                    let cx = 0.47 + rad * ang.cos();
                    let cy = 0.50 + rad * ang.sin() * sgn;
                    shape = shape.min((x - cx).hypot(y - cy) - 0.044);
                }
            } else {
                let d1 = sd_segment(x, y, 0.62, 0.32, 0.90, 0.68) - 0.048;
                let d2 = sd_segment(x, y, 0.62, 0.68, 0.90, 0.32) - 0.048;
                shape = shape.min(d1.min(d2));
            }
            let fill_a = aa(shape, px);
            let rim_a = aa(shape - outline_w, px);
            let sh_body = sd_round_box(x - 0.015, y - 0.03, 0.17, 0.50, 0.105, 0.165, 0.042);
            let sh_cone = sd_polygon(x - 0.015, y - 0.03, &cone_pts) - 0.032;
            let sh_d = sh_body.min(sh_cone) - outline_w;
            let shadow_a = 0.32 * (1.0 - sh_d.max(0.0) / (0.06_f64).max(1.5 * px)).clamp(0.0, 1.0);

            let mut out_a = shadow_a;
            let mut out_rgb = [outline[0] * shadow_a, outline[1] * shadow_a, outline[2] * shadow_a];
            let inv_r = 1.0 - rim_a;
            out_rgb = [
                outline[0] * rim_a + out_rgb[0] * inv_r,
                outline[1] * rim_a + out_rgb[1] * inv_r,
                outline[2] * rim_a + out_rgb[2] * inv_r,
            ];
            out_a = rim_a + out_a * inv_r;
            let inv_f = 1.0 - fill_a;
            out_rgb = [
                fill_col[0] * fill_a + out_rgb[0] * inv_f,
                fill_col[1] * fill_a + out_rgb[1] * inv_f,
                fill_col[2] * fill_a + out_rgb[2] * inv_f,
            ];
            out_a = fill_a + out_a * inv_f;

            let p = (row * size + col) * 4;
            if out_a > 1e-6 {
                out[p] = (out_rgb[0] / out_a).clamp(0.0, 255.0).round() as u8;
                out[p + 1] = (out_rgb[1] / out_a).clamp(0.0, 255.0).round() as u8;
                out[p + 2] = (out_rgb[2] / out_a).clamp(0.0, 255.0).round() as u8;
                out[p + 3] = (out_a * 255.0).clamp(0.0, 255.0).round() as u8;
            } else {
                out[p..p + 4].fill(0);
            }
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn osd_renders_all_pill_states_and_tray_icons() {
        let vol_w = 364;
        let vol_h = 98;
        let mut vol = vec![0u8; vol_w * vol_h * 4];
        let mut muted = vec![0u8; vol_w * vol_h * 4];
        assert_eq!(
            osd_render_v1(
                0.72, 1.0, 0, 0, vol_w, vol_h, 18, 328, 62,
                std::ptr::null(), 0, 0, 0, 0, 0,
                vol.as_mut_ptr(), vol.len()
            ),
            0
        );
        assert_eq!(
            osd_render_v1(
                0.0, 1.0, 1, 0, vol_w, vol_h, 18, 328, 62,
                std::ptr::null(), 0, 0, 0, 0, 0,
                muted.as_mut_ptr(), muted.len()
            ),
            0
        );
        let toast_w = 240;
        let toast_h = 84;
        let mut toast = vec![0u8; toast_w * toast_h * 4];
        assert_eq!(
            osd_render_v1(
                -1.0, 1.0, 0, 0, toast_w, toast_h, 18, 204, 48,
                std::ptr::null(), 0, 0, 0, 0, 0,
                toast.as_mut_ptr(), toast.len()
            ),
            0
        );

        assert_ne!(vol, muted);
        let mut max_g_minus_r: i32 = 0;
        for px in vol.chunks_exact(4) {
            assert!(px[0] <= px[3] && px[1] <= px[3] && px[2] <= px[3]);
            max_g_minus_r = max_g_minus_r.max(px[1] as i32 - px[2] as i32);
        }
        assert!(max_g_minus_r > 80);
        // Transparent outer corners
        assert_eq!(vol[3], 0);
        assert_eq!(vol[(vol_w - 1) * 4 + 3], 0);
        // Center alpha > 180
        let center_a = vol[((vol_h / 2) * vol_w + (vol_w / 2)) * 4 + 3];
        assert!(center_a > 180);

        for state in 0..=3 {
            let mut icon = vec![0u8; 32 * 32 * 4];
            assert_eq!(tray_icon_rgba_v1(state, 32, icon.as_mut_ptr(), icon.len()), 0);
            assert!(icon.iter().skip(3).step_by(4).any(|&a| a > 200));
        }
    }
}
