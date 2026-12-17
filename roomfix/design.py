"""Turn measurements into a correction: crossover, alignment, levels and EQ.

The result ("design") fully describes the processing per speaker:

    input -> eq (peaking filters) -> gain -> per way: crossover -> gain/polarity -> delay -> DAC channel

A subwoofer is one more, shared way below all speakers: every speaker is
high-passed at the subwoofer crossover and the subwoofer plays the low-passed
sum of them, level-matched, delayed and with the polarity that makes it add up
with the speakers. It may sit on another output device with another latency.

`render` runs a signal through exactly this chain, `export` writes it out for
CamillaDSP or Equalizer APO.

Changes by hand (cfg["adjust"]: level, delay and polarity of a speaker, of one of its
drivers, or of the subwoofer) come on top of the measured values. The EQ is fitted
without them, so that it does not undo them, and the predicted response includes them.
"""
import copy
import math

import numpy as np
from scipy import signal

from . import config, crossover, diagnostics, dsp, peq, verification_report
from .measure import PRE, protect_response

NFFT = 1 << 16
GRID = dsp.log_grid(20.0, 20000.0, 24)

# Bounded Natural Treble defaults (0.75-oct Gaussian FWHM, anchored 300-600 Hz,
# log-frequency smoothstep blend 600-1200 Hz, C2 asymmetric tanh bounds [-3, +2] dB).
NATURAL_HF_SMOOTH_OCT = 0.75
NATURAL_HF_ANCHOR_HZ = (300.0, 600.0)
NATURAL_HF_BLEND_HZ = (600.0, 1200.0)
NATURAL_HF_NEG_CAP_DB = 3.0
NATURAL_HF_POS_CAP_DB = 2.0
HF_BOOST_TAPER_START_HZ = 6000.0
HF_BOOST_TAPER_MID_HZ = 10000.0
HF_BOOST_TAPER_END_HZ = 18000.0
HF_BOOST_MID_CAP_DB = 2.0


def _gaussian_log_matrix(grid, fwhm_oct):
    lg = np.log2(grid)
    sigma = float(fwhm_oct) / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    w = np.exp(-0.5 * ((lg[:, None] - lg[None, :]) / sigma) ** 2)
    return w / np.maximum(w.sum(axis=1, keepdims=True), 1e-30)


_NAT_SMOOTH = _gaussian_log_matrix(GRID, NATURAL_HF_SMOOTH_OCT)


# ---- processing chain ----------------------------------------------------
def crossover_filters(cfg, wi, sub_fc=None):
    xo, n, out = cfg["crossover"], len(cfg["ways"]), []
    if wi == 0 and config.sub(cfg):
        fc = float(config.sub(cfg)["crossover"] if sub_fc is None else sub_fc)
        out += dsp.linkwitz_riley("Highpass", fc, "LR4")
    if wi > 0:
        out += dsp.linkwitz_riley("Highpass", xo["freqs"][wi - 1], xo["slope"])
    if wi < n - 1:
        out += dsp.linkwitz_riley("Lowpass", xo["freqs"][wi], xo["slope"])
    return out


def render(spk, x, fs):
    """Run mono signal x through a speaker's chain -> array [samples, ways]."""
    y = dsp.apply(spk["eq"], fs, x) * 10 ** (spk["gain"] / 20)
    out = np.zeros((len(x), len(spk["ways"])))
    for wi, way in enumerate(spk["ways"]):
        z = dsp.apply(way["filters"], fs, y) * 10 ** (way["gain"] / 20) * (-1 if way["invert"] else 1)
        d = way["delay"]
        out[d:, wi] = z[:len(z) - d]
    return out


def render_sub(design, si, x, fs):
    """What the subwoofer plays of speaker si's input signal x."""
    spk, sub = design["speakers"][si], design["sub"]
    y = dsp.apply(spk["eq"], fs, x) * 10 ** ((spk["gain"] + sub["gains"][si]) / 20) * (-1 if sub["invert"] else 1)
    y = dsp.apply(sub["filters"], fs, y)
    return np.concatenate([np.zeros(sub["delay"]), y[:len(y) - sub["delay"]]])


def way_response(way, fs, f):
    h = dsp.response(way["filters"], fs, f) * 10 ** (way["gain"] / 20) * (-1 if way["invert"] else 1)
    return h * np.exp(-2j * np.pi * f * way["delay"] / fs)


# ---- target --------------------------------------------------------------
def _smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _soft_bound(deviation_db, neg_cap=NATURAL_HF_NEG_CAP_DB, pos_cap=NATURAL_HF_POS_CAP_DB):
    """Smooth C2 asymmetric saturation into (-neg_cap, +pos_cap) without sharp corners."""
    dev = np.asarray(deviation_db, dtype=float)
    pos = pos_cap * np.tanh(dev / pos_cap) if pos_cap > 0 else np.zeros_like(dev)
    neg = neg_cap * np.tanh(dev / neg_cap) if neg_cap > 0 else np.zeros_like(dev)
    return np.where(dev >= 0.0, pos, neg)


def base_target_curve(f, t):
    """Configured tilt + bass shelf in dB (0 dB at 1 kHz before bass shelf)."""
    curve = float(t["tilt"]) * np.log2(f / 1000.0)
    curve = curve + float(t["bass_boost"]) / (1 + (f / max(float(t["bass_freq"]), 1.0)) ** 2)
    return curve


def _valid_custom_points(t):
    pts = []
    for p in t.get("points") or []:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            try:
                fq, g = float(p[0]), float(p[1])
            except (TypeError, ValueError):
                continue
            if fq > 0 and math.isfinite(fq) and math.isfinite(g):
                pts.append((fq, g))
    pts.sort()
    return pts


def custom_points_curve(f, t):
    """Interpolated custom target points offset in dB (zeros if fewer than 2 distinct frequencies)."""
    pts = _valid_custom_points(t)
    if len(pts) < 2:
        return np.zeros_like(f, dtype=float)
    pf, pg = [], []
    for fq, g in pts:
        if pf and abs(fq - pf[-1]) <= 1e-12:
            pg[-1].append(g)
        else:
            pf.append(fq)
            pg.append([g])
    if len(pf) < 2:
        return np.zeros_like(f, dtype=float)
    return np.interp(np.log(f), np.log(np.array(pf, dtype=float)), np.array([float(np.mean(g)) for g in pg]))


def target_curve(f, t):
    """Target shape in dB (0 dB at 1 kHz before bass shelf and custom points)."""
    return base_target_curve(f, t) + custom_points_curve(f, t)


def target_state(t, grid=GRID):
    """Inspect target settings and resolve explicit precedence between tilt/bass, custom points,
    and Natural Treble.

    Explicit custom points that modify frequencies above the Natural Treble blend start (600 Hz)
    take precedence over automatic Natural Treble rather than being silently discarded or
    unexpectedly compounded. Bass-only custom points (0 dB above 600 Hz, or constant across
    300-20000 Hz from right-endpoint clamping) coexist cleanly with Natural Treble.
    """
    tilt = float(t.get("tilt", 0.0))
    bass_boost = float(t.get("bass_boost", 0.0))
    bass_freq = float(t.get("bass_freq", 100.0))
    pts = _valid_custom_points(t)
    distinct = len({round(fq, 9) for fq, _ in pts})
    has_custom = distinct >= 2
    # Include the exact bounds and knots, as in analyzeTarget. The first
    # design bin above 300 Hz is already past a curve ending at 301 Hz.
    anchor, blend = NATURAL_HF_ANCHOR_HZ[0], NATURAL_HF_BLEND_HZ[0]
    probes = np.array([anchor, blend, 20000.0, *(fq for fq, _ in pts if anchor < fq < 20000)])
    custom_db = custom_points_curve(probes, t)
    has_custom_hf = (
        has_custom
        and bool(np.any(np.abs(custom_db[probes >= blend]) > 1e-6))
        and float(np.ptp(custom_db)) > 1e-6
    )
    nat_req = bool(t.get("natural_hf"))
    nat_active = nat_req and not has_custom_hf
    nat_bypassed = nat_req and has_custom_hf
    return {
        "tilt": tilt,
        "bass_boost": bass_boost,
        "bass_freq": bass_freq,
        "custom_points_count": len(pts),
        "custom_points_active": has_custom,
        "custom_hf_active": has_custom_hf,
        "natural_hf_requested": nat_req,
        "natural_hf_active": nat_active,
        "natural_hf_bypassed": nat_bypassed,
        "natural_hf_bounds_db": [-NATURAL_HF_NEG_CAP_DB, NATURAL_HF_POS_CAP_DB],
        "natural_hf_blend_hz": list(NATURAL_HF_BLEND_HZ),
    }


def _calibration_confidence(cal, grid=GRID):
    """1.0 within calibration frequency limits; fades smoothly above cal upper limit if < 20 kHz."""
    if cal is None:
        return np.ones(len(grid), dtype=float)
    cf = np.asarray(cal[0], dtype=float)
    if not len(cf):
        return np.ones(len(grid), dtype=float)
    f_cal_max = float(cf[-1])
    if f_cal_max >= float(grid[-1]) or f_cal_max < 2000.0:
        return np.ones(len(grid), dtype=float)
    return 1.0 - _smoothstep(np.log2(np.maximum(grid, 1.0) / f_cal_max) / 0.25)


TAIL_NOISE_MIN_IR_S = 0.50  # require >= 300 ms before the 60-85% tail so room reverb has decayed


def _tail_noise_window(ir, fs=48000):
    """Quiet tail window (60-85% of IR) for spectral HF noise-floor estimation, or None if unusable."""
    ir = np.asarray(ir, dtype=float)
    n = len(ir)
    if fs is not None and float(fs) > 0 and (n / float(fs)) < TAIL_NOISE_MIN_IR_S:
        return None, 1.0
    t_lo, t_hi = int(0.60 * n), int(0.85 * n)
    if t_hi <= t_lo + 16:
        return None, 1.0
    peak = float(np.max(np.abs(ir)))
    if peak <= 0.0 or float(np.max(np.abs(ir[t_lo:t_hi]))) >= 0.5 * peak:
        return None, 1.0
    wn = np.zeros(n, dtype=float)
    wn[t_lo:t_hi] = np.hanning(t_hi - t_lo)
    scale = max(float(np.sum(wn ** 2)) / n, 1e-12)
    return wn, scale


def _snr_confidence(snr_db, grid=GRID):
    """Confidence in [0, 1] above 1 kHz: 1.0 when 1/3-oct SNR >= 20 dB, fading to 0.0 by 10 dB."""
    return np.where(grid >= 1000.0, _smoothstep((np.asarray(snr_db, dtype=float) - 10.0) / 10.0), 1.0)


def _hf_boost_ceiling(grid, max_boost):
    """Smooth upper-treble positive boost limit: full max_boost <= 6 kHz, tapering to <= 2 dB at
    10 kHz and 0 dB by 18 kHz to avoid amplifying HF comb filtering, rolloff, or mic-angle error."""
    mb = float(max_boost)
    mid_cap = min(mb, HF_BOOST_MID_CAP_DB)
    u1 = _smoothstep(np.log2(np.maximum(grid, 1.0) / HF_BOOST_TAPER_START_HZ)
                     / np.log2(HF_BOOST_TAPER_MID_HZ / HF_BOOST_TAPER_START_HZ))
    u2 = _smoothstep(np.log2(np.maximum(grid, 1.0) / HF_BOOST_TAPER_MID_HZ)
                     / np.log2(HF_BOOST_TAPER_END_HZ / HF_BOOST_TAPER_MID_HZ))
    return np.where(grid <= HF_BOOST_TAPER_START_HZ, mb,
                    np.where(grid <= HF_BOOST_TAPER_MID_HZ, mb + (mid_cap - mb) * u1, mid_cap * (1.0 - u2)))


def bounded_natural_treble(base_db, nat_db, grid=GRID, neg_cap=None,
                           pos_cap=None, anchor_hz=NATURAL_HF_ANCHOR_HZ,
                           blend_hz=NATURAL_HF_BLEND_HZ, confidence=None):
    """Compute bounded Natural Treble target from `base_db` and 0.75-oct smoothed `nat_db`.

    Anchors `nat_db` to `base_db` across `anchor_hz` (300-600 Hz), bounds the deviation smoothly
    into (-neg_cap, +pos_cap), optionally scales by HF confidence (SNR / calibration limits),
    and blends over `blend_hz` (600-1200 Hz) with a log-frequency smoothstep.
    """
    neg_cap = NATURAL_HF_NEG_CAP_DB if neg_cap is None else float(neg_cap)
    pos_cap = NATURAL_HF_POS_CAP_DB if pos_cap is None else float(pos_cap)
    anchor = (grid >= anchor_hz[0]) & (grid <= anchor_hz[1])
    raw_dev = (nat_db - base_db) - float(np.mean((nat_db - base_db)[anchor]))
    bounded = _soft_bound(raw_dev, neg_cap=neg_cap, pos_cap=pos_cap)
    if confidence is not None:
        bounded = bounded * np.clip(confidence, 0.0, 1.0)
    u = np.log2(np.maximum(grid, 1.0) / blend_hz[0]) / np.log2(blend_hz[1] / blend_hz[0])
    blend = _smoothstep(u)
    return base_db + bounded * blend, raw_dev, bounded * blend


# ---- EQ fitting ----------------------------------------------------------
def fit_peq(f, wanted, fs, n, f_lo, f_hi, max_boost, max_cut):
    """Peaking filters whose combined response approximates `wanted` (dB) on grid f."""
    return peq.fit(f, wanted, fs, n, f_lo, f_hi, max_boost, max_cut)


# ---- crossover alignment ---------------------------------------------------
# An earlier arrival this strong (relative to the selected one), resolved from it within the
# +-1.2 ms window, is the direct sound: a reflection can be stronger, but never arrive first.
ARRIVAL_NEAR_RATIO = 0.5


def _band_resolution(band, fs):
    """Main-lobe width and sidelobe bound of one arrival filtered by the arrival band `band`
    (rfft bins of NFFT): the shape any single wavefront has in the band-limited response."""
    kernel = np.fft.fftshift(np.fft.irfft(np.asarray(band, dtype=float), NFFT))
    return diagnostics.lobe_resolution(np.abs(signal.hilbert(kernel)), fs)


def _earliest_direct_peak(ir, fs, search_end_s=0.35, band=None):
    """Earliest clear wavefront peak in a band-limited impulse response.

    Resists later room/ceiling reflections that can equal or slightly exceed the
    direct arrival while still ignoring pre-arrival noise and sidelobes:

    - more than 1.2 ms (and at most 20 ms) before the strongest peak, an earlier peak of at
      least 35 % of it, separated from it by a valley below 85 %, is the direct arrival;
    - with `band` (the arrival band window `ir` was filtered with), an earlier peak within
      1.2 ms of the one selected so far also is, when it is a resolved arrival of its own
      (as diagnostics tells one from the band's own ringing) of at least ARRIVAL_NEAR_RATIO.
      A wall about 20 cm behind a TV reflects 1.1-1.2 ms after the direct sound and can be
      the stronger of the two; it must not decide the speaker's delay.
    """
    end = min(len(ir), max(1, int(round(search_end_s * fs))))
    env = np.abs(signal.hilbert(ir[:end]))
    pk = int(np.argmax(env))
    peak = float(env[pk])
    if peak <= 0.0:
        return float(pk)
    med = float(np.median(env)) + 1e-12
    lo = max(0, pk - int(round(0.020 * fs)))
    excl = max(1, int(round(0.0012 * fs)))
    k = pk
    clear = dsp.db(peak / med) >= 18.0
    if clear and pk > lo + excl:
        # find_peaks never reports the first or last sample of what it is given: keep one
        # neighbour beyond each end, or a peak exactly excl + 1 samples earlier is missed
        a = max(0, lo - 1)
        cands = signal.find_peaks(env[a:pk - excl + 1], height=max(0.35 * peak, 10.0 * med), distance=excl)[0] + a
        for cand in cands[(cands >= lo) & (cands < pk - excl)]:
            cand = int(cand)
            if float(np.min(env[cand:pk + 1])) < 0.85 * min(float(env[cand]), peak):
                k = cand
                break
    if clear and band is not None:
        near = [c for c in diagnostics._reference_peaks(env, k, fs, _band_resolution(band, fs), excl, excl)
                if c["delay_samples"] < 0 and c["genuine"] and c["ratio"] >= ARRIVAL_NEAR_RATIO
                and float(env[c["sample"]]) >= 10.0 * med]
        if near:
            k = min(c["sample"] for c in near)
    return float(k + dsp._parabola(env, k))


def _arrival_band_window(f, f_lo, f_hi):
    """Smooth octave-tapered arrival bandpass preferring midband direct sound (450-2500 Hz)
    unless the speaker's usable passband lies higher (e.g., dedicated supertweeter)."""
    if f_lo <= 1200.0 and f_hi >= 1600.0:
        lo_edge, hi_edge = max(320.0, f_lo * 0.8), 3500.0
    else:
        lo_edge = max(350.0, f_lo)
        hi_edge = min(11000.0, max(lo_edge * 2.0, f_hi))
    return np.clip(np.minimum(np.log2(f / lo_edge) / 0.5, np.log2(hi_edge / f) / 0.5), 0, 1)


def _gate(ir, fs, length):
    """Keep the direct sound: from 2 ms before the direct arrival peak for `length` seconds."""
    k = int(round(_earliest_direct_peak(ir, fs, search_end_s=max(0.35, len(ir) / fs))))
    a, b, fade = max(k - int(0.002 * fs), 0), k + int(length * fs), int(length * fs / 2)
    win = np.zeros(len(ir))
    win[a:b] = 1.0
    ramp = 0.5 + 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    end = min(b + fade, len(ir))
    win[b:end] = ramp[:end - b]
    return ir * win


def align(lower, upper, f, fs, fc, hint=None):
    """Delay (samples, >0 delays the upper way) and polarity flip that make two
    crossover-filtered drivers add up best around fc.

    Within the crossover band a reversed driver looks almost the same as half a
    period of delay, so the delay is first located from the envelope of the
    cross-correlation (where both drivers arrive together), and the polarity is
    then read from its phase at that point. `hint` is the (delay, flip) found
    for the first speaker: the others search around the same delay, so that
    identical speakers get identical crossovers and only a genuinely reversed
    driver changes polarity.
    """
    band = (f > fc / 2) & (f < fc * 2)
    cross = lower[band] * np.conj(upper[band]) / f[band]
    span = int(max(0.002, 1.5 / fc) * fs)
    lags = np.arange(-span, span + 1)
    corr = np.exp(2j * np.pi * np.outer(lags, f[band]) / fs) @ cross
    if hint is None:
        k = int(np.argmax(np.abs(corr)))
        flip = bool(corr[k].real < 0)
        half = max(int(fs / fc / 2), 1)
        near = slice(max(k - half, 0), k + half + 1)
    else:
        k, half = hint[0] + span, max(int(fs / fc / 4), 1)
        near = slice(max(k - half, 0), k + half + 1)
        flip = bool(-corr.real[near].min() > corr.real[near].max())
    r = -corr.real if flip else corr.real
    return int(lags[near][np.argmax(r[near])]), flip


def _mean_db(curve, lo, hi):
    if hi < lo * 1.2:
        lo, hi = lo / 1.3, hi * 1.3
    sel = (GRID >= lo) & (GRID <= hi)
    return float(np.mean(curve[sel])) if sel.any() else float(np.mean(curve))


def _smooth_db(f, power, octaves):
    return 10 * np.log10(np.maximum(dsp.smooth(f, power, GRID, octaves), 1e-20))


FINE = np.interp(np.log(GRID), np.log([100.0, 1000.0]), [1 / 12, 1 / 3])  # smoothing width, octaves
COARSE = np.interp(np.log(GRID), np.log([4000.0, 10000.0]), [0.5, 0.85])  # dip-gating width, octaves


# ---- changes by hand -------------------------------------------------------
def _change(item):
    """(dB, ms, invert) of one entry of cfg["adjust"]."""
    item = item if isinstance(item, dict) else {}
    return float(item.get("gain") or 0.0), float(item.get("delay_ms") or 0.0), bool(item.get("invert"))


def changes(cfg, n_speakers, n_ways):
    """The changes by hand as (per speaker: (dB, ms, invert), per speaker and way: ..., sub)."""
    adj = cfg.get("adjust") or {}
    spk = list(adj.get("speakers") or [])
    spk = [spk[si] if si < len(spk) and isinstance(spk[si], dict) else {} for si in range(n_speakers)]
    ways = [[_change((s.get("ways") or [])[wi] if wi < len(s.get("ways") or []) else None) for wi in range(n_ways)]
            for s in spk]
    return [_change(s) for s in spk], ways, _change(adj.get("sub"))


def count_changes(cfg):
    """How many values are changed by hand."""
    adj = cfg.get("adjust") or {}
    items = [adj.get("sub")] + [s for s in adj.get("speakers") or []]
    items += [w for s in adj.get("speakers") or [] if isinstance(s, dict) for w in s.get("ways") or []]
    return sum(1 for item in items for v in _change(item) if v)


# ---- main ----------------------------------------------------------------
def design(cfg, meas, cal=None, verify_irs=None):
    fs, ways, n_ways = meas["fs"], cfg["ways"], len(cfg["ways"])
    f = np.fft.rfftfreq(NFFT, 1 / fs)
    f[0] = 1e-3
    mic = dsp.calibration_gain(cal, f)
    cal_conf = _calibration_confidence(cal, GRID)
    tgt = cfg["target"]
    tgt_info = target_state(tgt, GRID)
    shape = target_curve(GRID, tgt)
    spk_adj, way_adj, sub_adj = changes(cfg, len(cfg["speakers"]), n_ways)

    def ms(value):
        return int(round(value * fs / 1000))

    def raw(key, wi, ir):
        p = protect_response(cfg, wi, f)
        return np.fft.rfft(ir, NFFT) / mic * np.conj(p) / (np.abs(p) ** 2 + 1e-4)

    speakers, work, hints, notes = [], [], {}, []
    quality = diagnostics.audit_measurement(meas, cfg)
    valid_pos = quality.get("valid_indices")
    if quality.get("excluded_positions"):
        notes.append(quality["issues"][0])
    for si, spk in enumerate(cfg["speakers"]):
        keys = [f"s{si}w{wi}" for wi in range(n_ways)]
        raw_n_pos = len(meas["irs"][keys[0]])
        use_pos = [p for p in (valid_pos or range(raw_n_pos)) if p < raw_n_pos] or list(range(raw_n_pos))
        n_pos = len(use_pos)
        resp = [[raw(k, wi, meas["irs"][k][p]) for p in use_pos] for wi, k in enumerate(keys)]
        xo = [dsp.response(crossover_filters(cfg, wi), fs, f) for wi in range(n_ways)]
        drv_db = [_smooth_db(f, np.mean([np.abs(h) ** 2 for h in r], axis=0), 1 / 6) for r in resp]

        # driver levels: attenuate the louder drivers to match the quietest
        gains, delays, inverts = [0.0] * n_ways, [0] * n_ways, [False] * n_ways
        if n_ways > 1:
            fx = cfg["crossover"]["freqs"]
            lv = [_mean_db(drv_db[wi], fx[wi - 1] * 1.25 if wi else 100.0,
                           fx[wi] / 1.25 if wi < n_ways - 1 else 10000.0) for wi in range(n_ways)]
            gains = [float(np.clip(round(min(lv) - x, 1), -24, 0)) for x in lv]
            # time alignment and polarity, pairwise from the bottom up (direct sound, first valid position)
            p0 = use_pos[0]
            for wi in range(1, n_ways):
                fc = fx[wi - 1]
                length = float(np.clip(4 / fc, 0.004, 0.04))
                a = raw(keys[wi - 1], wi - 1, _gate(meas["irs"][keys[wi - 1]][p0], fs, length)) * xo[wi - 1]
                b = raw(keys[wi], wi, _gate(meas["irs"][keys[wi]][p0], fs, length)) * xo[wi]
                d, flip = align(a * 10 ** (gains[wi - 1] / 20), b * 10 ** (gains[wi] / 20), f, fs, fc,
                                hints[wi] if si else None)
                if not si:
                    hints[wi] = (d, flip)
                delays[wi] = delays[wi - 1] + d
                inverts[wi] = inverts[wi - 1] != flip
            delays = [d - min(delays) for d in delays]

        chain = [xo[wi] * 10 ** (gains[wi] / 20) * (-1 if inverts[wi] else 1)
                 * np.exp(-2j * np.pi * f * delays[wi] / fs) for wi in range(n_ways)]
        total = [sum(resp[wi][p] * chain[wi] for wi in range(n_ways)) for p in range(n_pos)]
        power = np.mean([np.abs(t) ** 2 for t in total], axis=0)

        # Estimate combined speaker HF noise floor from the quiet IR tail (60-85%)
        noise_terms = []
        for p_idx, p in enumerate(use_pos):
            acc = np.zeros(len(f), complex)
            valid_tail = True
            for wi, k in enumerate(keys):
                ir_p = meas["irs"][k][p]
                wn, scale = _tail_noise_window(ir_p, fs)
                if wn is None:
                    valid_tail = False
                    break
                acc = acc + raw(k, wi, np.asarray(ir_p, dtype=float) * wn) * (chain[wi] / math.sqrt(scale))
            if valid_tail:
                noise_terms.append(acc)
        noise_power = np.mean([np.abs(nt) ** 2 for nt in noise_terms], axis=0) if noise_terms else None

        fine, third = _smooth_db(f, power, FINE), _smooth_db(f, power, 1 / 3)
        coarse = _smooth_db(f, power, COARSE)
        snr_db = (third - _smooth_db(f, noise_power, 1 / 3)) if noise_power is not None else np.full(len(GRID), 60.0)
        hf_conf = _snr_confidence(snr_db, GRID) * cal_conf
        # usable range of the speaker: where the octave-smoothed level is within 6 dB of the midband
        wide = _smooth_db(f, power, 1.0)
        ok = np.where(wide > np.median(third[(GRID >= 200) & (GRID <= 5000)]) - 6)[0]
        f_lo = tgt["f_min"] or (GRID[ok[0]] if len(ok) else GRID[0])
        f_hi = tgt["f_max"] or (GRID[-1] if not len(ok) else GRID[ok[-1]])
        # arrival time of the whole speaker (position 1, direct midband wavefront)
        win = _arrival_band_window(f, float(f_lo), float(f_hi))
        arrival = _earliest_direct_peak(np.fft.irfft(total[0] * win, NFFT), fs, band=win)
        sel = (GRID >= max(2 * f_lo, 200)) & (GRID <= min(f_hi / 2, 6000))
        if not sel.any():
            sel = (GRID >= f_lo) & (GRID <= f_hi)
        offset = float(np.mean((fine - shape)[sel]))
        # a whole speaker wired in reverse shows up as a negative correlation with the first one
        if si == 0:
            first = total[0]
        else:
            band = (f > 200) & (f < 2000)
            cross = np.zeros(len(f), complex)
            cross[band] = first[band] * np.conj(total[0][band])
            lags = np.arange(-int(0.015 * fs), int(0.015 * fs) + 1)
            corr = signal.hilbert(np.fft.irfft(cross, NFFT))[lags % NFFT]
            peak = corr[np.argmax(np.abs(corr))]
            agree = peak.real / max(abs(peak), 1e-30)  # +1: same polarity, -1: reversed
            if agree < -0.5:
                inverts = [not x for x in inverts]
                total = [-t for t in total]  # what plays once corrected: for the sum with the subwoofer
                notes.append(f"{spk['name']} is connected with reversed polarity; this is corrected digitally.")
            elif agree < 0.5:  # reflections, not the speakers, decide the sign: leave it as wired
                notes.append(f"Could not tell for sure whether {spk['name']} has the same polarity as "
                             f"{cfg['speakers'][0]['name']}; it is left as connected. Measure again with the "
                             "microphone centred between the speakers to be sure.")
        # Keep way-0 spectrum without subwoofer HP (plus upper ways) so candidate subwoofer
        # crossover frequencies can be evaluated without touching active driver protection.
        no_sub_hp0 = (dsp.response(dsp.linkwitz_riley("Lowpass", cfg["crossover"]["freqs"][0], cfg["crossover"]["slope"]), fs, f)
                      if n_ways > 1 else np.ones(len(f), complex))
        sign0 = -1 if inverts[0] else 1
        w0_chain = no_sub_hp0 * 10 ** (gains[0] / 20) * sign0 * np.exp(-2j * np.pi * f * delays[0] / fs)
        woofer_pre_hp = [resp[0][p] * w0_chain for p in range(n_pos)]
        upper_ways = [sum((resp[wi][p] * chain[wi] for wi in range(1, n_ways)), np.zeros(len(f), complex))
                      for p in range(n_pos)]
        # the same with the changes by hand, for the predicted response
        sa, wa = spk_adj[si], way_adj[si]
        total_m, fine_m = total, fine
        w0_chain_m = no_sub_hp0 * 10 ** ((gains[0] + wa[0][0]) / 20) * (-1 if inverts[0] ^ wa[0][2] ^ sa[2] else 1) \
            * np.exp(-2j * np.pi * f * (delays[0] + ms(wa[0][1])) / fs)
        woofer_pre_hp_m = [resp[0][p] * w0_chain_m for p in range(n_pos)]
        upper_ways_m = upper_ways
        if sa[2] or any(g or d or i for g, d, i in wa):
            chain_m = [xo[wi] * 10 ** ((gains[wi] + wa[wi][0]) / 20) * (-1 if inverts[wi] ^ wa[wi][2] ^ sa[2] else 1)
                       * np.exp(-2j * np.pi * f * (delays[wi] + ms(wa[wi][1])) / fs) for wi in range(n_ways)]
            total_m = [sum(resp[wi][p] * chain_m[wi] for wi in range(n_ways)) for p in range(n_pos)]
            upper_ways_m = [sum((resp[wi][p] * chain_m[wi] for wi in range(1, n_ways)), np.zeros(len(f), complex))
                            for p in range(n_pos)]
            fine_m = _smooth_db(f, np.mean([np.abs(t) ** 2 for t in total_m], axis=0), FINE)
        work.append(dict(fine=fine, coarse=coarse, f_lo=float(f_lo), f_hi=float(f_hi), offset=offset,
                         arrival=arrival, drv_db=drv_db, xo=xo, gains=gains,
                         power=power, noise_power=noise_power, hf_conf=hf_conf,
                         total=total, total_m=total_m, fine_m=fine_m, woofer_pre_hp=woofer_pre_hp,
                         upper_ways=upper_ways, woofer_pre_hp_m=woofer_pre_hp_m, upper_ways_m=upper_ways_m))
        speakers.append({
            "name": spk["name"], "input": spk["input"], "eq": [], "gain": 0.0,
            "ways": [{"name": ways[wi]["name"], "channel": spk["channels"][wi],
                      "filters": crossover_filters(cfg, wi), "gain": gains[wi],
                      "invert": inverts[wi], "delay": int(delays[wi])} for wi in range(n_ways)],
        })

    if tgt_info["natural_hf_bypassed"]:
        notes.append(
            "Natural Treble is bypassed because custom target curve points modify frequencies above "
            f"{NATURAL_HF_BLEND_HZ[0]:.0f} Hz. Clear the custom curve to use Natural Treble, or turn off "
            "Natural Treble to use only the custom curve."
        )
    elif tgt_info["natural_hf_active"] and work:
        anchor = (GRID >= NATURAL_HF_ANCHOR_HZ[0]) & (GRID <= NATURAL_HF_ANCHOR_HZ[1])
        # Normalize each speaker to its 300-600 Hz anchor power before averaging so L/R level
        # asymmetry cannot bias the shared treble target toward the louder channel.
        norm_powers, norm_noises = [], []
        for w in work:
            ref_db = float(np.mean(_smooth_db(f, w["power"], 1 / 3)[anchor]))
            ref_lin = max(10.0 ** (ref_db / 10.0), 1e-20)
            norm_powers.append(w["power"] / ref_lin)
            if w["noise_power"] is not None:
                norm_noises.append(w["noise_power"] / ref_lin)
        avg_power = np.mean(norm_powers, axis=0)
        p_grid = np.maximum(dsp.smooth(f, avg_power, GRID, 1 / 24), 1e-20)
        nat_db = 10.0 * np.log10(np.maximum(_NAT_SMOOTH @ p_grid, 1e-20))
        if len(norm_noises) == len(work):
            avg_noise = np.mean(norm_noises, axis=0)
            nat_snr_db = _smooth_db(f, avg_power, 1 / 3) - _smooth_db(f, avg_noise, 1 / 3)
            nat_conf = _snr_confidence(nat_snr_db, GRID) * cal_conf
        else:
            nat_conf = cal_conf
        shape, raw_dev, applied_dev = bounded_natural_treble(
            shape, nat_db, GRID, confidence=nat_conf,
        )
        hi_mask = GRID >= NATURAL_HF_BLEND_HZ[0]
        tgt_info["natural_hf_raw_range_db"] = [
            round(float(np.min(raw_dev[hi_mask])), 2),
            round(float(np.max(raw_dev[hi_mask])), 2),
        ]
        tgt_info["natural_hf_applied_range_db"] = [
            round(float(np.min(applied_dev[hi_mask])), 2),
            round(float(np.max(applied_dev[hi_mask])), 2),
        ]
        for w in work:
            sel = (GRID >= max(2 * w["f_lo"], 200)) & (GRID <= min(w["f_hi"] / 2, 6000))
            if not sel.any():
                sel = (GRID >= w["f_lo"]) & (GRID <= w["f_hi"])
            w["offset"] = float(np.mean((w["fine"] - shape)[sel]))

    # speakers: equal level and equal arrival time at the microphone
    common = min(w["offset"] for w in work)
    latest = max(w["arrival"] for w in work)
    for spk, w in zip(speakers, work):
        spk["delay"] = int(round(latest - w["arrival"]))

    # subwoofer: timing-robust crossover, level, delay and polarity across all speakers & positions
    sub, wait, sub_analysis, uncertainty_ms = None, 0, None, 0.0
    if config.sub(cfg):
        raw_sub_irs = meas["irs"]["sub"]
        sub_pos = [p for p in (valid_pos or range(len(raw_sub_irs))) if p < len(raw_sub_irs)] or list(range(len(raw_sub_irs)))
        all_offsets = meas.get("offsets", {}).get("sub") or [0.0] * len(raw_sub_irs)
        # (on its own device, the subwoofer's level relative to the speakers is the one
        # measured through the playback engines, like its delay)
        all_gains = meas.get("gains", {}).get("sub") or [0.0] * len(all_offsets)
        offsets = [all_offsets[p] for p in sub_pos]
        gains = [all_gains[p] for p in sub_pos]
        hs = [np.fft.rfft(raw_sub_irs[p], NFFT) / mic * np.exp(-2j * np.pi * f * off / fs) * 10 ** (gain / 20)
              for p, off, gain in zip(sub_pos, offsets, gains)]
        sub_db = _smooth_db(f, np.mean([np.abs(h) ** 2 for h in hs], axis=0), 1 / 6)
        uncertainty_ms = crossover.effective_uncertainty_ms(cfg)
        opt = crossover.optimize_subwoofer(
            cfg,
            [w["woofer_pre_hp"] for w in work],
            [w["upper_ways"] for w in work],
            [spk["delay"] for spk in speakers],
            [w["offset"] for w in work],
            common,
            hs,
            sub_db,
            f,
            GRID,
            FINE,
            shape,
            fs,
            NFFT,
            [spk["name"] for spk in speakers],
            fallback_arrival=latest,
        )
        fc = float(opt["crossover_hz"])
        sub_analysis = opt["analysis"]
        lp = dsp.linkwitz_riley("Lowpass", fc, "LR4")
        h_lp = dsp.response(lp, fs, f)
        if abs(fc - float(config.sub(cfg)["crossover"])) > 1e-6:
            h_hp = dsp.response(dsp.linkwitz_riley("Highpass", fc, "LR4"), fs, f)
            for spk, w, tot in zip(speakers, work, opt["speaker_totals"]):
                spk["ways"][0]["filters"] = crossover_filters(cfg, 0, sub_fc=fc)
                w["total"] = tot
                w["fine"] = _smooth_db(f, np.mean([np.abs(t) ** 2 for t in tot], axis=0), FINE)
                w["total_m"] = [wf * h_hp + up for wf, up in zip(w["woofer_pre_hp_m"], w["upper_ways_m"])]
                w["fine_m"] = _smooth_db(f, np.mean([np.abs(t) ** 2 for t in w["total_m"]], axis=0), FINE)
        late = opt["late_samp"]  # > 0: the subwoofer arrives later, so the speakers must wait for it
        flip = opt["invert"]
        wait = max(late, 0)
        sub = {"name": "Subwoofer", "channel": config.sub(cfg)["channel"], "device": config.sub_device(cfg),
               "crossover": round(fc, 1), "filters": lp, "gains": opt["sub_gains"],
               "invert": bool(flip), "delay": int(max(-late, 0))}
        # room noise (rumble) must not pass for deep bass: the subwoofer is only corrected
        # down to where it is clearly above the noise floor of its measurement
        floor = 0.0
        if meas["irs"].get("noise_sub") is not None and len(meas["irs"]["noise_sub"]):
            noise_sub = [meas["irs"]["noise_sub"][p] for p in sub_pos if p < len(meas["irs"]["noise_sub"])] or list(meas["irs"]["noise_sub"])
            noise_db = _smooth_db(f, np.mean([np.abs(np.fft.rfft(n, NFFT) / mic * 10 ** (g / 20)) ** 2
                                              for n, g in zip(noise_sub, gains)], axis=0), 1 / 3)
            hidden = np.where((_smooth_db(f, np.mean([np.abs(h) ** 2 for h in hs], axis=0), 1 / 3) < noise_db + 10)
                              & (GRID < fc))[0]
            if len(hidden) and hidden[-1] + 1 < len(GRID):
                floor = float(GRID[hidden[-1] + 1])
                if floor > 30:
                    notes.append(f"Room noise is louder than the subwoofer below {floor:.0f} Hz, so nothing is "
                                 "corrected there. For deeper correction, measure when it is quieter or allow "
                                 "a higher subwoofer test level.")
        if sub["delay"] > 0.25 * fs or wait > 0.25 * fs:
            notes.append("The delay between the output devices is unusually long; sound will lag behind video.")
        for si, (spk, w, gain) in enumerate(zip(speakers, work, sub["gains"])):
            rel = sub["delay"] - spk["delay"] - wait
            term = [h * h_lp * 10 ** (gain / 20) * (-1 if flip else 1) * np.exp(-2j * np.pi * f * rel / fs) for h in hs]
            power = np.mean([np.abs(t + b) ** 2 for t, b in zip(w["total"], term)], axis=0)
            w["bass"] = {"speaker": w["fine"], "sub": _smooth_db(f, np.mean([np.abs(b) ** 2 for b in term], axis=0), FINE)}
            w["fine"], w["coarse"] = _smooth_db(f, power, FINE), _smooth_db(f, power, COARSE)
            # with the changes by hand. (A speaker's own level also sets what it sends to the
            # subwoofer; its polarity and delay do not.)
            rel_m = rel + ms(sub_adj[1]) - ms(spk_adj[si][1])
            term_m = [h * h_lp * 10 ** ((gain + sub_adj[0]) / 20) * (-1 if flip ^ sub_adj[2] else 1)
                      * np.exp(-2j * np.pi * f * rel_m / fs) for h in hs]
            w["sub_term_m"] = term_m
            power_m = np.mean([np.abs(t + b) ** 2 for t, b in zip(w["total_m"], term_m)], axis=0)
            w["bass_m"] = {"speaker": w["fine_m"],
                           "sub": _smooth_db(f, np.mean([np.abs(b) ** 2 for b in term_m], axis=0), FINE)}
            w["fine_m"] = _smooth_db(f, power_m, FINE)
            third, wide = _smooth_db(f, power, 1 / 3), _smooth_db(f, power, 1.0)
            ok = np.where(wide > np.median(third[(GRID >= 200) & (GRID <= 5000)]) - 6)[0]
            w["f_lo"] = float(tgt["f_min"] or max(GRID[ok[0]] if len(ok) else GRID[0], floor))

    hf_boost_cap = _hf_boost_ceiling(GRID, tgt["max_boost"])
    curves, eq_peak = [], 0.0
    for spk, w in zip(speakers, work):
        for way in spk["ways"]:
            way["delay"] += spk["delay"] + wait
        want_fine = shape + w["offset"] - w["fine"]
        want_coarse = shape + w["offset"] - w["coarse"]
        # cut peaks precisely, but fill only broad dips (narrow dips are cancellations)
        wanted = np.where(want_fine < 0, want_fine, np.clip(np.minimum(want_fine, want_coarse), 0, None))
        wanted = np.clip(wanted, -tgt["max_cut"], tgt["max_boost"])
        # avoid aggressively boosting >6-10 kHz dips, low-SNR regions, or uncalibrated HF tails
        wanted = np.where(wanted > 0, np.minimum(wanted, hf_boost_cap) * w["hf_conf"], wanted)
        # fade the correction out towards the limits of the speaker; boosts fade over a
        # full octave at both ends so EQ never pushes a driver past its rolloff
        up, down = np.log2(GRID / w["f_lo"]), np.log2(w["f_hi"] / GRID)
        edge = np.clip(np.minimum(np.where(wanted > 0, up, up * 2),
                                  np.where(wanted > 0, down, down * 2)) + 0.01, 0, 1)
        spk["eq"] = fit_peq(GRID, wanted * edge, fs, int(tgt["n_filters"]), w["f_lo"], w["f_hi"],
                            tgt["max_boost"], tgt["max_cut"])
        w["eq_db"] = dsp.db(dsp.response(spk["eq"], fs, GRID))
        w["trim"] = common - w["offset"]
        eq_peak = max(eq_peak, float(np.max(w["eq_db"])) + w["trim"])
    headroom = max(eq_peak, 0.0)  # keep the digital signal from clipping
    if sub:  # the subwoofer adds up all speakers' bass
        summed = float(dsp.db(sum(10 ** ((np.max(w["eq_db"]) + w["trim"] + g) / 20)
                                  for w, g in zip(work, sub["gains"]))))
        if summed > headroom + 3:
            notes.append(f"The subwoofer needs a high digital level, which costs {summed - headroom:.0f} dB of "
                         "overall volume. Turn up the subwoofer's own volume and measure again.")
        headroom = max(headroom, summed)
    # a level raised by hand: everything else plays that much quieter, so nothing clips
    raised = [sa[0] + wa[0] for sa, ws in zip(spk_adj, way_adj) for wa in ws]
    raised += [sa[0] + sub_adj[0] for sa in spk_adj] if sub else []
    shift = round(max(max(raised, default=0.0), 0.0), 1)
    for si, (spk, w) in enumerate(zip(speakers, work)):
        spk["gain"] = round(w["trim"] - headroom, 1)
        c = {
            "name": spk["name"],
            "measured": w["fine"] - common,
            "predicted": w["fine_m"] + w["eq_db"] + w["trim"] + spk_adj[si][0] - common,
            "range": [round(w["f_lo"]), round(w["f_hi"])],
            "drivers": [],
        }
        if n_ways > 1:
            for wi, way in enumerate(spk["ways"]):
                low = (ways[wi].get("min_freq") or 0) / 2.5 if wi else 0
                rawc = np.where(GRID >= low, w["drv_db"][wi] - common, np.nan)
                c["drivers"].append({"name": way["name"], "raw": rawc,
                                     "filtered": rawc + dsp.db(dsp.response(way["filters"], fs, GRID)) + way["gain"]
                                     + way_adj[si][wi][0]})
        if sub:
            c["bass"] = {k: v - common for k, v in w.get("bass_m", w["bass"]).items()}
            c["bass"]["sum"] = w["fine_m"] - common
            env = crossover.response_envelope(
                w["total_m"], w["sub_term_m"], f, GRID, FINE, fs, uncertainty_ms,
                w["eq_db"], w["trim"] + spk_adj[si][0] - common,
            )
            if env is not None:
                c["predicted_min"] = env["predicted_min"]
                c["predicted_max"] = env["predicted_max"]
                c["bass"]["sum_min"] = env["bass_sum_min"] - common
                c["bass"]["sum_max"] = env["bass_sum_max"] - common
        curves.append(c)

    # Enforce >= 0.5 dB sine-wave digital margin on the measured rounded transfer functions
    # BEFORE snapshotting `auto`, so TV App (`auto`) never depends on PC manual adjustments.
    headroom = _enforce_rounded_headroom(speakers, sub, fs, headroom, min_margin_db=0.5)
    auto = copy.deepcopy({"speakers": speakers, "sub": sub})  # as measured, before the changes by hand
    for spk, sa, ws in zip(speakers, spk_adj, way_adj):
        spk["gain"] = round(spk["gain"] + sa[0] - shift, 1)
        for way, wa in zip(spk["ways"], ws):
            way["gain"] = round(way["gain"] + wa[0], 1)
            way["invert"] = bool(way["invert"] ^ wa[2] ^ sa[2])
            way["delay"] += ms(sa[1]) + ms(wa[1])
    if sub:
        sub["gains"] = [round(g + sub_adj[0], 1) for g in sub["gains"]]
        sub["invert"] = bool(sub["invert"] ^ sub_adj[2])
        sub["delay"] += ms(sub_adj[1])
    # Re-verify >= 0.5 dB sine margin after manual adjustments (without mutating `auto`).
    headroom = _enforce_rounded_headroom(speakers, sub, fs, headroom, min_margin_db=0.5)
    early = min([way["delay"] for spk in speakers for way in spk["ways"]] + ([sub["delay"]] if sub else []))
    if early < 0:  # nothing can play before its sound arrives: the others wait instead
        for way in (way for spk in speakers for way in spk["ways"]):
            way["delay"] -= early
        if sub:
            sub["delay"] -= early
    if shift:
        notes.append(f"A level is raised by hand, so everything plays {shift:.1f} dB quieter: loud passages "
                     "must not clip. Turn the volume up by as much.")
    quality["arrivals_ms"] = [
        {
            "speaker": spk["name"],
            "arrival_ms": round(w["arrival"] * 1000.0 / fs, 3),
            "delay_samples": int(spk["delay"]),
        }
        for spk, w in zip(speakers, work)
    ]
    result = {"fs": fs, "speakers": speakers, "sub": sub, "sub_analysis": sub_analysis,
              "quality": {k: v for k, v in quality.items() if k != "valid_indices"},
              "curves": curves, "freq": GRID, "target": shape, "target_info": tgt_info,
              "dual_output_timing": meas.get("dual_output_timing", []),
              "headroom": round(headroom, 1), "warnings": diagnostics.measurement_warnings(meas, quality) + notes,
              "auto": auto, "shift": shift, "changes": count_changes(cfg),
              "_common": float(common)}
    if verify_irs is not None:
        attach_verification(result, cfg, meas, cal, verify_irs)
    return result


def _enforce_rounded_headroom(speakers, sub, fs, headroom, min_margin_db=0.5):
    """Verify final rounded main and worst-phase summed subwoofer transfer functions on a dense
    65,536-point FFT grid and trim all speaker gains equally if sine margin is below `min_margin_db`.
    """
    f_chk = np.fft.rfftfreq(NFFT, 1.0 / fs)
    f_chk = f_chk[f_chk >= 5.0]
    h_eqs = []
    main_peak = 0.0
    for spk in speakers:
        h_eq = dsp.response(spk["eq"], fs, f_chk)
        h_eqs.append(h_eq)
        spk_lin = 10.0 ** (float(spk["gain"]) / 20.0)
        for way in spk["ways"]:
            h_way = dsp.response(way["filters"], fs, f_chk) * (10.0 ** (float(way["gain"]) / 20.0))
            pk = float(np.max(np.abs(h_eq * spk_lin * h_way)))
            if pk > main_peak:
                main_peak = pk
    sub_peak = 0.0
    if sub:
        h_sub_xo = dsp.response(sub["filters"], fs, f_chk)
        mag_sum = np.zeros(len(f_chk), float)
        for spk, h_eq, g_sub in zip(speakers, h_eqs, sub["gains"]):
            gain_lin = 10.0 ** ((float(spk["gain"]) + float(g_sub)) / 20.0)
            mag_sum += np.abs(h_eq * gain_lin * h_sub_xo)
        sub_peak = float(np.max(mag_sum))
    peak_db = float(dsp.db(max(main_peak, sub_peak)))
    extra_db = math.ceil(max(0.0, peak_db + float(min_margin_db)) * 10.0) / 10.0
    if extra_db > 0.0:
        for spk in speakers:
            spk["gain"] = round(float(spk["gain"]) - extra_db, 1)
        headroom = float(headroom) + extra_db
    return float(headroom)


def signature(result):
    """Deterministic fingerprint of the designed DSP filters, gains, delays and crossover.

    Included in the verification cache key so any algorithm change invalidates older checks
    rather than overlaying them onto a new design.
    """
    if not result:
        return None
    sub = result.get("sub")
    return {
        "fs": result.get("fs"),
        "headroom": result.get("headroom"),
        "shift": result.get("shift"),
        "speakers": [
            {
                "gain": s.get("gain"),
                "delay": s.get("delay"),
                "eq": s.get("eq"),
                "ways": [
                    {k: w.get(k) for k in ("channel", "gain", "delay", "invert", "filters")}
                    for w in s.get("ways", [])
                ],
            }
            for s in result.get("speakers", [])
        ],
        "sub": (
            {k: sub.get(k) for k in ("channel", "device", "crossover", "filters", "gains", "invert", "delay")}
            if sub else None
        ),
    }


def attach_verification(result, cfg, meas, cal=None, verify_irs=None, sweeps=None):
    """Overlay verified impulse responses onto an already-computed design dict in place."""
    if verify_irs is None or not result:
        return result
    fs = int(result["fs"])
    f = np.fft.rfftfreq(NFFT, 1 / fs)
    f[0] = 1e-3
    mic = dsp.calibration_gain(cal, f)
    common = float(result.get("_common", 0.0))
    headroom = float(result["headroom"])
    shift = float(result["shift"])
    sub = result.get("sub")
    notes = result.setdefault("warnings", [])
    reports = []
    for si, c in enumerate(result["curves"]):
        if si >= len(verify_irs):
            continue
        h = np.fft.rfft(verify_irs[si], NFFT) / mic
        c["verified"] = _smooth_db(f, np.abs(h) ** 2, FINE) - common + headroom + shift
        c["verified_raw"] = c["verified"].copy()
        sweep = sweeps[si] if sweeps and si < len(sweeps) else {}
        reports.append(verification_report.channel(result, cfg, meas, si, f, mic, h, c["verified"], sweep))
        f_lo, f_hi = c["range"]
        win = _arrival_band_window(f, f_lo, f_hi)
        c["verified_arrival_ms"] = round((_earliest_direct_peak(np.fft.irfft(h * win, NFFT), fs, band=win) / fs - PRE)
                                          * 1000, 3)
        if sub and sub["device"]:
            # measured through the system audio path: neither its volume nor its latency is known
            c["verified"] += reports[-1]["normalization_db"] or 0
            c["verified_arrival_ms"] = None
            fc = sub.get("crossover", config.sub(cfg)["crossover"])
            around = (GRID >= fc / 1.4) & (GRID <= fc * 1.4)
            diff_around = (c["predicted"] - c["verified"])[around]
            missing = float(np.mean(diff_around))
            max_missing = float(np.max(diff_around))
            if (missing > 2.5 or (missing > 1.2 and max_missing > 5.0)) and not any("add up" in n for n in notes):
                detail = (f"{missing:.0f} dB is missing" if missing > 2.5
                          else f"up to {max_missing:.0f} dB is missing")
                notes.append(f"Subwoofer and speakers do not add up as predicted around {fc:g} Hz "
                             f"({detail}). A timing change is one possible cause. "
                             "Press \"Measure result again\" with the microphone in the same position.")
    result["verification_report"] = verification_report.summarize(reports)
    return result


def to_json(obj):
    """Design -> plain JSON-serialisable structure (curves rounded, NaN -> None)."""
    if isinstance(obj, dict):
        return {k: to_json(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [None if not np.isfinite(v) else round(float(v), 2) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj
