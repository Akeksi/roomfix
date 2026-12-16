"""Timing-robust subwoofer crossover, delay and polarity optimization.

When a subwoofer runs on a separate output device, relative acoustic timing
between the two DACs varies slightly over time and across engine restarts.
A solution tuned only for 0 ms offset can sit near a steep phase boundary
where a 1-2 ms shift causes severe cancellation.

This module evaluates candidate delays, polarities and crossover frequencies
across a weighted set of relative timing offsets using physically exact complex
frequency-response shifts, scoring Left and Right speakers separately across
all valid microphone positions, and produces a predicted response uncertainty
envelope for the UI.
"""
import numpy as np
from scipy import signal

from . import dsp

DEFAULT_DUAL_UNCERTAINTY_MS = 1.0
MAX_UNCERTAINTY_MS = 5.0
OFFSET_STENCIL = np.array([-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0], dtype=float)
CANDIDATE_CROSSOVERS = (60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0)


def timing_grid(uncertainty_ms):
    """Return (offsets_ms, weights, nominal_index) for timing uncertainty evaluation.

    With uncertainty_ms=1.0, offsets are 0, +-0.25, +-0.5, +-1.0, +-2.0 ms with
    Gaussian weights favoring plausible offsets while keeping adverse tails active.
    """
    u = float(uncertainty_ms or 0.0)
    if u <= 1e-6:
        return np.array([0.0]), np.array([1.0]), 0
    offsets = u * OFFSET_STENCIL
    weights = np.exp(-0.5 * (offsets / u) ** 2)
    weights /= weights.sum()
    return offsets, weights, 4


def effective_uncertainty_ms(cfg):
    """Configured timing uncertainty in ms (defaults to 1.0 ms for dual-DAC, 0.0 ms same-DAC)."""
    sub = cfg.get("sub") or {}
    val = sub.get("timing_uncertainty_ms")
    if val is not None:
        return float(np.clip(float(val), 0.0, MAX_UNCERTAINTY_MS))
    has_other = bool(sub.get("device") and sub.get("device") != cfg.get("output_device"))
    return DEFAULT_DUAL_UNCERTAINTY_MS if has_other else 0.0


def _smooth_matrix(f_lin, f_out, octaves):
    """Linear fractional-octave smoothing matrix matching dsp.smooth() on f_lin."""
    df = f_lin[1] - f_lin[0]
    n_in = len(f_lin)
    w = np.zeros(n_in, dtype=float)
    w[1:] = 1.0 / np.arange(1, n_in)
    half = 2.0 ** (np.asarray(octaves) / 2.0)
    lo = np.clip(np.floor(f_out / half / df).astype(int), 1, n_in - 1)
    hi = np.clip(np.ceil(f_out * half / df).astype(int) + 1, lo + 1, n_in)
    mat = np.zeros((len(f_out), n_in), dtype=float)
    for i in range(len(f_out)):
        ww = w[lo[i]:hi[i]]
        mat[i, lo[i]:hi[i]] = ww / max(float(ww.sum()), 1e-30)
    return mat


def _unwrap_index(idx, nfft):
    return idx if idx < nfft // 2 else idx - nfft


def _anchor_delay(spk_totals, spk_delays, spk_offsets, common, hs_sub, h_lp, sub_offset,
                  f, fs, fc, nfft, fallback_arrival=None):
    """Physical crossover-band bulk delay (samples; >0 delays sub, <0 delays speakers).

    Anchors on the crossover-band energy arrival of speakers and subwoofer so
    speakers with internal bass DSP group delay stay near true group alignment,
    while clamping unreasonable late room-ringing peaks when speakers roll off.
    """
    n_spk = len(spk_totals)
    band = (f > max(25.0, fc / 2.0)) & (f < fc * 2.0)
    upper = sum(
        spk_totals[si][0] * np.exp(-2j * np.pi * f * spk_delays[si] / fs) * 10.0 ** ((common - spk_offsets[si]) / 20.0)
        for si in range(n_spk)
    )
    lower = hs_sub[0] * h_lp * 10.0 ** ((common - sub_offset) / 20.0) * n_spk

    seen_up = np.zeros(len(f), complex)
    seen_lo = np.zeros(len(f), complex)
    cross = np.zeros(len(f), complex)
    seen_up[band] = upper[band]
    seen_lo[band] = lower[band]
    cross[band] = lower[band] * np.conj(upper[band])

    t_up = _unwrap_index(dsp.envelope_peak(np.fft.irfft(seen_up, nfft)), nfft)
    t_lo = _unwrap_index(dsp.envelope_peak(np.fft.irfft(seen_lo, nfft)), nfft)
    if fallback_arrival is not None:
        # Guard against deep speaker rolloff at very low fc where room ringing peaks 30+ ms late
        max_lag = int(round(0.022 * fs))
        if t_up < fallback_arrival - int(round(0.005 * fs)) or t_up > fallback_arrival + max_lag:
            t_up = float(np.clip(t_up, fallback_arrival, fallback_arrival + max_lag))

    approx_late = int(round(t_lo - t_up))
    span = max(int(round(fs / fc)), int(round(0.008 * fs)))
    near = approx_late + np.arange(-span, span + 1)
    env = np.abs(signal.hilbert(np.fft.irfft(cross, nfft)))
    bulk_late = int(near[int(np.argmax(env[near % nfft]))])
    return -bulk_late  # signed_sub_delay (>0 delays sub, <0 delays speakers)


def _sub_level_offset(sub_db, grid, shape, fc):
    """Estimate subwoofer in-band level offset (dB relative to target shape).

    Anchors the subwoofer's usable passband `[sub_lo, sub_hi]` to a modal-resistant
    reference (75th percentile of active bins within 18 dB of peak) so a narrow room
    mode peak cannot exclude deep bass (e.g. 35-55 Hz) or over-attenuate the subwoofer,
    while clamping peaks within PEQ cut capability (<= +10 dB above target).
    """
    sub_band = (grid >= 20.0) & (grid <= max(fc, 120.0))
    peak_all = float(np.max(sub_db[sub_band]))
    active = sub_band & (sub_db >= peak_all - 18.0)
    ref = float(np.percentile(sub_db[active], 75)) if np.any(active) else peak_all
    sub_ok = np.where(sub_band & (sub_db >= ref - 6.0))[0]
    sub_lo = float(grid[sub_ok[0]]) if len(sub_ok) else fc / 2.5
    sub_hi = float(grid[sub_ok[-1]]) if len(sub_ok) else max(fc, 90.0)
    lo = max(25.0, sub_lo)
    hi = min(max(fc, 85.0), max(sub_hi, lo * 1.25))
    if hi < lo * 1.2:
        lo, hi = max(20.0, lo / 1.3), hi * 1.3
    sel = (grid >= lo) & (grid <= hi)
    diff = sub_db - shape
    if not sel.any():
        return float(np.mean(diff)), sub_lo
    d_sel = diff[sel]
    sub_offset = max(float(np.median(d_sel)), float(np.max(d_sel)) - 10.0)
    return sub_offset, sub_lo


def _eval_batch(delays_samp, inv, spk_arr, sub_base, inc_db, off_phase, f_sub, fs, S,
                offsets_spk, g_shape, core_w, core_mask, w_off, idx0, anchor_samp, fc,
                dist_weight=0.80, headroom_est_db=0.0, eq_aware=False, max_cut=12.0, max_boost=6.0):
    """Vectorized evaluation of a 1D array of candidate signed delays for one polarity."""
    sign = -1.0 if inv else 1.0
    n_del = len(delays_samp)
    n_off = off_phase.shape[0]
    n_spk, n_pos, _ = spk_arr.shape
    st = S.T

    base_ph = sign * np.exp(-2j * np.pi * np.outer(delays_samp, f_sub) / fs)

    chunk_size = 24
    results = []
    for c0 in range(0, n_del, chunk_size):
        c1 = min(c0 + chunk_size, n_del)
        m = c1 - c0
        ph = base_ph[c0:c1, None, :] * off_phase[None, :, :]

        rms_sq = np.zeros((m, n_off), dtype=float)
        eq_rms_sq = np.zeros((m, n_off), dtype=float)
        dip = np.full((m, n_off), np.inf, dtype=float)
        cancel = np.full((m, n_off), np.inf, dtype=float)
        boost_need = np.zeros((m, n_off), dtype=float)
        spread_sum = np.zeros(m, dtype=float)
        per_spk_nom_sum = np.zeros((m, n_spk), dtype=float)
        per_spk_worst_sum = np.zeros((m, n_spk), dtype=float)
        per_spk_spread = np.zeros((m, n_spk), dtype=float)

        for si in range(n_spk):
            pwr = np.zeros((m, n_off, spk_arr.shape[2]), dtype=float)
            for pi in range(n_pos):
                tot = spk_arr[si, pi][None, None, :] + sub_base[si, pi][None, None, :] * ph
                pwr += (tot.real ** 2 + tot.imag ** 2)
            pwr *= (1.0 / n_pos)
            db_coh = 10.0 * np.log10(np.maximum(np.matmul(pwr, st), 1e-20))
            err = db_coh - offsets_spk[si] - g_shape[None, None, :]
            sum_gain = db_coh - inc_db[si][None, None, :]

            rms_sq += np.sum(core_w[None, None, :] * (err ** 2), axis=2)

            if eq_aware:
                # Approximate EQ-corrected residual: peaks up to max_cut are cheaply cuttable
                # (zero headroom cost), whereas dips beyond modest boost or timing shifts remain.
                nom_err = err[:, idx0:idx0 + 1, :]
                est_eq = np.clip(-nom_err, -max_cut, min(max_boost, 4.0))
                # Narrow cancellations (sum_gain < -2 dB) should not be assumed fillable by EQ
                fillable = np.clip((sum_gain[:, idx0:idx0 + 1, :] + 4.0) / 3.0, 0.0, 1.0)
                est_eq = np.where(est_eq > 0.0, est_eq * fillable, est_eq)
                post_err = err + est_eq
                eq_rms_sq += np.sum(core_w[None, None, :] * (post_err ** 2), axis=2)
                dip_src = post_err[:, :, core_mask]
            else:
                dip_src = err[:, :, core_mask]

            core_err = err[:, :, core_mask]
            core_sum = sum_gain[:, :, core_mask]
            spk_dip = 0.5 * np.min(dip_src, axis=2) + 0.5 * np.percentile(dip_src, 15, axis=2)
            spk_can = 0.5 * np.min(core_sum, axis=2) + 0.5 * np.percentile(core_sum, 15, axis=2)
            spk_boost = np.mean(np.maximum(0.0, -core_err), axis=2)

            dip = np.minimum(dip, spk_dip)
            cancel = np.minimum(cancel, spk_can)
            boost_need = np.maximum(boost_need, spk_boost)

            core_db = db_coh[:, :, core_mask]
            mean_db = np.sum(w_off[None, :, None] * core_db, axis=1)
            var_db = np.sum(w_off[None, :, None] * (core_db - mean_db[:, None, :]) ** 2, axis=1)
            spk_spread = np.sqrt(np.mean(var_db, axis=1))
            spread_sum += spk_spread
            per_spk_nom_sum[:, si] = spk_can[:, idx0]
            per_spk_worst_sum[:, si] = np.min(spk_can, axis=1)
            per_spk_spread[:, si] = spk_spread

        rms_per_off = np.sqrt((eq_rms_sq if eq_aware else rms_sq) / n_spk)
        w_rms = np.sum(w_off[None, :] * rms_per_off, axis=1)
        worst_rms = np.max(rms_per_off, axis=1)
        fragility = spread_sum / n_spk
        w_boost = np.sum(w_off[None, :] * boost_need, axis=1)

        w_can_pen = np.sum(w_off[None, :] * np.maximum(0.0, -1.0 - cancel) ** 2, axis=1)
        worst_can_pen = np.maximum(0.0, -2.0 - np.min(cancel, axis=1)) ** 2
        dip_thresh = -3.5 if eq_aware else -4.5
        worst_dip_thresh = -5.5 if eq_aware else -6.5
        w_dip_pen = np.sum(w_off[None, :] * np.maximum(0.0, dip_thresh - dip) ** 2, axis=1)
        worst_dip_pen = np.maximum(0.0, worst_dip_thresh - np.min(dip, axis=1)) ** 2

        delta_cycles = np.abs(delays_samp[c0:c1] - anchor_samp) / (fs / fc)
        dist_pen = dist_weight * (delta_cycles ** 2)

        scores = (
            1.00 * w_rms
            + 0.40 * worst_rms
            + 0.40 * fragility
            + 0.30 * w_boost
            + 0.25 * w_can_pen
            + 0.15 * worst_can_pen
            + 0.14 * w_dip_pen
            + 0.10 * worst_dip_pen
            + dist_pen
        )

        for i in range(m):
            results.append({
                "delay_samp": int(delays_samp[c0 + i]),
                "invert": bool(inv),
                "score": float(scores[i]),
                "weighted_rms_db": float(w_rms[i]),
                "worst_rms_db": float(worst_rms[i]),
                "nominal_rms_db": float(rms_per_off[i, idx0]),
                "nominal_dip_db": float(dip[i, idx0]),
                "worst_dip_db": float(np.min(dip[i])),
                "nominal_sum_db": float(cancel[i, idx0]),
                "worst_sum_db": float(np.min(cancel[i])),
                "fragility_db": float(fragility[i]),
                "boost_demand_db": float(w_boost[i]),
                "headroom_est_db": float(headroom_est_db),
                "per_speaker": [
                    {
                        "nominal_sum_db": round(float(per_spk_nom_sum[i, si]), 2),
                        "worst_sum_db": round(float(per_spk_worst_sum[i, si]), 2),
                        "spread_db": round(float(per_spk_spread[i, si]), 2),
                    }
                    for si in range(n_spk)
                ],
            })
    return results


def optimize_at_crossover(spk_totals, spk_delays, spk_offsets, common, hs_sub, sub_db,
                          f, grid, fine_oct, shape, fs, fc, nfft, uncertainty_ms,
                          anchor_samp=None, fallback_arrival=None):
    """Optimize subwoofer signed delay & polarity at one crossover frequency `fc`."""
    n_spk = len(spk_totals)
    n_pos = len(hs_sub)
    lp = dsp.linkwitz_riley("Lowpass", fc, "LR4")
    h_lp_full = dsp.response(lp, fs, f)

    sub_offset, sub_lo = _sub_level_offset(sub_db, grid, shape, fc)
    sub_gains = [round(o - sub_offset, 1) for o in spk_offsets]

    if anchor_samp is None:
        anchor_samp = _anchor_delay(
            spk_totals, spk_delays, spk_offsets, common, hs_sub, h_lp_full, sub_offset,
            f, fs, fc, nfft, fallback_arrival=fallback_arrival,
        )

    f_lo_grid = max(30.0, fc / 2.5)
    f_hi_grid = min(320.0, fc * 2.2)
    grid_sel = (grid >= f_lo_grid) & (grid <= f_hi_grid)
    g_eval = grid[grid_sel]
    g_oct = fine_oct[grid_sel]
    g_shape = shape[grid_sel]

    core_w = 0.25 + 0.75 * np.exp(-0.5 * (np.log2(g_eval / fc) / 0.75) ** 2)
    core_w /= core_w.sum()
    core_mask = (g_eval >= fc / 1.6) & (g_eval <= fc * 1.6)
    if not np.any(core_mask):
        core_mask = np.ones(len(g_eval), dtype=bool)

    f_max_bin = float(g_eval[-1] * (2.0 ** (g_oct[-1] / 2.0)) * 1.05)
    n_bins = min(len(f), int(np.searchsorted(f, f_max_bin)) + 2)
    f_sub = f[:n_bins]
    S = _smooth_matrix(f_sub, g_eval, g_oct)
    h_lp = h_lp_full[:n_bins]

    offsets_ms, w_off, idx0 = timing_grid(uncertainty_ms)
    offsets_samp = offsets_ms * fs / 1000.0
    off_phase = np.exp(-2j * np.pi * np.outer(offsets_samp, f_sub) / fs)

    spk_arr = np.zeros((n_spk, n_pos, n_bins), dtype=np.complex128)
    sub_base = np.zeros((n_spk, n_pos, n_bins), dtype=np.complex128)
    inc_db = np.zeros((n_spk, len(g_eval)), dtype=float)

    for si in range(n_spk):
        ph = np.exp(-2j * np.pi * f_sub * spk_delays[si] / fs)
        g_lin = 10.0 ** (sub_gains[si] / 20.0)
        for pi in range(n_pos):
            spk_arr[si, pi] = spk_totals[si][pi][:n_bins] * ph
            sub_base[si, pi] = hs_sub[pi][:n_bins] * h_lp * g_lin
        p_inc = np.mean(np.abs(spk_arr[si]) ** 2 + np.abs(sub_base[si]) ** 2, axis=0)
        inc_db[si] = 10.0 * np.log10(np.maximum(S @ p_inc, 1e-20))

    sub_sum_db = float(dsp.db(sum(10.0 ** ((common - o + g) / 20.0) for o, g in zip(spk_offsets, sub_gains))))

    search_s = min(0.014, max(0.009, 1.15 / fc))
    span_samp = int(round(search_s * fs))
    coarse_step = max(1, int(round(0.25 * fs / 1000.0)))
    coarse_delays = np.arange(anchor_samp - span_samp, anchor_samp + span_samp + 1, coarse_step, dtype=int)

    best_by_pol = {}
    for inv in (False, True):
        coarse_res = _eval_batch(
            coarse_delays, inv, spk_arr, sub_base, inc_db, off_phase, f_sub, fs, S,
            spk_offsets, g_shape, core_w, core_mask, w_off, idx0, anchor_samp, fc,
            headroom_est_db=sub_sum_db,
        )
        best = min(coarse_res, key=lambda r: r["score"])
        fine_half = int(round(0.5 * fs / 1000.0))
        fine_delays = np.arange(best["delay_samp"] - fine_half, best["delay_samp"] + fine_half + 1, 2, dtype=int)
        fine_res = _eval_batch(
            fine_delays, inv, spk_arr, sub_base, inc_db, off_phase, f_sub, fs, S,
            spk_offsets, g_shape, core_w, core_mask, w_off, idx0, anchor_samp, fc,
            headroom_est_db=sub_sum_db,
        )
        best_fine = min(fine_res, key=lambda r: r["score"])
        best_by_pol[inv] = best_fine if best_fine["score"] < best["score"] else best

    best_inv = False if best_by_pol[False]["score"] <= best_by_pol[True]["score"] else True
    chosen = best_by_pol[best_inv]
    alt = best_by_pol[not best_inv]
    return {
        "crossover_hz": float(fc),
        "anchor_samp": int(anchor_samp),
        "sub_offset": float(sub_offset),
        "sub_lo": float(sub_lo),
        "sub_gains": sub_gains,
        "chosen": chosen,
        "alternative": alt,
    }


def evaluate_common_band(spk_totals, spk_delays, spk_offsets, common, hs_sub, sub_gains,
                         f, grid, fine_oct, shape, fs, fc, uncertainty_ms,
                         delay_samp, invert, band=(40.0, 250.0), max_cut=12.0, max_boost=6.0,
                         spk_raw_db=None, anchor_samp=None, dist_weight=0.0):
    """Evaluate a candidate (fc, delay, polarity) on a fixed bass-to-lower-mid band for
    fair EQ-aware comparison across different crossover frequencies."""
    n_spk = len(spk_totals)
    n_pos = len(hs_sub)
    lp = dsp.linkwitz_riley("Lowpass", fc, "LR4")
    h_lp_full = dsp.response(lp, fs, f)

    grid_sel = (grid >= band[0]) & (grid <= band[1])
    g_eval = grid[grid_sel]
    g_oct = fine_oct[grid_sel]
    g_shape = shape[grid_sel]
    core_w = np.ones(len(g_eval), dtype=float) / len(g_eval)
    core_mask = (g_eval >= max(band[0], fc / 1.8)) & (g_eval <= min(band[1], fc * 1.8))
    if not np.any(core_mask):
        core_mask = np.ones(len(g_eval), dtype=bool)

    f_max_bin = float(g_eval[-1] * (2.0 ** (g_oct[-1] / 2.0)) * 1.05)
    n_bins = min(len(f), int(np.searchsorted(f, f_max_bin)) + 2)
    f_sub = f[:n_bins]
    S = _smooth_matrix(f_sub, g_eval, g_oct)
    h_lp = h_lp_full[:n_bins]

    offsets_ms, w_off, idx0 = timing_grid(uncertainty_ms)
    offsets_samp = offsets_ms * fs / 1000.0
    off_phase = np.exp(-2j * np.pi * np.outer(offsets_samp, f_sub) / fs)

    spk_arr = np.zeros((n_spk, n_pos, n_bins), dtype=np.complex128)
    sub_base = np.zeros((n_spk, n_pos, n_bins), dtype=np.complex128)
    inc_db = np.zeros((n_spk, len(g_eval)), dtype=float)
    for si in range(n_spk):
        ph = np.exp(-2j * np.pi * f_sub * spk_delays[si] / fs)
        g_lin = 10.0 ** (sub_gains[si] / 20.0)
        for pi in range(n_pos):
            spk_arr[si, pi] = spk_totals[si][pi][:n_bins] * ph
            sub_base[si, pi] = hs_sub[pi][:n_bins] * h_lp * g_lin
        p_inc = np.mean(np.abs(spk_arr[si]) ** 2 + np.abs(sub_base[si]) ** 2, axis=0)
        inc_db[si] = 10.0 * np.log10(np.maximum(S @ p_inc, 1e-20))

    sub_sum_db = float(dsp.db(sum(10.0 ** ((common - o + g) / 20.0) for o, g in zip(spk_offsets, sub_gains))))
    ref_anchor = delay_samp if anchor_samp is None else int(anchor_samp)
    res = _eval_batch(
        np.array([delay_samp], dtype=int), invert, spk_arr, sub_base, inc_db, off_phase,
        f_sub, fs, S, spk_offsets, g_shape, core_w, core_mask, w_off, idx0, ref_anchor, fc,
        dist_weight=dist_weight, headroom_est_db=sub_sum_db, eq_aware=True,
        max_cut=max_cut, max_boost=max_boost,
    )[0]
    # Penalize crossing below the main speakers' usable bass capability (check both the
    # passband just above fc and the crossover transition itself so a nearby room mode cannot
    # hide steep low-frequency speaker rolloff right at fc).
    rolloff_pen = 0.0
    if spk_raw_db is not None:
        above = (grid >= fc) & (grid <= fc * 1.45)
        at_xo = (grid >= fc * 0.85) & (grid <= fc * 1.15)
        shortfall = 0.0
        if np.any(above):
            shortfall = max(shortfall, max(
                max(0.0, -4.0 - float(np.mean((spk_raw_db[si] - spk_offsets[si] - shape)[above])))
                for si in range(n_spk)
            ))
        if np.any(at_xo):
            shortfall = max(shortfall, max(
                max(0.0, -5.0 - float(np.mean((spk_raw_db[si] - spk_offsets[si] - shape)[at_xo])))
                for si in range(n_spk)
            ))
        rolloff_pen = 0.35 * (shortfall ** 2)
    hdrm_pen = 0.25 * max(0.0, sub_sum_db - 4.0)
    loc_pen = 0.03 * max(0.0, fc - 120.0)
    res["common_score"] = float(res["score"] + rolloff_pen + hdrm_pen + loc_pen)
    return res


def optimize_subwoofer(cfg, woofer_resps, upper_resps, spk_delays, spk_offsets, common,
                       hs_sub, sub_db, f, grid, fine_oct, shape, fs, nfft, speaker_names,
                       fallback_arrival=None):
    """Optimize subwoofer crossover, delay and polarity with timing uncertainty."""
    sub_cfg = cfg["sub"]
    tgt = cfg["target"]
    user_fc = float(sub_cfg["crossover"])
    auto_xo = bool(sub_cfg.get("auto_crossover", False))
    uncertainty_ms = effective_uncertainty_ms(cfg)
    offsets_ms, _, _ = timing_grid(uncertainty_ms)

    max_safe_fc = 160.0
    if cfg.get("crossover", {}).get("freqs"):
        max_safe_fc = min(max_safe_fc, float(cfg["crossover"]["freqs"][0]) / 2.0)

    cand_freqs = sorted({fc for fc in CANDIDATE_CROSSOVERS if 60.0 <= fc <= max_safe_fc} | {user_fc})

    # Precompute raw (no subwoofer HP) smoothed speaker responses to detect speaker bass rolloff
    n_bins_raw = min(len(f), int(np.searchsorted(f, 450.0)) + 2)
    f_raw = f[:n_bins_raw]
    low_mask = grid <= 300.0
    S_raw = _smooth_matrix(f_raw, grid[low_mask], fine_oct[low_mask])
    spk_raw_db = []
    for w_list, u_list in zip(woofer_resps, upper_resps):
        pwr = np.mean([np.abs(w[:n_bins_raw] + u[:n_bins_raw]) ** 2 for w, u in zip(w_list, u_list)], axis=0)
        db_full = np.zeros(len(grid), dtype=float)
        db_full[low_mask] = 10.0 * np.log10(np.maximum(S_raw @ pwr, 1e-20))
        spk_raw_db.append(db_full)

    def spk_totals_for(fc):
        h_hp = dsp.response(dsp.linkwitz_riley("Highpass", fc, "LR4"), fs, f)
        return [
            [w * h_hp + u for w, u in zip(w_list, u_list)]
            for w_list, u_list in zip(woofer_resps, upper_resps)
        ]

    # Compute the physical anchor at a non-rolled-off crossover frequency so deep speaker
    # rolloff/modal ringing below cutoff cannot pull the shared group anchor +10 ms late.
    anchor_fc = user_fc
    for fc_try in sorted({fc for fc in cand_freqs if fc >= user_fc and fc <= 120.0} | {user_fc}):
        at_xo = (grid >= fc_try * 0.85) & (grid <= fc_try * 1.15)
        if np.any(at_xo) and all(
            float(np.mean((spk_raw_db[si] - spk_offsets[si] - shape)[at_xo])) > -4.0
            for si in range(len(spk_raw_db))
        ):
            anchor_fc = fc_try
            break
    anchor_totals = spk_totals_for(anchor_fc)
    user_totals = anchor_totals if abs(anchor_fc - user_fc) < 1e-6 else spk_totals_for(user_fc)
    anchor_sub_offset, base_sub_lo = _sub_level_offset(sub_db, grid, shape, anchor_fc)
    if abs(anchor_fc - user_fc) >= 1e-6:
        _, base_sub_lo = _sub_level_offset(sub_db, grid, shape, user_fc)
    anchor_h_lp = dsp.response(dsp.linkwitz_riley("Lowpass", anchor_fc, "LR4"), fs, f)
    shared_anchor = _anchor_delay(
        anchor_totals, spk_delays, spk_offsets, common, hs_sub, anchor_h_lp, anchor_sub_offset,
        f, fs, anchor_fc, nfft, fallback_arrival=fallback_arrival,
    )

    common_band = (max(35.0, min(55.0, base_sub_lo)), min(260.0, max(200.0, max(cand_freqs) * 1.5)))

    candidates = []
    by_fc = {}
    for fc in cand_freqs:
        totals = user_totals if abs(fc - user_fc) < 1e-6 else spk_totals_for(fc)
        opt = optimize_at_crossover(
            totals, spk_delays, spk_offsets, common, hs_sub, sub_db,
            f, grid, fine_oct, shape, fs, fc, nfft, uncertainty_ms,
            anchor_samp=shared_anchor, fallback_arrival=fallback_arrival,
        )
        ch = opt["chosen"]
        ev = evaluate_common_band(
            totals, spk_delays, spk_offsets, common, hs_sub, opt["sub_gains"],
            f, grid, fine_oct, shape, fs, fc, uncertainty_ms,
            ch["delay_samp"], ch["invert"], band=common_band,
            max_cut=float(tgt["max_cut"]), max_boost=float(tgt["max_boost"]),
            spk_raw_db=spk_raw_db, anchor_samp=shared_anchor, dist_weight=0.45,
        )
        by_fc[fc] = (opt, ev, totals)
        candidates.append({
            "crossover_hz": round(float(fc), 1),
            "delay_ms": round(max(ch["delay_samp"], 0) * 1000.0 / fs, 2),
            "signed_delay_ms": round(ch["delay_samp"] * 1000.0 / fs, 2),
            "invert": bool(ch["invert"]),
            "score": round(ev["common_score"], 2),
            "weighted_rms_db": round(ev["weighted_rms_db"], 2),
            "worst_rms_db": round(ev["worst_rms_db"], 2),
            "worst_dip_db": round(ev["worst_dip_db"], 1),
            "worst_sum_db": round(ev["worst_sum_db"], 1),
            "fragility_db": round(ev["fragility_db"], 2),
            "sub_sum_db": round(ch["headroom_est_db"], 1),
        })

    best_cand = min(candidates, key=lambda c: c["score"])
    recommended_fc = float(best_cand["crossover_hz"])
    selected_fc = recommended_fc if auto_xo else user_fc
    opt, _, selected_totals = by_fc[selected_fc]
    ch = opt["chosen"]
    alt = opt["alternative"]

    for item, name in zip(ch["per_speaker"], speaker_names):
        item["name"] = name

    pol_label = "inverted" if ch["invert"] else "normal"
    alt_pol_label = "inverted" if alt["invert"] else "normal"
    delay_ms = max(ch["delay_samp"], 0) * 1000.0 / fs
    if uncertainty_ms > 0:
        span_ms = float(offsets_ms[-1])
        summary = (
            f"Selected {selected_fc:g} Hz crossover, {pol_label} polarity and {delay_ms:.2f} ms subwoofer delay "
            f"across ±{span_ms:g} ms timing uncertainty (σ = {uncertainty_ms:g} ms): "
            f"crossover error {ch['nominal_rms_db']:.2f} dB RMS nominal / {ch['worst_rms_db']:.2f} dB worst-case, "
            f"worst summation dip {ch['worst_sum_db']:+.1f} dB vs incoherent sum "
            f"(alternative {alt_pol_label} polarity: {alt['worst_rms_db']:.2f} dB worst-case RMS, "
            f"{alt['worst_sum_db']:+.1f} dB worst sum)."
        )
    else:
        summary = (
            f"Selected {selected_fc:g} Hz crossover, {pol_label} polarity and {delay_ms:.2f} ms subwoofer delay "
            f"(same-device clock): crossover error {ch['nominal_rms_db']:.2f} dB RMS, "
            f"minimum summation {ch['nominal_sum_db']:+.1f} dB vs incoherent sum."
        )
    user_cand = next(c for c in candidates if abs(c["crossover_hz"] - selected_fc) < 1e-6)
    if not auto_xo and abs(recommended_fc - selected_fc) >= 5.0 and best_cand["score"] < user_cand["score"] - 0.8:
        summary += (
            f" {recommended_fc:g} Hz scores better for timing robustness "
            f"(estimated worst-case dip {best_cand['worst_dip_db']:+.1f} dB vs {user_cand['worst_dip_db']:+.1f} dB)."
        )

    analysis = {
        "crossover_hz": round(selected_fc, 1),
        "configured_crossover_hz": round(user_fc, 1),
        "auto_crossover": auto_xo,
        "recommended_crossover_hz": round(recommended_fc, 1),
        "delay_ms": round(delay_ms, 2),
        "signed_delay_ms": round(ch["delay_samp"] * 1000.0 / fs, 2),
        "invert": bool(ch["invert"]),
        "uncertainty_ms": round(uncertainty_ms, 2),
        "offsets_ms": [round(float(x), 3) for x in offsets_ms],
        "nominal": {
            "rms_db": round(ch["nominal_rms_db"], 2),
            "worst_dip_db": round(ch["nominal_dip_db"], 1),
            "min_sum_db": round(ch["nominal_sum_db"], 1),
        },
        "adverse": {
            "rms_db": round(ch["worst_rms_db"], 2),
            "worst_dip_db": round(ch["worst_dip_db"], 1),
            "min_sum_db": round(ch["worst_sum_db"], 1),
            "spread_db": round(ch["fragility_db"], 2),
        },
        "alternative_polarity": {
            "invert": bool(alt["invert"]),
            "delay_ms": round(max(alt["delay_samp"], 0) * 1000.0 / fs, 2),
            "nominal_rms_db": round(alt["nominal_rms_db"], 2),
            "worst_rms_db": round(alt["worst_rms_db"], 2),
            "worst_dip_db": round(alt["worst_dip_db"], 1),
            "min_sum_db": round(alt["worst_sum_db"], 1),
            "score": round(alt["score"], 2),
        },
        "per_speaker": ch["per_speaker"],
        "candidates": candidates,
        "summary": summary,
    }
    return {
        "crossover_hz": selected_fc,
        "late_samp": -int(ch["delay_samp"]),
        "invert": bool(ch["invert"]),
        "sub_gains": opt["sub_gains"],
        "sub_offset": opt["sub_offset"],
        "speaker_totals": selected_totals,
        "analysis": analysis,
    }


def response_envelope(spk_total_m, sub_term_m, f, grid, fine_oct, fs, uncertainty_ms,
                      eq_db, trim_minus_common):
    """Predicted response uncertainty envelope (min, max) across timing offsets."""
    if uncertainty_ms <= 1e-6:
        return None
    offsets_ms, _, _ = timing_grid(uncertainty_ms)
    offsets_samp = offsets_ms * fs / 1000.0
    n_pos = len(spk_total_m)

    n_bins = min(len(f), int(np.searchsorted(f, 700.0)) + 2)
    f_lo = f[:n_bins]
    low_grid_mask = grid <= 500.0
    g_lo = grid[low_grid_mask]
    S = _smooth_matrix(f_lo, g_lo, fine_oct[low_grid_mask])

    pwr_nom = np.mean([np.abs(t + b) ** 2 for t, b in zip(spk_total_m, sub_term_m)], axis=0)
    nom_db = 10.0 * np.log10(np.maximum(dsp.smooth(f, pwr_nom, grid, fine_oct), 1e-20))

    off_phase = np.exp(-2j * np.pi * np.outer(offsets_samp, f_lo) / fs)
    pwr_lo = np.zeros((len(offsets_samp), n_bins), dtype=float)
    for pi in range(n_pos):
        tot = spk_total_m[pi][:n_bins][None, :] + sub_term_m[pi][:n_bins][None, :] * off_phase
        pwr_lo += (tot.real ** 2 + tot.imag ** 2)
    pwr_lo *= (1.0 / n_pos)
    db_lo = 10.0 * np.log10(np.maximum(pwr_lo @ S.T, 1e-20))

    sum_min = nom_db.copy()
    sum_max = nom_db.copy()
    sum_min[low_grid_mask] = np.minimum(nom_db[low_grid_mask], np.min(db_lo, axis=0))
    sum_max[low_grid_mask] = np.maximum(nom_db[low_grid_mask], np.max(db_lo, axis=0))

    pred_min = sum_min + eq_db + trim_minus_common
    pred_max = sum_max + eq_db + trim_minus_common
    return {
        "predicted_min": pred_min,
        "predicted_max": pred_max,
        "bass_sum_min": sum_min,
        "bass_sum_max": sum_max,
    }
