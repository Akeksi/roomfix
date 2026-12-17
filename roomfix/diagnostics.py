"""Measurement quality, discontinuity and repeatability diagnostics.

Detects unreliable sweeps and impulse responses without misclassifying normal
room acoustics or speaker internal DSP group delay as clock drift:

- Microphone clipping and flat-top saturation.
- Broadband and passband signal-to-noise ratio.
- Audio dropouts and silent stream discontinuities (e.g. a dropped 10 ms WASAPI
  packet mid-sweep that PortAudio does not report as an xrun).
- Timing-reference confidence and competing early/late arrivals: genuine local maxima of
  the unmasked matched-filter envelope, never the edge of an excluded region.
- Frequency-dependent timing discrepancies across bands, distinguishing:
  * recording anchor shifts (all bands shift uniformly),
  * subwoofer-vs-speaker timing shifts (sub band shifts while mid/treble align),
  * mid-sweep stream discontinuities (both bass and lower-mid jump together by ~10 ms).
- Multi-position outlier / unreliable-position detection so bad positions are
  excluded from optimization when healthy positions exist.
"""
import re

import numpy as np
from scipy import signal

from . import dsp

BANDS = (
    ("30-100 Hz", 30.0, 100.0),
    ("100-220 Hz", 100.0, 220.0),
    ("220-500 Hz", 220.0, 500.0),
    ("500-1500 Hz", 500.0, 1500.0),
    ("1500-6000 Hz", 1500.0, 6000.0),
)


def _bandpass(x, lo, hi, fs, order=4):
    nyq = 0.5 * fs
    lo_c = max(5.0, min(lo, nyq * 0.9))
    hi_c = min(hi, nyq * 0.95)
    if hi_c <= lo_c * 1.05:
        return np.zeros_like(x, dtype=float)
    sos = signal.butter(order, [lo_c, hi_c], "bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, np.asarray(x, dtype=float))


# ---- Timing-reference competing-arrival analysis --------------------------------------
# Every limit is a time or an amplitude ratio, so results do not depend on the sample rate.
REF_SEARCH_S = 0.020          # competing arrivals are looked for within +-20 ms of the selected one
REF_PRIMARY_S = 0.0012        # half-width of the primary region around the selected arrival
REF_MIN_SNR_DB = 18.0
# A second arrival is distinct when the envelope between it and the selected arrival falls below
# 85 % of the lower of the two: the same test the earlier-direct-arrival selection uses.
REF_DISTINCT_VALLEY = 0.85
REF_SIDELOBE_MARGIN = 2.0     # must exceed twice the chirp's own autocorrelation sidelobe at that lag
REF_MIN_WIDTH_FRACTION = 0.5  # width at half prominence vs. the chirp autocorrelation main lobe
REF_REPORT_RATIO = 0.50       # weaker distinct arrivals are not listed
REF_EARLY_NOTE_RATIO = 0.50   # early_peak_ms
REF_EARLY_WARN_RATIO = 0.70   # competing earlier arrival outside the primary region
REF_LATE_NOTE_RATIO = 0.70    # late_reflection_ms
REF_LATE_WARN_RATIO = 0.85    # strong competing later arrival outside the primary region
REF_MAX_LISTED = 4
# Arrival selection (select_arrival): a reflection can be stronger than the direct sound, but it
# never arrives first. Every arrival the selection moves to reaches REF_DIRECT_RATIO of the
# strongest one; inside the primary region it must also reach REF_NEAR_RATIO of the arrival it
# replaces, as a lobe resolved from it.
REF_DIRECT_RATIO = 0.35
REF_NEAR_RATIO = 0.50
# Within this factor (2.2 dB) of a selection limit, noise or a small change can tip the choice
# between two captures of the same chirp: a direct arrival under 45 % of the strongest one is
# marginal. Every capture stores the resolved arrivals down to REF_DIRECT_RATIO / margin of the
# strongest, so that another capture's choice can be found among them.
REF_SELECTION_MARGIN = 0.45 / 0.35
REF_MAX_ARRIVALS = 12


def reference_autocorrelation(probe, fs):
    """Matched-filter envelope of one isolated reference chirp.

    Returns the main-lobe width at half height (`fwhm`, samples) and `bound[d]`, the highest
    level (relative to the main peak) the chirp's own correlation envelope reaches at a lag of
    `d` samples or more. A real second arrival must stand clearly above that bound; anything
    below it may be the selected arrival's own sidelobe structure.
    """
    p = np.asarray(probe, dtype=float)
    return lobe_resolution(np.abs(signal.hilbert(signal.fftconvolve(p, p[::-1], mode="full"))), fs)


def lobe_resolution(env, fs):
    """Main-lobe width and sidelobe bound (as reference_autocorrelation returns them) of the
    envelope a single isolated arrival has: `env` peaks once, anywhere in the array."""
    env = np.asarray(env, dtype=float)
    c = int(np.argmax(env))
    env = env / max(float(env[c]), 1e-30)
    m = min(c, len(env) - 1 - c)
    side = np.maximum(env[c:c + m + 1], env[c - m:c + 1][::-1])
    bound = np.maximum.accumulate(side[::-1])[::-1]
    fwhm = float(signal.peak_widths(env, [c], rel_height=0.5)[0][0])
    return {"fwhm": max(fwhm, 1.0), "bound": bound, "fs": float(fs)}


def _reference_peaks(env, k, fs, ac, excl, span):
    """Every local maximum of the unmasked envelope within +-span of the selected arrival `k`,
    with independently measured height, prominence, valley depth and width.

    Nothing is zeroed or cut before the maxima are found, so the edge of the primary region
    can never become a peak: a sample on the falling flank of a lobe is not a local maximum.
    """
    lo, hi = max(0, k - span), min(len(env), k + span + 1)
    a, b = max(0, lo - 1), min(len(env), hi + 1)
    peaks = signal.find_peaks(env[a:b])[0] + a
    peaks = peaks[(peaks >= lo) & (peaks < hi)]
    if not len(peaks):
        return []
    prom = signal.peak_prominences(env, peaks, wlen=2 * span + 1)
    widths = signal.peak_widths(env, peaks, rel_height=0.5, prominence_data=prom)[0]
    ref = float(env[k])
    res = int(np.ceil(ac["fwhm"]))
    half = 0.5 * ac["fwhm"]
    out = []
    for p, pr, w in zip(peaks, prom[0], widths):
        p = int(p)
        d = p - k
        if abs(d) < res:  # inside the main lobe: not resolvable from the selected arrival
            continue
        h = float(env[p])
        i0, i1 = min(p, k), max(p, k)
        valley = float(np.min(env[i0:i1 + 1]))
        sidelobe = float(ac["bound"][abs(d)]) if abs(d) < len(ac["bound"]) else 0.0
        distinct = valley < REF_DISTINCT_VALLEY * min(h, ref)
        prominent = float(pr) >= (1.0 - REF_DISTINCT_VALLEY) * h
        wide = float(w) >= REF_MIN_WIDTH_FRACTION * ac["fwhm"]
        above_sidelobes = h > REF_SIDELOBE_MARGIN * sidelobe * ref
        out.append({
            "sample": p,
            "delay_samples": int(d),
            "delay_ms": round(d * 1000.0 / fs, 3),
            "ratio": round(h / max(ref, 1e-30), 3),
            "prominence": round(float(pr) / max(ref, 1e-30), 3),
            "valley_ratio": round(valley / max(h, 1e-30), 3),
            "width_ms": round(float(w) * 1000.0 / fs, 3),
            "inside_primary": bool(abs(d) <= excl),
            "near_boundary": bool(abs(abs(d) - excl) <= half),
            "genuine": bool(distinct and prominent and wide and above_sidelobes),
        })
    return out


def select_arrival(env, fs, resolution=None):
    """The arrival a timing analysis locks onto in a correlation or impulse-response envelope.

    1. More than REF_PRIMARY_S and at most REF_SEARCH_S before the strongest peak, the earliest
       peak of at least REF_DIRECT_RATIO of it, separated from it by a valley below
       REF_DISTINCT_VALLEY, is the direct arrival.
    2. With `resolution` (lobe_resolution of one isolated arrival in this kind of envelope), an
       earlier arrival within REF_PRIMARY_S of the one selected so far is the direct arrival when
       it is resolved from it (as _reference_peaks tells one from that arrival's own sidelobes)
       and reaches REF_NEAR_RATIO of it. It must also reach REF_DIRECT_RATIO of the strongest
       peak, the limit of the first rule: otherwise the two relative limits would chain, and
       after a switch to a weak direct arrival the second could step on to a lobe at
       REF_NEAR_RATIO of that one (pre-ringing of a TV's processing, for example).

    Neither rule acts unless the strongest peak is 18 dB above the envelope median, and every
    arrival either rule selects stands 10 times above it.
    Returns `k` (the selected sample), `k_max` (the strongest), `direct` (rule 1 moved the
    selection), `near_from` (the sample rule 2 moved it from, or None) and `near_lobes`: every
    resolved earlier arrival rule 2 weighed, with `headroom` (how far above its nearest limit
    it is: 1.0 at the limit) and that `limit` ("ratio", "strongest" or "noise").
    """
    env = np.asarray(env, dtype=float)
    k_max = int(np.argmax(env))
    peak = float(env[k_max])
    out = {"k": k_max, "k_max": k_max, "direct": False, "near_from": None, "near_lobes": []}
    med = float(np.median(env)) + 1e-12
    if peak <= 0.0 or float(dsp.db(peak / med)) < REF_MIN_SNR_DB:
        return out
    span = int(round(REF_SEARCH_S * fs))
    excl = max(1, int(round(REF_PRIMARY_S * fs)))
    floor = max(REF_DIRECT_RATIO * peak, 10.0 * med)
    floor_kind = "strongest" if REF_DIRECT_RATIO * peak >= 10.0 * med else "noise"
    k = k_max
    lo = max(0, k_max - span)
    if k_max > excl + lo:
        # find_peaks never reports the first or last sample of what it is given: keep one
        # neighbour beyond each end, or a peak exactly excl + 1 samples earlier is missed
        a = max(0, lo - 1)
        cands = signal.find_peaks(env[a:k_max - excl + 1], height=floor, distance=excl)[0] + a
        for cand in cands[(cands >= lo) & (cands < k_max - excl)]:
            cand = int(cand)
            if float(np.min(env[cand:k_max + 1])) < REF_DISTINCT_VALLEY * min(float(env[cand]), peak):
                k = cand
                out["direct"] = True
                break
    if resolution is not None:
        ref = float(env[k])
        for c in _reference_peaks(env, k, fs, resolution, excl, excl):
            if c["delay_samples"] >= 0 or not c["genuine"]:
                continue
            h = float(env[c["sample"]])
            by_ratio, by_floor = h / (REF_NEAR_RATIO * ref), h / floor
            out["near_lobes"].append({"sample": c["sample"], "ratio": h / ref, "headroom": min(by_ratio, by_floor),
                                      "limit": "ratio" if by_ratio <= by_floor else floor_kind})
        near = [lobe["sample"] for lobe in out["near_lobes"] if lobe["headroom"] >= 1.0]
        if near:
            out["near_from"] = k
            k = min(near)
    out["k"] = int(k)
    return out


def _selection_tip(sel):
    """The pair of arrivals rule 2 of select_arrival decided within REF_SELECTION_MARGIN of
    one of its limits, where another capture of the same chirp may decide the other way:
    (the earlier arrival's lobe, the sample of the other arrival of the pair, whether the
    earlier one was taken), or None."""
    k = sel["k"]
    k0 = k if sel["near_from"] is None else sel["near_from"]
    best = None
    for lobe in sel["near_lobes"]:
        if lobe["sample"] == k and lobe["headroom"] < REF_SELECTION_MARGIN:
            # taken; without it, the next qualifying arrival (or the one it replaced) would be
            later = [m["sample"] for m in sel["near_lobes"] if m["headroom"] >= 1.0 and m["sample"] > k]
            tip = (lobe, min(later + [k0]), True)
        elif lobe["sample"] < k and 1.0 / REF_SELECTION_MARGIN <= lobe["headroom"] < 1.0:
            tip = (lobe, k, False)  # passed over
        else:
            continue
        if best is None or abs(np.log(lobe["headroom"])) < abs(np.log(best[0]["headroom"])):
            best = tip
    return best


def _masked_maximum(env, k, fs, excl, span, peak_samples):
    """Where the former detector looked: the largest sample outside a zeroed +-excl window.
    Kept only to explain older warnings; it is not used for classification."""
    lo, hi = max(0, k - span), min(len(env), k + span + 1)
    region = env[lo:hi].copy()
    region[max(0, k - excl - lo):min(len(region), k + excl + 1 - lo)] = 0.0
    if not len(region) or float(np.max(region)) <= 0.0:
        return None
    j = lo + int(np.argmax(region))
    return {
        "delay_samples": int(j - k),
        "delay_ms": round((j - k) * 1000.0 / fs, 3),
        "ratio": round(float(env[j]) / max(float(env[k]), 1e-30), 3),
        "local_max": bool(j in peak_samples),
    }


def _empty_reference(warning):
    return {"arrival": 0.0, "snr_db": 0.0, "confident": False, "secondary_ratio": 1.0,
            "early_peak_ms": None, "late_reflection_ms": None, "selected_direct": False,
            "selected_near": False, "warning": warning, "classification": "invalid", "ambiguous": False, "reason": warning,
            "primary_sample": None, "secondary_sample": None, "secondary_delay_ms": None,
            "nearby_arrival_ms": None, "nearby_ratio": None, "competing_delay_ms": None,
            "competing_ratio": None, "exclusion_ms": None,
            "autocorr_width_ms": None, "candidates": [], "arrivals": [], "masked_max": None}


def analyze_timing_reference(rec_head, probe, fs):
    """Evaluate matched-filter arrival and confidence of a timing chirp.

    The arrival is chosen by select_arrival, as the speaker arrivals in design are: an earlier
    distinct arrival of 35 % or more of the strongest one is the direct arrival, more than
    1.2 ms (and at most 20 ms) before it; within 1.2 ms of the selected one, a resolved earlier
    arrival is when it also reaches 50 % of that one. Reflections cannot shift the impulse
    timeline then, and a wall close behind the reference speaker (a reflection about 1.1 ms
    after its direct sound, as strong or stronger) cannot make captures of the same chirp lock
    onto different arrivals.

    Competing arrivals are genuine local maxima of the unmasked correlation envelope that are
    resolved from the selected arrival (separated by at least the chirp's autocorrelation
    width, with a valley below 85 % of the lower peak, measurable prominence, a lobe at least
    half as wide as the chirp's own and a level well above the chirp's own sidelobes).

    - Outside the +-1.2 ms primary region: an earlier arrival of 70 % or more that the
      selection did not take makes the reference not confident, a later one of 85 % or more is
      reported.
    - Inside it, when a resolved earlier arrival came within REF_SELECTION_MARGIN (2.2 dB) of
      a limit of the selection, taken or not, another capture may decide the other way: the
      reference is ambiguous by their separation (ambiguous_nearby). Any other resolved arrival
      there is a nearby reflection that cannot take over the selection; it is listed without
      a warning.
    """
    rec_head = np.asarray(rec_head, dtype=float)
    probe = np.asarray(probe, dtype=float)
    if len(rec_head) < len(probe) + 4:
        return _empty_reference("Timing reference recording too short.")
    env = np.abs(signal.hilbert(signal.fftconvolve(rec_head, probe[::-1], mode="valid")))
    k_max = int(np.argmax(env))
    peak_max = float(env[k_max])
    med = float(np.median(env)) + 1e-12

    span = int(round(REF_SEARCH_S * fs))
    excl = max(1, int(round(REF_PRIMARY_S * fs)))

    # The earliest genuine wavefront: a distinct earlier arrival more than `excl` samples
    # (outside the primary region, as the competing-arrival analysis below counts it) and at
    # most `span` samples before the global maximum, then a resolved earlier one within `excl`
    # of that, told from the chirp's own sidelobes by its autocorrelation
    ac = reference_autocorrelation(probe, fs)
    sel = select_arrival(env, fs, ac)
    k = sel["k"]
    switched_to_direct = sel["direct"]
    near_from = sel["near_from"]
    k_direct = k if near_from is None else near_from  # where the first rule left the selection

    selected_peak = float(env[k])
    snr_db = float(dsp.db(selected_peak / med))
    arrival = float(k + dsp._parabola(env, k))

    # Competing arrivals: genuine local maxima of the unmasked envelope within +-20 ms
    peaks = _reference_peaks(env, k, fs, ac, excl, span)
    if k != k_max:
        # The selection has already established the stronger later arrival as distinct.
        for c in peaks:
            if c["sample"] == k_max:
                c["genuine"] = True
        if not any(c["sample"] == k_max for c in peaks):
            peaks.append({
                "sample": k_max, "delay_samples": int(k_max - k),
                "delay_ms": round((k_max - k) * 1000.0 / fs, 3),
                "ratio": round(peak_max / max(selected_peak, 1e-30), 3), "prominence": None,
                "valley_ratio": None, "width_ms": None, "inside_primary": bool(k_max - k <= excl),
                "near_boundary": False, "genuine": True,
            })
    genuine = sorted((c for c in peaks if c["genuine"]), key=lambda c: -c["ratio"])
    masked = _masked_maximum(env, k, fs, excl, span, {c["sample"] for c in peaks})

    def strongest(pred):
        return next((c for c in genuine if pred(c)), None)

    early_out = strongest(lambda c: c["delay_samples"] < 0 and not c["inside_primary"])
    late_out = strongest(lambda c: c["delay_samples"] > 0 and not c["inside_primary"])
    nearby = strongest(lambda c: c["inside_primary"])
    secondary = genuine[0] if genuine else None
    secondary_ratio = float(secondary["ratio"]) if secondary else 0.0

    early_peak_ms = (round(-early_out["delay_ms"], 2)
                     if early_out and early_out["ratio"] >= REF_EARLY_NOTE_RATIO else None)
    late_reflection_ms = (round(late_out["delay_ms"], 2)
                          if late_out and late_out["ratio"] >= REF_LATE_NOTE_RATIO else None)
    tip = _selection_tip(sel)
    excl_ms = excl * 1000.0 / fs
    margin_db = 20.0 * np.log10(REF_SELECTION_MARGIN)

    # How the selection got where it is, for the reason
    path = []
    if switched_to_direct:
        path.append(f"selected a distinct earlier arrival {(k_max - k_direct) * 1000.0 / fs:.2f} ms before the "
                    f"strongest one ({float(env[k_direct]) / max(peak_max, 1e-30) * 100:.0f}% of it)")
    if near_from is not None:
        path.append(f"{'then ' if switched_to_direct else 'selected '}a resolved arrival "
                    f"{(near_from - k) * 1000.0 / fs:.2f} ms before {'that one' if switched_to_direct else 'the strongest one'} "
                    f"({selected_peak / float(env[near_from]) * 100:.0f}% of it): a reflection can be stronger, "
                    "but never arrives first")

    pair = None
    if tip is not None:
        lobe, other, taken = tip
        pair = other if taken else lobe["sample"]  # the other arrival of the pair
        gap = abs(pair - k) * 1000.0 / fs
        h = float(env[lobe["sample"]])
        limit = {
            "ratio": f"the earlier one reached {lobe['ratio'] * 100:.0f}% of the later one, close to the "
                     f"{REF_NEAR_RATIO * 100:.0f}% from which an earlier arrival is taken",
            "strongest": f"the earlier one reached {h / peak_max * 100:.0f}% of the strongest arrival, close to the "
                         f"{REF_DIRECT_RATIO * 100:.0f}% from which an earlier arrival is taken",
            "noise": f"the earlier one stands {dsp.db(h / med):.0f} dB above the median level, close to the "
                     "20 dB from which an earlier arrival is taken",
        }[lobe["limit"]]
        tip_warning = (f"Timing reference has two arrivals {gap:.2f} ms apart and selected the "
                       f"{'earlier' if taken else 'later'} one; {limit}, so another capture may lock onto the "
                       f"{'later' if taken else 'earlier'} one, which moves the reference by {gap:.2f} ms.")
        tip_reason = (f"resolved earlier arrival inside the {excl_ms:.2f} ms primary region "
                      f"{'taken' if taken else 'passed over'} within {margin_db:.1f} dB of a selection limit: {limit}")

    warning = None
    reason = None
    classification = "clean"
    confident = snr_db >= REF_MIN_SNR_DB
    if snr_db < REF_MIN_SNR_DB:
        classification = "low_snr"
        warning = f"Low timing-reference SNR ({snr_db:.1f} dB)."
        reason = warning
    elif tip is not None:
        # The pair next to the selected arrival decides where the reference is
        classification = "ambiguous_nearby"
        confident = False
        warning = tip_warning
        reason = tip_reason
    elif switched_to_direct:
        lag_ms = (k_max - k) * 1000.0 / fs
        marginal = (float(env[k_direct]) < REF_DIRECT_RATIO * REF_SELECTION_MARGIN * peak_max) or (snr_db < 25.0)
        confident = not marginal
        classification = "direct_selected"
        if secondary_ratio >= 0.90 or marginal:
            warning = (f"Timing reference locked onto earlier direct arrival "
                       f"(reflection {lag_ms:.1f} ms later reached {secondary_ratio * 100:.0f}% of direct).")
    else:
        flags = []
        if early_out and early_out["ratio"] >= REF_EARLY_WARN_RATIO:
            flags.append((early_out["ratio"], "competing_earlier", early_out))
        if late_out and late_out["ratio"] >= REF_LATE_WARN_RATIO:
            flags.append((late_out["ratio"], "competing_later", late_out))
        if any(kind == "competing_earlier" for _, kind, _ in flags):
            confident = False
        if flags:
            _, classification, c = max(flags, key=lambda f: (f[0], f[2]["delay_samples"] < 0))
            gap = abs(c["delay_ms"])
            if classification == "competing_earlier":
                warning = (f"Timing reference has a competing earlier arrival ({gap:.1f} ms earlier, "
                           f"{c['ratio'] * 100:.0f}% of peak); speaker delay may be sensitive to reflections.")
                reason = (f"distinct earlier local maximum {gap:.2f} ms before the selected arrival, outside "
                          f"the {excl_ms:.2f} ms primary region, reached {c['ratio'] * 100:.0f}%")
            else:
                warning = (f"Timing reference has a strong competing reflection ({gap:.1f} ms later, "
                           f"{c['ratio'] * 100:.0f}% of peak).")
                reason = (f"distinct later local maximum {gap:.2f} ms after the selected arrival, outside "
                          f"the {excl_ms:.2f} ms primary region, reached {c['ratio'] * 100:.0f}%")
        elif nearby is not None and nearby["ratio"] >= REF_REPORT_RATIO:
            classification = "nearby_reflection"
            reason = (f"resolved arrival {abs(nearby['delay_ms']):.2f} ms "
                      f"{'earlier' if nearby['delay_samples'] < 0 else 'later'} at {nearby['ratio'] * 100:.0f}% "
                      f"inside the primary region cannot take over the selection, which takes an earlier "
                      f"arrival from {REF_NEAR_RATIO * 100:.0f}% of the later one and "
                      f"{REF_DIRECT_RATIO * 100:.0f}% of the strongest")
    if reason is None and masked is not None and not masked["local_max"] and masked["ratio"] >= REF_REPORT_RATIO:
        reason = (f"no competing arrival: the largest sample outside the primary region "
                  f"({masked['delay_ms']:+.2f} ms, {masked['ratio'] * 100:.0f}%) lies on the flank of a lobe, "
                  "not on a peak of its own")
    if path and classification != "low_snr":
        reason = "; ".join(path + ([reason] if reason else []))

    listed = [c for c in genuine if c["ratio"] >= REF_REPORT_RATIO][:REF_MAX_LISTED]
    # every arrival another capture of this chirp could lock onto, for consolidate_timing_reference
    reachable = [c for c in genuine
                 if float(env[c["sample"]]) >= REF_DIRECT_RATIO / REF_SELECTION_MARGIN * peak_max]
    behind = {"competing_earlier": early_out, "competing_later": late_out,
              "nearby_reflection": nearby, "direct_selected": secondary}.get(classification)
    if classification == "ambiguous_nearby":
        behind = {"delay_ms": round((pair - k) * 1000.0 / fs, 3),
                  "ratio": round(float(env[pair]) / max(selected_peak, 1e-30), 3)}
    return {
        "arrival": arrival,
        "snr_db": round(snr_db, 1),
        "secondary_ratio": round(secondary_ratio, 3),
        "early_peak_ms": early_peak_ms,
        "late_reflection_ms": late_reflection_ms,
        "selected_direct": bool(switched_to_direct),
        "selected_near": near_from is not None,
        "confident": bool(confident),
        "warning": warning,
        "classification": classification,
        "ambiguous": bool(not confident and classification != "low_snr"),
        "reason": reason,
        "primary_sample": int(k),
        "secondary_sample": int(secondary["sample"]) if secondary else None,
        "secondary_delay_ms": float(secondary["delay_ms"]) if secondary else None,
        "nearby_arrival_ms": float(nearby["delay_ms"]) if nearby else None,
        "nearby_ratio": float(nearby["ratio"]) if nearby else None,
        "competing_delay_ms": float(behind["delay_ms"]) if behind else None,
        "competing_ratio": float(behind["ratio"]) if behind else None,
        "exclusion_ms": round(excl_ms, 3),
        "autocorr_width_ms": round(ac["fwhm"] * 1000.0 / fs, 3),
        "candidates": [{key: c[key] for key in ("sample", "delay_ms", "ratio", "prominence", "valley_ratio",
                                                 "width_ms", "inside_primary", "near_boundary")}
                       for c in listed],
        "arrivals": [[c["delay_ms"], c["ratio"]] for c in reachable[:REF_MAX_ARRIVALS]],
        "masked_max": masked,
    }


def detect_clipping(rec):
    """Detect microphone clipping and flat-top saturation in a raw recording."""
    x = np.abs(np.asarray(rec, dtype=float))
    if not len(x):
        return {"peak": 0.0, "clipped": False, "clipped_samples": 0, "flat_top_run": 0}
    peak = float(np.max(x))
    clipped_mask = x >= 0.95
    clipped_samples = int(np.sum(clipped_mask))
    # Longest run of consecutive samples near full scale (>= 0.98)
    sat = x >= 0.98
    flat_top_run = 0
    if np.any(sat):
        padded = np.concatenate([[0], sat.astype(np.int8), [0]])
        diff = np.diff(padded)
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        flat_top_run = int(np.max(ends - starts)) if len(starts) else 0
    return {
        "peak": round(peak, 4),
        "clipped": bool(peak >= 0.95 or flat_top_run >= 3),
        "clipped_samples": clipped_samples,
        "flat_top_run": flat_top_run,
    }


def detect_sweep_discontinuity(rec, sweep, start, fs, f1=15.0, f2=22000.0):
    """Detect audio dropouts or sudden packet-skip discontinuities in a raw log-sweep recording.

    Two complementary time-domain checks (neither is confused by smooth speaker/TV DSP group delay):
    1. Sudden silence dropout (>= 2 ms drop > 24 dB below local sweep envelope).
    2. Broadband high-frequency click/step (> 6.5 kHz) during the low/mid portion of a broadband
       log sweep where f(t) < 2000 Hz, caused by an abrupt sample skip/insertion or loud transient.
    """
    rec = np.asarray(rec, dtype=float)
    n_sweep = len(sweep)
    if n_sweep < int(0.4 * fs) or len(rec) < start + n_sweep:
        return {"discontinuity": False, "dropout": False, "click_crest_db": 0.0, "reason": None}

    # Locate approximate acoustic onset of the sweep via broadband energy envelope
    seg = rec[start:min(len(rec), start + n_sweep + int(0.35 * fs))]
    win_n = max(1, int(round(0.010 * fs)))  # 10 ms RMS blocks
    n_blocks = len(seg) // win_n
    if n_blocks < 25:
        return {"discontinuity": False, "dropout": False, "click_crest_db": 0.0, "reason": None}
    blk_rms = np.sqrt(np.mean(seg[:n_blocks * win_n].reshape(n_blocks, win_n) ** 2, axis=1))
    # Active sweep body: middle 60% of the sweep (well clear of fade-in/out and deep bass rolloff)
    body_lo = max(1, int(0.25 * n_sweep / win_n))
    body_hi = min(n_blocks, int(0.90 * n_sweep / win_n))
    body = blk_rms[body_lo:body_hi]
    if len(body) < 10:
        return {"discontinuity": False, "dropout": False, "click_crest_db": 0.0, "reason": None}

    med_body = float(np.median(body))
    dropout = False
    dropout_t = None
    if med_body > 1e-5:
        # Look for an isolated near-zero block (>= 28 dB below surrounding blocks)
        # using fine 2 ms sub-blocks inside any suspect 10 ms block
        fine_n = max(1, int(round(0.002 * fs)))
        s0 = start + body_lo * win_n
        s1 = start + body_hi * win_n
        fine_cnt = (s1 - s0) // fine_n
        fine_rms = np.sqrt(np.mean(rec[s0:s0 + fine_cnt * fine_n].reshape(fine_cnt, fine_n) ** 2, axis=1))
        # Compare each 2 ms block against local 40 ms context (median of +-10 blocks)
        for idx in range(10, len(fine_rms) - 10):
            local = float(np.median(np.concatenate([fine_rms[idx - 10:idx - 2], fine_rms[idx + 3:idx + 11]])))
            if local > 5e-5 and fine_rms[idx] < local * 10 ** (-28.0 / 20.0):
                # Require at least 2 consecutive 2 ms quiet blocks (4 ms) OR near-digital-zero (< -60 dB)
                if (idx + 1 < len(fine_rms) and fine_rms[idx + 1] < local * 10 ** (-24.0 / 20.0)) or fine_rms[idx] < local * 1e-3:
                    dropout = True
                    dropout_t = round((body_lo * win_n + idx * fine_n) / fs, 2)
                    break

    # Broadband click / phase-step discontinuity check for wide-range sweeps
    click_crest_db = 0.0
    click_detected = False
    click_t = None
    if f1 <= 60.0 and f2 >= 10000.0 and fs >= 32000:
        dur = n_sweep / fs
        rate = dur / np.log(f2 / f1)
        # Time when instantaneous sweep frequency reaches 1600 Hz (4th harmonic still < 6.4 kHz)
        t_cut = rate * np.log(1600.0 / f1)
        t_beg = max(0.25, rate * np.log(60.0 / f1))
        if t_cut > t_beg + 0.3:
            # Allow up to 0.25 s latency before acoustic sweep arrives
            i0 = start + int(round((t_beg + 0.05) * fs))
            i1 = min(len(rec), start + int(round(t_cut * fs)))
            if i1 - i0 > int(0.3 * fs):
                sos_hp = signal.butter(6, 7500.0, "highpass", fs=fs, output="sos")
                hp = signal.sosfiltfilt(sos_hp, rec[max(0, i0 - 256):min(len(rec), i1 + 256)])
                hp = hp[256:256 + (i1 - i0)]
                # 1 ms moving peak vs robust noise floor (MAD)
                hop = max(1, int(round(0.001 * fs)))
                nb = len(hp) // hop
                if nb >= 50:
                    peaks = np.max(np.abs(hp[:nb * hop].reshape(nb, hop)), axis=1)
                    floor = float(np.percentile(peaks, 60)) + 1e-12
                    k_max = int(np.argmax(peaks))
                    peak_val = float(peaks[k_max])
                    click_crest_db = float(dsp.db(peak_val / floor))
                    # Require both large crest above HF floor (>= 24 dB) AND meaningful absolute amplitude
                    # relative to sweep body (>= -45 dB below sweep body RMS)
                    if click_crest_db >= 24.0 and peak_val > med_body * 10 ** (-45.0 / 20.0):
                        click_detected = True
                        click_t = round((i0 - start + k_max * hop) / fs, 2)

    reason = None
    if dropout:
        reason = f"Audio dropout detected at {dropout_t:.2f} s into the sweep."
    elif click_detected:
        reason = f"Sudden discontinuity or transient click detected at {click_t:.2f} s into the sweep ({click_crest_db:.1f} dB crest)."

    return {
        "discontinuity": bool(dropout or click_detected),
        "dropout": bool(dropout),
        "click_detected": bool(click_detected),
        "click_crest_db": round(click_crest_db, 1),
        "reason": reason,
    }


def _earliest_onset(ir, fs):
    """Earliest clear mid/high-frequency arrival (>= 25% of peak) to avoid mistaking
    a speaker's own early direct arrival for acausal pre-arrival glitch energy."""
    sos = signal.butter(2, [500.0, 8000.0], fs=fs, btype="bandpass", output="sos")
    env = np.abs(signal.hilbert(signal.sosfiltfilt(sos, ir)))
    peak = int(np.argmax(env))
    if env[peak] <= 0 or env[peak] < 10.0 * float(np.median(env)):
        return int(np.argmax(np.abs(ir)))
    start = max(0, peak - int(round(0.015 * fs)))
    region = env[start:peak + int(round(0.002 * fs))]
    cands = signal.find_peaks(region, height=0.25 * env[peak], distance=max(1, int(round(0.001 * fs))))[0]
    return start + int(cands[0]) if len(cands) else peak


def analyze_ir_quality(ir, fs, anchor=None, is_sub=False):
    """Single impulse-response health metrics: SNR, acausal pre-arrival energy, anchor offset."""
    ir = np.asarray(ir, dtype=float)
    n = len(ir)
    if n < int(0.05 * fs) or not np.isfinite(ir).all():
        return {"ok": False, "snr_db": 0.0, "pre_bp_db": 0.0, "pre_hp_db": 0.0, "issues": ["Invalid impulse response."]}

    if anchor is None:
        anchor = int(np.argmax(np.abs(ir[:int(0.1 * fs)]))) if is_sub else _earliest_onset(ir, fs)

    # Tail noise floor (last 15% of IR before taper)
    t_lo = int(0.60 * n)
    t_hi = int(0.85 * n)
    tail_rms = float(np.sqrt(np.mean(ir[t_lo:t_hi] ** 2))) if t_hi > t_lo else 1e-12
    peak = float(np.max(np.abs(ir)))
    snr_db = float(dsp.db(peak / max(tail_rms, 1e-12)))

    issues = []
    pre_bp_db = -99.0
    pre_hp_db = -99.0
    if not is_sub and anchor >= int(0.008 * fs):
        a_lo = max(0, anchor - int(round(0.015 * fs)))
        a_hi = max(a_lo + 1, anchor - int(round(0.001 * fs)))
        main_end = min(n, anchor + int(round(0.050 * fs)))
        if a_hi - a_lo >= int(0.004 * fs) and main_end > anchor:
            # Causal 2nd-order filters never leak post-arrival energy backwards in time
            # while keeping group delay small (~2.5 ms) so a 10 ms pre-arrival glitch stays
            # inside [anchor - 15 ms, anchor - 1 ms].
            sos_bp = signal.butter(2, [40.0, 250.0], "bandpass", fs=fs, output="sos")
            sos_hp = signal.butter(2, 250.0, "highpass", fs=fs, output="sos")
            ir_bp = signal.sosfilt(sos_bp, ir)
            ir_hp = signal.sosfilt(sos_hp, ir)
            pre_bp_db = float(dsp.db(np.max(np.abs(ir_bp[a_lo:a_hi])) / max(np.max(np.abs(ir_bp[anchor:main_end])), 1e-12)))
            pre_hp_db = float(dsp.db(np.max(np.abs(ir_hp[a_lo:a_hi])) / max(np.max(np.abs(ir_hp[anchor:main_end])), 1e-12)))
            # A negative 10 ms stream dropout shifts low/mid energy right into [anchor - 15 ms, anchor - 1 ms]
            if pre_bp_db > -18.5:
                issues.append(
                    f"Strong pre-arrival low-frequency energy ({pre_bp_db:.1f} dB before main arrival), "
                    "typical of a mid-sweep recording discontinuity or packet drop."
                )
            if pre_hp_db > -20.0:
                issues.append(
                    f"Strong pre-arrival mid/high energy ({pre_hp_db:.1f} dB before main arrival), "
                    "indicating a recording glitch or misaligned anchor."
                )

    if snr_db < (18.0 if is_sub else 25.0):
        issues.append(f"Low impulse signal-to-noise ratio ({snr_db:.1f} dB).")

    return {
        "ok": len(issues) == 0,
        "snr_db": round(snr_db, 1),
        "anchor_ms": round(anchor * 1000.0 / fs, 2),
        "pre_bp_db": round(pre_bp_db, 1),
        "pre_hp_db": round(pre_hp_db, 1),
        "issues": issues,
    }


def compare_band_timing(ir_current, ir_reference, fs, max_lag_ms=25.0):
    """Band-by-band cross-correlation lag (current relative to reference) for repeatability diagnostics.

    Positive lag means `ir_current` arrives later than `ir_reference`.
    Classifies any large discrepancy into:
      - "consistent": all correlated bands agree within ~2 ms
      - "uniform_shift": all bands shifted together (recording window / anchor shift)
      - "sub_timing_shift": low bass (<100 Hz) shifted while mid/treble (>220 Hz) stay aligned
      - "stream_discontinuity": bass AND lower-mid (220-500 Hz) jump together relative to treble
        (the exact signature of a WASAPI 10 ms packet dropout mid-sweep)
    """
    a = np.asarray(ir_reference, dtype=float)
    b = np.asarray(ir_current, dtype=float)
    win = min(len(a), len(b), int(0.25 * fs))
    a_w, b_w = a[:win], b[:win]
    max_samp = int(round(max_lag_ms * fs / 1000.0))

    band_results = []
    for label, lo, hi in BANDS:
        fa = _bandpass(a_w, lo, hi, fs)
        fb = _bandpass(b_w, lo, hi, fs)
        denom = float(np.sqrt(np.sum(fa ** 2) * np.sum(fb ** 2)))
        if denom < 1e-20:
            band_results.append({"band": label, "lo_hz": lo, "hi_hz": hi, "lag_ms": None, "corr": 0.0})
            continue
        cc = signal.correlate(fb, fa, mode="full")
        lags = signal.correlation_lags(len(fb), len(fa), mode="full")
        mask = np.abs(lags) <= max_samp
        cc_m, lags_m = cc[mask], lags[mask]
        k = int(np.argmax(cc_m))
        lag_samp = float(lags_m[k])
        if 0 < k < len(cc_m) - 1:
            lag_samp += float(dsp._parabola(cc_m, k))
        corr = float(cc_m[k] / denom)
        band_results.append({
            "band": label,
            "lo_hz": lo,
            "hi_hz": hi,
            "lag_ms": round(lag_samp * 1000.0 / fs, 2),
            "corr": round(corr, 3),
        })

    valid = [r for r in band_results if r["lag_ms"] is not None and r["corr"] >= 0.55]
    high = [r for r in valid if r["lo_hz"] >= 500.0]
    low = [r for r in valid if r["hi_hz"] <= 220.0]
    lower_mid = [r for r in valid if r["lo_hz"] == 220.0]

    ref_high_ms = float(np.median([r["lag_ms"] for r in high])) if high else 0.0
    max_step_ms = 0.0
    low_vs_high_ms = 0.0
    mid_vs_high_ms = 0.0
    if low and high:
        low_vs_high_ms = float(np.median([r["lag_ms"] for r in low]) - ref_high_ms)
    if lower_mid and high:
        mid_vs_high_ms = float(lower_mid[0]["lag_ms"] - ref_high_ms)
    if len(valid) >= 2:
        lags_v = [r["lag_ms"] for r in valid]
        max_step_ms = float(max(lags_v) - min(lags_v))

    classification = "consistent"
    warning = None
    if max_step_ms >= 3.0:
        # Both bass AND 220-500 Hz (main speaker above subwoofer crossover) jumped together vs treble
        if abs(low_vs_high_ms) >= 3.0 and abs(mid_vs_high_ms) >= 3.0 and np.sign(low_vs_high_ms) == np.sign(mid_vs_high_ms):
            classification = "stream_discontinuity"
            jump = 0.5 * (low_vs_high_ms + mid_vs_high_ms)
            near_10 = " (near one 10 ms Windows audio buffer packet)" if abs(abs(jump) - 10.0) <= 1.5 else ""
            warning = (
                f"Frequency-dependent timing jump of {jump:+.1f} ms between 30–500 Hz and >500 Hz{near_10}. "
                "Because midbass above the subwoofer crossover shifted by the same amount as deep bass, "
                "this indicates a recording or playback stream discontinuity during the sweep rather than DAC clock drift."
            )
        elif abs(low_vs_high_ms) >= 2.0 and abs(mid_vs_high_ms) < 2.0:
            classification = "sub_timing_shift"
            warning = (
                f"Low-frequency timing shifted by {low_vs_high_ms:+.1f} ms relative to midrange/treble "
                "while 220–6000 Hz stayed aligned, consistent with a subwoofer-to-speaker timing change."
            )
        else:
            classification = "band_discrepancy"
            warning = f"Frequency-dependent timing discrepancy of {max_step_ms:.1f} ms across bands; check sweep repeatability."
    elif abs(ref_high_ms) >= 2.5 and max_step_ms < 2.0:
        classification = "uniform_shift"
        warning = (
            f"All frequency bands shifted uniformly by {ref_high_ms:+.1f} ms (recording reference/anchor shift, "
            "not a relative DAC delay change)."
        )

    return {
        "bands": band_results,
        "classification": classification,
        "low_vs_high_ms": round(low_vs_high_ms, 2),
        "mid_vs_high_ms": round(mid_vs_high_ms, 2),
        "max_band_spread_ms": round(max_step_ms, 2),
        "uniform_shift_ms": round(ref_high_ms, 2),
        "warning": warning,
    }


def check_verification_sweep(rec, ir, sweep, start, fs, prev_ir=None, snr_db=None, timing=None):
    """Comprehensive reliability gate for a newly recorded verification sweep.

    Returns {ok, fatal_reason, warnings, clip, discontinuity, ir_quality, repeatability}.
    When `ok` is False, the caller must discard this verification and preserve the previous result.
    """
    clip = detect_clipping(rec)
    disc = detect_sweep_discontinuity(rec, sweep, start, fs)
    ir_q = analyze_ir_quality(ir, fs)
    rep = compare_band_timing(ir, prev_ir, fs) if prev_ir is not None else None

    warnings = []
    fatal = None

    if clip["clipped"]:
        fatal = "Microphone clipped during verification. Reduce the test level and retry."
    elif snr_db is not None and (not np.isfinite(snr_db) or snr_db < 25.0 or clip["peak"] < 1e-7):
        fatal = "Live sweep too quiet or noisy. Pause other audio and check the microphone and volume."
    elif disc["dropout"]:
        fatal = f"Unreliable verification: {disc['reason']} Previous result was kept."
    elif disc["click_detected"]:
        fatal = f"Unreliable verification: {disc['reason']} Previous result was kept."
    elif rep is not None and rep["classification"] == "stream_discontinuity":
        fatal = f"Unreliable verification: {rep['warning']} Previous result was kept."
    elif ir_q["pre_bp_db"] > -17.0 or ir_q["pre_hp_db"] > -18.0:
        fatal = (
            "Unreliable verification: strong energy appeared before the main acoustic arrival "
            f"(bass {ir_q['pre_bp_db']:.1f} dB, mid/high {ir_q['pre_hp_db']:.1f} dB), indicating a "
            "stream discontinuity during the sweep. Previous result was kept."
        )

    if not fatal:
        if ir_q["issues"]:
            warnings.extend(ir_q["issues"])
        if rep is not None and rep["warning"] and rep["classification"] != "uniform_shift":
            warnings.append(rep["warning"])
        if timing:
            rows = timing.get("trace") or []
            gaps = [r["buffer_difference_ms"] for r in rows if "buffer_difference_ms" in r]
            if gaps and max(gaps) - min(gaps) > 2.0:
                warnings.append(
                    f"Playback buffer difference varied by {max(gaps) - min(gaps):.2f} ms during the sweep."
                )

    return {
        "ok": fatal is None,
        "fatal_reason": fatal,
        "warnings": warnings,
        "clip": clip,
        "discontinuity": disc,
        "ir_quality": ir_q,
        "repeatability": rep,
    }


def _reference_view(tr):
    """Classification, the arrival behind it (signed delay ms, ratio) and every listed distinct
    arrival of one stored timing-reference analysis. Analyses stored before 0.4.9 kept only the
    former detector's single pick; they are read from early_peak_ms / late_reflection_ms."""
    kind = tr.get("classification")
    legacy = kind is None
    if legacy:
        w = tr.get("warning") or ""
        early, late = tr.get("early_peak_ms"), tr.get("late_reflection_ms")
        if w.startswith("Low timing-reference SNR"):
            kind = "low_snr"
        elif tr.get("selected_direct"):
            kind = "direct_selected"
        elif w and early is not None:
            kind = "competing_earlier"
        elif w and "competing reflection" in w:
            kind = "competing_later"
        else:
            kind = "other" if w else "clean"
        ratio = tr.get("secondary_ratio")
        arrivals = [(-float(early), float(ratio or 0.0))] if early is not None else []
        arrivals += [(float(late), float(ratio or 0.0))] if late is not None else []
        delay = arrivals[0][0] if arrivals else None
        tol = 0.2
    else:
        delay, ratio = tr.get("competing_delay_ms"), tr.get("competing_ratio")
        if tr.get("arrivals") is not None:
            arrivals = [(float(d), float(r)) for d, r in tr["arrivals"]]
        else:  # stored by a 0.4.9 build before the arrivals list: arrivals of 50 % or more
            arrivals = [(float(c["delay_ms"]), float(c["ratio"])) for c in tr.get("candidates") or []]
        tol = 0.5 * float(tr.get("autocorr_width_ms") or 0.4)
    if kind == "direct_selected" and not tr.get("warning"):
        kind = "clean"
    return {"kind": kind, "legacy": legacy, "arrivals": arrivals, "tol": tol,
            "delay_ms": None if delay is None else float(delay), "ratio": None if ratio is None else float(ratio),
            "snr_db": tr.get("snr_db"), "warning": tr.get("warning")}


def _span(values, fmt="{:.2f}", unit=""):
    lo, hi = fmt.format(min(values)), fmt.format(max(values))
    return (lo if lo == hi else f"{lo}–{hi}") + unit


def _names(labels):
    return ", ".join(labels[:-1]) + " and " + labels[-1] if len(labels) > 1 else labels[0]


def _selection_shifts(rows):
    """Arrival each capture locked onto, as a shift (ms) relative to the first capture's choice.

    If two captures locked onto arrivals D ms apart, the first sees a distinct arrival at +D
    that the other does not, and the other sees one at -D that the first does not. D is tried
    only among arrivals a selection can take (REF_DIRECT_RATIO of the strongest or more); the
    stored lists reach lower, so that a capture which passed such an arrival over (a direct
    arrival just under the limit, say) still lists it.
    """
    def selectable(view):
        top = max([1.0] + [r for _, r in view["arrivals"]])
        return [d for d, r in sorted(view["arrivals"], key=lambda a: -a[1]) if r >= REF_DIRECT_RATIO * top]

    def has(view, d):
        return any(abs(a - d) <= view["tol"] for a, _ in view["arrivals"])

    base = next((v for _, v in rows if selectable(v)), rows[0][1])
    shifts = {}
    for label, v in rows:
        shift = 0.0
        for d in selectable(base):
            if has(v, -d) and not has(v, d) and not has(base, -d):
                shift = d
                break
        shifts[label] = round(shift, 3)
    return shifts


def consolidate_timing_reference(entries, reference=None, fs=None):
    """One finding for a timing reference that several captures share.

    Every driver's capture (and a subwoofer delay sync) records the same chirp from the same
    reference driver, so a property of that chirp repeats once per driver. Delays between
    drivers stay correct as long as every capture locks onto the same arrival of the chirp;
    a capture that locks onto an arrival D ms later shifts its driver's delay by D.

    entries: [(label, timing_ref dict)] in capture order. Returns `warning` (needs attention),
    `note` (informational), `consistent`, `offset_ms` and the per-capture view in `captures`.
    """
    rows = [(label, _reference_view(tr)) for label, tr in entries if tr]
    out = {"warning": None, "note": None, "consistent": True, "offset_ms": None,
           "captures": [{"label": label, "classification": v["kind"], "delay_ms": v["delay_ms"],
                         "ratio": v["ratio"], "legacy": v["legacy"]} for label, v in rows]}
    if not rows:
        return out
    shifts = _selection_shifts(rows)
    for cap in out["captures"]:
        cap["selection_shift_ms"] = shifts[cap["label"]]
    levels = sorted(set(shifts.values()))
    warn, note = [], []
    if len(levels) > 1:
        out["consistent"] = False
        gap = levels[-1] - levels[0]
        out["offset_ms"] = round(gap, 3)
        first = [lab for lab, s in shifts.items() if s == levels[0]]
        last = [lab for lab, s in shifts.items() if s == levels[-1]]
        warn.append(f"captures locked onto different arrivals {gap:.2f} ms apart ({_names(first)} on the earlier "
                    f"one, {_names(last)} on the later one), so delays between these drivers may be off by "
                    f"{gap:.2f} ms; measure again")

    by_kind = {}
    for label, v in rows:
        by_kind.setdefault(v["kind"], []).append((label, v))

    def gaps(items):
        vals = [abs(v["delay_ms"]) for _, v in items if v["delay_ms"] is not None]
        return _span(vals) if vals else "?"

    def pct(items):
        vals = [v["ratio"] * 100 for _, v in items if v["ratio"] is not None]
        return _span(vals, "{:.0f}", "%") if vals else "?"

    def names(items):
        return _names([label for label, _ in items])

    # ambiguous_nearby; near_equal_nearby was its name in 0.4.9 builds before the selection
    # preferred the earlier arrival of a resolved pair
    items = by_kind.get("ambiguous_nearby", []) + by_kind.get("near_equal_nearby", [])
    if items:
        earlier = [(v["ratio"] if v["delay_ms"] < 0 else 1.0 / v["ratio"]) * 100 for _, v in items
                   if v["ratio"] and v["delay_ms"] is not None]
        level = f"the earlier one reached {_span(earlier, '{:.0f}', '%')} of the later one" if earlier else None
        text = (f"two arrivals {gaps(items)} ms apart in {names(items)}"
                + (f" ({level})" if level else "")
                + ", close to the limit at which the earlier one is taken as the direct arrival")
        if out["consistent"]:
            note.append(f"{text}; every capture locked onto the same one, so delays between drivers are "
                        f"consistent, but the choice may differ in another measurement and move all arrival "
                        f"times together by about {gaps(items)} ms")
        else:
            warn.append(text)
    if "competing_earlier" in by_kind:
        items = by_kind["competing_earlier"]
        warn.append(f"competing earlier arrival ({gaps(items)} ms earlier, {pct(items)} of peak) in {names(items)}; "
                    "speaker delay may be sensitive to reflections")
    if "competing_later" in by_kind:
        items = by_kind["competing_later"]
        warn.append(f"strong competing reflection ({gaps(items)} ms later, {pct(items)} of peak) in {names(items)}")
    if "direct_selected" in by_kind:
        items = by_kind["direct_selected"]
        warn.append(f"locked onto an earlier direct arrival in {names(items)} (a reflection {gaps(items)} ms later "
                    f"reached {pct(items)} of it)")
    if "low_snr" in by_kind:
        items = by_kind["low_snr"]
        snr = [float(v["snr_db"]) for _, v in items if v["snr_db"] is not None]
        warn.append(f"low signal-to-noise ratio ({_span(snr, '{:.1f}', ' dB') if snr else '?'}) in {names(items)}")
    for kind in ("other", "invalid"):
        warn.extend(f"{label}: {v['warning']}" for label, v in by_kind.get(kind, []))

    if fs:
        # The former check reported the first sample outside its window: often the flank of a lobe
        edge_ms = (max(1, int(round(REF_PRIMARY_S * fs))) + 1) * 1000.0 / fs
        if any(v["legacy"] and v["kind"] != "clean" and v["delay_ms"] is not None
               and abs(abs(v["delay_ms"]) - edge_ms) < 0.006 for _, v in rows):
            (warn if warn else note).append(
                f"recorded before 0.4.9 at the edge of the {REF_PRIMARY_S * 1000:.1f} ms window, where that check "
                "could mistake the flank of a nearer lobe for an arrival; measure again to re-check")

    prefix = f"Timing reference (chirp from {reference})" if reference else "Timing reference"
    if warn:
        out["warning"] = f"{prefix}: " + "; ".join(warn) + "."
    if note:
        out["note"] = f"{prefix}: " + "; ".join(note) + "."
    return out


_LEGACY_REF_LINE = re.compile(r"^[^:]{1,80}: (Timing reference |Low timing-reference SNR)")


def measurement_warnings(meas, audit):
    """Stored measurement warnings. Measurements made before 0.4.9 stored one timing-reference
    line per driver; those lines are replaced by the audit's single line per position."""
    warnings = list(meas.get("warnings") or [])
    refs = [(q or {}).get("timing_ref") for rows in (meas.get("quality") or {}).values() for q in rows or []]
    if not any(r and "classification" not in r for r in refs):
        return warnings
    kept = [w for w in warnings if not _LEGACY_REF_LINE.match(w)]
    many = (audit.get("n_positions") or 1) > 1
    for summary in audit.get("timing_reference") or []:
        if summary.get("warning"):
            kept.append((f"Position {summary['position']}: " if many else "") + summary["warning"])
    return kept


def driver_label(cfg, key):
    """The driver name Measurer uses for a measurement key (s{speaker}w{way} or sub)."""
    if key == "sub":
        return "Subwoofer"
    si, wi = (int(x) for x in key[1:].split("w"))
    spk = cfg["speakers"][si]["name"]
    return f"{spk} {cfg['ways'][wi]['name'].lower()}" if len(cfg["ways"]) > 1 else spk


def audit_measurement(meas, cfg):
    """Audit stored measurement IRs (and any capture diagnostics) and flag unreliable positions.

    In multi-position measurements (positions >= 2), positions with severe clipping,
    dropouts/discontinuities or catastrophically low SNR are excluded from optimization
    when at least one clean position remains.
    """
    fs = meas["fs"]
    n_ways = len(cfg["ways"])
    keys = [f"s{si}w{wi}" for si in range(len(cfg["speakers"])) for wi in range(n_ways)]
    if "sub" in meas.get("irs", {}):
        keys.append("sub")
    if not keys or keys[0] not in meas.get("irs", {}):
        return {"status": "good", "excluded_positions": [], "issues": [], "drivers": {}, "timing_reference": []}

    n_pos = len(meas["irs"][keys[0]])
    capture_q = meas.get("quality") or {}
    bad_positions = set()
    issues = []
    per_driver = {}

    for key in keys:
        irs = meas["irs"].get(key) or []
        is_sub = key == "sub"
        drv_rows = []
        levels = []
        for pi, ir in enumerate(irs):
            q = analyze_ir_quality(ir, fs, is_sub=is_sub)
            cap = (capture_q.get(key) or [None] * n_pos)[pi] if pi < len(capture_q.get(key) or []) else None
            clipped = bool(cap and (cap.get("clip") or {}).get("clipped"))
            discont = bool(cap and (cap.get("discontinuity") or {}).get("discontinuity"))
            ref_info = (cap or {}).get("timing_ref")
            rms = float(np.sqrt(np.mean(np.asarray(ir, dtype=float) ** 2)))
            levels.append(dsp.db(rms))
            severe = clipped or discont or (q["snr_db"] < (12.0 if is_sub else 18.0)) or (
                not is_sub and (q["pre_bp_db"] > -17.0 or q["pre_hp_db"] > -18.0)
            )
            row = {
                "position": pi + 1,
                "snr_db": q["snr_db"],
                "pre_bp_db": q["pre_bp_db"],
                "pre_hp_db": q["pre_hp_db"],
                "clipped": clipped,
                "discontinuity": discont,
                "severe": severe,
                "issues": list(q["issues"]),
            }
            if ref_info:
                # Shared by every driver's capture: reported once per position below
                view = _reference_view(ref_info)
                row["timing_ref"] = {"classification": view["kind"], "delay_ms": view["delay_ms"],
                                     "ratio": view["ratio"], "warning": ref_info.get("warning")}
            if cap and (cap.get("discontinuity") or {}).get("reason"):
                row["issues"].append(cap["discontinuity"]["reason"])
            if severe and n_pos > 1:
                bad_positions.add(pi)
            drv_rows.append(row)

        # In multi-position measurements, also flag a position whose level dropped > 12 dB below median
        if n_pos >= 3 and len(levels) == n_pos:
            med_lv = float(np.median(levels))
            for pi, lv in enumerate(levels):
                if lv < med_lv - 12.0:
                    bad_positions.add(pi)
                    drv_rows[pi]["severe"] = True
                    drv_rows[pi]["issues"].append(
                        f"Level {lv - med_lv:.1f} dB below other positions (possible mic obstruction or dropout)."
                    )
        per_driver[key] = drv_rows

    # Never exclude ALL positions — keep at least one
    if len(bad_positions) >= n_pos:
        bad_positions.clear()

    excluded = sorted(bad_positions)
    if excluded:
        pos_list = ", ".join(str(p + 1) for p in excluded)
        issues.append(
            f"Excluded unreliable microphone position(s) {pos_list} from optimization due to recording glitches, "
            "clipping or low signal-to-noise ratio."
        )

    any_warn = bool(excluded)
    # One timing-reference finding per position: the same chirp is captured with every driver
    reference = driver_label(cfg, f"s0w{n_ways - 1}") if cfg["speakers"] else None
    timing = []
    timing_lines = []
    for pi in range(n_pos):
        entries = []
        for key in keys:
            caps = capture_q.get(key) or []
            ref_info = (caps[pi] or {}).get("timing_ref") if pi < len(caps) else None
            if ref_info:
                entries.append((driver_label(cfg, key), ref_info))
        for t in meas.get("dual_output_timing") or []:
            if t.get("timing_ref") and int(t.get("position", 1)) == pi + 1:
                entries.append(("Subwoofer delay sync", t["timing_ref"]))
        if not entries:
            continue
        summary = consolidate_timing_reference(entries, reference, fs)
        summary["position"] = pi + 1
        timing.append(summary)
        for text in (summary["warning"], summary["note"]):
            if text:
                any_warn = True
                timing_lines.append(f"Position {pi + 1}: {text}" if n_pos > 1 else text)
    # Per-driver messages keep the room they had before the timing reference was reported once
    # per position (at most 8 lines with the excluded-positions line); the shared timing lines,
    # one or two per position, come on top of them instead of using it up
    driver_lines = []
    budget = 8 - len(issues)
    for key, rows in per_driver.items():
        for r in rows:
            for msg in r["issues"]:
                any_warn = True
                if len(driver_lines) < budget:
                    tag = f"{key} pos {r['position']}" if n_pos > 1 else key
                    driver_lines.append(f"{tag}: {msg}")
    issues += timing_lines + driver_lines

    status = "degraded" if excluded else ("warning" if any_warn else "good")
    return {
        "status": status,
        "n_positions": n_pos,
        "excluded_positions": [p + 1 for p in excluded],
        "valid_indices": [p for p in range(n_pos) if p not in bad_positions],
        "issues": issues,
        "drivers": per_driver,
        "timing_reference": timing,
    }
