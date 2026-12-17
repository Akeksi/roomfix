"""Regression tests for timing-reference competing-arrival diagnostics.

The reference chirp is matched-filtered and its Hilbert envelope searched for arrivals that
compete with the selected one. The former detector zeroed +-1.2 ms around the selected arrival
and took the largest remaining sample, so the falling flank of a lobe at the edge of that
window (+-59 samples at 48 kHz) was reported as a "competing arrival 1.23 ms away".
"""
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from roomfix import diagnostics, dsp

RATES = (44100, 48000, 88200, 96000, 192000)


def _probe(fs, kind="1way"):
    # The probes Measurer uses: full-range 1-way speakers, or a multi-way tweeter
    if kind == "1way":
        return dsp.log_sweep(fs, 600.0, 4800.0, 0.12)
    return dsp.log_sweep(fs, 2200.0, 8800.0, 0.10)


def _record(fs, arrivals, probe=None, noise=0.0, seed=0, smear=None):
    """Recording of the chirp: (delay_s, amplitude) arrivals relative to t0, optional smear
    (an impulse response the chirp passes through, centred) and white noise."""
    probe = _probe(fs) if probe is None else probe
    t0 = int(round(0.10 * fs))
    n = t0 + len(probe) + int(0.15 * fs)
    rec = np.zeros(n)
    for delay_s, amp in arrivals:
        i = t0 + int(round(delay_s * fs))
        rec[i:i + len(probe)] += amp * probe
    if smear is not None:
        rec = np.convolve(rec, smear)[(len(smear) - 1) // 2:][:n]
    if noise:
        rec += np.random.default_rng(seed).normal(0.0, noise, n)
    return rec, probe, t0


def _linear_phase_smear(fs, sigma_s, f0=2000.0):
    """Symmetric (linear-phase) narrow-band response: one broad lobe, no second peak, whose
    flanks reach well past +-1.2 ms. Models a long linear-phase DSP filter in a TV."""
    m = int(round(6 * sigma_s * fs))
    t = (np.arange(2 * m + 1) - m) / fs
    return np.exp(-0.5 * (t / sigma_s) ** 2) * np.cos(2 * np.pi * f0 * t) / (sigma_s * fs)


def _analyze(fs, arrivals, **kw):
    rec, probe, t0 = _record(fs, arrivals, **kw)
    info = diagnostics.analyze_timing_reference(rec, probe, fs)
    info["_t0"] = t0
    info["_rec"] = rec
    info["_probe"] = probe
    return info


def _selected_ms(info, fs):
    return (info["arrival"] - info["_t0"]) * 1000.0 / fs


@pytest.mark.parametrize("fs", RATES)
def test_reference_autocorrelation_width_is_sample_rate_independent(fs):
    for kind, expected_ms in (("1way", 0.34), ("2way", 0.206)):
        ac = diagnostics.reference_autocorrelation(_probe(fs, kind), fs)
        assert ac["fwhm"] * 1000.0 / fs == pytest.approx(expected_ms, abs=0.01)
        # Its own sidelobes stay far below any reported arrival (50 %)
        assert ac["bound"][int(np.ceil(ac["fwhm"]))] < 0.45
        assert ac["bound"][int(round(0.0012 * fs))] < 0.15


@pytest.mark.parametrize("fs", RATES)
def test_isolated_chirp_has_no_competing_arrival(fs):
    info = _analyze(fs, [(0.0, 1.0)])
    assert info["warning"] is None
    assert info["classification"] == "clean"
    assert info["confident"] is True and info["ambiguous"] is False
    assert info["candidates"] == [] and info["secondary_ratio"] == 0.0
    assert info["early_peak_ms"] is None and info["late_reflection_ms"] is None
    assert abs(_selected_ms(info, fs)) < 0.01
    assert info["exclusion_ms"] == pytest.approx(1.2, abs=0.011)


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("sigma_ms", (1.6, 2.2))
def test_correlation_shoulder_crossing_boundary_is_not_an_arrival(fs, sigma_ms):
    info = _analyze(fs, [(0.0, 1.0)], smear=_linear_phase_smear(fs, sigma_ms * 1e-3))
    masked = info["masked_max"]
    # The former detector's pick: the first sample outside the window, high on the flank...
    assert abs(abs(masked["delay_ms"]) - info["exclusion_ms"]) < 0.05
    assert masked["ratio"] >= 0.70
    # ...which is not a peak of its own
    assert masked["local_max"] is False
    assert info["classification"] == "clean"
    assert info["warning"] is None and info["confident"] is True
    assert info["early_peak_ms"] is None and info["late_reflection_ms"] is None
    assert "flank" in info["reason"]
    assert abs(_selected_ms(info, fs)) < 0.02


@pytest.mark.parametrize("fs", RATES)
def test_real_local_maximum_first_sample_outside_boundary_is_detected(fs):
    excl = max(1, int(round(0.0012 * fs)))
    first_out = (excl + 1) / fs  # 59 samples (1.229 ms) at 48 kHz

    # An earlier one is outside the primary region for the selection too: it is the direct arrival
    early = _analyze(fs, [(0.0, 1.0), (-first_out, 0.8)])
    assert early["classification"] == "direct_selected" and early["selected_direct"] is True
    assert _selected_ms(early, fs) == pytest.approx(-first_out * 1000.0, abs=0.03)
    assert early["masked_max"]["local_max"] is True
    cand = early["candidates"][0]  # the stronger, later arrival, seen from the selected one
    assert cand["sample"] - early["primary_sample"] == excl + 1
    assert cand["inside_primary"] is False and cand["near_boundary"] is True
    assert cand["prominence"] > 0.3
    assert f"{first_out * 1000.0:.1f} ms later" in early["warning"]

    late = _analyze(fs, [(0.0, 1.0), (first_out, 0.9)])
    assert late["classification"] == "competing_later"
    assert late["late_reflection_ms"] == pytest.approx(first_out * 1000.0, abs=0.03)
    assert "strong competing reflection" in late["warning"]


@pytest.mark.parametrize("amp", (0.75, 0.95))
@pytest.mark.parametrize("kind", ("1way", "2way"))
@pytest.mark.parametrize("fs", RATES)
def test_selection_and_diagnostics_share_the_primary_region_edge(fs, kind, amp):
    """The earlier-direct selection used to miss a local maximum exactly excl + 1 samples
    earlier (find_peaks never reports the last sample of the slice it is given), while the
    competing-arrival analysis counted that maximum as outside the primary region. The edge is
    now the same for both at every sample rate: a resolved earlier arrival is either inside
    the primary region, or outside it and preferred as the direct one. Either way the earlier
    arrival is selected: inside the region by the near-arrival rule."""
    probe = _probe(fs, kind)
    excl = max(1, int(round(0.0012 * fs)))
    for off in range(-2, 4):
        d = excl + off
        info = _analyze(fs, [(0.0, 1.0), (-d / fs, amp)], probe=probe)
        assert info["classification"] != "competing_earlier", (off, info["reason"])
        later = info["candidates"][0]
        if info["selected_direct"]:
            assert info["classification"] == "direct_selected"
            assert later["sample"] - info["primary_sample"] > excl and later["inside_primary"] is False
        else:
            assert info["selected_near"] is True
            assert info["classification"] == "nearby_reflection" and info["warning"] is None
            assert later["inside_primary"] is True
        # overlapping lobes may pull the two envelope peaks one sample apart
        assert _selected_ms(info, fs) == pytest.approx(-d * 1000.0 / fs, abs=1500.0 / fs)
        if off >= 1:
            assert info["selected_direct"] is True, off
        if off <= 0 and kind == "1way":
            assert info["selected_direct"] is False, off


@pytest.mark.parametrize("fs", RATES)
def test_selection_reaches_the_far_end_of_its_search(fs):
    """The same slice edge hid an earlier arrival exactly 20 ms (the search span) before the
    strongest one: the analysis reported it as competing, but the selection could not take it."""
    span = int(round(0.020 * fs))
    info = _analyze(fs, [(0.0, 1.0), (-span / fs, 0.75)])
    assert info["classification"] == "direct_selected"
    assert _selected_ms(info, fs) == pytest.approx(-span * 1000.0 / fs, abs=0.03)
    beyond = _analyze(fs, [(0.0, 1.0), (-(span + 1) / fs, 0.75)])
    assert beyond["selected_direct"] is False and abs(_selected_ms(beyond, fs)) < 0.05


@pytest.mark.parametrize("seed", range(4))
def test_competing_earlier_arrival_the_selection_turns_down(seed):
    """An earlier arrival the selection does not take (here: too close to the noise floor for
    its 10x median-envelope limit) is still reported as competing."""
    fs = 48000
    info = _analyze(fs, [(0.0, 1.0), (-2.0e-3, 0.8)], noise=4.0, seed=seed)
    assert 18.0 <= info["snr_db"] < 23.0
    assert info["selected_direct"] is False and abs(_selected_ms(info, fs)) < 0.05
    assert info["classification"] == "competing_earlier" and info["confident"] is False
    assert info["early_peak_ms"] == pytest.approx(2.0, abs=0.05)
    assert "competing earlier arrival (2.0 ms earlier" in info["warning"]


# Delay (ms, negative = earlier), amplitude -> expected classification and selected arrival (ms)
REFLECTIONS = [
    (+0.80, 0.75, "nearby_reflection", 0.0),
    (-0.80, 0.75, "nearby_reflection", -0.80),
    (+0.80, 0.95, "nearby_reflection", 0.0),
    (-0.80, 0.95, "nearby_reflection", -0.80),
    (+1.15, 0.75, "nearby_reflection", 0.0),
    (-1.15, 0.75, "nearby_reflection", -1.15),
    (+1.15, 0.95, "nearby_reflection", 0.0),
    (-1.15, 0.95, "nearby_reflection", -1.15),
    (+1.23, 0.75, "clean", 0.0),
    (-1.23, 0.75, "direct_selected", -1.23),
    (+1.23, 0.95, "competing_later", 0.0),
    (-1.23, 0.95, "direct_selected", -1.23),
    (+1.50, 0.75, "clean", 0.0),
    (-1.50, 0.75, "direct_selected", -1.50),
    (+1.50, 0.95, "competing_later", 0.0),
    (-1.50, 0.95, "direct_selected", -1.50),
    (+2.00, 0.75, "clean", 0.0),
    (-2.00, 0.75, "direct_selected", -2.00),
    (+2.00, 0.95, "competing_later", 0.0),
    (-2.00, 0.95, "direct_selected", -2.00),
    (+9.80, 0.75, "clean", 0.0),
    (-9.80, 0.75, "direct_selected", -9.80),
    (+9.80, 0.95, "competing_later", 0.0),
    (-9.80, 0.93, "direct_selected", -9.80),
]


@pytest.mark.parametrize("delay_ms,amp,expected,selected_ms", REFLECTIONS)
def test_reflection_matrix(delay_ms, amp, expected, selected_ms):
    fs = 48000
    info = _analyze(fs, [(0.0, 1.0), (delay_ms * 1e-3, amp)])
    assert info["classification"] == expected
    # Overlapping lobes pull the envelope peaks together by up to ~0.1 ms at 0.8 ms spacing
    assert _selected_ms(info, fs) == pytest.approx(selected_ms, abs=0.1 if abs(delay_ms) < 1.0 else 0.05)
    if expected in ("competing_earlier", "competing_later", "direct_selected"):
        assert info["warning"]
    else:
        assert info["warning"] is None
    if expected == "nearby_reflection":
        # A resolved earlier arrival inside the primary region (75 % or more here) is selected:
        # the arrival left beside the selected one is always the later of the two
        assert info["confident"] is True
        assert info["selected_near"] is (delay_ms < 0)
        assert info["nearby_arrival_ms"] == pytest.approx(abs(delay_ms), abs=0.1)
        assert info["nearby_ratio"] >= 0.5
        assert "cannot take over" in info["reason"]
    if expected == "competing_earlier":
        assert info["confident"] is False
        assert info["early_peak_ms"] == pytest.approx(-delay_ms, abs=0.03)
    if expected == "competing_later":
        assert info["late_reflection_ms"] == pytest.approx(delay_ms, abs=0.05)
    if expected == "direct_selected":
        assert info["selected_direct"] is True
        assert f"{-delay_ms:.1f} ms later" in info["warning"]
    if expected == "clean" and delay_ms > 0:
        # A weaker later arrival is still recorded, without a warning
        assert info["late_reflection_ms"] == pytest.approx(delay_ms, abs=0.05)
    if not info["selected_direct"] and not info["selected_near"]:
        # Nothing but the diagnostics changed: the arrival is still the envelope maximum
        assert info["arrival"] == pytest.approx(dsp.find_arrival(info["_rec"], info["_probe"])[0], abs=1e-9)


def test_historical_9_8_ms_competing_arrival_still_reported():
    """Two copies of the chirp 9.8 ms apart, the earlier one at 93 % (13 Dec 2026 archive)."""
    fs = 48000
    info = _analyze(fs, [(0.0, 0.93), (0.0098, 1.0)], noise=1e-4, seed=7)
    assert info["selected_direct"] is True
    assert abs(_selected_ms(info, fs)) < 0.02
    assert info["secondary_ratio"] == pytest.approx(1 / 0.93, abs=0.02)
    assert "9.8 ms later" in info["warning"]


def test_existing_earlier_direct_preference_is_unchanged():
    fs = 48000
    info = _analyze(fs, [(0.0, 0.30), (0.0098, 0.345)], noise=1e-4, seed=123)
    assert info["selected_direct"] is True and info["confident"] is True
    assert abs(_selected_ms(info, fs)) < 0.05
    assert info["secondary_ratio"] > 1.0
    assert "earlier direct arrival" in info["warning"]


@pytest.mark.parametrize("gap_ms", (1.0, 3.0))
def test_equal_amplitude_arrivals_select_the_earlier_one(gap_ms):
    fs = 48000
    info = _analyze(fs, [(0.0, 1.0), (gap_ms * 1e-3, 1.0)], noise=1e-4, seed=11)
    assert info["secondary_ratio"] == pytest.approx(1.0, abs=0.05)
    if gap_ms < 1.2:
        # whichever of the two is the maximum, the earlier one is selected: nothing to warn about
        assert info["classification"] == "nearby_reflection" and info["confident"] is True
        assert info["warning"] is None
    else:
        assert info["classification"] in ("competing_later", "direct_selected") and info["warning"]
    assert abs(_selected_ms(info, fs)) < 0.05  # the earlier of the two


@pytest.mark.parametrize("noise,snr_lo,snr_hi", ((0.3, 40.0, 46.0), (2.0, 24.0, 30.0), (4.0, 18.0, 23.0)))
def test_noisy_isolated_chirp_stays_clean(noise, snr_lo, snr_hi):
    fs = 48000
    for seed in range(12):
        info = _analyze(fs, [(0.0, 1.0)], noise=noise, seed=seed)
        assert snr_lo < info["snr_db"] < snr_hi
        assert info["classification"] == "clean" and info["warning"] is None
        assert info["candidates"] == []
        assert abs(_selected_ms(info, fs)) < 0.05


def test_noisy_pairs_inside_the_primary_region():
    """At ~27 dB SNR noise used to make the selection swap within a 95 % pair 1.15 ms apart.
    The earlier arrival of a resolved pair is selected now, whichever is the stronger, so such
    a pair never swaps and is not flagged. A pair can still swap when the earlier arrival is
    close to 50 % of the later one: at ~30 dB, 42 % (about 51 % as measured, the chirp's own
    sidelobe adding to it) swaps in some captures, and every capture of it is flagged."""
    fs = 48000
    swaps = 0
    for seed in range(30):
        for pair in ([(0.0, 1.0), (1.15e-3, 0.95)], [(0.0, 0.95), (1.15e-3, 1.0)], [(0.0, 0.75), (1.15e-3, 1.0)]):
            info = _analyze(fs, pair, noise=2.0, seed=seed)
            assert abs(_selected_ms(info, fs)) < 0.05
            assert info["classification"] == "nearby_reflection" and info["warning"] is None
        info = _analyze(fs, [(0.0, 0.42), (1.15e-3, 1.0)], noise=1.0, seed=seed)
        assert info["classification"] == "ambiguous_nearby" and info["confident"] is False
        assert abs(info["competing_delay_ms"]) == pytest.approx(1.15, abs=0.05)
        assert "1.1" in info["warning"] and "close to the 50%" in info["warning"]
        swaps += _selected_ms(info, fs) > 0.5
    assert 3 <= swaps <= 27


@pytest.mark.parametrize("amp,taken", ((0.55, True), (0.35, False)))
def test_pair_close_to_the_selection_limit_is_ambiguous(amp, taken):
    """An earlier arrival 0.9 ms before the strongest one, within 2.2 dB of the 50 % limit
    (61 % and 43 % as measured: lobes this close interfere): taken or not, another capture may
    decide the other way."""
    fs = 48000
    info = _analyze(fs, [(0.0, 1.0), (-0.9e-3, amp)], noise=1e-3, seed=4)
    assert info["classification"] == "ambiguous_nearby"
    assert info["confident"] is False and info["ambiguous"] is True
    assert info["selected_near"] is taken
    assert _selected_ms(info, fs) == pytest.approx(-0.9 if taken else 0.0, abs=0.06)
    assert info["competing_delay_ms"] == pytest.approx(0.9 if taken else -0.9, abs=0.06)
    assert f"selected the {'earlier' if taken else 'later'} one" in info["warning"]
    assert "close to the 50%" in info["warning"] and "inside the" in info["reason"]
    # clear of the limit on either side: no ambiguity
    for clear in (0.75, 0.3):
        assert _analyze(fs, [(0.0, 1.0), (-0.9e-3, clear)], noise=1e-3, seed=4)["ambiguous"] is False


def test_low_snr_reference():
    fs = 48000
    info = _analyze(fs, [(0.0, 1.0)], noise=20.0, seed=1)
    assert info["snr_db"] < 18.0
    assert info["classification"] == "low_snr"
    assert info["confident"] is False and info["ambiguous"] is False
    assert "Low timing-reference SNR" in info["warning"]


SR_CASES = [
    ("isolated", [(0.0, 1.0)], None, "clean", None),
    ("shoulder", [(0.0, 1.0)], 2.2, "clean", None),
    ("near-equal later 1.15", [(0.0, 1.0), (1.15e-3, 0.95)], None, "nearby_reflection", 1.15),
    ("near-equal earlier 1.15", [(0.0, 1.0), (-1.15e-3, 0.95)], None, "nearby_reflection", 1.15),
    ("at the limit earlier 1.15", [(0.0, 1.0), (-1.15e-3, 0.5)], None, "ambiguous_nearby", None),
    ("nearby later 0.8", [(0.0, 1.0), (0.8e-3, 0.75)], None, "nearby_reflection", 0.8),
    ("later 1.25", [(0.0, 1.0), (1.25e-3, 0.9)], None, "competing_later", None),
    ("later 1.5", [(0.0, 1.0), (1.5e-3, 0.95)], None, "competing_later", None),
    ("earlier 9.8", [(0.0, 1.0), (-9.8e-3, 0.93)], None, "direct_selected", None),
]


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("kind", ("1way", "2way"))
@pytest.mark.parametrize("name,arrivals,smear_ms,expected,nearby_ms", SR_CASES, ids=[c[0] for c in SR_CASES])
def test_supported_sample_rates_classify_alike(fs, kind, name, arrivals, smear_ms, expected, nearby_ms):
    probe = _probe(fs, kind)
    smear = None
    if smear_ms:
        smear = _linear_phase_smear(fs, smear_ms * 1e-3, 2000.0 if kind == "1way" else 4000.0)
    info = _analyze(fs, arrivals, probe=probe, smear=smear)
    assert info["classification"] == expected
    if nearby_ms is not None:
        # peak pulling of overlapping lobes: within 0.1 ms
        assert info["nearby_arrival_ms"] == pytest.approx(nearby_ms, abs=0.1)


def test_tv_stand_pair_model():
    """Parametric model of the LG OLED55B16LA Stand-mode reference (archive 14-15 Dec 2026):
    two arrivals 54 samples (1.125 ms) apart at 48 kHz with 94-96 % amplitude ratio. The former
    detector reported the flank at 59 samples (1.23 ms, 70-80 %). Whichever of the two is the
    stronger, the earlier one is selected, so captures cannot lock onto different ones."""
    fs = 48000
    for second, amp in ((-54 / fs, 0.94), (54 / fs, 0.96)):
        info = _analyze(fs, [(0.0, 1.0), (second, amp)], noise=1e-3, seed=2)
        assert info["masked_max"]["local_max"] is False
        assert abs(info["masked_max"]["delay_ms"]) == pytest.approx(1.229, abs=0.001)
        assert info["classification"] == "nearby_reflection" and info["warning"] is None
        assert info["selected_near"] is (second < 0)
        assert _selected_ms(info, fs) == pytest.approx(min(second, 0.0) * 1000.0, abs=0.03)
        assert info["nearby_arrival_ms"] == pytest.approx(54000.0 / fs, abs=0.03)
        assert info["candidates"][0]["near_boundary"] is True
        assert info["candidates"][0]["inside_primary"] is True


def test_result_is_json_serializable():
    info = _analyze(48000, [(0.0, 1.0), (1.15e-3, 0.95), (0.0098, 0.9)])
    clean = {k: v for k, v in info.items() if not k.startswith("_") and k != "arrival"}
    assert json.loads(json.dumps(clean)) == clean


ARCHIVE = os.environ.get("ROOMFIX_FIXTURE_DIR")


@pytest.mark.skipif(not ARCHIVE, reason="set ROOMFIX_FIXTURE_DIR to a read-only copy of archived measurements")
def test_archived_measurements_reconstructed():
    """APPROXIMATION: raw chirp recordings are not archived. The reference recording is
    rebuilt as (left speaker IR, aligned to the reference arrival) convolved with the chirp.
    Every archived 1.23 ms competing-arrival report must turn out to be a lobe flank, beside a
    resolved pair whose earlier arrival is now selected."""
    files = sorted(Path(ARCHIVE).rglob("*.npz"))
    checked = 0
    for path in files:
        with np.load(path) as data:
            if "meta" not in data.files or "s0w0" not in data.files:
                continue
            meta = json.loads(str(data["meta"]))
            ir = np.asarray(data["s0w0"][0], dtype=float)
        refs = [(q or {}).get("timing_ref") for q in (meta.get("quality") or {}).get("s0w0", [])]
        ref = refs[0] if refs else None
        if not ref:
            continue
        fs = int(meta["fs"])
        probe = _probe(fs)
        lead = int(0.0625 * fs)
        rec = np.concatenate([np.zeros(lead), np.convolve(ir, probe)[:int(0.17 * fs) + len(probe)]])
        info = diagnostics.analyze_timing_reference(rec, probe, fs)
        old_ms = ref.get("early_peak_ms") or ref.get("late_reflection_ms")
        if old_ms is not None and abs(old_ms - 1.23) < 0.005:
            checked += 1
            masked = info["masked_max"]
            assert masked["local_max"] is False, path.name
            assert abs(masked["delay_ms"]) == pytest.approx(1.229, abs=0.001)
            # the earlier of the two arrivals is selected now: the other one is always later
            assert info["classification"] == "nearby_reflection", path.name
            assert 1.0 < info["nearby_arrival_ms"] < 1.2
            # it was the stronger one where the archived report saw an earlier arrival
            assert info["selected_near"] is bool(ref.get("early_peak_ms"))
    assert checked >= 1


# ---------------- One finding per shared reference ----------------

def _capture_ref(fs, arrivals, **kw):
    info = _analyze(fs, arrivals, **kw)
    return {k: v for k, v in info.items() if not k.startswith("_") and k != "arrival"}


LEGACY_9_8 = [
    ("Left", {"snr_db": 63.0, "secondary_ratio": 0.934, "early_peak_ms": 9.81, "confident": False,
              "warning": "Timing reference has a competing earlier arrival (9.8 ms earlier, 93% of peak); "
                         "speaker delay may be sensitive to reflections."}),
    ("Right", {"snr_db": 61.5, "secondary_ratio": 0.924, "early_peak_ms": 9.81, "confident": False,
               "warning": "Timing reference has a competing earlier arrival (9.8 ms earlier, 92% of peak); "
                          "speaker delay may be sensitive to reflections."}),
    ("Subwoofer", {"snr_db": 63.1, "secondary_ratio": 0.918, "early_peak_ms": 9.83, "confident": False,
                   "warning": "Timing reference has a competing earlier arrival (9.8 ms earlier, 92% of peak); "
                              "speaker delay may be sensitive to reflections."}),
]


def _legacy_boundary(ratios=(0.755, 0.702, 0.72), early=True, warn=True):
    out = []
    for label, r in zip(("Left", "Right", "Subwoofer"), ratios):
        tr = {"snr_db": 64.0, "secondary_ratio": r, "early_peak_ms": 1.23 if early else None,
              "late_reflection_ms": None if early else 1.23, "selected_direct": False, "confident": not warn,
              "warning": (f"Timing reference has a competing earlier arrival (1.2 ms earlier, {r * 100:.0f}% of "
                          "peak); speaker delay may be sensitive to reflections.") if warn else None}
        out.append((label, tr))
    return out


def test_shared_ambiguous_reference_is_one_note_when_captures_agree():
    """Every capture passed over an earlier arrival at 44-46 % of the strongest one, close to
    the 50 % limit: one note, since they all locked onto the same arrival."""
    fs = 48000
    entries = [(label, _capture_ref(fs, [(0.0, 1.0), (-1.125e-3, amp)], noise=1e-3, seed=i))
               for i, (label, amp) in enumerate((("Left", 0.36), ("Right", 0.37), ("Subwoofer", 0.38)))]
    assert all(not tr["selected_near"] for _, tr in entries)
    out = diagnostics.consolidate_timing_reference(entries, "Left", fs)
    assert out["consistent"] is True and out["warning"] is None
    assert out["note"].count("Timing reference") == 1
    assert "Left, Right and Subwoofer" in out["note"]
    assert "1.12 ms apart" in out["note"]
    assert re.search(r"the earlier one reached 4\d–4\d% of the later one", out["note"])
    assert [c["label"] for c in out["captures"]] == ["Left", "Right", "Subwoofer"]
    assert all(c["classification"] == "ambiguous_nearby" for c in out["captures"])
    assert all(c["selection_shift_ms"] == 0.0 for c in out["captures"])
    # analyses stored by 0.4.9 builds before this name read the same
    renamed = [(label, dict(tr, classification="near_equal_nearby")) for label, tr in entries]
    assert diagnostics.consolidate_timing_reference(renamed, "Left", fs)["note"] == out["note"]


def test_captures_locked_onto_different_arrivals_is_a_warning():
    """An earlier arrival 1.15 ms before the strongest one, close to the 50 % limit: Left's and
    Right's captures took it, the subwoofer delay sync capture did not. The subwoofer's delay
    is then off by 1.15 ms."""
    fs = 48000
    taken = [(0.0, 0.46), (1.15e-3, 1.0)]
    passed = [(0.0, 0.38), (1.15e-3, 1.0)]
    entries = [("Left", _capture_ref(fs, taken)), ("Right", _capture_ref(fs, taken)),
               ("Subwoofer", _capture_ref(fs, passed))]
    assert [tr["selected_near"] for _, tr in entries] == [True, True, False]
    assert entries[0][1]["nearby_arrival_ms"] > 0 > entries[2][1]["nearby_arrival_ms"]
    out = diagnostics.consolidate_timing_reference(entries, "Left", fs)
    assert out["consistent"] is False
    assert out["offset_ms"] == pytest.approx(1.15, abs=0.03)
    assert "Left and Right on the earlier one, Subwoofer on the later one" in out["warning"]
    assert "may be off by 1.15 ms" in out["warning"]
    assert "close to the limit" in out["warning"]
    assert out["note"] is None
    assert {c["label"]: c["selection_shift_ms"] for c in out["captures"]} == pytest.approx(
        {"Left": 0.0, "Right": 0.0, "Subwoofer": 1.146}, abs=0.03)


def test_flip_check_needs_an_asymmetric_pair():
    """Arrivals on both sides at the same distance are not a sign of a different choice."""
    fs = 48000
    left, right = (_capture_ref(fs, [(0.0, 1.0)], noise=1e-3, seed=i) for i in range(2))
    left["arrivals"] = [[-0.9, 0.6], [0.9, 0.6]]
    right["arrivals"] = [[-0.89, 0.62], [0.91, 0.58]]
    out = diagnostics.consolidate_timing_reference([("Left", left), ("Right", right)], "Left", fs)
    assert out["consistent"] is True and out["warning"] is None and out["note"] is None


def test_flip_past_a_weak_direct_arrival_is_a_warning():
    """One capture switched to a direct arrival at 36 % of a reflection 3 ms later, another
    stayed on the reflection (the direct arrival at 34 % there, under the 35 % limit): their
    drivers' IRs are 3 ms apart. Captures used to list only arrivals of 50 % or more of the
    selected one, so the one that stayed did not list the direct arrival it passed over, and
    the two looked consistent."""
    fs = 48000
    switched = _capture_ref(fs, [(0.0, 0.36), (3e-3, 1.0)], noise=1e-3, seed=1)
    stayed = _capture_ref(fs, [(0.0, 0.34), (3e-3, 1.0)], noise=1e-3, seed=2)
    assert switched["selected_direct"] is True and stayed["selected_direct"] is False
    assert all(c["ratio"] >= 0.5 for c in stayed["candidates"]) and stayed["arrivals"]
    for first, second in ((("Left", switched), ("Right", stayed)), (("Left", stayed), ("Right", switched))):
        out = diagnostics.consolidate_timing_reference([first, second], "Left", fs)
        assert out["consistent"] is False
        assert out["offset_ms"] == pytest.approx(3.0, abs=0.05)
        early, late = (first[0], second[0]) if first[1] is switched else (second[0], first[0])
        assert f"({early} on the earlier one, {late} on the later one)" in out["warning"]
    # on the same side of the limit, the captures agree
    for amps in ((0.36, 0.37), (0.33, 0.34)):
        entries = [(name, _capture_ref(fs, [(0.0, amp), (3e-3, 1.0)], noise=1e-3, seed=i))
                   for i, (name, amp) in enumerate(zip(("Left", "Right"), amps))]
        assert diagnostics.consolidate_timing_reference(entries, "Left", fs)["consistent"] is True


def test_clean_references_consolidate_to_nothing():
    fs = 48000
    entries = [(name, _capture_ref(fs, [(0.0, 1.0)], noise=1e-3, seed=i)) for i, name in enumerate("ABC")]
    out = diagnostics.consolidate_timing_reference(entries, "A", fs)
    assert out["warning"] is None and out["note"] is None and out["consistent"] is True


def test_competing_arrivals_consolidate_with_ratio_range():
    # Earlier arrivals the selection turns down near the noise floor (see above)
    fs = 48000
    entries = [(name, _capture_ref(fs, [(0.0, 1.0), (-2.0e-3, amp)], noise=4.0, seed=seed))
               for name, amp, seed in (("Left", 0.80, 0), ("Right", 0.85, 1))]
    assert [tr["classification"] for _, tr in entries] == ["competing_earlier"] * 2
    out = diagnostics.consolidate_timing_reference(entries, "Left", fs)
    assert out["warning"].count("competing earlier arrival") == 1
    assert re.search(r"competing earlier arrival \(\d\.\d\d(–\d\.\d\d)? ms earlier, \d+(–\d+)?% of peak\) "
                     r"in Left and Right", out["warning"])
    assert "recorded before 0.4.9" not in out["warning"]
    assert out["consistent"] is True


def test_direct_selected_references_consolidate():
    fs = 48000
    entries = [(name, _capture_ref(fs, [(0.0, 1.0), (-59 / fs, amp)]))
               for name, amp in (("Left", 0.80), ("Right", 0.85))]
    out = diagnostics.consolidate_timing_reference(entries, "Left", fs)
    assert out["warning"].count("locked onto an earlier direct arrival") == 1
    assert "in Left and Right (a reflection 1.23 ms later" in out["warning"]
    assert out["consistent"] is True


def test_pair_next_to_a_selected_direct_arrival():
    """After a switch to an earlier direct arrival (60 % of a reflection 3 ms later), a resolved
    arrival 0.9 ms before it is the direct sound when it reaches 50 % of it and 35 % of the
    strongest. Close to the 35 % it can go either way: that pair is what the capture reports.
    (It used to be dropped: the switch always set its own warning first.)"""
    fs = 48000
    clear = _analyze(fs, [(0.0, 0.6), (-0.9e-3, 0.55), (3e-3, 1.0)], noise=1e-3, seed=0)
    assert clear["selected_direct"] is True and clear["selected_near"] is True
    assert clear["classification"] == "direct_selected"
    assert _selected_ms(clear, fs) == pytest.approx(-0.9, abs=0.06)
    assert "then a resolved arrival" in clear["reason"]

    arrivals = [(0.0, 0.6), (-0.9e-3, 0.33), (3e-3, 1.0)]
    info = _analyze(fs, arrivals, noise=1e-3, seed=0)
    assert info["selected_direct"] is True
    assert info["classification"] == "ambiguous_nearby" and info["confident"] is False
    assert "of the strongest arrival, close to the 35%" in info["warning"]
    assert "selected a distinct earlier arrival" in info["reason"]
    entries = [(n, _capture_ref(fs, arrivals, noise=1e-3, seed=i)) for i, n in enumerate(("Left", "Right"))]
    out = diagnostics.consolidate_timing_reference(entries, "Left", fs)
    assert out["warning"] is None
    assert "two arrivals 0.8" in out["note"] and "reflection" not in out["note"]


def test_legacy_9_8_ms_reports_consolidate_and_keep_their_warning():
    out = diagnostics.consolidate_timing_reference(LEGACY_9_8, "Left", 48000)
    assert out["warning"] == (
        "Timing reference (chirp from Left): competing earlier arrival (9.81–9.83 ms earlier, 92–93% of peak) "
        "in Left, Right and Subwoofer; speaker delay may be sensitive to reflections.")
    assert out["consistent"] is True


def test_legacy_boundary_reports_get_a_recheck_hint():
    out = diagnostics.consolidate_timing_reference(_legacy_boundary(), "Left", 48000)
    assert out["warning"].count("competing earlier arrival (1.23 ms earlier, 70–76% of peak)") == 1
    assert "recorded before 0.4.9" in out["warning"]
    # No warning was given for the later-side flank: nothing to add
    quiet = diagnostics.consolidate_timing_reference(_legacy_boundary((0.78, 0.82, 0.82), early=False, warn=False),
                                                     "Left", 48000)
    assert quiet["warning"] is None and quiet["note"] is None


def _one_way_meas(entries_by_key, n_pos=1, warnings=()):
    cfg = {"speakers": [{"name": "Left", "input": 0, "channels": [0]}, {"name": "Right", "input": 1, "channels": [1]}],
           "ways": [{"name": "Full range", "min_freq": 0}]}
    fs = 48000
    ir = np.zeros(1 << 13)
    ir[960] = 1.0
    ir[960:] += np.random.default_rng(0).normal(0, 1e-4, len(ir) - 960)
    meas = {"fs": fs, "irs": {k: [ir.copy() for _ in range(n_pos)] for k in entries_by_key},
            "quality": {k: [{"timing_ref": tr} for tr in trs] for k, trs in entries_by_key.items()},
            "warnings": list(warnings)}
    return meas, cfg


def test_audit_lists_a_shared_reference_once_and_keeps_per_driver_data():
    legacy = dict(_legacy_boundary())
    meas, cfg = _one_way_meas({"s0w0": [legacy["Left"]], "s1w0": [legacy["Right"]], "sub": [legacy["Subwoofer"]]})
    audit = diagnostics.audit_measurement(meas, cfg)
    timing_lines = [i for i in audit["issues"] if "Timing reference" in i]
    assert len(timing_lines) == 1 and timing_lines[0].startswith("Timing reference (chirp from Left)")
    assert "Left, Right and Subwoofer" in timing_lines[0]
    assert audit["status"] == "warning"
    for key in ("s0w0", "s1w0", "sub"):
        row = audit["drivers"][key][0]
        assert row["timing_ref"]["classification"] == "competing_earlier"
        assert row["timing_ref"]["delay_ms"] == -1.23
        assert not any("Timing reference" in msg for msg in row["issues"])
    assert audit["timing_reference"][0]["position"] == 1
    json.dumps(audit["timing_reference"])


def test_audit_ambiguous_note_per_position():
    fs = 48000
    pair = _capture_ref(fs, [(0.0, 1.0), (-1.125e-3, 0.37)])
    clean = _capture_ref(fs, [(0.0, 1.0)])
    meas, cfg = _one_way_meas({"s0w0": [pair, clean], "s1w0": [pair, clean]}, n_pos=2)
    audit = diagnostics.audit_measurement(meas, cfg)
    lines = [i for i in audit["issues"] if "Timing reference" in i]
    assert lines == [i for i in lines if i.startswith("Position 1: Timing reference (chirp from Left): two arrivals")]
    assert len(lines) == 1
    assert audit["excluded_positions"] == []


def test_per_position_timing_lines_leave_room_for_driver_issues():
    """Six positions, each with a timing-reference note, and a level drop at position 4: the
    timing lines used to take the room the per-driver messages had (eight lines with the
    excluded-positions line), so only one of the drivers' messages was listed."""
    fs = 48000
    pair = _capture_ref(fs, [(0.0, 1.0), (-1.125e-3, 0.37)])
    meas, cfg = _one_way_meas({"s0w0": [pair] * 6, "s1w0": [pair] * 6}, n_pos=6)
    meas["quality"] = {k: [dict(q) for q in rows] for k, rows in meas["quality"].items()}
    for key in ("s0w0", "s1w0"):
        meas["irs"][key][3] = meas["irs"][key][3] * 0.1
    for pi in (1, 4):
        meas["quality"]["s0w0"][pi]["discontinuity"] = {"discontinuity": False, "reason": "Short dropout."}
    audit = diagnostics.audit_measurement(meas, cfg)
    assert audit["excluded_positions"] == [4]
    timing = [i for i in audit["issues"] if "Timing reference" in i]
    assert [i.split(":")[0] for i in timing] == [f"Position {p}" for p in range(1, 7)]
    drivers = [i for i in audit["issues"] if i.startswith(("s0w0", "s1w0"))]
    assert drivers == ["s0w0 pos 2: Short dropout.", "s0w0 pos 4: Level -20.0 dB below other positions "
                       "(possible mic obstruction or dropout).", "s0w0 pos 5: Short dropout.",
                       "s1w0 pos 4: Level -20.0 dB below other positions (possible mic obstruction or dropout)."]
    assert audit["issues"][0].startswith("Excluded unreliable microphone position(s) 4")


def test_measurement_warnings_replace_legacy_per_driver_lines():
    legacy = dict(_legacy_boundary())
    stored = [f"{name}: {tr['warning']}" for name, tr in _legacy_boundary()] + ["Subwoofer: noisy measurement."]
    meas, cfg = _one_way_meas({"s0w0": [legacy["Left"]], "s1w0": [legacy["Right"]], "sub": [legacy["Subwoofer"]]},
                              warnings=stored)
    audit = diagnostics.audit_measurement(meas, cfg)
    shown = diagnostics.measurement_warnings(meas, audit)
    assert shown[0] == "Subwoofer: noisy measurement."
    assert len(shown) == 2 and shown[1].startswith("Timing reference (chirp from Left): competing earlier")
    # Measurements made with this version keep their warnings as stored
    pair = _capture_ref(48000, [(0.0, 1.0), (1.125e-3, 0.95)])
    meas2, _ = _one_way_meas({"s0w0": [pair]}, warnings=["Timing reference (chirp from Left): x."])
    assert diagnostics.measurement_warnings(meas2, diagnostics.audit_measurement(meas2, cfg)) == [
        "Timing reference (chirp from Left): x."]


@pytest.mark.parametrize("flip", (False, True))
def test_simulated_measurement_reports_shared_reference_once(monkeypatch, flip):
    """Wiring through Measurer.measure(): each capture's reference analysis is replaced by a
    pair close to the selection limit (the subwoofer-free demo has four captures of the same
    chirp)."""
    from roomfix import config, measure, sim

    real = diagnostics.analyze_timing_reference
    calls = []

    def fake(rec, probe, fs):
        info = real(rec, probe, fs)
        n = len(calls)
        calls.append(n)
        d = -1.125 if (flip and n == 3) else 1.125
        info.update(classification="ambiguous_nearby", confident=False, ambiguous=True,
                    warning="Timing reference has two arrivals 1.12 ms apart and selected the earlier one.",
                    nearby_arrival_ms=d, nearby_ratio=0.95, competing_delay_ms=d, competing_ratio=0.95,
                    autocorr_width_ms=0.34, candidates=[{"sample": 0, "delay_ms": d, "ratio": 0.95}],
                    arrivals=[[d, 0.95]])
        return info

    monkeypatch.setattr(diagnostics, "analyze_timing_reference", fake)
    cfg = config.demo()
    meas = measure.Measurer(cfg, sim.SimAudio(cfg)).measure()
    assert len(calls) == 4
    timing = [w for w in meas["warnings"] if "Timing reference" in w]
    if flip:
        assert len(timing) == 1
        assert timing[0].startswith("Timing reference (chirp from Left tweeter): captures locked onto different")
        assert "(Left woofer, Left tweeter and Right woofer on the earlier one, Right tweeter on the later one)" \
            in timing[0]
    else:
        assert timing == []  # a consistent pair is a note, listed by the quality audit only
    audit = diagnostics.audit_measurement(meas, cfg)
    assert len([i for i in audit["issues"] if "Timing reference" in i]) == 1
    # per-driver analyses are all kept
    assert all(meas["quality"][k][0]["timing_ref"]["classification"] == "ambiguous_nearby"
               for k in ("s0w0", "s0w1", "s1w0", "s1w1"))
