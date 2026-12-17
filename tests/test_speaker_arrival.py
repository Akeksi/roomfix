"""Regression tests for the speaker arrival that sets the delays between speakers.

The arrival of each speaker is the earliest clear wavefront in its 320-3500 Hz response. A wall
about 20 cm behind a TV reflects 1.1-1.2 ms after the direct sound, inside the 1.2 ms window in
which no earlier peak used to count, and it can be the stronger of the two. Then that speaker
was timed on its reflection and the other speakers were delayed about 1 ms to match it
(archive of 14-15 Dec 2026: Right delayed 45-48 samples instead of Left by 4-8).
"""
import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from roomfix import config, corrections, design, dsp

RATES = (44100, 48000, 96000)
PRE_S = 0.020  # measure.PRE: every stored IR has the timing reference 20 ms in


def _band(fs):
    f = np.fft.rfftfreq(design.NFFT, 1 / fs)
    f[0] = 1e-3
    return design._arrival_band_window(f, 100.0, 10000.0)  # full-range speaker: 320-3500 Hz


def _band_limited(fs, arrivals, speaker=False, noise=0.0, seed=0):
    """Arrival-band response with (ms after PRE, amplitude) arrivals, and the band window."""
    x = np.zeros(design.NFFT)
    for t_ms, a in arrivals:
        x[int(round((PRE_S + t_ms / 1000.0) * fs))] += a
    if speaker:  # a small TV speaker's own response: band-pass with resonances
        sos = signal.butter(2, [120.0, 12000.0], "bandpass", fs=fs, output="sos")
        x = signal.sosfilt(sos, x)
        x = dsp.apply([{"type": "Peaking", "freq": f0, "q": q, "gain": g}
                       for f0, g, q in ((180.0, 6.0, 4.0), (900.0, -4.0, 2.0), (6000.0, 5.0, 3.0))], fs, x)
    if noise:
        x = x + np.random.default_rng(seed).normal(0.0, noise, len(x))
    win = _band(fs)
    return np.fft.irfft(np.fft.rfft(x) * win, design.NFFT), win


def _arrival_ms(fs, arrivals, band=True, **kw):
    """Arrival (ms after PRE) found in the arrival band of a response with (ms, amplitude) arrivals."""
    y, win = _band_limited(fs, arrivals, **kw)
    return (design._earliest_direct_peak(y, fs, band=win if band else None) / fs - PRE_S) * 1000.0


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("gap_ms", (0.6, 0.9, 1.08, 1.13, 1.17))
@pytest.mark.parametrize("reflection", (1.02, 1.15, 1.6))
def test_stronger_wall_reflection_inside_the_window_does_not_set_the_arrival(fs, gap_ms, reflection):
    found = _arrival_ms(fs, [(0.0, 1.0), (gap_ms, reflection)])
    # overlapping lobes pull the envelope peaks apart by up to ~0.1 ms at close spacing
    assert found == pytest.approx(0.0, abs=0.1 if gap_ms < 0.8 else 0.05)
    # the former rule followed the stronger reflection
    assert _arrival_ms(fs, [(0.0, 1.0), (gap_ms, reflection)], band=False) == pytest.approx(gap_ms, abs=0.05)


@pytest.mark.parametrize("fs", RATES)
def test_tv_speaker_with_wall_reflection(fs):
    """The archived pattern through a speaker-like response: direct sound at 84-98 % of a
    reflection 1.08-1.10 ms later. Noise at about 45 dB below the peak."""
    for direct in (0.84, 0.90, 0.98):
        found = _arrival_ms(fs, [(0.0, direct), (1.09, 1.0), (4.3, 0.3), (9.0, 0.25)], speaker=True,
                            noise=1e-4, seed=3)
        lone = _arrival_ms(fs, [(0.0, 1.0)], speaker=True)
        assert found == pytest.approx(lone, abs=0.06)


@pytest.mark.parametrize("fs", RATES)
def test_single_arrival_ringing_never_moves_it(fs):
    for speaker in (False, True):
        new = _arrival_ms(fs, [(0.0, 1.0), (4.3, 0.3), (9.0, 0.25)], speaker=speaker, noise=1e-4, seed=1)
        old = _arrival_ms(fs, [(0.0, 1.0), (4.3, 0.3), (9.0, 0.25)], speaker=speaker, noise=1e-4, seed=1,
                          band=False)
        assert new == pytest.approx(old, abs=1e-9)
        if not speaker:
            assert new == pytest.approx(0.0, abs=0.02)


@pytest.mark.parametrize("fs", RATES)
def test_weaker_earlier_peak_inside_the_window_is_not_trusted(fs):
    """Below ARRIVAL_NEAR_RATIO an earlier peak inside 1.2 ms could be pre-ringing of the
    speaker's processing: the strongest peak stays the arrival, as before."""
    assert design.ARRIVAL_NEAR_RATIO == 0.5
    found = _arrival_ms(fs, [(0.0, 0.45), (1.1, 1.0)])
    assert found == pytest.approx(1.1, abs=0.05)


@pytest.mark.parametrize("fs", RATES)
def test_direct_preference_beyond_the_window_is_unchanged(fs):
    for band in (True, False):
        assert _arrival_ms(fs, [(0.0, 0.4), (2.0, 1.0)], band=band) == pytest.approx(0.0, abs=0.03)
        assert _arrival_ms(fs, [(0.0, 0.3), (2.0, 1.0)], band=band) == pytest.approx(2.0, abs=0.03)


@pytest.mark.parametrize("fs", RATES)
def test_the_two_rules_do_not_chain_below_the_direct_limit(fs):
    """After a switch to a weak direct arrival (40 % of a reflection 2.5 ms later), an earlier
    lobe 0.6 ms before it at 70 % of it (28 % of the strongest; pre-ringing of a TV's
    linear-phase processing, say) used to become the arrival: -0.68 ms. Every arrival either
    rule takes now reaches 35 % of the strongest one, the limit of the first rule."""
    for gap_ms in (0.6, 1.0):
        assert _arrival_ms(fs, [(0.0, 0.4), (2.5, 1.0), (-gap_ms, 0.28)]) == pytest.approx(0.0, abs=0.03)
    # above that limit the earlier lobe is still taken (closer than ~1 ms, two lobes this alike
    # interfere in the arrival band and are not resolved)
    assert _arrival_ms(fs, [(0.0, 0.4), (2.5, 1.0), (-1.0, 0.38)]) == pytest.approx(-1.0, abs=0.05)


@pytest.mark.parametrize("fs", RATES)
def test_near_rule_after_a_switch_reaches_a_direct_sound_the_first_rule_skipped(fs):
    """The first rule keeps one peak per 1.2 ms, the stronger: a direct sound at 38 % of the
    strongest arrival, 1.1 ms before its 40 % wall reflection, is skipped by it and reached by
    the second. At 30 % of the strongest it is below the first rule's limit and is not taken."""
    later = [(1.1, 0.40), (3.6, 1.0)]
    assert _arrival_ms(fs, [(0.0, 0.38)] + later) == pytest.approx(0.0, abs=0.05)
    assert _arrival_ms(fs, [(0.0, 0.30)] + later) == pytest.approx(1.1, abs=0.05)


@pytest.mark.parametrize("fs", RATES)
def test_earlier_arrival_just_outside_the_window_is_reachable(fs):
    """The same slice edge as in the timing reference: an earlier peak exactly excl + 1 samples
    before the strongest one could never be selected, one sample further it could. Too weak
    (40 %) for the near rule, so only the window edge decides; also without a band (the
    crossover-alignment gate). Overlap pulls the weaker lobe a sample or two, so the gap is
    taken from the envelope itself."""
    excl = max(1, int(round(0.0012 * fs)))
    gaps = set()
    for d in range(excl - 2, excl + 8):
        y, win = _band_limited(fs, [(0.0, 0.4), (d * 1000.0 / fs, 1.0)])
        env = np.abs(signal.hilbert(y[:int(0.35 * fs)]))
        pk = int(np.argmax(env))
        peaks = signal.find_peaks(env)[0]
        earlier = int(peaks[np.argmin(np.abs(peaks - (pk - d)))])
        gap = pk - earlier
        gaps.add(gap)
        for band in (win, None):
            found = design._earliest_direct_peak(y, fs, band=band)
            assert found == pytest.approx(earlier if gap > excl else pk, abs=1.0), (gap - excl, band is None)
    assert {excl, excl + 1, excl + 2} <= gaps  # both sides of the edge were exercised


def _one_way_cfg():
    cfg = copy.deepcopy(config.demo())
    cfg["ways"] = [{"name": "Full range", "min_freq": 0}]
    cfg["crossover"] = {"freqs": [], "slope": "LR4"}
    cfg["speakers"] = [{"name": "Left", "input": 0, "channels": [0]},
                       {"name": "Right", "input": 1, "channels": [1]}]
    cfg["sub"]["enabled"] = False
    return cfg


def _speaker_ir(fs, arrivals, n=32768):
    x = np.zeros(n)
    for t_ms, a in arrivals:
        x[int(round((PRE_S + t_ms / 1000.0) * fs))] += a
    return signal.sosfilt(signal.butter(2, [120.0, 12000.0], "bandpass", fs=fs, output="sos"), x).astype(np.float32)


def test_design_delays_speakers_by_their_direct_sound():
    """Left's wall reflection is stronger than its direct sound, Right's is weaker; Right's
    direct sound arrives 0.10 ms after Left's. Left must wait 5 samples, not Right 49."""
    fs = 48000
    room = [(4.3, 0.3), (9.0, 0.25)]
    left = _speaker_ir(fs, [(0.0, 1.0), (1.13, 1.15)] + room)
    right = _speaker_ir(fs, [(0.10, 1.0), (1.23, 0.80)] + room)
    meas = {"fs": fs, "irs": {"s0w0": [left], "s1w0": [right]}, "levels": {"s0w0": -24.0, "s1w0": -24.0},
            "warnings": []}
    cfg = _one_way_cfg()
    d = design.design(cfg, meas, verify_irs=[left, right])
    delays = [s["ways"][0]["delay"] for s in d["speakers"]]
    assert delays == [5, 0]
    arrivals = [a["arrival_ms"] - PRE_S * 1000 for a in d["quality"]["arrivals_ms"]]
    assert arrivals[1] - arrivals[0] == pytest.approx(0.10, abs=0.03)
    # Verification measures the arrival the same way
    verified = [c["verified_arrival_ms"] for c in d["curves"]]
    assert verified[1] - verified[0] == pytest.approx(0.10, abs=0.03)


ARCHIVE = os.environ.get("ROOMFIX_FIXTURE_DIR")
STAND = ("2c98ca6fc55c475a", "9a394959362c1a0a", "1ffdeb487827ff2a", "56b02b5ddb22a590", "cece329dfeb51774")


@pytest.mark.skipif(not ARCHIVE, reason="set ROOMFIX_FIXTURE_DIR to a read-only copy of archived measurements")
def test_archived_stand_corrections_align_on_the_direct_sound():
    """Real design() of the archived Stand-placement corrections (TV about 20 cm from the
    wall), with each correction's settings and the microphone calibration: Left was timed on
    its wall reflection and Right delayed 45-48 samples; Left's direct sound arrives first."""
    root = Path(ARCHIVE).parents[1]
    if not (root / "settings.json").exists():
        pytest.skip("archive copy without settings.json")
    base = json.loads((root / "settings.json").read_text(encoding="utf-8"))
    cal_path = root / "mic_cal.txt"
    cal = dsp.load_calibration(cal_path.read_text(encoding="utf-8", errors="replace")) if cal_path.exists() else None
    done = 0
    for meta_path in sorted((root / "corrections").glob("*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        npz = root / "corrections" / "measurements" / f"{meta.get('measurement')}.npz"
        if meta.get("measurement") not in STAND or not npz.exists():
            continue
        cfg = copy.deepcopy(base)
        corrections.restore_settings(cfg, meta["settings"])
        with np.load(npz) as data:
            meas = dict(json.loads(str(data["meta"])), irs={k: list(data[k]) for k in data.files if k != "meta"})
        d = design.design(cfg, meas, cal)
        left, right = (s["ways"][0]["delay"] for s in d["speakers"])
        assert right == 0 and 3 <= left <= 10, (meta_path.parent.name, left, right)
        done += 1
    if not done:
        pytest.skip("no Stand-placement corrections in the archive copy")
