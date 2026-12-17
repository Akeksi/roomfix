"""Regression tests for bounded Natural Treble target generation, custom target
precedence, HF overcorrection safeguards, and UI/API target status reporting."""
import copy
import math

import numpy as np
import pytest

from roomfix import config, design, dsp, server

FS = 48000
N_IR = 32768


def _make_ir(filters=(), fs=FS, n=N_IR, delay_samp=960, gain_db=0.0, comb=None, noise_rms=0.0, seed=0):
    x = np.zeros(n, dtype=float)
    x[delay_samp] = 10.0 ** (gain_db / 20.0)
    if filters:
        x = dsp.apply(filters, fs, x)
    if comb is not None:
        d_ms, amp = comb
        d = int(round(d_ms * fs / 1000.0))
        y = x.copy()
        y[d:] += amp * x[:-d]
        x = y
    if noise_rms > 0.0:
        x = x + noise_rms * np.random.default_rng(seed).standard_normal(n)
    return x.astype(np.float32)


def _make_meas(ir_l, ir_r, fs=FS):
    return {
        "fs": fs,
        "levels": {"s0w0": -12.0, "s1w0": -12.0},
        "irs": {"s0w0": [ir_l], "s1w0": [ir_r]},
        "warnings": [],
        "offsets": {},
        "gains": {},
        "quality": {},
    }


def _cfg(natural_hf=True, tilt=-0.5, bass_boost=0.0, points=None, n_filters=12):
    cfg = copy.deepcopy(config.DEFAULT)
    cfg["target"].update(
        tilt=tilt,
        bass_boost=bass_boost,
        natural_hf=natural_hf,
        points=list(points) if points is not None else [],
        n_filters=n_filters,
    )
    return cfg


def test_bounded_natural_treble_bounds_blend_and_smoothness():
    """Bounded Natural Treble keeps <=600 Hz exact, blends smoothly over 600-1200 Hz,
    stays strictly within (-3, +2) dB of base_db, and has no sharp derivative kinks."""
    grid = design.GRID
    base = -0.5 * np.log2(grid / 1000.0)
    # Construct synthetic speaker with large +8 dB peak at 2.5 kHz, +9 dB at 12.5 kHz, and -7 dB dip at 6 kHz
    lg = np.log2(grid)
    nat = (
        base
        + 8.0 * np.exp(-0.5 * ((lg - np.log2(2500.0)) / 0.35) ** 2)
        - 7.0 * np.exp(-0.5 * ((lg - np.log2(6000.0)) / 0.35) ** 2)
        + 9.0 * np.exp(-0.5 * ((lg - np.log2(12500.0)) / 0.35) ** 2)
    )
    target, raw_dev, applied = design.bounded_natural_treble(base, nat, grid)

    # Exact identity at and below 600 Hz (including entire 300-600 Hz anchor band)
    low = grid <= 600.0
    np.testing.assert_allclose(target[low], base[low], atol=1e-12)

    # Strictly bounded inside (-3.0, +2.0) dB everywhere
    assert float(np.max(applied)) <= design.NATURAL_HF_POS_CAP_DB + 1e-12
    assert float(np.min(applied)) >= -design.NATURAL_HF_NEG_CAP_DB - 1e-12
    assert float(np.max(applied)) > 1.9  # large positive peak approaches +2 dB cap smoothly
    assert float(np.min(applied)) < -2.8  # large negative trough approaches -3 dB cap smoothly

    # Smoothness across blend and cap transitions: much lower curvature than hard clamp + linear blend,
    # and strictly bounded slope <= input slope + blend contribution
    dlog = np.diff(lg)
    d1 = np.diff(target) / dlog
    d2 = np.diff(d1) / dlog[:-1]
    hard_blend = np.clip(np.log2(grid / 600.0), 0.0, 1.0)
    hard_target = base + np.clip(raw_dev, -3.0, 2.0) * hard_blend
    hard_d1 = np.diff(hard_target) / dlog
    hard_d2 = np.diff(hard_d1) / dlog[:-1]
    assert float(np.max(np.abs(d2))) < 0.5 * float(np.max(np.abs(hard_d2)))

    # Smoothstep has zero derivative jump at 600 Hz and 1200 Hz boundaries
    i600 = int(np.argmin(np.abs(grid - 600.0)))
    i1200 = int(np.argmin(np.abs(grid - 1200.0)))
    assert abs(float(d1[i600] - d1[i600 - 1])) < 0.05
    assert abs(float(d1[i1200] - d1[i1200 - 1])) < 0.5

    # Soft bound is C1/C2 smooth at 0 with unit slope
    eps = 1e-5
    slope_pos = float(design._soft_bound(eps) / eps)
    slope_neg = float(design._soft_bound(-eps) / (-eps))
    assert slope_pos == pytest.approx(1.0, abs=1e-6)
    assert slope_neg == pytest.approx(1.0, abs=1e-6)


def test_bounded_natural_treble_suppresses_large_resonances_in_design():
    """Large +7 dB @ 2.5 kHz and +7 dB @ 12.5 kHz speaker resonances must be bounded in the
    target and cut down in the predicted response rather than preserved as the target."""
    hp = [{"type": "Highpass", "freq": 50.0, "q": 0.707}]
    res = hp + [
        {"type": "Peaking", "freq": 2500.0, "q": 1.6, "gain": +7.0},
        {"type": "Peaking", "freq": 12500.0, "q": 1.6, "gain": +7.0},
    ]
    meas = _make_meas(_make_ir(res), _make_ir(res))
    cfg = _cfg(natural_hf=True, tilt=-0.5, bass_boost=0.0, n_filters=12)
    d = design.design(cfg, meas)

    grid = d["freq"]
    base = design.base_target_curve(grid, cfg["target"])
    dev_applied = d["target"] - base

    assert d["target_info"]["natural_hf_active"] is True
    assert d["target_info"]["natural_hf_bypassed"] is False
    np.testing.assert_allclose(d["target"][grid <= 600.0], base[grid <= 600.0], atol=1e-12)
    assert float(np.max(dev_applied)) <= design.NATURAL_HF_POS_CAP_DB + 1e-6
    assert float(np.min(dev_applied)) >= -design.NATURAL_HF_NEG_CAP_DB - 1e-6

    # Predicted levels at 2.5 kHz and 12.5 kHz relative to 300-600 Hz must be well below the raw +7 dB peaks
    anc = (grid >= 300.0) & (grid <= 600.0)
    for c in d["curves"]:
        ref = float(np.mean(c["predicted"][anc]))
        p25 = float(np.interp(np.log(2500.0), np.log(grid), c["predicted"])) - ref
        p125 = float(np.interp(np.log(12500.0), np.log(grid), c["predicted"])) - ref
        assert p25 < 2.2
        assert p125 < 1.5


def test_bounded_natural_treble_preserves_gentle_downward_slope():
    """A naturally downward-sloping speaker keeps its gentle HF rolloff up to the -3 dB bound."""
    flts = [{"type": "Highpass", "freq": 50.0, "q": 0.707}, {"type": "LowpassFO", "freq": 8000.0}]
    meas = _make_meas(_make_ir(flts), _make_ir(flts))
    cfg = _cfg(natural_hf=True, tilt=-0.5, bass_boost=0.0)
    d = design.design(cfg, meas)
    grid = d["freq"]
    base = design.base_target_curve(grid, cfg["target"])

    # Target at 12.5 kHz should sit below base_db (following natural downward slope) but within -3 dB of base_db
    t12 = float(np.interp(np.log(12500.0), np.log(grid), d["target"]))
    b12 = float(np.interp(np.log(12500.0), np.log(grid), base))
    assert b12 - 3.0 < t12 < b12 - 1.0


def test_custom_target_precedence_not_discarded_not_compounded_and_clearable(tmp_path, monkeypatch):
    """Explicit custom HF points take precedence over Natural Treble (neither discarded nor
    compounded), bass-only custom points coexist with Natural Treble, clearing points removes
    their influence cleanly, and disabling Natural Treble + clearing points keeps tilt/bass."""
    hp = [{"type": "Highpass", "freq": 50.0, "q": 0.707}]
    bright = hp + [{"type": "Peaking", "freq": 2500.0, "q": 1.5, "gain": +6.0}]
    meas = _make_meas(_make_ir(bright), _make_ir(bright))
    grid = design.GRID

    # 1. Explicit HF custom points with natural_hf=True -> honored verbatim (no discard, no compounding)
    pts_hf = [[20, 0], [600, 0], [3000, -2.5], [12500, +4.0], [20000, +4.0]]
    cfg_both = _cfg(natural_hf=True, tilt=-0.5, bass_boost=2.0, points=pts_hf)
    d_both = design.design(cfg_both, meas)
    expected_custom = design.target_curve(grid, cfg_both["target"])
    np.testing.assert_allclose(d_both["target"], expected_custom, atol=1e-12)
    assert d_both["target_info"]["natural_hf_requested"] is True
    assert d_both["target_info"]["natural_hf_active"] is False
    assert d_both["target_info"]["natural_hf_bypassed"] is True
    assert any("Natural Treble is bypassed" in w for w in d_both["warnings"])

    # Identical target to having natural_hf=False with the same custom HF points (zero compounding)
    cfg_off_pts = _cfg(natural_hf=False, tilt=-0.5, bass_boost=2.0, points=pts_hf)
    d_off_pts = design.design(cfg_off_pts, meas)
    np.testing.assert_allclose(d_both["target"], d_off_pts["target"], atol=1e-12)

    # 2. Bass-only custom points (0 dB above 600 Hz) coexist cleanly with Bounded Natural Treble
    pts_bass = [[20, +2.0], [100, +2.0], [400, 0.0], [600, 0.0], [20000, 0.0]]
    cfg_bass = _cfg(natural_hf=True, tilt=-0.5, bass_boost=0.0, points=pts_bass)
    d_bass = design.design(cfg_bass, meas)
    assert d_bass["target_info"]["custom_points_active"] is True
    assert d_bass["target_info"]["custom_hf_active"] is False
    assert d_bass["target_info"]["natural_hf_active"] is True
    assert d_bass["target_info"]["natural_hf_bypassed"] is False
    # Below 600 Hz keeps bass custom points; at 2.5 kHz Natural Treble raises target toward bounded cap
    base_bass = design.target_curve(grid, cfg_bass["target"])
    np.testing.assert_allclose(d_bass["target"][grid <= 600.0], base_bass[grid <= 600.0], atol=1e-12)
    i25 = int(np.argmin(np.abs(grid - 2500.0)))
    assert d_bass["target"][i25] > base_bass[i25] + 1.0

    # 3. Clearing custom points removes their influence and activates Bounded Natural Treble
    cfg_clr = copy.deepcopy(cfg_both)
    cfg_clr["target"]["points"] = []
    d_clr = design.design(cfg_clr, meas)
    assert d_clr["target_info"]["custom_points_active"] is False
    assert d_clr["target_info"]["natural_hf_active"] is True
    assert not any("Natural Treble is bypassed" in w for w in d_clr["warnings"])
    assert not np.allclose(d_clr["target"], d_both["target"])

    # 4. Disabling Natural Treble AND clearing points still leaves configured tilt and bass shelf active
    cfg_tilt_only = _cfg(natural_hf=False, tilt=-0.5, bass_boost=3.0, points=[])
    d_tilt_only = design.design(cfg_tilt_only, meas)
    expected_base = design.base_target_curve(grid, cfg_tilt_only["target"])
    np.testing.assert_allclose(d_tilt_only["target"], expected_base, atol=1e-12)
    assert d_tilt_only["target"][0] > 3.0  # bass boost + negative tilt active
    assert d_tilt_only["target"][-1] < -1.5  # negative tilt active

    # 5. Server summary accurately reflects active precedence (never misleadingly stacks both)
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    app = server.App(demo=True)
    app.cfg["target"].update(tilt=-0.5, bass_boost=0.0, natural_hf=True, points=pts_hf)
    s_bypass = app.summary()
    assert "overrides natural treble" in s_bypass
    assert "bounded natural treble" not in s_bypass

    app.cfg["target"]["points"] = []
    s_nat = app.summary()
    assert "bounded natural treble" in s_nat
    assert "own curve" not in s_nat

    # Single point has no effect and is not reported as active "own curve"
    app.cfg["target"]["points"] = [[3000, -2.0]]
    assert "own curve" not in app.summary()


def test_channel_asymmetry_does_not_bias_natural_treble_toward_louder_speaker():
    """Anchor-normalizing each speaker before channel averaging eliminates L/R level-skew bias."""
    hp = [{"type": "Highpass", "freq": 50.0, "q": 0.707}]
    flat_f = hp
    peak_f = hp + [{"type": "Peaking", "freq": 3000.0, "q": 1.5, "gain": +6.0}]

    meas_l_louder = _make_meas(_make_ir(flat_f, gain_db=+6.0), _make_ir(peak_f, gain_db=0.0))
    meas_r_louder = _make_meas(_make_ir(flat_f, gain_db=0.0), _make_ir(peak_f, gain_db=+6.0))
    cfg = _cfg(natural_hf=True, tilt=-0.5, bass_boost=0.0)

    d1 = design.design(cfg, meas_l_louder)
    d2 = design.design(cfg, meas_r_louder)
    np.testing.assert_allclose(d1["target"], d2["target"], atol=1e-3)


def test_hf_overcorrection_safeguards_narrow_null_low_snr_and_cal_limit():
    """Avoid aggressive boosting of narrow >10 kHz nulls, low-SNR HF noise, and frequencies
    beyond microphone calibration limits while preserving cuts of real HF peaks."""
    hp = [{"type": "Highpass", "freq": 50.0, "q": 0.707}]
    grid = design.GRID

    # 1. Narrow Q=6 -10 dB null at 11 kHz must NOT receive aggressive >10 kHz boost
    null_f = hp + [{"type": "Peaking", "freq": 11000.0, "q": 6.0, "gain": -10.0}]
    d_null = design.design(_cfg(natural_hf=False, tilt=-0.5, n_filters=12), _make_meas(_make_ir(null_f), _make_ir(null_f)))
    eq_db = dsp.db(dsp.response(d_null["speakers"][0]["eq"], FS, grid))
    assert float(np.max(eq_db[grid >= 10000.0])) < 1.5

    # 2. Low-SNR rolled-off HF with steep -8 dB @ 20 kHz 90-deg calibration:
    # must NOT boost noise floor or let Natural Treble pull target upward into calibrated noise
    roll_f = hp + [{"type": "Lowpass", "freq": 9000.0, "q": 0.707}]
    cal_90 = (
        np.array([20.0, 1000.0, 5000.0, 10000.0, 12500.0, 16000.0, 20000.0]),
        np.array([0.0, 0.0, +1.0, -1.3, -3.4, -5.9, -8.0]),
    )
    meas_noisy = _make_meas(_make_ir(roll_f, noise_rms=0.0015, seed=1), _make_ir(roll_f, noise_rms=0.0015, seed=2))
    cfg_nat = _cfg(natural_hf=True, tilt=-0.5, n_filters=12)
    d_noisy = design.design(cfg_nat, meas_noisy, cal=cal_90)
    base = design.base_target_curve(grid, cfg_nat["target"])
    # In low-SNR >12 kHz region, Natural Treble fades cleanly back to base_db instead of tracking noise
    assert np.allclose(d_noisy["target"][grid >= 12500.0], base[grid >= 12500.0], atol=0.3)
    eq_noisy = dsp.db(dsp.response(d_noisy["speakers"][0]["eq"], FS, grid))
    assert float(np.max(eq_noisy[grid >= 10000.0])) < 0.5

    # 3. Calibration file ending at 14 kHz must taper boosts above 14 kHz
    cal_14k = (np.array([20.0, 1000.0, 14000.0]), np.array([0.0, 0.0, -4.0]))
    roll_14 = hp + [{"type": "Lowpass", "freq": 14000.0, "q": 0.707}]
    d_cal = design.design(_cfg(natural_hf=False, tilt=-0.5, n_filters=12),
                          _make_meas(_make_ir(roll_14), _make_ir(roll_14)), cal=cal_14k)
    eq_cal = dsp.db(dsp.response(d_cal["speakers"][0]["eq"], FS, grid))
    assert float(np.max(eq_cal[grid >= 14500.0])) < 0.5

    # 4. Real broad +6 dB peak at 12.5 kHz MUST still be cut cleanly
    peak_12k = hp + [{"type": "Peaking", "freq": 12500.0, "q": 1.5, "gain": +6.0}]
    d_pk = design.design(_cfg(natural_hf=False, tilt=-0.5, n_filters=12),
                         _make_meas(_make_ir(peak_12k), _make_ir(peak_12k)))
    eq_pk = dsp.db(dsp.response(d_pk["speakers"][0]["eq"], FS, grid))
    assert float(np.interp(np.log(12500.0), np.log(grid), eq_pk)) < -4.0


def test_set_config_preserves_saved_points_and_clears_when_requested(tmp_path, monkeypatch):
    """Saved custom points are preserved across unrelated config updates and removed when cleared."""
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    app = server.App(demo=True)
    pts = [[20, 0], [1000, 0], [12500, 8.97], [20000, 3.33]]
    app.set_config({"target": {**app.cfg["target"], "points": pts, "natural_hf": True}})
    assert app.cfg["target"]["points"] == pts

    # Toggling natural_hf does NOT automatically erase saved custom points
    app.set_config({"target": {**app.cfg["target"], "natural_hf": False}})
    assert app.cfg["target"]["points"] == pts

    # Explicitly clearing points removes them completely
    app.set_config({"target": {**app.cfg["target"], "points": []}})
    assert app.cfg["target"]["points"] == []
    assert design.target_state(app.cfg["target"])["custom_points_active"] is False


def test_web_ui_contains_target_status_and_clear_controls():
    """Verify web UI templates and scripts include active target status and clear-points controls."""
    from pathlib import Path
    web = Path(server.__file__).parent / "web"
    html = (web / "index.html").read_text(encoding="utf-8")
    js = (web / "app.js").read_text(encoding="utf-8")
    assert 'id="target-active"' in html
    assert 'id="points-clear"' in html
    assert 'id="points-badge"' in html
    assert "Keep natural treble (&gt;600 Hz, bounded)" in html
    assert "function analyzeTarget" in js
    assert "function renderTargetStatus" in js
    assert '$("#points-clear").onclick' in js


def test_bass_only_custom_points_ending_nonzero_keep_natural_treble_active():
    """Bass-only curves ending above 0 dB (constant across 300-20000 Hz from endpoint clamping)
    must not bypass Natural Treble, while curves that change level above 300 Hz still do."""
    hp = [{"type": "Highpass", "freq": 50.0, "q": 0.707}]
    bright = hp + [{"type": "Peaking", "freq": 2500.0, "q": 1.5, "gain": +6.0}]
    meas = _make_meas(_make_ir(bright), _make_ir(bright))

    for pts in ([[30, 0], [100, +2]], [[20, +4], [250, +2]], [[20, +2], [20000, +2]]):
        st = design.target_state(_cfg(natural_hf=True, points=pts)["target"])
        assert st["custom_points_active"] is True
        assert st["custom_hf_active"] is False
        assert st["natural_hf_active"] is True
        assert st["natural_hf_bypassed"] is False

    # [[30, 0], [100, +2]] differs from [[30, -2], [100, 0]] only by a constant +2 dB offset
    d_pos = design.design(_cfg(natural_hf=True, points=[[30, 0], [100, +2]]), meas)
    d_zero = design.design(_cfg(natural_hf=True, points=[[30, -2], [100, 0]]), meas)
    np.testing.assert_allclose(d_pos["target"] - 2.0, d_zero["target"], atol=1e-12)
    assert d_pos["_common"] + 2.0 == pytest.approx(d_zero["_common"], abs=1e-12)
    eq_pos = dsp.db(dsp.response(d_pos["speakers"][0]["eq"], FS, design.GRID))
    eq_zero = dsp.db(dsp.response(d_zero["speakers"][0]["eq"], FS, design.GRID))
    np.testing.assert_allclose(eq_pos, eq_zero, atol=0.1)

    # Curves with a real step or slope above 300 Hz still bypass Natural Treble
    for pts in ([[20, 0], [500, 0], [600, +2]], [[400, 0], [800, +2]], [[100, 0], [301, 2]]):
        st = design.target_state(_cfg(natural_hf=True, points=pts)["target"])
        assert st["custom_hf_active"] is True
        assert st["natural_hf_bypassed"] is True


def test_tail_noise_window_skips_short_high_sample_rate_irs():
    """Fixed 32768-sample IRs at 88.2/96 kHz are too short for 60-85% tail SNR estimation
    (still inside room reverb), so _tail_noise_window returns None until duration >= 0.50 s."""
    ir_32k = _make_ir(n=32768, delay_samp=960)
    ir_64k = _make_ir(n=65536, delay_samp=1920)
    assert design._tail_noise_window(ir_32k, 44100)[0] is not None
    assert design._tail_noise_window(ir_32k, 48000)[0] is not None
    assert design._tail_noise_window(ir_64k, 96000)[0] is not None
    assert design._tail_noise_window(ir_32k, 88200) == (None, 1.0)
    assert design._tail_noise_window(ir_32k, 96000) == (None, 1.0)

    # At 96 kHz with a 32768-sample IR containing simulated 200-290 ms decay energy,
    # Natural Treble and HF design must not treat the short tail as a noisy floor.
    rng = np.random.default_rng(7)
    t96 = np.arange(32768) / 96000.0
    reverb = (0.002 * np.exp(-np.maximum(t96 - 0.02, 0.0) / 0.12) * (t96 > 0.02) * rng.standard_normal(32768))
    ir_rev = (_make_ir([{"type": "Highpass", "freq": 50.0, "q": 0.707},
                        {"type": "Peaking", "freq": 2500.0, "q": 1.5, "gain": +6.0}],
                       fs=96000, n=32768, delay_samp=1920) + reverb).astype(np.float32)
    cfg = _cfg(natural_hf=True, tilt=-0.5, bass_boost=0.0)
    cfg["sample_rate"] = 96000
    d_96 = design.design(cfg, _make_meas(ir_rev, ir_rev, fs=96000))
    base = design.base_target_curve(d_96["freq"], cfg["target"])
    i25 = int(np.argmin(np.abs(d_96["freq"] - 2500.0)))
    assert d_96["target"][i25] > base[i25] + 1.5
