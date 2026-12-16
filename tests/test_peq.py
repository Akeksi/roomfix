"""Regression tests for anti-clustering PEQ fitting, diagnostics, headroom, and sample-rate safety."""
import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest

from roomfix import config, corrections, design, dsp, measure, peq, sim


def _peq_curve(f, fs, freq, q, gain):
    return dsp.db(dsp.response([{"type": "Peaking", "freq": freq, "q": q, "gain": gain}], fs, f))


def _wrms(f, wanted, flts, fs, f_lo, f_hi):
    mask = (f >= f_lo) & (f <= f_hi)
    weight = np.where(mask, 1.0, 0.5)
    eq = dsp.db(dsp.response(flts, fs, f)) if flts else np.zeros_like(f)
    return float(np.sqrt(np.mean(((eq - wanted) * weight) ** 2)))


def test_peaking_db_and_analytic_jacobian_match_rbj_across_sample_rates():
    f = design.GRID
    rng = np.random.default_rng(7)
    for fs in (44100, 48000, 96000, 192000):
        P = np.column_stack([
            np.log2(10.0 ** rng.uniform(1.3, np.log10(0.48 * fs), 25)),
            rng.uniform(-12.0, 6.0, 25),
            np.log2(rng.uniform(0.4, 10.0, 25)),
        ])
        D, dD = peq.peaking_db_and_jac(P, fs, f, need_jac=True)
        for i in range(len(P)):
            ref = _peq_curve(f, fs, 2.0 ** P[i, 0], 2.0 ** P[i, 2], P[i, 1])
            assert np.max(np.abs(D[i] - ref)) < 1e-6
        h = 1e-6
        for j in range(3):
            Pp = P.copy()
            Pm = P.copy()
            Pp[:, j] += h
            Pm[:, j] -= h
            fd = (peq.peaking_db_and_jac(Pp, fs, f, False) - peq.peaking_db_and_jac(Pm, fs, f, False)) / (2.0 * h)
            assert np.max(np.abs(dD[:, j, :] - fd)) < 1e-5


def test_diagnose_metrics_and_cascade_processing_order():
    fs = 48000
    f = design.GRID
    # Pathological cluster: 3 stacked boosts around 3270 Hz followed by opposing cuts around 3400 Hz
    clustered = [
        {"type": "Peaking", "freq": 3265.0, "q": 3.0, "gain": 4.0},
        {"type": "Peaking", "freq": 3269.0, "q": 3.0, "gain": 4.0},
        {"type": "Peaking", "freq": 3280.0, "q": 3.0, "gain": 4.5},
        {"type": "Peaking", "freq": 3395.0, "q": 2.5, "gain": -4.5},
        {"type": "Peaking", "freq": 3430.0, "q": 2.5, "gain": -5.0},
    ]
    diag = peq.diagnose(clustered, fs, f, preamp_db=-6.0)
    # Verify exact identities: gross = sum(|d_i|), net = sum(d_i), cancellation = gross - |net|
    per = np.array([dsp.db(dsp.response([x], fs, f)) for x in clustered])
    assert np.allclose(diag["gross_db"], np.abs(per).sum(0), atol=1e-9)
    assert np.allclose(diag["net_db"], per.sum(0), atol=1e-9)
    assert np.allclose(diag["cancellation_db"], diag["gross_db"] - np.abs(diag["net_db"]), atol=1e-9)
    # Gross boost sum (+12.5 dB) >> actual final peak (~+3-4 dB), while intermediate peaks reach ~+12.5 dB
    assert diag["positive_gain_sum_db"] == pytest.approx(12.5)
    assert diag["final_peak_db"] < 5.5
    assert diag["max_intermediate_db"] > 11.0
    assert diag["max_intermediate_with_preamp_db"] == pytest.approx(diag["max_intermediate_db"] - 6.0)
    assert diag["max_cancellation_db"] > 15.0
    kinds = {p["kind"] for p in diag["pairs"]}
    assert "near_duplicate" in kinds
    assert "opposing" in kinds
    assert peq.log_distance_octaves(3265.0, 3280.0) == pytest.approx(abs(np.log2(3265.0 / 3280.0)))


def test_synthetic_flat_response_produces_no_filters():
    f, fs = design.GRID, 48000
    assert design.fit_peq(f, np.zeros_like(f), fs, 12, 30.0, 18000.0, 6.0, 12.0) == []
    tiny = 0.25 * np.sin(2.0 * np.pi * np.log2(f / 20.0) * 3.0)
    assert design.fit_peq(f, tiny, fs, 12, 30.0, 18000.0, 6.0, 12.0) == []


def test_synthetic_broad_resonance_single_clean_filter():
    f, fs = design.GRID, 48000
    wanted = _peq_curve(f, fs, 180.0, 1.2, -6.5)
    flts = design.fit_peq(f, wanted, fs, 12, 30.0, 18000.0, 6.0, 12.0)
    assert len(flts) == 1
    assert abs(flts[0]["freq"] - 180.0) < 3.0
    assert abs(flts[0]["gain"] - (-6.5)) < 0.2
    assert _wrms(f, wanted, flts, fs, 30.0, 18000.0) < 0.05
    assert peq.diagnose(flts, fs, f)["max_cancellation_db"] < 0.1


def test_synthetic_narrow_null_does_not_stack_cancelling_filters():
    f, fs = design.GRID, 48000
    # Bass null narrower than Q_max=10
    w_bass = np.clip(_peq_curve(f, fs, 90.0, 14.0, 6.0), -12.0, 6.0)
    flts_b = design.fit_peq(f, w_bass, fs, 12, 30.0, 18000.0, 6.0, 12.0)
    assert len(flts_b) == 1
    assert peq.diagnose(flts_b, fs, f)["max_cancellation_db"] < 0.1

    # Mid/treble narrow positive target (Q=7 > Q_max=3): classic trigger for boost+cut stacking
    w_mid = np.clip(_peq_curve(f, fs, 3250.0, 7.0, 4.5), -12.0, 6.0)
    flts_m = design.fit_peq(f, w_mid, fs, 20, 30.0, 18000.0, 6.0, 12.0)
    diag = peq.diagnose(flts_m, fs, f)
    assert len(flts_m) == 1
    assert diag["max_cancellation_db"] < 0.1
    assert flts_m[0]["q"] <= 3.0
    assert not diag["pairs"]


def test_synthetic_two_closely_spaced_resonances_both_preserved():
    f, fs = design.GRID, 48000
    # 100 Hz and 110 Hz (0.138 oct apart): legitimate narrow bass modes
    wanted = np.clip(_peq_curve(f, fs, 100.0, 9.0, -7.0) + _peq_curve(f, fs, 110.0, 9.0, -6.0), -12.0, 6.0)
    flts = design.fit_peq(f, wanted, fs, 12, 30.0, 18000.0, 6.0, 12.0)
    assert len(flts) == 2
    assert abs(flts[0]["freq"] - 100.0) < 2.0 and abs(flts[1]["freq"] - 110.0) < 2.0
    assert flts[0]["gain"] < -5.5 and flts[1]["gain"] < -5.0
    assert _wrms(f, wanted, flts, fs, 30.0, 18000.0) < 0.05
    assert peq.diagnose(flts, fs, f)["max_cancellation_db"] < 0.1


def test_synthetic_sharp_peak_next_to_dip_preserved():
    f, fs = design.GRID, 48000
    # Bass peak/dip
    w_bass = np.clip(_peq_curve(f, fs, 85.0, 6.5, -8.5) + _peq_curve(f, fs, 108.0, 4.5, 4.5), -12.0, 6.0)
    fb = design.fit_peq(f, w_bass, fs, 12, 30.0, 18000.0, 6.0, 12.0)
    assert len(fb) == 2
    assert fb[0]["gain"] < -7.5 and fb[1]["gain"] > 3.5
    assert _wrms(f, w_bass, fb, fs, 30.0, 18000.0) < 0.05

    # Midrange peak/dip (Q=3)
    w_mid = np.clip(_peq_curve(f, fs, 1800.0, 3.0, -4.5) + _peq_curve(f, fs, 2350.0, 3.0, 4.0), -12.0, 6.0)
    fm = design.fit_peq(f, w_mid, fs, 12, 30.0, 18000.0, 6.0, 12.0)
    assert len(fm) == 2
    assert fm[0]["gain"] < -3.5 and fm[1]["gain"] > 3.0
    assert _wrms(f, w_mid, fm, fs, 30.0, 18000.0) < 0.05


def test_synthetic_m_shaped_dip_inside_broad_boost_preserved():
    """A genuine narrow dip flanked by broad boosts on both sides must not be rejected."""
    f, fs = design.GRID, 48000
    wanted = np.clip(_peq_curve(f, fs, 2600.0, 0.9, 3.2) + _peq_curve(f, fs, 2550.0, 3.0, -5.2), -12.0, 6.0)
    flts = design.fit_peq(f, wanted, fs, 12, 30.0, 18000.0, 6.0, 12.0)
    assert 2 <= len(flts) <= 4
    assert _wrms(f, wanted, flts, fs, 30.0, 18000.0) < 0.15


def test_synthetic_all_negative_valley_does_not_add_fake_boost():
    """Two cuts separated by a shallow negative valley must not spawn a valley-lifting boost."""
    f, fs = design.GRID, 48000
    wanted = np.clip(_peq_curve(f, fs, 248.0, 7.5, -5.5) + _peq_curve(f, fs, 320.0, 7.0, -4.0), -12.0, 6.0)
    flts = design.fit_peq(f, wanted, fs, 12, 30.0, 18000.0, 6.0, 12.0)
    assert len(flts) == 2
    assert all(x["gain"] < 0 for x in flts)
    assert peq.diagnose(flts, fs, f)["max_cancellation_db"] < 0.1


def test_synthetic_noisy_treble_stays_compact_and_unclustered():
    f, fs = design.GRID, 48000
    rng = np.random.default_rng(42)
    hf_mask = np.clip(np.log2(f / 1500.0), 0.0, 1.0)
    noise = np.convolve(rng.normal(0.0, 1.4, size=len(f)), [0.25, 0.5, 0.25], mode="same")
    wanted = np.clip(_peq_curve(f, fs, 6000.0, 0.9, -2.5) + hf_mask * noise, -12.0, 6.0)
    flts = design.fit_peq(f, wanted, fs, 20, 30.0, 18000.0, 6.0, 12.0)
    diag = peq.diagnose(flts, fs, f)
    assert len(flts) <= 4  # recovers broad cut without chasing random HF spikes
    assert diag["max_cancellation_db"] < 5.0
    assert not any(p["kind"] == "near_duplicate" for p in diag["pairs"])


def test_synthetic_bass_only_correction():
    f, fs = design.GRID, 48000
    w_bass = (
        _peq_curve(f, fs, 52.0, 5.0, -8.0)
        + _peq_curve(f, fs, 76.0, 3.5, 4.0)
        + _peq_curve(f, fs, 118.0, 7.0, -7.0)
        + _peq_curve(f, fs, 175.0, 6.0, -5.0)
    )
    edge = np.clip(np.log2(260.0 / f) * 2.0, 0.0, 1.0)
    wanted = np.clip(w_bass * edge, -12.0, 6.0)
    flts = design.fit_peq(f, wanted, fs, 12, 30.0, 250.0, 6.0, 12.0)
    assert len(flts) == 4
    assert all(30.0 <= x["freq"] <= 250.0 for x in flts)
    assert _wrms(f, wanted, flts, fs, 30.0, 250.0) < 0.1
    assert not any(p["kind"] == "near_duplicate" for p in peq.diagnose(flts, fs, f)["pairs"])


def test_synthetic_cece_like_3khz_feature_avoids_cluster():
    """Sharp positive feature around 3.25 kHz flanked by cuts must not spawn stacked boost/cut clusters."""
    f, fs = design.GRID, 48000
    wanted = np.clip(
        _peq_curve(f, fs, 83.0, 3.5, -8.0)
        + _peq_curve(f, fs, 2080.0, 4.5, 2.2)
        + _peq_curve(f, fs, 2550.0, 3.5, -3.7)
        + _peq_curve(f, fs, 3260.0, 6.5, 3.8),
        -12.0, 6.0,
    )
    flts = design.fit_peq(f, wanted, fs, 20, 30.0, 18000.0, 6.0, 12.0)
    diag = peq.diagnose(flts, fs, f)
    assert len(flts) <= 8
    assert diag["max_cancellation_db"] < 8.0
    assert diag["max_intermediate_db"] < 5.0
    assert not any(p["kind"] == "near_duplicate" for p in diag["pairs"])


def test_sample_rate_and_edge_case_safety():
    f = design.GRID
    wanted = np.clip(
        _peq_curve(f, 48000, 60.0, 5.0, -7.0)
        + _peq_curve(f, 48000, 3000.0, 3.0, 4.0)
        + _peq_curve(f, 48000, 14000.0, 2.0, -3.0),
        -12.0, 6.0,
    )
    for fs in (32000, 44100, 48000, 88200, 96000, 176400, 192000):
        flts = design.fit_peq(f, wanted, fs, 12, 25.0, 20000.0, 6.0, 12.0)
        assert len(flts) >= 2
        imp = np.zeros(2048)
        imp[32] = 1.0
        out = dsp.apply(flts, fs, imp)
        assert np.all(np.isfinite(out))
        for x in flts:
            assert 0.0 < x["freq"] < 0.5 * fs
            assert x["q"] <= peq.q_limit(x["freq"]) + 0.01
            assert all(np.isfinite(dsp.coeffs(x, fs)))
            assert dsp.pole_radius(x, fs) < 0.999999

    # Cuts-only, boosts-only, zero budget, zero gain bounds, empty range
    cuts_only = design.fit_peq(f, wanted, 48000, 12, 25.0, 18000.0, 0.0, 12.0)
    assert all(x["gain"] < 0 for x in cuts_only)
    boosts_only = design.fit_peq(f, wanted, 48000, 12, 25.0, 18000.0, 6.0, 0.0)
    assert all(x["gain"] > 0 for x in boosts_only)
    assert design.fit_peq(f, wanted, 48000, 0, 25.0, 18000.0, 6.0, 12.0) == []
    assert design.fit_peq(f, wanted, 48000, 12, 25.0, 18000.0, 0.0, 0.0) == []
    assert design.fit_peq(f, wanted, 48000, 12, 5000.0, 100.0, 6.0, 12.0) == []


def test_headroom_uses_combined_transfer_function_not_positive_gain_sum():
    """Two non-overlapping +4 dB boosts require ~4.5 dB headroom, not +8 dB."""
    fs = 48000
    speakers = [
        {
            "name": "Left", "gain": -4.0,
            "eq": [
                {"type": "Peaking", "freq": 60.0, "q": 3.0, "gain": 4.0},
                {"type": "Peaking", "freq": 4000.0, "q": 3.0, "gain": 4.0},
            ],
            "ways": [{"filters": [], "gain": 0.0, "delay": 0, "invert": False}],
        },
    ]
    diag = peq.diagnose(speakers[0]["eq"], fs, design.GRID, preamp_db=speakers[0]["gain"])
    assert diag["positive_gain_sum_db"] == pytest.approx(8.0)
    assert diag["final_peak_db"] == pytest.approx(4.0, abs=0.1)
    hr = design._enforce_rounded_headroom(speakers, None, fs, 4.0, min_margin_db=0.5)
    assert 4.4 <= hr <= 4.7
    f_chk = np.fft.rfftfreq(design.NFFT, 1.0 / fs)
    f_chk = f_chk[f_chk >= 5.0]
    h = dsp.response(speakers[0]["eq"], fs, f_chk) * (10.0 ** (speakers[0]["gain"] / 20.0))
    assert float(dsp.db(np.max(np.abs(h)))) <= -0.5 + 1e-6


@pytest.mark.parametrize("target_mode", ["saved", "bounded", "flat"])
def test_archived_cece329d_regression_readonly(target_mode):
    """Read-only regression test against archived cece329dfeb51774.npz when available."""
    appdata = os.environ.get("APPDATA")
    if not appdata:
        pytest.skip("APPDATA not set")
    root = Path(appdata) / "roomfix"
    meas_path = root / "corrections" / "measurements" / "cece329dfeb51774.npz"
    settings_path = root / "settings.json"
    cal_path = root / "mic_cal.txt"
    if not (meas_path.exists() and settings_path.exists()):
        pytest.skip("archived cece329d fixture not present")

    cfg = copy.deepcopy(config.DEFAULT)
    saved = json.loads(settings_path.read_text(encoding="utf-8"))
    cfg.update({k: v for k, v in saved.items() if k in config.DEFAULT})
    for k in ("target", "sub", "tv_app", "adjust"):
        cfg[k] = {**config.DEFAULT[k], **(cfg.get(k) or {})}
    # Find newest correction metadata matching cece329dfeb51774 (read-only)
    corr_root = root / "corrections"
    meta_match = None
    for p in sorted(corr_root.glob("*/meta.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        if m.get("measurement") == "cece329dfeb51774" and m.get("settings"):
            meta_match = m
    if meta_match:
        corrections.restore_settings(cfg, meta_match["settings"])
    cfg["target"]["n_filters"] = 20
    if target_mode != "saved":
        cfg["target"].update(points=[], natural_hf=target_mode == "bounded")
        if target_mode == "flat":
            cfg["target"]["tilt"] = 0.0

    with np.load(meas_path) as data:
        meas = json.loads(str(data["meta"]))
        meas["irs"] = {k: list(data[k]) for k in data.files if k != "meta"}
    cal = dsp.load_calibration(cal_path.read_text(encoding="utf-8", errors="replace")) if cal_path.exists() else None

    res = design.design(cfg, meas, cal, None)
    f = np.asarray(res["freq"], float)
    if target_mode == "bounded":
        assert res["target_info"]["natural_hf_active"]
    custom = res["target_info"]["custom_hf_active"]
    if custom:
        # 0.4.8 replaced the archived +8.97 dB curve with the natural response.
        # The custom curve now takes precedence, even where boosts are limited.
        np.testing.assert_allclose(res["target"], design.target_curve(f, cfg["target"]))
    f_dense = np.fft.rfftfreq(design.NFFT, 1.0 / res["fs"])
    f_dense = f_dense[f_dense >= 5.0]
    for si, spk in enumerate(res["speakers"]):
        diag = peq.diagnose(spk["eq"], res["fs"], f, preamp_db=spk["gain"])
        diag_d = peq.diagnose(spk["eq"], res["fs"], f_dense, preamp_db=spk["gain"])
        assert len(spk["eq"]) <= 20
        assert not any(p["kind"] == "near_duplicate" for p in diag["pairs"])
        assert diag_d["max_cancellation_db"] < 8.0
        assert diag_d["max_intermediate_db"] < 4.5
        assert diag_d["max_intermediate_with_preamp_db"] <= -0.5
        # Predicted-vs-target RMS bands remain well-controlled
        c = res["curves"][si]
        err = np.asarray(c["predicted"], float) - np.asarray(res["target"], float)
        rng = (f >= c["range"][0]) & (f <= c["range"][1])
        for lo, hi, cap in ((40.0, 200.0, 2.2), (200.0, 1500.0, 1.0), (1500.0, 16000.0, 1.1)):
            sel = rng & (f >= lo) & (f <= hi)
            if custom and lo == 1500.0:
                # Require improvement against the actual target and check the same
                # 1.1 dB fit budget against what the HF boost ceiling permits.
                before = err - dsp.db(dsp.response(spk["eq"], res["fs"], f))
                assert np.mean(err[sel] ** 2) < np.mean(before[sel] ** 2)
                ceiling = design._hf_boost_ceiling(f, cfg["target"]["max_boost"])
                err = err - np.minimum(before + ceiling, 0.0)
            assert float(np.sqrt(np.mean(err[sel] ** 2))) < cap
