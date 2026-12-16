"""Regression tests for timing-robust crossover optimization, measurement quality/repeatability
diagnostics, continuous engine routing safety, Rust telemetry/control FFI, and server API contracts."""
import copy
import json
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import signal

from roomfix import (
    audio as audio_mod,
    config,
    continuous,
    corrections,
    crossover,
    design,
    diagnostics,
    dsp,
    engine,
    measure,
    monitor,
    server,
    sim,
)

FS = 48000


def _camilla_bin():
    for candidate in (os.environ.get("CAMILLADSP"), shutil.which("camilladsp")):
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_dual_sub_cfg(auto_crossover=False, uncertainty=None):
    cfg = copy.deepcopy(config.demo())
    cfg["capture_device"] = "CABLE Output"
    cfg["ways"] = [{"name": "Full range", "min_freq": 0}]
    cfg["crossover"] = {"freqs": [], "slope": "LR4"}
    cfg["speakers"] = [
        {"name": "Left", "input": 0, "channels": [0]},
        {"name": "Right", "input": 1, "channels": [1]},
    ]
    cfg["sub"] = {
        "enabled": True,
        "device": "Simulated Sub USB DAC",
        "channel": 0,
        "crossover": 120.0,
        "max_level_db": -12.0,
        "timing_uncertainty_ms": uncertainty,
        "auto_crossover": auto_crossover,
    }
    return cfg


def _synthetic_sub_measurement(sub_delay_ms=10.0, spk_low_gd_ms=0.0, sub_invert=False,
                               asymmetric_r_ms=0.0, n_pos=1):
    """Build deterministic synthetic speaker + subwoofer impulse responses."""
    n = int(0.5 * FS)
    base = int(0.05 * FS)
    irs_l, irs_r, irs_sub = [], [], []
    # 2nd-order HP at 80 Hz for small speakers, LP at 200 Hz for subwoofer
    hp_spk = signal.butter(2, 80.0, "highpass", fs=FS, output="sos")
    lp_sub = signal.butter(2, 200.0, "lowpass", fs=FS, output="sos")
    # Optional allpass / low-frequency group delay on speakers (like TV DSP)
    sos_ap = signal.butter(4, 300.0, "lowpass", fs=FS, output="sos")
    sos_hi = signal.butter(4, 300.0, "highpass", fs=FS, output="sos")

    for p in range(n_pos):
        jitter = int(round((p - (n_pos - 1) / 2.0) * 0.15 * FS / 1000.0))
        imp_l = np.zeros(n, dtype=float)
        imp_l[base + jitter] = 1.0
        sp_l = signal.sosfilt(hp_spk, imp_l)
        if spk_low_gd_ms > 0:
            gd = int(round(spk_low_gd_ms * FS / 1000.0))
            lo = signal.sosfilt(sos_ap, sp_l)
            hi = signal.sosfilt(sos_hi, sp_l)
            sp_l = hi + np.concatenate([np.zeros(gd), lo[:-gd]])

        imp_r = np.zeros(n, dtype=float)
        r_shift = int(round(asymmetric_r_ms * FS / 1000.0))
        imp_r[base + jitter + r_shift] = 1.0
        sp_r = signal.sosfilt(hp_spk, imp_r)
        if spk_low_gd_ms > 0:
            gd = int(round(spk_low_gd_ms * FS / 1000.0))
            lo = signal.sosfilt(sos_ap, sp_r)
            hi = signal.sosfilt(sos_hi, sp_r)
            sp_r = hi + np.concatenate([np.zeros(gd), lo[:-gd]])

        imp_s = np.zeros(n, dtype=float)
        s_idx = base + jitter + int(round(sub_delay_ms * FS / 1000.0))
        imp_s[s_idx] = -1.0 if sub_invert else 1.0
        sb = signal.sosfilt(lp_sub, imp_s)

        irs_l.append(sp_l.astype(np.float32))
        irs_r.append(sp_r.astype(np.float32))
        irs_sub.append(sb.astype(np.float32))

    return {
        "fs": FS,
        "irs": {"s0w0": irs_l, "s1w0": irs_r, "sub": irs_sub},
        "levels": {"s0w0": -24.0, "s1w0": -24.0, "sub": -24.0},
        "warnings": [],
    }


# ---------------- Priority 1: Timing-robust crossover optimization ----------------

def test_timing_grid_and_uncertainty_defaults():
    offsets, weights, idx0 = crossover.timing_grid(1.0)
    assert np.allclose(offsets, [-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0])
    assert offsets[idx0] == 0.0
    assert np.isclose(np.sum(weights), 1.0)
    assert np.allclose(weights, weights[::-1])
    assert weights[idx0] > weights[idx0 + 1] > weights[-1]

    offsets0, weights0, idx0_0 = crossover.timing_grid(0.0)
    assert len(offsets0) == 1 and offsets0[0] == 0.0 and weights0[0] == 1.0 and idx0_0 == 0

    same_dac = _make_dual_sub_cfg(uncertainty=None)
    same_dac["sub"]["device"] = ""
    assert crossover.effective_uncertainty_ms(same_dac) == 0.0

    dual_dac = _make_dual_sub_cfg(uncertainty=None)
    assert crossover.effective_uncertainty_ms(dual_dac) == 1.0

    custom = _make_dual_sub_cfg(uncertainty=2.0)
    assert crossover.effective_uncertainty_ms(custom) == 2.0


def test_config_validates_timing_uncertainty():
    cfg = _make_dual_sub_cfg(uncertainty=1.5)
    assert config.validate(cfg, 8, 2) == []

    bad_neg = _make_dual_sub_cfg(uncertainty=-0.5)
    assert any("uncertainty" in e.lower() for e in config.validate(bad_neg, 8, 2))

    bad_big = _make_dual_sub_cfg(uncertainty=6.0)
    assert any("uncertainty" in e.lower() for e in config.validate(bad_big, 8, 2))


def test_corrections_round_trip_sub_options():
    cfg = _make_dual_sub_cfg(auto_crossover=True, uncertainty=1.75)
    kept = corrections.settings_of(cfg)
    assert kept["sub_timing_uncertainty_ms"] == 1.75
    assert kept["sub_auto_crossover"] is True

    other = _make_dual_sub_cfg(auto_crossover=False, uncertainty=None)
    corrections.restore_settings(other, kept)
    assert other["sub"]["timing_uncertainty_ms"] == 1.75
    assert other["sub"]["auto_crossover"] is True

    # Restoring legacy 0.3.2 settings without the new keys resets them cleanly
    legacy = copy.deepcopy(kept)
    legacy.pop("sub_timing_uncertainty_ms")
    legacy.pop("sub_auto_crossover")
    legacy["target"].pop("natural_hf", None)
    corrections.restore_settings(other, legacy)
    assert other["sub"]["timing_uncertainty_ms"] is None
    assert other["sub"]["auto_crossover"] is False
    assert "natural_hf" in other["target"]


def test_timing_robust_optimizer_handles_low_freq_group_delay_and_envelopes():
    """With a 15 ms low-frequency group delay on the main speakers (like LG TV internal DSP),
    the robust optimizer must find the true acoustic crossover timing and produce valid
    predicted timing uncertainty envelopes."""
    cfg = _make_dual_sub_cfg(uncertainty=1.0)
    # Speakers have 15 ms extra group delay below 300 Hz; sub arrives 5 ms later than HF peak
    # so acoustically around 120 Hz, speakers are 10 ms LATER than sub -> sub must be delayed ~10 ms
    meas = _synthetic_sub_measurement(sub_delay_ms=5.0, spk_low_gd_ms=15.0, sub_invert=True)
    d = design.design(cfg, meas)

    assert d["sub_analysis"] is not None
    sa = d["sub_analysis"]
    assert sa["uncertainty_ms"] == 1.0
    assert len(sa["per_speaker"]) == 2
    assert sa["per_speaker"][0]["name"] == "Left"
    assert sa["per_speaker"][1]["name"] == "Right"
    assert sa["adverse"]["min_sum_db"] > -3.5
    assert sa["adverse"]["rms_db"] <= sa["alternative_polarity"]["worst_rms_db"] + 0.5
    assert "Selected 120 Hz" in sa["summary"]

    # Envelopes must bracket nominal predicted and bass sum curves everywhere
    for c in d["curves"]:
        assert "predicted_min" in c and "predicted_max" in c
        assert np.all(c["predicted_min"] <= c["predicted"] + 1e-6)
        assert np.all(c["predicted_max"] >= c["predicted"] - 1e-6)
        assert "sum" in c["bass"] and "sum_min" in c["bass"] and "sum_max" in c["bass"]
        assert np.all(c["bass"]["sum_min"] <= c["bass"]["sum"] + 1e-6)
        assert np.all(c["bass"]["sum_max"] >= c["bass"]["sum"] - 1e-6)
        # Around crossover there must be non-zero timing sensitivity spread
        xo_band = (d["freq"] >= 80) & (d["freq"] <= 180)
        assert np.max(c["predicted_max"][xo_band] - c["predicted_min"][xo_band]) > 0.05


def test_manual_adjust_updates_envelope_and_bass_sum():
    cfg = _make_dual_sub_cfg(uncertainty=1.0)
    meas = _synthetic_sub_measurement(sub_delay_ms=0.0, spk_low_gd_ms=0.0)
    d0 = design.design(cfg, meas)

    cfg_flip = copy.deepcopy(cfg)
    cfg_flip["adjust"]["sub"] = {"invert": True, "delay_ms": 0.0, "gain": 0.0}
    d1 = design.design(cfg_flip, meas)

    xo_band = (d0["freq"] >= 90) & (d0["freq"] <= 160)
    # Flipping polarity at an aligned crossover must visibly depress bass.sum and predicted
    assert np.min(d1["curves"][0]["bass"]["sum"][xo_band]) < np.min(d0["curves"][0]["bass"]["sum"][xo_band]) - 5.0
    for c in d1["curves"]:
        assert np.all(c["bass"]["sum_min"] <= c["bass"]["sum"] + 1e-6)
        assert np.all(c["bass"]["sum_max"] >= c["bass"]["sum"] - 1e-6)
        assert np.all(c["predicted_min"] <= c["predicted"] + 1e-6)
        assert np.all(c["predicted_max"] >= c["predicted"] - 1e-6)


def test_auto_crossover_respects_active_driver_limits():
    cfg = copy.deepcopy(config.demo())
    cfg["capture_device"] = "CABLE Output"
    cfg["sub"] = {
        "enabled": True,
        "device": "Simulated Sub USB DAC",
        "channel": 0,
        "crossover": 100.0,
        "max_level_db": -12.0,
        "timing_uncertainty_ms": 1.0,
        "auto_crossover": True,
    }
    # Lower the active woofer/tweeter crossover to 240 Hz so max safe sub fc <= 120 Hz
    cfg["ways"][1]["min_freq"] = 200
    cfg["crossover"]["freqs"] = [240]
    audio = sim.SimAudio(cfg)
    meas = measure.Measurer(cfg, audio).measure()
    d = design.design(cfg, meas)

    sa = d["sub_analysis"]
    assert sa["auto_crossover"] is True
    assert d["sub"]["crossover"] == sa["crossover_hz"] == sa["recommended_crossover_hz"]
    assert all(c["crossover_hz"] <= 120.0 for c in sa["candidates"])
    assert d["sub"]["crossover"] <= 120.0


# ---------------- Priority 2: Measurement quality & repeatability diagnostics ----------------

def test_clipping_and_flat_top_detection():
    t = np.arange(FS) / FS
    clean = 0.5 * np.sin(2 * np.pi * 440 * t)
    assert not diagnostics.detect_clipping(clean)["clipped"]

    hard_clip = np.clip(1.4 * np.sin(2 * np.pi * 440 * t), -1.0, 1.0)
    res = diagnostics.detect_clipping(hard_clip)
    assert res["clipped"] and res["clipped_samples"] > 4

    # Flat-top digital saturation run at full scale (>= 0.98)
    rail = np.clip(1.4 * np.sin(2 * np.pi * 100 * t), -0.99, 0.99)
    res_rail = diagnostics.detect_clipping(rail)
    assert res_rail["clipped"] and res_rail["flat_top_run"] >= 3


def test_sweep_discontinuity_detects_silence_dropout_and_10ms_packet_skip():
    sweep = dsp.log_sweep(FS, 20.0, 20000.0, 3.0)
    pre = int(0.4 * FS)
    post = int(0.6 * FS)
    # Clean recorded sweep with light room decay and low noise floor
    rng = np.random.default_rng(42)
    ir = np.zeros(int(0.1 * FS))
    ir[int(0.01 * FS)] = 0.4
    ir[int(0.014 * FS)] = 0.12
    clean_body = signal.fftconvolve(sweep, ir)[:len(sweep)]
    rec_clean = np.concatenate([np.zeros(pre), clean_body, np.zeros(post)])
    rec_clean += rng.normal(0, 1e-4, len(rec_clean))

    d_clean = diagnostics.detect_sweep_discontinuity(rec_clean, sweep, pre, FS)
    assert not d_clean["discontinuity"], d_clean

    # Case A: 15 ms silence dropout mid-sweep (~1.2 s into sweep)
    rec_drop = rec_clean.copy()
    cut = pre + int(1.2 * FS)
    rec_drop[cut:cut + int(0.015 * FS)] = 0.0
    d_drop = diagnostics.detect_sweep_discontinuity(rec_drop, sweep, pre, FS)
    assert d_drop["discontinuity"] and d_drop["dropout"]

    # Case B: silent 10 ms (480-sample) WASAPI packet skip mid-sweep (~1.35 s, f ≈ 450 Hz)
    skip_at = pre + int(1.35 * FS)
    skip_len = int(0.010 * FS)  # 480 samples
    rec_skip = np.concatenate([rec_clean[:skip_at], rec_clean[skip_at + skip_len:], np.zeros(skip_len)])
    d_skip = diagnostics.detect_sweep_discontinuity(rec_skip, sweep, pre, FS)
    assert d_skip["discontinuity"] and d_skip["click_detected"]

    # Deconvolving the 10 ms packet-skipped sweep also produces pre-arrival low-frequency energy
    nfft = 1 << int(np.ceil(np.log2(len(rec_clean) + FS)))
    ir_clean = np.fft.irfft(dsp.deconvolve(rec_clean[pre:pre + len(sweep) + int(0.4 * FS)], sweep, nfft), nfft)
    ir_skip = np.fft.irfft(dsp.deconvolve(rec_skip[pre:pre + len(sweep) + int(0.4 * FS)], sweep, nfft), nfft)
    a_c = diagnostics._earliest_onset(ir_clean[:int(0.2 * FS)], FS)
    a_s = diagnostics._earliest_onset(ir_skip[:int(0.2 * FS)], FS)
    win_c = np.roll(ir_clean, int(0.05 * FS) - a_c)[:int(0.3 * FS)]
    win_s = np.roll(ir_skip, int(0.05 * FS) - a_s)[:int(0.3 * FS)]
    q_clean = diagnostics.analyze_ir_quality(win_c, FS)
    q_skip = diagnostics.analyze_ir_quality(win_s, FS)
    assert q_clean["ok"], q_clean
    assert q_skip["pre_bp_db"] > q_clean["pre_bp_db"] + 15.0


def test_band_timing_classifications():
    n = int(0.25 * FS)
    rng = np.random.default_rng(7)
    base_ir = np.zeros(n)
    # Broadband impulse with rich low, mid, and high frequency content
    base_ir[int(0.05 * FS)] = 1.0
    base_ir[int(0.052 * FS)] = 0.35
    base_ir[int(0.056 * FS)] = -0.2
    # Add light broadband minimum-phase tail
    base_ir += signal.lfilter([0.05], [1.0, -0.85], rng.normal(0, 0.01, n))

    # 1. Consistent
    r_same = diagnostics.compare_band_timing(base_ir, base_ir, FS)
    assert r_same["classification"] == "consistent" and r_same["warning"] is None

    # 2. Uniform shift (+4 ms everywhere)
    shift4 = int(round(0.004 * FS))
    ir_uni = np.concatenate([np.zeros(shift4), base_ir[:-shift4]])
    r_uni = diagnostics.compare_band_timing(ir_uni, base_ir, FS)
    assert r_uni["classification"] == "uniform_shift"
    assert abs(r_uni["uniform_shift_ms"] - 4.0) < 0.3

    # 3. Subwoofer-only shift (+4 ms below 150 Hz, 0 ms above 200 Hz)
    sos_lo = signal.butter(4, 150.0, "lowpass", fs=FS, output="sos")
    sos_hi = signal.butter(4, 150.0, "highpass", fs=FS, output="sos")
    lo = signal.sosfiltfilt(sos_lo, base_ir)
    hi = signal.sosfiltfilt(sos_hi, base_ir)
    ir_sub = hi + np.concatenate([np.zeros(shift4), lo[:-shift4]])
    r_sub = diagnostics.compare_band_timing(ir_sub, base_ir, FS)
    assert r_sub["classification"] == "sub_timing_shift"
    assert abs(r_sub["low_vs_high_ms"] - 4.0) < 0.6

    # 4. Stream discontinuity (-10 ms across 30-450 Hz, 0 ms above 500 Hz)
    sos_lo2 = signal.butter(4, 480.0, "lowpass", fs=FS, output="sos")
    sos_hi2 = signal.butter(4, 480.0, "highpass", fs=FS, output="sos")
    lo2 = signal.sosfiltfilt(sos_lo2, base_ir)
    hi2 = signal.sosfiltfilt(sos_hi2, base_ir)
    skip10 = int(round(0.010 * FS))
    ir_disc = hi2 + np.concatenate([lo2[skip10:], np.zeros(skip10)])
    r_disc = diagnostics.compare_band_timing(ir_disc, base_ir, FS)
    assert r_disc["classification"] == "stream_discontinuity"
    assert abs(r_disc["low_vs_high_ms"] - (-10.0)) < 0.8
    assert abs(r_disc["mid_vs_high_ms"] - (-10.0)) < 0.8
    assert "10 ms" in (r_disc["warning"] or "")


def test_verification_failure_preserves_previous_result(tmp_path, monkeypatch):
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    app = server.App(demo=True)
    audio = sim.SimAudio(app.cfg)
    m = measure.Measurer(app.cfg, audio)
    meas = m.measure()
    meas["layout"] = app.layout()
    app.meas = meas
    app._save_measurement()
    app.redesign()
    good_irs = m.verify(app.design, meas["levels"])
    app.redesign(verify_irs=good_irs, sweeps=m.verification_sweeps)
    saved_time = app.design["verified_at"]
    saved_curve = app.design["curves"][0]["verified"].copy()

    # Now make verification record clipped audio -> verify() must fail and keep previous result
    class ClippedAudio(sim.SimAudio):
        def playrec(self, out, tail=0.3, device=None):
            return np.clip(super().playrec(out, tail, device) * 500.0, -1.0, 1.0)

    bad_m = measure.Measurer(app.cfg, ClippedAudio(app.cfg))
    with pytest.raises(RuntimeError, match="clipped"):
        bad_m.verify(app.design, meas["levels"], previous_irs=good_irs)

    assert app.design["verified_at"] == saved_time
    assert np.allclose(app.design["curves"][0]["verified"], saved_curve)


def test_multi_position_audit_excludes_corrupted_position():
    cfg = _make_dual_sub_cfg(uncertainty=1.0)
    meas = _synthetic_sub_measurement(n_pos=3)
    clean_d = design.design(cfg, meas)
    assert clean_d["quality"]["status"] == "good"
    assert clean_d["quality"]["excluded_positions"] == []

    # Corrupt position 2 (index 1) with heavy noise so SNR collapses
    bad_meas = copy.deepcopy(meas)
    rng = np.random.default_rng(99)
    bad_meas["irs"]["s0w0"][1] = rng.normal(0, 0.5, len(meas["irs"]["s0w0"][1])).astype(np.float32)
    degraded_d = design.design(cfg, bad_meas)
    assert degraded_d["quality"]["status"] == "degraded"
    assert degraded_d["quality"]["excluded_positions"] == [2]
    # Because pos 2 was excluded, the resulting curves stay close to the clean measurement
    diff = np.abs(degraded_d["curves"][0]["measured"] - clean_d["curves"][0]["measured"])
    assert np.percentile(diff, 95) < 0.5

    # If ALL positions are corrupted, never exclude all of them
    all_bad = copy.deepcopy(meas)
    for pi in range(3):
        all_bad["irs"]["s0w0"][pi] = rng.normal(0, 0.5, len(meas["irs"]["s0w0"][pi])).astype(np.float32)
    fallback_d = design.design(cfg, all_bad)
    assert fallback_d["quality"]["excluded_positions"] == []


# ---------------- Priority 3: Continuous engine routing safety ----------------

def test_continuous_routing_safety_guards_and_rollback():
    running_yml = {
        "devices": {
            "samplerate": FS, "chunksize": 1024, "target_level": 1024,
            "capture": {"type": "Stdin", "channels": 2, "format": "S32LE"},
            "playback": {"type": "File", "channels": 4, "filename": os.devnull, "format": "S32LE"},
        },
        "mixers": {}, "filters": {}, "pipeline": [],
    }
    prot = dsp.butterworth4("Highpass", 1800)
    tweeter_route = {
        "source_ch": 0, "dest_ch": 2, "gain_db": -12.0,
        "protect": prot, "name": "Left tweeter", "min_freq": 1800, "wi": 1,
    }

    # Protected tweeter route builds cleanly and preserves devices verbatim
    tw_yml = continuous.measurement_config(running_yml, [tweeter_route])
    assert continuous._devices_equal(running_yml["devices"], tw_yml["devices"])
    assert len(tw_yml["filters"]) == 2
    assert any(s.get("type") == "Filter" and s.get("channels") == [2] for s in tw_yml["pipeline"])

    # Unprotected tweeter (missing highpass or too-low cutoff) is refused
    with pytest.raises(RuntimeError, match="protection"):
        continuous.measurement_config(running_yml, [{**tweeter_route, "protect": []}])
    with pytest.raises(RuntimeError, match="protection"):
        continuous.measurement_config(running_yml, [{**tweeter_route, "protect": dsp.butterworth4("Highpass", 1000)}])

    # Positive digital gain is refused
    with pytest.raises(RuntimeError, match="positive"):
        continuous.measurement_config(running_yml, [{**tweeter_route, "gain_db": 3.0}])

    # ContinuousRoutingGuard restores original config & mute even when body raises
    state = {"volume": -28.0, "mute": False, "config": yaml.safe_dump(running_yml, sort_keys=False)}

    def fake_ask(port, req):
        if req == "GetState":
            return {"result": "Ok", "value": "Running"}
        if req == "GetConfig":
            return {"result": "Ok", "value": state["config"]}
        if req == "GetVolume":
            return {"result": "Ok", "value": state["volume"]}
        if req == "GetMute":
            return {"result": "Ok", "value": state["mute"]}
        if isinstance(req, dict) and "SetConfig" in req:
            state["config"] = req["SetConfig"]
            return {"result": "Ok"}
        if isinstance(req, dict) and "SetMute" in req:
            state["mute"] = req["SetMute"]
            return {"result": "Ok"}
        if isinstance(req, dict) and "SetVolume" in req:
            state["volume"] = req["SetVolume"]
            return {"result": "Ok"}
        return {"result": "Ok"}

    with pytest.raises(ValueError, match="simulated failure"):
        with continuous.ContinuousRoutingGuard(
            [{"device": "Main", "port": 12345}], request_fn=fake_ask, mute_settle_s=0.0
        ) as guard:
            guard.apply_routes({"Main": [tweeter_route]})
            assert yaml.safe_load(state["config"])["filters"]  # protected route active
            raise ValueError("simulated failure")

    assert yaml.safe_load(state["config"]) == running_yml
    assert state["mute"] is False
    assert state["volume"] == -28.0


def test_continuous_camilladsp_live_setconfig_preserves_resampler(tmp_path):
    camilla = _camilla_bin()
    if not camilla:
        pytest.skip("CAMILLADSP not available")

    port = _free_port()
    out_raw = tmp_path / "out.raw"
    log_path = tmp_path / "camilla.log"
    base_yml = {
        "devices": {
            "samplerate": FS, "chunksize": 1024, "capture_samplerate": FS,
            "enable_rate_adjust": True, "adjust_period": 1.0, "target_level": 1024,
            "resampler": {"type": "AsyncSinc", "profile": "Balanced"},
            "capture": {"type": "Stdin", "channels": 2, "format": "F32_LE"},
            "playback": {"type": "File", "channels": 4, "filename": str(out_raw), "format": "F32_LE"},
        },
        "mixers": {
            "pass": {
                "channels": {"in": 2, "out": 4},
                "mapping": [{"dest": c, "sources": [{"channel": c % 2, "gain": -20.0, "inverted": False}]}
                            for c in range(4)],
            }
        },
        "filters": {},
        "pipeline": [{"type": "Mixer", "name": "pass"}],
    }
    yml_path = tmp_path / "base.yml"
    yml_path.write_text(yaml.safe_dump(base_yml, sort_keys=False), encoding="utf-8")

    # Continuous silence stream on stdin so CamillaDSP stays active while we swap configs
    proc = subprocess.Popen(
        [camilla, "-p", str(port), "-l", "debug", "-o", str(log_path), str(yml_path)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    stop_feed = False
    chunk = bytes(480 * 2 * 4)

    def feed():
        while not stop_feed:
            try:
                proc.stdin.write(chunk)
                proc.stdin.flush()
                time.sleep(0.01)
            except OSError:
                break

    import threading
    t = threading.Thread(target=feed, daemon=True)
    t.start()
    try:
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            try:
                if engine._request(port, "GetState").get("value") == "Running":
                    break
            except Exception:
                pass
            time.sleep(0.05)
        engine._request(port, {"SetVolume": -28.0})
        pid_before = proc.pid

        tweeter_route = {
            "source_ch": 0, "dest_ch": 2, "gain_db": -12.0,
            "protect": dsp.butterworth4("Highpass", 1500),
            "name": "Left tweeter", "min_freq": 1500, "wi": 1,
        }
        with continuous.ContinuousRoutingGuard(
            [{"device": "Main", "port": port, "pid": pid_before}],
            request_fn=engine._request, mute_settle_s=0.05,
        ) as guard:
            guard.apply_routes({"Main": [tweeter_route]})
            time.sleep(0.2)
            assert proc.pid == pid_before and proc.poll() is None
            assert abs(engine._request(port, "GetVolume")["value"] - (-28.0)) < 0.05

        assert proc.pid == pid_before and proc.poll() is None
        assert abs(engine._request(port, "GetVolume")["value"] - (-28.0)) < 0.05
        assert engine._request(port, "GetMute")["value"] is False
    finally:
        stop_feed = True
        try:
            engine._request(port, "Stop")
        except Exception:
            pass
        try:
            proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)
        t.join(timeout=1)

    log_txt = log_path.read_text(encoding="utf-8", errors="replace")
    assert log_txt.count("Creating asynchronous resampler") == 1
    assert log_txt.count("starting playback loop") == 1
    assert log_txt.count("Rebuilding pipeline") >= 2


# ---------------- Priority 4: Rust history & persistent WebSocket control ----------------

def test_rust_timing_history_rolling_and_long_term():
    sample, backend = monitor.reader()
    step = getattr(sample, "history_step", None)
    if backend != "rust" or step is None:
        pytest.skip("native history_step_v1 unavailable")

    hist = monitor.TimingHistory(step=step)
    rng = np.random.default_rng(123)
    steady_diffs = []
    steady_gaps = []
    snap = None
    for sec in range(85):
        main_ppm = 20.0 + float(rng.normal(0, 5.0))
        sub_ppm = 17.0 + float(rng.normal(0, 5.0))
        gap_samples = int(round(rng.normal(0, 12)))
        row = {
            "outputs": [
                {"samples": 1024, "rate_ppm": main_ppm},
                {"samples": 1024 + gap_samples, "rate_ppm": sub_ppm},
            ],
            "buffer_difference_ms": gap_samples * 1000.0 / FS,
        }
        snap = hist.update(float(sec), row, uptime_s=float(sec))
        if sec >= 60:
            steady_diffs.append(sub_ppm - main_ppm)
            steady_gaps.append(gap_samples * 1000.0 / FS)

    assert snap is not None
    assert snap["seconds"] == 60
    assert "gap_p95_ms" in snap and "gap_rms_ms" in snap
    assert "long_term" in snap
    lt = snap["long_term"]
    assert lt["samples"] == len(steady_diffs)
    assert abs(lt["diff_ppm"] - float(np.mean(steady_diffs))) < 0.05
    assert abs(lt["diff_std_ppm"] - float(np.std(steady_diffs, ddof=1))) < 0.05
    assert abs(lt["gap_std_ms"] - float(np.std(steady_gaps, ddof=1))) < 0.02

    # Missing reading resets history cleanly
    assert hist.update(86.0, None, uptime_s=86.0) is None
    assert hist.update(87.0, {"outputs": [{"samples": 1024, "rate_ppm": 0.0},
                                          {"samples": 1024, "rate_ppm": 0.0}],
                              "buffer_difference_ms": 0.0}, uptime_s=87.0) is None  # only 1 sample


def test_rust_persistent_control_client_against_camilladsp(tmp_path):
    camilla = _camilla_bin()
    if not camilla:
        pytest.skip("CAMILLADSP not available")
    ctrl = monitor.native_control()
    if ctrl is None:
        pytest.skip("native DLL unavailable")

    port = _free_port()
    out_raw = tmp_path / "ctrl.raw"
    yml = {
        "devices": {
            "samplerate": FS, "chunksize": 1024, "target_level": 1024,
            "capture": {"type": "Stdin", "channels": 2, "format": "F32_LE"},
            "playback": {"type": "File", "channels": 2, "filename": str(out_raw), "format": "F32_LE"},
        },
        "mixers": {}, "filters": {}, "pipeline": [],
    }
    yml_path = tmp_path / "ctrl.yml"
    yml_path.write_text(yaml.safe_dump(yml, sort_keys=False), encoding="utf-8")
    proc = subprocess.Popen(
        [camilla, "-p", str(port), str(yml_path)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    stop_feed = False
    chunk = bytes(1024 * 2 * 4)

    def feed():
        while not stop_feed:
            try:
                proc.stdin.write(chunk)
                proc.stdin.flush()
                time.sleep(0.015)
            except OSError:
                break

    import threading
    t = threading.Thread(target=feed, daemon=True)
    t.start()
    try:
        deadline = time.monotonic() + 8.0
        polled = None
        while time.monotonic() < deadline:
            p = ctrl.engine_poll_v1(0, port, 0)
            if p.state != 0:
                polled = p
                break
            time.sleep(0.05)
        assert polled is not None
        assert monitor.ENGINE_STATES.get(polled.state) in ("Running", "Paused", "Starting", "Stalled")

        # Push volume + mute over persistent Rust WebSocket connection
        assert ctrl.engine_set_volume_mute_v1(0, port, -22.5, 1) == 1
        p2 = ctrl.engine_poll_v1(0, port, 0)
        assert p2.state != 0
        assert abs(engine._request(port, "GetVolume")["value"] - (-22.5)) < 0.05
        assert engine._request(port, "GetMute")["value"] is True

        # Exit command (cmd_id=2) stops CamillaDSP cleanly and closes cached slot
        assert ctrl.engine_command_v1(0, port, 2) == 1
        proc.wait(timeout=4)
    finally:
        stop_feed = True
        ctrl.engine_poll_v1(0, 0, 0)
        try:
            proc.stdin.close()
        except Exception:
            pass
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2)
        t.join(timeout=1)


# ---------------- Priority 5: Server API & UX contracts ----------------

def test_server_api_exposes_sub_analysis_quality_and_repeatability(tmp_path, monkeypatch):
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    app = server.App(demo=True)
    app.cfg["capture_device"] = "CABLE Output"
    app.cfg["sub"].update(enabled=True, device="Simulated Sub USB DAC", channel=0, crossover=100.0)
    app.cfg["ways"] = [{"name": "Full range", "min_freq": 0}]
    app.cfg["crossover"] = {"freqs": [], "slope": "LR4"}
    app.cfg["speakers"] = [
        {"name": "Left", "input": 0, "channels": [0]},
        {"name": "Right", "input": 1, "channels": [1]},
    ]

    meas = _synthetic_sub_measurement(sub_delay_ms=4.0, spk_low_gd_ms=10.0)
    meas["layout"] = app.layout()
    app.meas = meas
    app._save_measurement()
    app.redesign()

    d_json = design.to_json(app.design)
    assert d_json["sub_analysis"]["crossover_hz"] == 100.0
    assert len(d_json["sub_analysis"]["candidates"]) >= 5
    assert d_json["quality"]["status"] == "good"
    assert "predicted_min" in d_json["curves"][0]
    assert "sum_min" in d_json["curves"][0]["bass"]

    # Record two verifications and check comparison repeatability payload
    ir_a = [meas["irs"]["s0w0"][0], meas["irs"]["s1w0"][0]]
    app.redesign(verify_irs=ir_a, sweeps=[])
    time.sleep(0.01)
    # Second verification identical -> earlier_checks has 1 entry, repeatability is consistent
    app.redesign(verify_irs=ir_a, sweeps=[])
    assert len(app.design["earlier_checks"]) == 1
    comp = app.comparison(app.design["earlier_checks"][0])
    assert len(comp["repeatability"]) == 2
    assert all(r["classification"] == "consistent" for r in comp["repeatability"])


# ---------------- Native Rust WASAPI I/O layer ----------------

def test_rust_wasapi_passive_enumeration_matches_schema():
    if os.name != "nt" or monitor.native_wasapi() is None:
        pytest.skip("native Rust WASAPI unavailable")
    devs = monitor.wasapi_devices()
    assert devs is not None
    assert "inputs" in devs and "outputs" in devs
    for kind in ("inputs", "outputs"):
        for d in devs[kind]:
            assert isinstance(d["name"], str) and d["name"]
            assert isinstance(d["id"], str)
            assert isinstance(d["channels"], int) and d["channels"] > 0
            assert isinstance(d["samplerate"], int) and d["samplerate"] > 0
            assert isinstance(d["default"], bool)
    # audio.list_devices() uses Rust WASAPI cleanly and returns the same names/channels
    listed = audio_mod.list_devices(fresh=True)
    assert [(d["name"], d["channels"]) for d in listed["outputs"]] == [
        (d["name"], d["channels"]) for d in devs["outputs"]
    ]


def test_audio_playrec_rust_handles_ok_glitch_cancel_and_live_abort():
    import ctypes
    import threading

    a = audio_mod.Audio.__new__(audio_mod.Audio)
    a.fs = FS
    a.in_ch = 0
    a.inp = {"name": "Fake Mic", "id": "{in}", "channels": 2, "index": 0}
    a.out = {"name": "Fake DAC", "id": "{out}", "channels": 2, "index": 0}
    a.outputs = [
        {"name": "Fake DAC", "id": "{out}", "channels": 2, "default": False},
        {"name": "CABLE Input", "id": "{cab}", "channels": 2, "default": True},
    ]
    a.cfg = {"capture_device": "Some Virtual Cable", "capture_loopback": False,
             "output_device": "Fake DAC", "sub": {"enabled": False}}
    a.cancel = threading.Event()
    a.live_pair = None
    a.last_io_stats = None

    # Default output resolution uses Rust WASAPI default flag without PortAudio
    assert a.system_output() == "CABLE Input"

    def make_lib(status=0, in_disc=0, in_skips=0, dropped=0, underflows=0, block_until_cancel=False):
        class FakeLib:
            def wasapi_playrec_v1(self, out_id, out_len, in_id, in_len, fs, out_ch, in_ch,
                                  play_ptr, play_frames, rec_ptr, rec_frames, cancel_ptr, timeout_ms):
                if block_until_cancel:
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline and cancel_ptr._obj.value == 0:
                        time.sleep(0.01)
                    return monitor.WasapiPlayRecResult(status=1)
                for i in range(rec_frames):
                    rec_ptr[i] = 0.25 if i < 4 else 0.0
                return monitor.WasapiPlayRecResult(
                    status=status, hresult=0, frames_recorded=rec_frames, frames_played=play_frames,
                    in_discontinuities=in_disc, in_pos_skips=in_skips, in_dropped_frames=dropped,
                    in_silent_packets=0, out_underflows=underflows,
                    in_raw_mode=1, out_raw_mode=1, mmcss_ok=3, in_buf_frames=2400, out_buf_frames=2400,
                )
        return FakeLib()

    sig = np.zeros((100, 2), dtype=np.float32)

    # 1. Clean completion
    rec = a._playrec_rust(make_lib(status=0), sig, 0.01, a.out)
    assert len(rec) == 100 + int(0.01 * FS)
    assert np.allclose(rec[:4], 0.25)
    assert a.last_io_stats["io_backend"] == "rust-wasapi"
    assert a.last_io_stats["mmcss_pro_audio"] is True
    assert a.last_io_stats["in_raw_mode"] is True and a.last_io_stats["out_raw_mode"] is True

    # 2. Hardware WASAPI 10 ms packet discontinuity -> raises descriptive RuntimeError
    with pytest.raises(RuntimeError, match="480 frames"):
        a._playrec_rust(make_lib(status=2, in_disc=1, in_skips=1, dropped=480), sig, 0.01, a.out)

    # 3. Playback underflow -> raises RuntimeError
    with pytest.raises(RuntimeError, match="underflow"):
        a._playrec_rust(make_lib(status=2, underflows=2), sig, 0.01, a.out)

    # 4. Atomic cancellation -> flips cancel_word and raises measure.Cancelled
    a.cancel = threading.Event()
    threading.Timer(0.08, a.cancel.set).start()
    with pytest.raises(measure.Cancelled):
        a._playrec_rust(make_lib(block_until_cancel=True), sig, 0.01, a.out)

    # 5. Live verification heartbeat abort (e.g. user lowered volume) -> cancels immediately
    a.cancel = threading.Event()
    class AbortingPair:
        def check(self):
            raise RuntimeError("Playback volume changed during live check.")
    a.live_pair = AbortingPair()
    with pytest.raises(RuntimeError, match="volume changed"):
        a._playrec_rust(make_lib(block_until_cancel=True), sig, 0.01, a.out)


def _eval_camilla_yaml(conf, stereo_in, volume_db, fs):
    """Pure-Python execution of a CamillaDSP config (`mixers` + `filters` + `pipeline` + master volume)."""
    data = np.asarray(stereo_in, dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    n = len(data)
    flts = conf.get("filters") or {}
    mixers = conf.get("mixers") or {}
    for step in conf.get("pipeline") or []:
        if step["type"] == "Mixer":
            m = mixers[step["name"]]
            out = np.zeros((n, int(m["channels"]["out"])), dtype=float)
            for mp in m["mapping"]:
                dst = int(mp["dest"])
                for src in mp["sources"]:
                    g = 10.0 ** (float(src.get("gain", 0.0)) / 20.0)
                    if src.get("inverted"):
                        g = -g
                    out[:, dst] += data[:, int(src["channel"])] * g
            data = out
        elif step["type"] == "Filter":
            for ch in step["channels"]:
                x = data[:, int(ch)].copy()
                for name in step["names"]:
                    f = flts[name]
                    ft, p = f["type"], f["parameters"]
                    if ft == "Biquad":
                        x = dsp.apply([p], fs, x)
                    elif ft == "Delay":
                        d = float(p["delay"])
                        samp = int(round(d * fs / 1000.0)) if p.get("unit", "ms") == "ms" else int(round(d))
                        if samp > 0:
                            x = np.concatenate([np.zeros(min(samp, n)), x[:max(0, n - samp)]])
                    elif ft == "Gain":
                        g = 10.0 ** (float(p.get("gain", 0.0)) / 20.0)
                        if p.get("inverted"):
                            g = -g
                        x = x * g
                data[:, int(ch)] = x
    return data * (10.0 ** (volume_db / 20.0))


def test_continuous_calibration_end_to_end_dual_dac_active_2way_and_sub(monkeypatch):
    """Full restart-free calibration & unapplied verification on a simulated dual-DAC 2-way
    active system (woofer + protected tweeter min_freq=2000 Hz + USB DAC subwoofer with 86 ms
    HDMI TV latency and +24 sample buffer delta): zero _sync(), zero engine restarts, strict
    tweeter HPF enforcement, accurate delay recovery, silent prompts, and clean restoration."""
    from roomfix import supervisor as sup_mod

    cfg = copy.deepcopy(config.demo())
    cfg["capture_device"] = "CABLE Output"
    cfg["output_device"] = "HDMI TV"
    cfg["positions"] = 2
    cfg["ways"] = [
        {"name": "Woofer", "min_freq": 0},
        {"name": "Tweeter", "min_freq": 2000},
    ]
    cfg["crossover"] = {"freqs": [2400.0], "slope": "LR4"}
    cfg["speakers"] = [
        {"name": "Left", "input": 0, "channels": [0, 1]},
        {"name": "Right", "input": 1, "channels": [2, 3]},
    ]
    cfg["sub"] = {
        "enabled": True,
        "device": "USB Sub DAC",
        "channel": 0,
        "crossover": 100.0,
        "max_level_db": -12.0,
    }

    main_base = {
        "title": "roomfix",
        "devices": {
            "samplerate": FS, "chunksize": 1024, "target_level": 1024,
            "enable_rate_adjust": True, "adjust_period": 10,
            "capture": {"type": "Wasapi", "channels": 2, "device": "CABLE Output"},
            "playback": {"type": "Wasapi", "channels": 4, "device": "HDMI TV", "exclusive": True},
        },
        "mixers": {"in": {"channels": {"in": 2, "out": 4}, "mapping": []}},
        "filters": {},
        "pipeline": [{"type": "Mixer", "name": "in"}],
    }
    sub_base = {
        "title": "roomfix",
        "devices": {
            "samplerate": FS, "chunksize": 1024, "target_level": 1024,
            "enable_rate_adjust": True, "adjust_period": 10,
            "capture": {"type": "Wasapi", "channels": 2, "device": "CABLE Output"},
            "playback": {"type": "Wasapi", "channels": 2, "device": "USB Sub DAC", "exclusive": True},
        },
        "mixers": {"in": {"channels": {"in": 2, "out": 2}, "mapping": []}},
        "filters": {},
        "pipeline": [{"type": "Mixer", "name": "in"}],
    }

    # Verify verify_config safety: unprotected tweeter on main is rejected; sub engine is allowed
    bad_main = copy.deepcopy(main_base)
    with pytest.raises(RuntimeError, match="protection high-pass"):
        continuous.verify_config(main_base, bad_main, cfg, is_main=True)
    ok_sub = continuous.verify_config(sub_base, sub_base, cfg, is_main=False)
    assert ok_sub["devices"] == sub_base["devices"]

    # Fake running CamillaDSP pair (master volume -22 dB, unmuted)
    orig_main_yaml = yaml.safe_dump(main_base, sort_keys=False)
    orig_sub_yaml = yaml.safe_dump(sub_base, sort_keys=False)
    engines_state = {
        11001: {"device": "HDMI TV", "yaml": orig_main_yaml, "conf": copy.deepcopy(main_base),
                "volume": -22.0, "mute": False, "state": "Running"},
        11002: {"device": "USB Sub DAC", "yaml": orig_sub_yaml, "conf": copy.deepcopy(sub_base),
                "volume": -22.0, "mute": False, "state": "Running"},
    }
    setconfig_history = []

    def fake_ask(port, cmd):
        st = engines_state[port]
        if cmd == "GetConfig":
            return {"result": "Ok", "value": st["yaml"]}
        if cmd == "GetVolume":
            return {"result": "Ok", "value": st["volume"]}
        if cmd == "GetMute":
            return {"result": "Ok", "value": st["mute"]}
        if cmd == "GetState":
            return {"result": "Ok", "value": st["state"]}
        if isinstance(cmd, dict) and "SetMute" in cmd:
            st["mute"] = bool(cmd["SetMute"])
            return {"result": "Ok"}
        if isinstance(cmd, dict) and "SetVolume" in cmd:
            st["volume"] = float(cmd["SetVolume"])
            return {"result": "Ok"}
        if isinstance(cmd, dict) and "SetConfig" in cmd:
            parsed = yaml.safe_load(cmd["SetConfig"])
            # devices section must NEVER change
            orig = main_base if port == 11001 else sub_base
            assert parsed["devices"] == orig["devices"]
            st["yaml"] = cmd["SetConfig"]
            st["conf"] = parsed
            setconfig_history.append((port, copy.deepcopy(parsed)))
            return {"result": "Ok"}
        return {"result": "Ok"}

    outputs_meta = [
        {"device": "HDMI TV", "port": 11001, "pid": 4101},
        {"device": "USB Sub DAC", "port": 11002, "pid": 4102},
    ]
    sup_calls = []

    def fake_sup(path, body=None, **kw):
        sup_calls.append((path, body))
        if path == "/api/verification" and body["action"] == "unmute_routes":
            for port in engines_state:
                fake_ask(port, {"SetMute": False})
            return {"ok": True}
        if path == "/api/verification":
            return {
                "token": "cal-tok-1",
                "volume": -22.0,
                "outputs": outputs_meta,
                "baseline": None,
                "recent": [],
            }
        return {"ok": True}

    monkeypatch.setattr(sup_mod, "request", fake_sup)

    # Realistic acoustic room: HDMI TV latency = 120 ms (5760), USB Sub = 34 ms (1632) + 24 buf delta
    # True steady-state latency difference (when buffers match) = 1632 - 5760 = -4128 samples (-86.0 ms)
    L_MAIN = 5760
    L_SUB = 1632
    BUF_DELTA = 24  # sub engine holds +24 extra samples during this sweep

    wf_sos = signal.butter(2, [45.0, 4500.0], btype="bandpass", fs=FS, output="sos")
    tw_sos = signal.butter(2, [1500.0, 18000.0], btype="bandpass", fs=FS, output="sos")
    sub_sos = signal.butter(2, [25.0, 180.0], btype="bandpass", fs=FS, output="sos")
    rng = np.random.default_rng(7)

    class FakeCableAudio:
        live_pair = None
        last_io_stats = {"io_backend": "rust-wasapi", "mmcss_pro_audio": True}

        def system_output(self):
            return "CABLE Input"

        def device_channels(self):
            return {"HDMI TV": 4, "USB Sub DAC": 2, "CABLE Output": 2}

        def playrec(self, sig, extra=0.3, device=None):
            assert device == "CABLE Input"
            n_total = len(sig) + int(round(extra * FS))
            padded = np.zeros((n_total, sig.shape[1]), dtype=float)
            padded[:len(sig)] = sig
            # Run both live CamillaDSP engines on the VB-CABLE signal
            st_m, st_s = engines_state[11001], engines_state[11002]
            out_m = np.zeros((n_total, 4)) if st_m["mute"] else _eval_camilla_yaml(st_m["conf"], padded, st_m["volume"], FS)
            out_s = np.zeros((n_total, 2)) if st_s["mute"] else _eval_camilla_yaml(st_s["conf"], padded, st_s["volume"], FS)
            # Acoustic propagation + independent DAC latencies
            ac_m = (
                signal.sosfilt(wf_sos, out_m[:, 0]) * 0.85
                + signal.sosfilt(tw_sos, out_m[:, 1]) * 0.85
                + signal.sosfilt(wf_sos, out_m[:, 2]) * 0.85
                + signal.sosfilt(tw_sos, out_m[:, 3]) * 0.85
            )
            ac_s = signal.sosfilt(sub_sos, out_s[:, 0]) * 0.90
            rec = np.zeros(n_total, dtype=float)
            if L_MAIN < n_total:
                rec[L_MAIN:] += ac_m[:n_total - L_MAIN]
            sub_lat = L_SUB + BUF_DELTA
            if sub_lat < n_total:
                rec[sub_lat:] += ac_s[:n_total - sub_lat]
            rec += rng.normal(0.0, 1e-5, n_total)
            return rec

    prompts_saw_muted = []

    def on_prompt(msg):
        # Engines must be silently routed (empty mixer mapping) whenever waiting on user prompts!
        prompts_saw_muted.append((
            engines_state[11001]["conf"]["mixers"]["measure"]["mapping"] == [],
            engines_state[11002]["conf"]["mixers"]["measure"]["mapping"] == [],
        ))
        return True

    fake_audio = FakeCableAudio()
    with continuous.ContinuousCalibration(cfg, request_fn=fake_ask) as cont:
        # Patch buffers + settle_pair to return deterministic +24 sample delta without waiting
        cont.buffers = lambda: {"HDMI TV": 1024, "USB Sub DAC": 1024 + BUF_DELTA}
        cont.settle_pair = lambda on_wait=None, timeout=45.0: {
            "wait_s": 0.0, "reused_samples": 7, "buffer_difference_ms": BUF_DELTA * 1000.0 / FS,
        }
        cont.guard.mute_settle_s = 0.0

        m = measure.Measurer(cfg, fake_audio, prompt=on_prompt, continuous_session=cont)
        m._sync = lambda *a, **kw: pytest.fail("_sync() must NEVER be called in continuous calibration!")

        meas = m.measure()

        # 1. Position-2 prompt muted both running engines
        assert prompts_saw_muted == [(True, True)]

        # 2. Tweeter measurement routes carried >= 2000 Hz 4th-order protection HPF inside CamillaDSP
        tweeter_routes = [
            conf for port, conf in setconfig_history
            if port == 11001 and any(mp["dest"] in (1, 3) for mp in (conf.get("mixers", {}).get("measure", {}).get("mapping") or []))
        ]
        assert tweeter_routes
        for conf in tweeter_routes:
            hps = [
                f["parameters"]["freq"]
                for f in conf["filters"].values()
                if f["type"] == "Biquad" and f["parameters"]["type"].startswith("Highpass")
            ]
            assert len(hps) >= 2 and min(hps) >= 2000.0

        # 3. Dual-DAC subwoofer timing recovered accurately (< 0.25 ms vs true -86.0 ms + sub_sos peak delay)
        sub_imp = signal.sosfilt(sub_sos, np.concatenate([[1.0], np.zeros(4095)]))
        sub_peak_ms = float(np.argmax(np.abs(sub_imp))) * 1000.0 / FS
        assert len(meas["dual_output_timing"]) == 2
        for tinfo in meas["dual_output_timing"]:
            assert tinfo["continuous"] is True
            assert tinfo["pids"] == [4101, 4102]
            assert abs(tinfo["adjusted_offset_ms"] - (-86.0 + sub_peak_ms)) < 0.25

        # 4. Design & in-memory verification on the SAME running engines (unapplied candidate!)
        des = design.design(cfg, meas)
        assert abs(des["sub"]["delay"] * 1000.0 / FS - 86.0) < 2.0
        # For verification, buffers have settled to equal levels (0 delta)
        BUF_DELTA = 0
        cont.buffers = lambda: {"HDMI TV": 1024, "USB Sub DAC": 1024}
        verify_irs = m.verify(des, meas["levels"])
        assert len(verify_irs) == 2
        assert all(sw["mode"] == "live" and sw["pids"] == [4101, 4102] for sw in m.verification_sweeps)

        verified_des = design.design(cfg, meas, verify_irs=verify_irs)
        grid = np.asarray(design.GRID)
        mid = (grid >= 60.0) & (grid <= 8000.0)
        for curve in verified_des["curves"]:
            err = np.abs(np.asarray(curve["verified"]) - np.asarray(curve["predicted"]))[mid]
            assert float(np.median(err)) < 1.0

    # 5. On exit, original configs, volume, and mute are restored and supervisor reservation ended
    assert engines_state[11001]["yaml"] == orig_main_yaml
    assert engines_state[11002]["yaml"] == orig_sub_yaml
    assert engines_state[11001]["volume"] == -22.0 and engines_state[11001]["mute"] is False
    assert engines_state[11002]["volume"] == -22.0 and engines_state[11002]["mute"] is False
    assert any(p == "/api/verification" and b.get("action") == "end" for p, b in sup_calls)


def test_single_dac_continuous_playrec_verify_compensates_cable_clamp():
    """On single-DAC continuous verification when master volume is low enough that CABLE_CEILING
    clamps the drive signal (actual_scale < 1), playrec_verify divides rec by actual_scale so
    absolute gain matches 0 dBFS direct calibration."""
    cont = continuous.ContinuousCalibration.__new__(continuous.ContinuousCalibration)
    cont.volume = -40.0  # wanted = 100x; peak 0.1 * 100 = 10.0 > CABLE_CEILING (~0.708) -> clamped!
    cont.outputs = [{"device": "Main DAC", "port": 11001, "pid": 5001}]
    cont.pids = [5001]
    cont.backend = "rust"
    cont.check = lambda: None
    cont.apply_design_configs = lambda cfgs: None
    cont.buffers = lambda: {}

    class UnitySingleDACAudio:
        live_pair = None
        last_io_stats = None
        def system_output(self): return "CABLE Input"
        def playrec(self, sig, extra, dev):
            # Simulates CamillaDSP attenuating by master volume (-40 dB)
            return sig[:, 0] * (10.0 ** (-40.0 / 20.0))

    out = np.zeros((480, 2), dtype=float)
    out[:, 0] = 0.1  # desired DAC output = 0.1 linear (-20 dBFS)
    driven, actual_scale = cont.drive_to_cable(out)
    assert actual_scale < 0.1  # definitely clamped by CABLE_CEILING!

    recs, sweeps = cont.playrec_verify(UnitySingleDACAudio(), [], [out], extra=0.0)
    assert len(recs) == 1 and len(sweeps) == 1
    assert np.allclose(recs[0], 0.1, atol=1e-6)


def test_rust_dsp_offline_exact_parity_with_python_reference():
    """Verify compiled Rust 64-bit DSP graph matches roomfix/engine.py:simulate() to <1e-10
    across a full 2-way active speaker + separate-DAC subwoofer design, and verify +18 ppm
    AsyncSinc resampling + volume scaling through FFI."""
    if monitor.native_dsp() is None:
        pytest.skip("Native Rust DSP library unavailable")

    cfg = copy.deepcopy(config.demo())
    cfg["backend"] = "rust"
    cfg["capture_device"] = "CABLE Output"
    cfg["ways"] = [
        {"name": "Woofer", "min_freq": 0},
        {"name": "Tweeter", "min_freq": 2000},
    ]
    cfg["crossover"] = {"freqs": [2400.0], "slope": "LR4"}
    cfg["speakers"] = [
        {"name": "Left", "input": 0, "channels": [0, 1]},
        {"name": "Right", "input": 1, "channels": [2, 3]},
    ]
    cfg["sub"] = {
        "enabled": True,
        "device": "USB Sub DAC",
        "channel": 0,
        "crossover": 100.0,
        "max_level_db": -12.0,
    }
    assert config.validate(cfg) == []

    sim_audio = sim.SimAudio(cfg)
    meas = measure.Measurer(cfg, sim_audio).measure()
    des = design.design(cfg, meas)
    ch = {cfg["output_device"]: 4, "USB Sub DAC": 2, "CABLE Output": 2}
    configs = engine.camilladsp_configs(cfg, des, ch)
    assert len(configs) == 2

    rng = np.random.default_rng(42)
    x = rng.standard_normal((4096, 2)) * 0.25

    for dev, conf in configs:
        py_out = engine.simulate(conf, x, FS)
        rs_out = monitor.dsp_offline_process(conf, x, ratio=1.0, volume_db=0.0)
        assert rs_out.shape == py_out.shape
        max_err = float(np.max(np.abs(rs_out - py_out)))
        assert max_err < 1e-10, f"Rust vs Python DSP mismatch on {dev}: max_err={max_err}"

    # Verify +18 ppm AsyncSinc resampling + -12 dB volume scaling on a 1 kHz sine through unity pipeline
    unity_conf = {
        "devices": {"samplerate": FS, "capture": {"channels": 2}, "playback": {"channels": 2}},
        "mixers": {"m": {"channels": {"in": 2, "out": 2}, "mapping": [
            {"dest": 0, "sources": [{"channel": 0, "gain": 0.0}]},
            {"dest": 1, "sources": [{"channel": 1, "gain": 0.0}]},
        ]}},
        "filters": {},
        "pipeline": [{"type": "Mixer", "name": "m"}],
    }
    t = np.arange(16000) / FS
    sine = np.column_stack([np.sin(2 * np.pi * 1000.0 * t), np.sin(2 * np.pi * 2500.0 * t)])
    ratio = 1.0 + 18.0e-6
    rs_vol = monitor.dsp_offline_process(unity_conf, sine, ratio=ratio, volume_db=-12.0)
    assert len(rs_vol) > 15800
    # Check exact -12.00 dB RMS and > 100 dB SNR at +18 ppm!
    seg = rs_vol[1000:15000, 0]
    idx = np.arange(1000, 15000) / (ratio * FS)
    ref = np.sin(2 * np.pi * 1000.0 * idx) * (10.0 ** (-12.0 / 20.0))
    snr_db = 10.0 * np.log10(np.sum(ref ** 2) / max(np.sum((seg - ref) ** 2), 1e-30))
    assert snr_db > 105.0, f"Expected > 105 dB SNR through Rust FFI resampler+volume, got {snr_db:.2f} dB"


def test_continuous_calibration_native_rust_routing_and_restore(monkeypatch):
    """Verify ContinuousCalibration on `engine_backend='rust'` uses `/api/native_route`
    (zero WebSocket calls), enforces tweeter protection, and restores original pipelines on exit."""
    from roomfix import supervisor as sup_mod

    cfg = copy.deepcopy(config.demo())
    cfg["backend"] = "rust"
    cfg["capture_device"] = "CABLE Output"
    cfg["output_device"] = "HDMI TV"
    cfg["ways"] = [{"name": "Woofer", "min_freq": 0}, {"name": "Tweeter", "min_freq": 2000}]
    cfg["crossover"] = {"freqs": [2400.0], "slope": "LR4"}
    cfg["speakers"] = [{"name": "Left", "input": 0, "channels": [0, 1]}]
    cfg["sub"] = {"enabled": True, "device": "USB Sub DAC", "channel": 0, "crossover": 100.0, "max_level_db": -12.0}

    base_main = {
        "devices": {"samplerate": FS, "capture": {"channels": 2}, "playback": {"channels": 2}},
        "mixers": {"in": {"channels": {"in": 2, "out": 2}, "mapping": []}},
        "filters": {}, "pipeline": [{"type": "Mixer", "name": "in"}],
    }
    base_sub = {
        "devices": {"samplerate": FS, "capture": {"channels": 2}, "playback": {"channels": 2}},
        "mixers": {"in": {"channels": {"in": 2, "out": 2}, "mapping": []}},
        "filters": {}, "pipeline": [{"type": "Mixer", "name": "in"}],
    }
    swapped = []

    def fake_sup(path, body=None, **kw):
        if path == "/api/verification":
            return {
                "token": "rust-tok", "volume": -24.0, "engine_backend": "rust",
                "outputs": [
                    {"device": "HDMI TV", "port": 0, "pid": 9001, "slot": 0},
                    {"device": "USB Sub DAC", "port": 0, "pid": 9001, "slot": 1},
                ],
                "baseline": None, "recent": [],
            }
        if path == "/api/native_route":
            act = body["action"]
            if act == "get":
                return {
                    "volume": -24.0, "mute": False,
                    "outputs": [
                        {"device": "HDMI TV", "slot": 0, "status": "running", "config": copy.deepcopy(base_main)},
                        {"device": "USB Sub DAC", "slot": 1, "status": "running", "config": copy.deepcopy(base_sub)},
                    ],
                }
            if act == "buffers":
                return {"buffers": {"HDMI TV": 1024.0, "USB Sub DAC": 1024.2}}
            if act == "swap":
                swapped.append(copy.deepcopy(body["configs"]))
                return {"ok": True}
        return {"ok": True}

    monkeypatch.setattr(sup_mod, "request", fake_sup)
    monkeypatch.setattr(engine, "_request", lambda *a, **kw: pytest.fail("WebSocket must NOT be called on Rust backend"))

    with continuous.ContinuousCalibration(cfg) as cont:
        assert cont.engine_backend == "rust"
        assert cont.buffers() == {"HDMI TV": 1024.0, "USB Sub DAC": 1024.2}
        # Unprotected tweeter route is blocked before touching native engine
        with pytest.raises(RuntimeError, match="protection high-pass"):
            cont.apply_routes_cached({
                "HDMI TV": [{"source_ch": 0, "dest_ch": 1, "gain_db": 0.0, "protect": [],
                             "name": "Left tweeter", "min_freq": 2000.0, "wi": 1}]
            })
        # Protected tweeter route succeeds cleanly via /api/native_route swap
        cont.apply_routes_cached({
            "HDMI TV": [{"source_ch": 0, "dest_ch": 1, "gain_db": 0.0,
                         "protect": dsp.butterworth4("Highpass", 2000.0),
                         "name": "Left tweeter", "min_freq": 2000.0, "wi": 1}]
        })
        assert len(swapped) == 1
        assert "meas_0_prot0" in swapped[0]["HDMI TV"]["filters"]
        assert swapped[0]["USB Sub DAC"]["mixers"]["measure"]["mapping"] == []

    # On exit, original pipelines were swapped back cleanly!
    assert len(swapped) == 2
    assert swapped[-1]["HDMI TV"] == base_main
    assert swapped[-1]["USB Sub DAC"] == base_sub


def test_wasapi_list_devices_caches_and_backend_switch_marks_unapplied(monkeypatch, tmp_path):
    """list_devices(fresh=False) must cache native WASAPI enumeration so /api/state polls
    never hammer Windows Audio Service / active exclusive endpoints, and changing backend
    must mark the design as unapplied."""
    monkeypatch.setattr(audio_mod, "_WASAPI_CACHE", None)
    calls = []
    fake_devs = {
        "inputs": [{"name": "Mic", "channels": 2, "index": 0}],
        "outputs": [{"name": "DAC", "channels": 2, "index": 0}],
    }
    monkeypatch.setattr(monitor, "wasapi_devices", lambda: calls.append(1) or fake_devs)
    monkeypatch.setattr(audio_mod.sys, "platform", "win32")

    assert audio_mod.list_devices() == fake_devs
    assert audio_mod.list_devices() == fake_devs
    assert audio_mod.list_devices(fresh=False) == fake_devs
    assert len(calls) == 1  # cached!
    assert audio_mod.list_devices(fresh=True) == fake_devs
    assert len(calls) == 2  # refreshed only on fresh=True!

    # Changing cfg["backend"] from running supervisor's engine_backend marks unapplied=True
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    app = server.App(demo=True)
    app.demo = False
    app.design = {"speakers": [], "sub": None}
    app.cfg["backend"] = "rust"
    assert app.unapplied({"enabled": True, "engine_backend": "camilladsp"}) is True


# ---------------- Priority 1-6 Regressions (0.4.6) ----------------

def test_timing_reference_prefers_earlier_direct_over_loud_reflection():
    cfg_1way = _make_dual_sub_cfg(auto_crossover=True, uncertainty=1.0)
    m_1way = measure.Measurer(cfg_1way, sim.SimAudio(cfg_1way))
    # Full-range 1-way system uses midband probe (< 1000 Hz start) for direct-path dominance
    f_probe = np.fft.rfftfreq(len(m_1way.probe), 1.0 / FS)
    spec = np.abs(np.fft.rfft(m_1way.probe))
    assert spec[(f_probe >= 650) & (f_probe <= 1000)].max() > 0.1 * spec.max()

    cfg_2way = copy.deepcopy(config.demo())
    cfg_2way["ways"][1]["min_freq"] = 2500
    cfg_2way["crossover"]["freqs"] = [3000]
    m_2way = measure.Measurer(cfg_2way, sim.SimAudio(cfg_2way))
    f_hi = np.fft.rfftfreq(len(m_2way.probe), 1.0 / FS)
    spec_hi = np.abs(np.fft.rfft(m_2way.probe))
    assert spec_hi[f_hi < 1500].max() < 0.05 * spec_hi.max()

    # Build timing recording where a +9.8 ms room bounce is 1.15x taller than the direct arrival
    direct_idx = int(0.18 * FS)
    refl_idx = direct_idx + int(round(0.0098 * FS))
    rec = np.zeros(int(0.45 * FS), dtype=float)
    rec[direct_idx:direct_idx + len(m_1way.probe)] += 0.30 * m_1way.probe
    rec[refl_idx:refl_idx + len(m_1way.probe)] += 0.345 * m_1way.probe
    rec += np.random.default_rng(123).normal(0, 1e-4, len(rec))

    info = diagnostics.analyze_timing_reference(rec, m_1way.probe, FS)
    assert info["selected_direct"] is True
    assert info["confident"] is True
    assert abs(info["arrival"] - direct_idx) < 2.0
    assert info["secondary_ratio"] > 1.0
    assert "earlier direct arrival" in (info["warning"] or "")


def test_speaker_delay_and_auto_crossover_resist_hf_reflection_and_bass_rolloff():
    cfg = _make_dual_sub_cfg(auto_crossover=True, uncertainty=1.0)
    n = int(0.6 * FS)
    base = int(0.020 * FS)  # 20 ms direct sound

    # Speakers with steep rolloff below ~68 Hz + room boom around 85 Hz
    hp_spk = signal.butter(4, 68.0, "highpass", fs=FS, output="sos")
    imp = np.zeros(n, dtype=float)
    imp[base] = 1.0
    spk_ir = dsp.apply([{"type": "Peaking", "freq": 85.0, "q": 3.0, "gain": 8.0}], FS, signal.sosfilt(hp_spk, imp))

    # Add a +8.5 ms reflection on Right whose HF (>3.5 kHz) energy exceeds direct peak
    refl_lag = int(round(0.0085 * FS))
    sos_hf = signal.butter(3, 3500.0, "highpass", fs=FS, output="sos")
    hf_bounce = 1.35 * signal.sosfilt(sos_hf, imp)
    r_ir = spk_ir.copy()
    r_ir[refl_lag:] += hf_bounce[:-refl_lag]

    # Subwoofer arrives 5 ms after speaker direct wave, lowpassed cleanly below 150 Hz
    lp_sub = signal.butter(2, 150.0, "lowpass", fs=FS, output="sos")
    s_imp = np.zeros(n, dtype=float)
    s_imp[base + int(0.005 * FS)] = 1.0
    sub_ir = signal.sosfilt(lp_sub, s_imp)

    meas = {
        "fs": FS,
        "irs": {
            "s0w0": [spk_ir.astype(np.float32)],
            "s1w0": [r_ir.astype(np.float32)],
            "sub": [sub_ir.astype(np.float32)],
        },
        "offsets": {"sub": [0.0]},
        "levels": {"s0w0": -18.0, "s1w0": -18.0, "sub": -18.0},
        "warnings": [],
    }
    d = design.design(cfg, meas)
    # Direct midband alignment must not delay Left by ~8.5 ms onto Right's HF bounce
    assert abs(d["speakers"][0]["delay"] - d["speakers"][1]["delay"]) <= 2
    # Auto-crossover must avoid 60 Hz where the speakers have already rolled off deeply
    assert d["sub"]["crossover"] >= 70.0
    assert len(d["quality"]["arrivals_ms"]) == 2


def test_continuous_sub_snr_ignores_slow_low_freq_prerise():
    cfg = _make_dual_sub_cfg(auto_crossover=False, uncertainty=1.0)
    cfg["sub"]["crossover"] = 90.0
    audio = sim.SimAudio(cfg)
    audio.noise_level = 1e-6

    class StubCont:
        pids = [1001, 1002]
        volume = -16.0

        def settle_pair(self, on_wait=None):
            pass

        def max_dac_db(self, drv_max):
            return min(drv_max, self.volume - 3.0)

        def drive_to_cable(self, sig):
            return sig, 1.0

        def apply_routes_cached(self, routes):
            pass

        def playrec_routed(self, _audio, routes, out, extra=1.0, record_buffers=False):
            rec = np.zeros(len(out) + int(extra * FS), dtype=float)
            # Deliver probe on ch0 and delayed LR2-like sub impulse on ch1
            rec[2000:2000 + len(out)] += 0.25 * out[:, 0]
            sub_sos = signal.butter(2, 160.0, "lowpass", fs=FS, output="sos")
            sub_sig = 0.08 * signal.sosfilt(sub_sos, out[:, 1])
            rec[1200:1200 + len(sub_sig)] += sub_sig
            buf = {
                "before": {cfg["output_device"]: 1984.0, cfg["sub"]["device"]: 1984.0},
                "after": {cfg["output_device"]: 1984.0, cfg["sub"]["device"]: 1984.0},
            } if record_buffers else None
            return rec, buf

    m = measure.Measurer(cfg, audio, continuous_session=StubCont())
    sub_drv = next(d for d in m.drivers if d.get("sub"))
    sweep = dsp.log_sweep(FS, sub_drv["f1"], sub_drv["f2"], 2.0)
    _, _, snr, _, _, _ = m._capture_continuous(sub_drv, sweep, 0.1, 0.1)
    assert snr > 40.0


def test_tray_and_osd_avoid_numpy_when_native_dll_present():
    import sys
    if monitor.native_osd() is None:
        pytest.skip("Native Rust OSD library unavailable")
    code = (
        "import sys; "
        "from roomfix import supervisor, tray, osd; "
        "b1, _ = osd.render_osd_bytes('-18.0 dB', 0.72, scale=1.0, muted=False); "
        "b2, _ = osd.render_osd_bytes('Source: TV App', None, scale=1.0); "
        "ico = tray.icon_file('on', sizes=(16, 32)); "
        "assert len(b1) > 0 and len(b2) > 0 and len(ico) > 0; "
        "assert 'numpy' not in sys.modules and 'scipy' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_sub_level_offset_resists_room_mode_peak_and_preserves_deep_bass():
    g = design.GRID
    shape = np.zeros_like(g)

    # 1. Flat 35-95 Hz subwoofer with a +11 dB room mode peak at 80 Hz (like DALI E-9 F in room)
    sub_peaky = (
        10.0 * np.log10(1.0 / (1.0 + (34.0 / g) ** 8) / (1.0 + (g / 100.0) ** 6))
        + 11.0 * np.exp(-0.5 * ((np.log2(g / 80.0)) / 0.13) ** 2)
    )
    off, sub_lo = crossover._sub_level_offset(sub_peaky, g, shape, 90.0)
    assert sub_lo < 36.0
    # Must NOT calibrate onto the +11 dB room peak (which would push 35-55 Hz to -9 dB)
    assert off < 3.0
    # Must also keep peak within PEQ cut range (<= +10 dB above offset)
    assert float(np.max(sub_peaky[(g >= 35) & (g <= 90)])) - off <= 10.5

    # 2. Small sealed sub rolling off at 45 Hz must keep sub_lo near its true corner (~40 Hz)
    sub_small = 10.0 * np.log10(1.0 / (1.0 + (45.0 / g) ** 8))
    off_s, lo_s = crossover._sub_level_offset(sub_small, g, shape, 90.0)
    assert 36.0 <= lo_s <= 45.0 and abs(off_s) < 1.5

    # 3. Deep -12 dB narrow room null at 50 Hz and internal LPF at 65 Hz stay near true sensitivity
    sub_null = 10.0 * np.log10(1.0 / (1.0 + (28.0 / g) ** 8)) - 12.0 * np.exp(-0.5 * ((np.log2(g / 50.0)) / 0.12) ** 2)
    off_n, lo_n = crossover._sub_level_offset(sub_null, g, shape, 90.0)
    assert lo_n < 30.0 and abs(off_n) < 2.0

    sub_lpf65 = 10.0 * np.log10(1.0 / (1.0 + (30.0 / g) ** 8) / (1.0 + (g / 65.0) ** 8))
    off_l, _ = crossover._sub_level_offset(sub_lpf65, g, shape, 100.0)
    assert abs(off_l) < 2.5

    # 4. End-to-end design: peaky 80 Hz room mode on subwoofer must not leave 35-55 Hz 8 dB down
    cfg = _make_dual_sub_cfg(auto_crossover=True, uncertainty=1.0)
    n = int(0.6 * FS)
    base = int(0.020 * FS)
    imp = np.zeros(n, dtype=float)
    imp[base] = 1.0
    spk_ir = signal.sosfilt(signal.butter(4, 70.0, "highpass", fs=FS, output="sos"), imp)
    sub_raw = signal.sosfilt(signal.butter(4, [33.0, 105.0], "bandpass", fs=FS, output="sos"), imp)
    sub_ir = dsp.apply([{"type": "Peaking", "freq": 80.0, "q": 3.5, "gain": 11.0}], FS, sub_raw)
    meas = {
        "fs": FS,
        "irs": {"s0w0": [spk_ir.astype(np.float32)], "s1w0": [spk_ir.astype(np.float32)], "sub": [sub_ir.astype(np.float32)]},
        "offsets": {"sub": [0.0]},
        "levels": {"s0w0": -18.0, "s1w0": -18.0, "sub": -18.0},
        "warnings": [],
    }
    d = design.design(cfg, meas)
    f = d["freq"]
    c0 = d["curves"][0]
    assert c0["range"][0] <= 35
    err = np.asarray(c0["predicted"]) - np.asarray(d["target"])
    err -= float(np.mean(err[(f >= 200) & (f <= 2000)]))
    assert float(np.mean(err[(f >= 35) & (f <= 60)])) > -2.5


def test_rounded_fft_headroom_enforces_half_db_margin():
    """Post-rounding 65,536-pt FFT check guarantees >= 0.5 dB sine margin on both main ways
    and worst-phase summed subwoofer paths."""
    speakers = [
        {"name": "Left", "gain": -5.8, "eq": [{"type": "Peaking", "freq": 120.0, "q": 3.0, "gain": 6.0}],
         "ways": [{"filters": dsp.linkwitz_riley("Highpass", 70.0, "LR4"), "gain": 0.0, "delay": 0, "invert": False}]},
        {"name": "Right", "gain": -5.8, "eq": [{"type": "Peaking", "freq": 120.0, "q": 3.0, "gain": 6.0}],
         "ways": [{"filters": dsp.linkwitz_riley("Highpass", 70.0, "LR4"), "gain": 0.0, "delay": 0, "invert": False}]},
    ]
    sub = {"filters": dsp.linkwitz_riley("Lowpass", 70.0, "LR4"), "gains": [-0.2, -0.2], "invert": False, "delay": 0}

    new_hr = design._enforce_rounded_headroom(speakers, sub, FS, 5.8, min_margin_db=0.5)
    assert round(new_hr, 1) >= 6.4
    assert speakers[0]["gain"] == speakers[1]["gain"]
    # Verify actual dense FFT peak <= -0.5 dBFS across both main and worst-phase L+R sub sum
    f_chk = np.fft.rfftfreq(design.NFFT, 1.0 / FS)
    f_chk = f_chk[f_chk >= 5.0]
    h_eq = dsp.response(speakers[0]["eq"], FS, f_chk) * (10.0 ** (speakers[0]["gain"] / 20.0))
    h_hp = dsp.response(speakers[0]["ways"][0]["filters"], FS, f_chk)
    h_lp = dsp.response(sub["filters"], FS, f_chk) * (10.0 ** (sub["gains"][0] / 20.0))
    assert float(dsp.db(np.max(np.abs(h_eq * h_hp)))) <= -0.5 + 1e-6
    assert float(dsp.db(np.max(2.0 * np.abs(h_eq * h_lp)))) <= -0.5 + 1e-6


def test_verification_key_auto_invalidates_when_design_changes(tmp_path, monkeypatch):
    """Changing the designed DSP output (e.g. an algorithm update) automatically changes the
    verification key so stale verification checks never overlay a newer design."""
    from roomfix.server import App

    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    cfg = _make_dual_sub_cfg(auto_crossover=False)
    audio = sim.SimAudio(cfg)
    meas = measure.Measurer(cfg, audio).measure()

    app = App(demo=True)
    app.cfg = cfg
    app.meas = dict(meas, layout=app.layout())
    app._save_measurement()
    app.redesign()
    key_before = app._verification_key()
    assert key_before == app._verification_key(app.design)

    # Simulate an algorithm revision changing subwoofer gain without changing user settings
    modified = json.loads(json.dumps(design.to_json(app.design)))
    modified["sub"]["gains"] = [round(g + 3.0, 1) for g in modified["sub"]["gains"]]
    key_after = app._verification_key(modified)
    assert key_after != key_before


def test_native_inject_supervisor_safety_and_direct_continuous_routing(tmp_path, monkeypatch):
    """Supervisor native_inject enforces reservation/mute/volume safety and clears injection on end;
    ContinuousCalibration uses direct capture_only + inject_play without touching VB-CABLE Input."""
    from roomfix import continuous, monitor, supervisor

    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    injected = []
    cleared = []

    base_conf = {
        "devices": {
            "samplerate": 48000,
            "chunksize": 1024,
            "capture": {"type": "Wasapi", "channels": 2, "device": "CABLE Output (VB-Audio Virtual Cable)", "loopback": False},
            "playback": {"type": "Wasapi", "channels": 2, "device": "TV", "exclusive": True},
        },
        "mixers": {"speakers": {"channels": {"in": 2, "out": 2}, "mapping": []}},
        "filters": {},
        "pipeline": [{"type": "Mixer", "name": "speakers"}],
    }
    sub_conf = json.loads(json.dumps(base_conf))
    sub_conf["devices"]["playback"]["device"] = "USB"

    f1 = tmp_path / "camilladsp.yml"
    f2 = tmp_path / "camilladsp_2.yml"
    import yaml
    f1.write_text(yaml.safe_dump(base_conf), encoding="utf-8")
    f2.write_text(yaml.safe_dump(sub_conf), encoding="utf-8")

    st_box = {
        "running": True,
        "generation": 1,
        "pid": 4242,
        "volume_db": -16.0,
        "mute": False,
        "capture": {"status": "running", "peak_db": -40.0, "raw_mode": True, "discontinuities": 0, "pos_skips": 0},
        "outputs": [
            {"slot": 0, "device": "TV", "status": "running", "samples": 1984.0, "rate_ppm": 18.0,
             "hw_drift_ppm": 18.0, "phase_trim_ppm": 0.0, "integral_trim_ppm": 0.0, "clock_valid": True,
             "swap_pending": False, "config_json": json.dumps(base_conf)},
            {"slot": 1, "device": "USB", "status": "running", "samples": 1984.0, "rate_ppm": 18.0,
             "hw_drift_ppm": 18.0, "phase_trim_ppm": 0.0, "integral_trim_ppm": 0.0, "clock_valid": True,
             "swap_pending": False, "config_json": json.dumps(sub_conf)},
        ],
    }

    fake_api = (
        lambda spec: 0,
        lambda slot, conf: True,
        lambda vol, mute: True,
        lambda: st_box,
        lambda: None,
        lambda raw, frames, ch, hold_ms: (injected.append((len(raw), frames, ch, hold_ms)) or True),
        lambda: (cleared.append(1) or True),
    )
    sup = supervisor.Supervisor([f1, f2], engine_backend="rust", native_api=fake_api,
                                outputs=lambda: ["TV", "USB"],
                                inputs=lambda: ["CABLE Output (VB-Audio Virtual Cable)"])
    sup.volume = -16.0
    sup.mute = False
    sup.check()

    # Unauthorized inject fails before reservation
    with pytest.raises(ValueError, match="reservation"):
        sup.native_inject("bad", b"\x00" * 32, 4, 2, 1000)

    res = sup.verification({"action": "begin", "mode": "calibrate", "devices": ["TV", "USB"]})
    tok = res["token"]
    payload = np.zeros((16, 2), dtype=np.float32).tobytes()
    assert sup.native_inject(tok, payload, 16, 2, 1500) == {"ok": True}
    assert injected == [(16 * 2 * 4, 16, 2, 1500)]

    # Dimension mismatch rejected
    with pytest.raises(ValueError, match="dimensions"):
        sup.native_inject(tok, payload[:-4], 16, 2, 1500)

    # Ending reservation automatically clears direct injection
    sup.verification({"action": "end", "token": tok})
    assert len(cleared) >= 1

    # Also test ContinuousCalibration direct injection path bypasses system_output() completely
    cont = continuous.ContinuousCalibration(json.loads(json.dumps(config.DEFAULT)))
    cont.engine_backend = "rust"
    cont.token = "tok123"
    cont.volume = -16.0
    cont._capture_channels = 2
    cont.outputs = [{"device": "TV", "port": 0, "pid": 1}]
    cont.ports = {"TV": 0}
    cont.pids = [1]
    cont.deadline = time.monotonic() + 30.0
    cont.apply_design_configs = lambda cfgs: None
    cont.settle_pair = lambda on_wait=None: None

    calls = []
    monkeypatch.setattr(monitor, "native_wasapi", lambda: type("Lib", (), {"wasapi_capture_v1": object()})())
    monkeypatch.setattr(cont, "inject_play", lambda sig, hold_ms=3000: calls.append(("inject", sig.shape, hold_ms)))
    monkeypatch.setattr(cont, "inject_clear", lambda: calls.append(("clear",)))

    class DirectOnlyAudio:
        simulated = False
        fs = 48000
        last_io_stats = {"io_backend": "rust-wasapi-direct", "status": 0}
        def system_output(self):
            raise AssertionError("Direct injection must never open VB-CABLE Input")
        def playrec(self, *a, **kw):
            raise AssertionError("Direct injection must use capture_only, not playrec")
        def capture_only(self, rec_frames, on_started=None):
            calls.append(("capture_only", rec_frames))
            if on_started:
                on_started()
            return np.zeros(rec_frames, dtype=float)

    wake = np.zeros((480, 2), dtype=float)
    sweep_out = np.zeros((960, 2), dtype=float)
    sweep_out[:, 0] = 0.05
    recs, sweeps = cont.playrec_verify(DirectOnlyAudio(), [], [sweep_out], extra=0.1, wake=wake)
    assert len(recs) == 1 and sweeps[0]["direct_inject"] is True
    assert any(c[0] == "capture_only" for c in calls)
    assert any(c[0] == "inject" for c in calls)
    assert any(c[0] == "clear" for c in calls)


def test_sub_wake_and_speaker_named_verification_error(monkeypatch):
    """Non-simulated verification passes a safety-bounded 50 Hz subwoofer wake-up burst
    and prefixes the failing speaker name on verification rejection."""
    cfg = _make_dual_sub_cfg(auto_crossover=False)
    sim_audio = sim.SimAudio(cfg)
    meas = measure.Measurer(cfg, sim_audio).measure()
    d = design.design(cfg, meas)

    captured_wake = []

    class FakeCont:
        volume = -16.0
        def max_dac_db(self, x):
            return min(x, self.volume - 3.0)
        def playrec_verify(self, audio_dev, configs, outs, extra=1.0, on_wait=None, on_sweep=None, wake=None):
            captured_wake.append(wake)
            # Return silent recordings -> triggers SNR fatal verification rejection on Left
            recs = [np.zeros(len(o) + FS, dtype=float) for o in outs]
            sweeps = [{"mode": "live", "trace": []} for _ in outs]
            return recs, sweeps

    class FakeLiveAudio:
        simulated = False
        fs = FS
        def device_channels(self):
            return {cfg["output_device"]: 2, cfg["sub"]["device"]: 2}

    m = measure.Measurer(cfg, FakeLiveAudio(), continuous_session=FakeCont())
    with pytest.raises(RuntimeError, match=r"^Left: "):
        m.verify(d, meas["levels"])
    assert len(captured_wake) == 1 and captured_wake[0] is not None
    assert float(np.max(np.abs(captured_wake[0]))) <= 10 ** (cfg["max_level_db"] / 20.0) + 1e-6


def test_native_reading_surfaces_capture_discontinuities_and_raw_mode():
    from roomfix import monitor
    st = {
        "running": True,
        "capture": {"status": "running", "raw_mode": True, "discontinuities": 2, "pos_skips": 1},
        "outputs": [
            {"slot": 0, "device": "TV", "status": "running", "samples": 1984.0, "rate_ppm": 18.0},
            {"slot": 1, "device": "USB", "status": "running", "samples": 1984.5, "rate_ppm": 18.1},
        ],
    }
    row = monitor.native_reading(st, [(0, "TV"), (1, "USB")])
    assert row["capture_raw_mode"] is True
    assert row["capture_discontinuities"] == 2
    assert row["capture_pos_skips"] == 1






