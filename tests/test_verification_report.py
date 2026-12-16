"""Entirely offline, with a known continuous-time phase ramp independent of the fitter."""
import numpy as np
import pytest

from roomfix import acoustic_fit, config, design, dsp, engine, sweep_events, verification_report as report

FS = 48000
F = np.fft.rfftfreq(65536, 1 / FS)
W = 2j * np.pi * F / 1000


def scene(delay=0, gain=0, common=0, level=0, fc=80, polarity=1, noise=.003, null=False, ppm=0):
    # Different multipath on each output. Notches every 100 Hz with null=True.
    a = dsp.response(dsp.linkwitz_riley("Highpass", fc, "LR4"), FS, F) * (1 + .3*np.exp(-W*3))
    b = dsp.response(dsp.linkwitz_riley("Lowpass", fc, "LR4"), FS, F) * (1 + .42*np.exp(-W*6))
    if null:
        b *= (1 + np.exp(-W*10))
    rng = np.random.default_rng(814)
    elapsed = 3.7 * np.log(np.maximum(F, 15)/15) / np.log(22000/15)
    y = a + polarity * b * np.exp(-W * delay) * 10**(gain/20)
    y *= np.exp(-W * (common + elapsed * ppm / 1000)) * 10**(level/20)
    y += noise * (rng.normal(size=len(F)) + 1j*rng.normal(size=len(F)))
    return acoustic_fit.fit(F, a, b, y, FS, fc)


def summary(*fits):
    return report.summarize([dict(name=str(i), fit=f, validity="passed") for i, f in enumerate(fits)])


@pytest.mark.parametrize("fc", [60, 80, 120])
def test_perturbations(fc):
    errors, warnings = [], 0
    for sign in (-1, 1):
        for d, g in ([(v, 0) for v in (.25, .5, 1, 2, 5)] +
                     [(0, v) for v in (.5, 1, 2, 3)] + [(2, -3), (5, 2), (.25, 1)]):
            delay, gain = d * sign, g * sign
            fit = scene(delay, gain, common=sign*31.371, level=sign*2, fc=fc)
            assert fit["confidence"] == "high", (delay, gain, fit)
            assert abs(fit["common_ms"]-sign*31.371) < .01
            assert abs(fit["main_db"]-sign*2) < .05
            errors.append([fit["delay_ms"]-delay, fit["relative_db"]-gain])
            count = len(summary(fit)["warnings"])
            assert count == int(d > 1) + int(abs(g) > 1.5)
            warnings += count
    print(fc, "bias", np.mean(errors, axis=0), "max", np.max(np.abs(errors), axis=0), warnings)
    assert np.max(np.abs(errors)) < .05


def test_rejections_and_drift():
    for result in (scene(polarity=-1), scene(noise=2), scene(gain=-60), scene(ppm=350)):
        assert result["confidence"] == "low", result
        assert not summary(result)["warnings"]
    for result in (scene(null=True), scene(ppm=40), scene(common=127.89, level=-4)):
        assert abs(result["delay_ms"]) < .2
        assert not summary(result)["warnings"]
    assert summary(scene(delay=2), scene(delay=-2))["consistent"] is False
    assert summary(scene(delay=.25), scene(delay=.3))["consistent"] is True


def test_masks_raw_level_target_and_normalization():
    grid = design.GRID
    target = np.zeros_like(grid)
    pred = target + 2
    measured = pred - 3
    measured[22] = np.nan
    record = report.accuracy(grid, measured, pred, target, FS)
    assert record["normalization_db"] == 3
    for band in record["bands"].values():
        assert band["prediction"]["raw"] == {"mean": -3, "rms": 3}
        assert band["prediction"]["normalized"]["rms"] == 0
        assert band["target"]["raw"]["mean"] == -1
        assert band["target"]["normalized"]["mean"] == 2
    assert record["bands"]["35-60"]["bins"] == record["bands"]["35-60"]["total"]-1


def trace(t):
    rows = []
    for i in range(11):
        now = 100 + i/2
        count = int(now >= t+.45)
        watch = dict(events=count, reconnects=0, recent_events=[
            dict(events=1, event_s=t, confidence="position_only", frames=48)] if count else [])
        rows.append(dict(qpc_s=now, elapsed_s=i/2, generation=4, outputs=[
            dict(samples=1984, rate_ppm=10, missing_frames=0, clock_watch=dict(events=0)),
            dict(samples=1960, rate_ppm=-3, missing_frames=0, clock_watch=watch)]))
    return dict(trace=rows, playback=dict(inject_request_s=100.08, inject_ack_s=100.1),
                anchor_samples=6000)


@pytest.mark.parametrize("t,phase,risk", [(100.3, "before", False), (101.3, "during", True),
                                         (101.8, "boundary", True), (103.82, "after", False)])
def test_clock_time_not_poll_time(t, phase, risk):
    r = sweep_events.analyze(trace(t), FS, [0, 480])
    assert len(r["events"]) == 1
    assert r["events"][0]["phase"] == phase
    assert r["bass_at_risk"] == risk
    assert r["capture_bass_frames"][0] > 6000 + .3 * FS
    if phase == "after":
        assert not r["reference_at_risk"]


def test_missing_reconnect_and_legacy():
    sweep = trace(110)
    for r in sweep["trace"][2:]:
        r["outputs"][0]["missing_frames"] = 20
        r["outputs"][1]["clock_watch"]["reconnects"] = 1
    events = sweep_events.analyze(sweep, FS, [0])["events"]
    assert [e["kind"] for e in events] == ["missing frames", "reconnects"]
    assert sweep_events.analyze({}, FS, [0])["status"] == "unavailable"
    old = []
    for t in np.arange(0, 5.5, .5):
        delta = 48*(1-np.exp(-max(t-3.82, 0)/3.5))
        old.append(dict(elapsed_s=float(t), engine_backend="rust",
                        outputs=[dict(samples=1984), dict(samples=1984+delta)]))
    r = sweep_events.analyze(dict(trace=old, direct_inject=True), FS, [0, 1900])
    assert r["events"][0]["phase"] == "after"
    assert not r["bass_at_risk"] and not r["reference_at_risk"]


def test_final_chain_and_archive_round_trip(tmp_path, monkeypatch):
    """Generate an independent verification through the exported engine configuration."""
    from roomfix import verification

    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    cfg = config.demo()
    cfg.update(ways=[dict(name="Full range", min_freq=0)], capture_device="Cable")
    cfg["sub"].update(enabled=True, device="USB", channel=0, crossover=80)
    cfg["crossover"]["freqs"] = []
    cfg["speakers"] = [dict(name="Main", channels=[0], input=0)]
    cfg["adjust"] = dict(speakers=[dict(delay_ms=1.5, gain=-2)],
                         sub=dict(delay_ms=-.75, gain=1, invert=True))
    ir = np.zeros(32768)
    ir[960] = 1
    ir[1104] = .25
    meas = dict(fs=FS, irs=dict(s0w0=[ir], sub=[ir]), offsets=dict(sub=[-311.4]), gains=dict(sub=[-1.]))
    cal = (np.array([20., 1000., 20000.]), np.array([-1., 0., 3.]))
    result = design.design(cfg, meas, cal)
    sig = design.signature(result)
    assert sig["speakers"][0]["eq"] and sig["sub"]["invert"] != result["auto"]["sub"]["invert"]
    impulse = np.zeros((design.NFFT, 1))
    impulse[0] = 1
    a, b = [np.fft.rfft(engine.simulate(conf, impulse, FS)[:, 0])
            for _, conf in engine.camilladsp_configs(cfg, result)]
    y = (a + b * np.exp(-W * (2.5 - 311.4*1000/FS)) * 10**((2-1)/20))
    recorded = np.fft.irfft(y * np.fft.rfft(ir, design.NFFT) * 10**(-3/20))
    sweep = trace(103.8)
    sweep.update(quality=dict(ok=True), ir_snr_db=60)
    key = "a"*64
    verification.save(key, 1., [recorded], [sweep])
    _, _, saved, timing = verification.load(verification.recordings(key)[0], 1)
    design.attach_verification(result, cfg, meas, cal, saved, timing)
    analysis = result["verification_report"]
    fit = analysis["channels"][0]["fit"]
    assert fit["timing"] == "significant" and len(analysis["warnings"]) == 2
    assert fit["delay_ms"] == pytest.approx(2.5, abs=.01)
    assert fit["relative_db"] == pytest.approx(2, abs=.01)
    assert fit["main_db"] == pytest.approx(-3, abs=.01)
    assert design.signature(result) == sig
    sweep.update(trace=trace(101.3)["trace"])
    design.attach_verification(result, cfg, meas, cal, saved, [sweep])
    assert not result["verification_report"]["warnings"]
    assert result["verification_report"]["channels"][0]["fit"]["confidence"] == "low"


def test_native_sweep_observes_qpc_and_events_without_changing_settle_reads():
    from contextlib import nullcontext
    from types import SimpleNamespace
    from roomfix import audio, continuous, supervisor

    st = dict(running=True, generation=8, outputs=[
        dict(device=name, slot=i, samples=1984, status="running", rate_ppm=i-1,
             clock_watch=dict(events=1, recent_events=[dict(events=1, event_s=10, frames=48,
                                                             confidence="queue_only", raw=1999)]))
        for i, name in enumerate(["TV", "USB"])])
    pair = [(SimpleNamespace(native_slot=i), 0, name) for i, name in enumerate(["TV", "USB"])]
    sup = SimpleNamespace(engine_lock=nullcontext(), lock=nullcontext(), engine_backend="rust",
                          _verification=dict(token="mock", mode="calibrate", pair=pair),
                          _verifying=lambda: True, _native_host=SimpleNamespace(api=[None]*3+[lambda: st]))
    session = object.__new__(continuous.ContinuousCalibration)
    session.engine_backend = "rust"
    session.ports = dict(TV=0, USB=0)
    session.sample = lambda *_: None
    session._native_req = lambda action, **kw: supervisor.Supervisor.native_route(
        sup, dict(action=action, token="mock", **kw))
    session.inject_play = lambda *a, **k: None
    session.inject_clear = lambda: None
    device = SimpleNamespace(fs=FS, capture_only=lambda frames, on_started: on_started())
    assert "recent_events" not in session.native_reading()["outputs"][0]["clock_watch"]
    playback = {}
    with audio.sweep_trace(session) as rows:
        session._playrec_direct(device, np.zeros((128, 2)), 1., playback)
    assert (rows[0]["qpc_s"] <= playback["capture_request_s"] <= playback["inject_request_s"]
            <= playback["inject_ack_s"] <= playback["capture_return_s"] <= rows[-1]["request_qpc_s"])
    watch = rows[0]["outputs"][1]["clock_watch"]
    assert watch["recent_events"] == [dict(events=1, event_s=10, frames=48, confidence="queue_only")]
    assert "raw" in st["outputs"][1]["clock_watch"]["recent_events"][0]
    assert not sweep_events.analyze(dict(trace=rows, playback=playback), FS, [0])["events"]
