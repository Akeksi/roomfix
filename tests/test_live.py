"""The live verification path must never stop engines or turn up playback."""
import json
import copy
import os
import shutil
import subprocess
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from roomfix import audio, corrections, engine, live, measure, monitor, supervisor
from roomfix import config, server, sim


def setup_pair(tmp_path, monkeypatch):
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    monkeypatch.setattr(corrections, "active", lambda: "current")
    clock = [0]
    sup = supervisor.Supervisor([tmp_path / "a", tmp_path / "b"], clock=lambda: clock[0])
    sup.set_volume(-38)
    for i, e in enumerate(sup.engines):
        e.device = ["TV", "USB"][i]
        e.status = "running"
        e.proc = SimpleNamespace(pid=100+i, poll=lambda: None)
        e.sent = (-38, False)
    return sup, clock


def test_reservation_controls_and_timeout(tmp_path, monkeypatch):
    sup, clock = setup_pair(tmp_path, monkeypatch)
    monkeypatch.setattr(sup, "ask", lambda *args: {"result": "Ok"})
    begin = {"action": "begin", "correction": "current"}
    info = sup.verification(begin)
    check = {"action": "check", "token": info["token"]}
    assert sup.verification(check) == info
    with pytest.raises(ValueError):
        sup.verification(begin)
    with pytest.raises(ValueError):
        sup.use_correction("other")
    with pytest.raises(ValueError):
        sup.verification(dict(check, token="wrong"))
    assert sup.set_volume(-5)["volume"] == -38
    assert sup.set_volume(-40)["volume"] == -40
    with pytest.raises(ValueError):
        sup.verification(check)
    sup.verification(dict(check, action="end"))
    info = sup.verification(begin)
    sup.set_mute(True)
    with pytest.raises(ValueError):
        sup.verification(dict(check, token=info["token"]))
    clock[0] += 11
    assert sup.set_volume(-25, unmute=True)["volume"] == -25
    info = sup.verification(begin)
    sup.engines[1].proc = SimpleNamespace(pid=120, poll=lambda: None)
    with pytest.raises(ValueError):
        sup.verification(dict(check, token=info["token"]))


@pytest.mark.parametrize("volume", [-60, -38, -10, 0])
def test_cable_peak_and_driver_ceiling(volume):
    pair = live.RunningPair([], "current", None)
    pair.volume = volume
    signal = np.array([0., .1, -.15])
    driven = pair.drive(signal)
    assert max(abs(driven)) <= 10 ** (-3/20) + 1e-8
    assert np.all(abs(driven) * 10 ** (volume/20) <= abs(signal) + 1e-8)


def test_native_sync_gap_spike_and_reset():
    sample, backend = monitor.reader()
    if backend != "rust":
        pytest.skip("native DLL unavailable")
    window = monitor.PairSync(sample)
    row = {"outputs": [{"samples": 1024, "rate_ppm": 10}, {"samples": 1022, "rate_ppm": 32}]}
    for i in range(6):
        assert window.update(i, row) == (i >= 4)
    assert row["sync"]["differential_ppm"] == pytest.approx(22)
    row["outputs"][1]["rate_ppm"] = 240
    assert not window.update(6, row)
    assert not window.update(7, None)
    assert not window.update(8, row)
    seeded = monitor.PairSync(sample, {"seconds": 300, "differential_ppm": 22.0})
    for i in range(5):
        assert not seeded.update(i, row)  # 230 ppm is far from this pair's sustained rate
    assert 22 < row["sync"]["differential_ppm"] < 70


def test_native_sync_centered_jitter_requires_full_window():
    sample, backend = monitor.reader()
    if backend != "rust":
        pytest.skip("native DLL unavailable")
    window = monitor.PairSync(sample)
    for i, gap in enumerate([-55, 40, 25, -12, 50, -45, -28, 21]):
        row = {"outputs": [{"samples": 1024, "rate_ppm": 0}, {"samples": 1024 + gap, "rate_ppm": 25}]}
        assert window.update(i, row) == (i == 7)
    assert row["sync"]["centered"]
    assert not window.update(8, None)
    assert not window.update(9, row)


def test_live_sweeps_and_cancellation(tmp_path, monkeypatch):
    sup, _ = setup_pair(tmp_path, monkeypatch)
    configs = [(e.device, {"title": e.device}) for e in sup.engines]
    volumes = {e.port: {"GetVolume": -38, "GetClippedSamples": 0, "GetState": "Running",
                         "GetMute": False, "GetConfig": json.dumps(conf)}
               for e, (_, conf) in zip(sup.engines, configs)}
    monkeypatch.setattr(supervisor, "request", lambda path, body: sup.verification(body))
    monkeypatch.setattr(engine, "_ws", lambda port, cmd: volumes[port][cmd])
    monkeypatch.setattr(engine, "camilla_stop", lambda: pytest.fail("stopped the running pair"))
    monkeypatch.setattr(monitor, "reader", lambda: (lambda slot, port: monitor.Reading(1024, 1), "python"))
    cancellation = threading.Event()
    monkeypatch.setattr(cancellation, "wait", lambda seconds: False)
    source = SimpleNamespace(live_correction="current", system_output=lambda: "Cable",
                             cfg={"capture_loopback": False}, cancel=cancellation,
                             playrec=lambda out, *args: out.copy())
    outs = [np.ones(100) * .1] * 2
    def run():
        return audio.Audio.system_playrec(source, configs, outs, settle=True)
    recs, traces = run()
    assert len(recs) == 2 and all(r["pids"] == [100, 101] for r in traces)
    assert all(r["mode"] == "live" and r["trace"] for r in traces)
    assert all(len(r["ready"]["observations"]) == 5 for r in traces)
    assert traces[0]["sweep_peak_dbfs"] == -41
    now = time.monotonic()
    rows = [(now - i, [{"device": d, "samples": 1024, "rate_ppm": 0} for d in ("TV", "USB")])
            for i in range(7, -1, -1)]
    sup.sync_recent = (monitor.pair(sup), rows)
    _, warm = run()
    assert all(len(t["ready"]["observations"]) == 1 and t["ready"]["reused_samples"] >= 4 for t in warm)
    assert monitor.PairSync(None).prime(rows, ["TV", "USB"], now + 3) == 0
    assert monitor.PairSync(None).prime(rows, ["USB", "TV"], now) == 0
    assert monitor.PairSync(None).prime(rows[:3] + rows[-3:], ["TV", "USB"], now) == 2
    sup.sync_recent = ((), rows)
    assert run()[1][0]["ready"]["reused_samples"] == 0
    assert sup._verification is None and source.live_pair is None
    volumes[sup.engines[0].port]["GetConfig"] = "title: other"
    with pytest.raises(RuntimeError, match="Live processing"):
        run()
    assert sup._verification is None
    volumes[sup.engines[0].port]["GetConfig"] = "title: TV"
    source.playrec = lambda *args: cancellation.set()
    with pytest.raises(measure.Cancelled):
        run()
    assert sup._verification is None and source.live_pair is None


def test_repeat_live_verification_through_app(tmp_path, monkeypatch):
    sup, _ = setup_pair(tmp_path, monkeypatch)
    cfg = copy.deepcopy(config.DEFAULT)
    cfg.update(output_device="TV", input_device="Mic", capture_device="CABLE Output", correction="current")
    cfg["sub"].update(enabled=True, device="USB", channel=0, crossover=120)
    simulated = sim.SimAudio(cfg)
    meas = measure.Measurer(cfg, simulated).measure()
    app = server.App(demo=True)
    app.demo, app.cfg = False, cfg
    app.meas = dict(meas, layout=app.layout())
    app._save_measurement()
    app.redesign()
    configs = engine.camilladsp_configs(cfg, app.design)
    monkeypatch.setattr(app, "unapplied", lambda: False)
    monkeypatch.setattr(engine, "WINDOWS", True)
    monkeypatch.setattr(engine, "paused", lambda *_: pytest.fail("stopped the supervisor"))
    monkeypatch.setattr(engine, "session", lambda *_: pytest.fail("temporary engines"))
    monkeypatch.setattr(supervisor, "request", lambda path, body: sup.verification(body))
    expected = {e.port: yaml.safe_dump(conf) for e, (_, conf) in zip(sup.engines, configs)}
    monkeypatch.setattr(engine, "_ws", lambda port, cmd: {
        "GetConfig": expected[port], "GetVolume": -38, "GetClippedSamples": 0, "GetMute": False,
        "GetState": "Running"}[cmd])
    monkeypatch.setattr(monitor, "reader", lambda: (lambda slot, port: monitor.Reading(1024, 1), "python"))
    monkeypatch.setattr(app._cancel, "wait", lambda seconds: False)
    def play(out, extra, name):
        return simulated.system_playrec(configs, [out * 10**(-38/20)], extra, settle=True)[0][0]
    device = SimpleNamespace(system_output=lambda: "Cable", device_channels=lambda: {},
                             playrec=play, cfg=cfg, cancel=app._cancel)
    device.system_playrec = audio.Audio.system_playrec.__get__(device)
    monkeypatch.setattr(audio, "Audio", lambda *args, **kwargs: device)
    for _ in range(2):
        app._run("verify", False)
        assert not app.job["error"], app.job
        assert sup._verification is None
        assert all(t["pids"] == [100, 101] for t in app.design["verification_sweeps"])
    assert len(app.design["earlier_checks"]) == 1
    before = app.design
    device.playrec = lambda out, extra, name: np.zeros(len(out) + 48000)
    app._run("verify", False)
    assert "too quiet" in app.job["error"] and app.design is before


def test_fixed_volume_is_one_session_only(monkeypatch):
    seen = []
    def enter(sess):
        seen.append(sess.gain)
        sess.ports = {}
        return sess
    monkeypatch.setattr(engine.session, "__enter__", enter)
    monkeypatch.setattr(engine.session, "settle", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine.session, "__exit__", lambda *args: seen.append("closed"))
    dev = SimpleNamespace(test_gain=-21, cancel=None, system_output=lambda: "Cable",
                          playrec=lambda out, *args: out * 10**(-21/20))
    recs, traces = audio.Audio.system_playrec(dev, [], [np.array([.2]), np.array([.01])], settle=True)
    assert seen == [-21, "closed"]
    assert [t["sweep_peak_dbfs"] for t in traces] == [-24, -40]
    assert recs[0][0] == pytest.approx(10**(-24/20))
    assert recs[1][0] == pytest.approx(.01)


@pytest.mark.parametrize("gain", [-38, -21])
def test_real_processes_survive_reservation(tmp_path, monkeypatch, gain):
    """Two actual CamillaDSP instances with silent file sinks. No DAC access."""
    exe = os.environ.get("CAMILLADSP") or shutil.which("camilladsp")
    if not exe:
        pytest.skip("CamillaDSP not available")
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    monkeypatch.setattr(engine, "_exe", lambda: exe)
    monkeypatch.setattr(corrections, "active", lambda: "current")
    files = [tmp_path / "a.yml", tmp_path / "b.yml"]
    for path in files:
        path.write_text(yaml.safe_dump({"devices": {
            "samplerate": 48000, "chunksize": 1024,
            "capture": {"type": "Stdin", "channels": 2, "format": "S16_LE"},
            "playback": {"type": "File", "channels": 2, "format": "S16_LE", "filename": os.devnull}}}))
    def spawn(path, port, volume, mute):
        proc = subprocess.Popen([exe, "-p", str(port), f"--gain={volume}", str(path)],
                                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
        def feed():
            try:
                while proc.poll() is None:
                    proc.stdin.write(bytes(4096))
                    proc.stdin.flush()
                    time.sleep(.02)
            except OSError:
                pass
            finally:
                proc.stdin.close()
        threading.Thread(target=feed, daemon=True).start()
        return proc

    sup = supervisor.Supervisor(files, spawn=spawn)
    sup.set_volume(gain)
    srv = supervisor._Server(("127.0.0.1", 0), supervisor._handler(sup))
    monkeypatch.setattr(supervisor, "_info", lambda: {"port": srv.server_port})
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        for _ in range(50):
            sup.check()
            if monitor.pair(sup):
                break
            time.sleep(.1)
        assert monitor.pair(sup), [(e.status, e.detail, engine._ws(e.port, "GetState")) for e in sup.engines]
        configs = []
        for e in sup.engines:
            e.device = e.path.stem
            configs.append((e.device, yaml.safe_load(engine._ws(e.port, "GetConfig"))))
        before = [e.proc for e in sup.engines]
        with live.RunningPair(configs, "current", None) as pair:
            time.sleep(.65)
            pair.finish()
            assert [o["pid"] for o in pair.outputs] == [p.pid for p in before]
        assert not sup._verifying()
        for e, p in zip(sup.engines, before):
            assert e.proc is p and p.poll() is None
            assert engine._ws(e.port, "GetVolume") == gain
    finally:
        srv.shutdown()
        srv.server_close()
        sup.stop()


def test_fixed_cancel_restores_playback(monkeypatch):
    events = []
    monkeypatch.setattr(engine, "WINDOWS", True)
    monkeypatch.setattr(engine, "camilla_running", lambda: True)
    monkeypatch.setattr(engine, "camilla_stop", lambda: events.append("stop"))
    monkeypatch.setattr(engine, "correction_start", lambda: events.append("resume"))
    with pytest.raises(measure.Cancelled):
        with engine.paused({"backend": "camilladsp"}):
            raise measure.Cancelled()
    assert events == ["stop", "resume"]


def test_interrupted_calibration_cannot_unmute_or_overwrite_gain(tmp_path, monkeypatch):
    sup, _ = setup_pair(tmp_path, monkeypatch)
    sup.engine_backend = "camilladsp"
    calls = []
    def ask(port, command):
        calls.append(command)
        return {"result": "Ok"}
    monkeypatch.setattr(sup, "ask", ask)
    info = sup.verification({"action": "begin", "mode": "calibrate"})
    command = {"action": "unmute_routes", "token": info["token"]}
    sup.verification(command)
    assert calls == [{"SetMute": False}] * 2
    sup.set_mute(True)
    calls.clear()
    with pytest.raises(ValueError):
        sup.verification(command)
    assert not calls and sup.mute
    assert sup.verification(dict(command, action="recover"))["recovering"]
    assert sup._restart


def test_native_restore_failure_requests_recovery(monkeypatch):
    from roomfix import continuous
    session = continuous.ContinuousCalibration(config.demo())
    session.token = "reservation"
    session.engine_backend = "rust"
    session._native_originals = {"TV": {}}
    calls = []
    def request(path, body):
        calls.append(body["action"])
        return {"error": "failed"} if body["action"] == "swap" else {"recovering": True}
    monkeypatch.setattr(supervisor, "request", request)
    with pytest.raises(RuntimeError, match="restoration"):
        session.__exit__(None, None, None)
    assert calls == ["swap", "recover"]


def test_invalid_offline_input_rejected_before_ffi(monkeypatch):
    monkeypatch.setattr(monitor, "native_dsp", lambda: object())
    with pytest.raises(ValueError, match="channels"):
        monitor.dsp_offline_process({"devices": {"capture": {"channels": 2}}}, np.zeros(480))


@pytest.mark.parametrize("native", [False, True])
def test_shared_capture_reserve_preserves_readiness_and_gap(native):
    sample, backend = monitor.reader()
    if native and backend != "rust":
        pytest.skip("native DLL unavailable")
    pair = monitor.PairSync(sample if native else None)
    outputs = [dict(device=d, slot=i, samples=1984+i, target_samples=1984, rate_ppm=18,
                    missing_frames=12, status="running") for i, d in enumerate(("tv", "usb"))]
    row = monitor.native_reading(dict(running=True, outputs=outputs), [(0, "tv"), (1, "usb")])
    for i in range(5):
        assert pair.update(i, row) == (i == 4)
    assert row["outputs"][0]["samples"] == 1984
    assert row["outputs"][0]["missing_frames"] == 12
    assert row["buffer_difference_ms"] == 0.021
    row["outputs"][1]["samples"] += 96
    assert not pair.update(5, row)
    for o in row["outputs"]:
        o["samples"] = 1024
    for i in range(6, 14):
        assert not pair.update(i, row)
