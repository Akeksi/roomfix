"""The supervisor keeps the playback engines running and owns the master volume."""
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest
import yaml

from roomfix import engine, supervisor


class Proc:
    def __init__(self):
        self.code = None
        self.hung = False  # the process lives, but answers nothing
        self.pid = id(self)

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        return self.code

    def kill(self):
        self.code = 1


class World:
    """A fake computer: output devices, CamillaDSP processes and their websocket API."""

    def __init__(self, outputs, inputs=()):
        self.outputs, self.inputs, self.now = list(outputs), list(inputs), 0.0
        self.spawned, self.by_port, self.sent = [], {}, []
        self.state = "Running"
        self.peak = -20.0  # dBFS of what arrives at the engines' inputs
        self.clashes = []  # an engine started on a device that another running engine holds
        self.reloaded, self.reload_ok = [], True  # engines told to read their configuration again
        # until then (and at that time) no question reaches the engines, which play on: a
        # network filter resets the connections, or the computer is too busy to answer in time
        self.deaf = -1.0
        self.taken = set()  # ports another program holds: an engine there has no API

    def spawn(self, path, port, volume, mute):
        proc = Proc()
        proc.device = yaml.safe_load(path.read_text())["devices"]["playback"]["device"]
        proc.hung = port in self.taken
        path.with_suffix(".log").write_text(  # (CamillaDSP starts its log anew)
            "ERROR [camillalib::socketserver] <src\\socketserver.rs:568> Failed to start websocket server: "
            "address in use (os error 10048)\n" if proc.hung else "")
        self.clashes += [proc.device for other in self.by_port.values()
                         if other.code is None and other.device == proc.device]
        self.spawned.append((path.name, volume, mute))
        self.by_port[port] = proc
        return proc

    def ask(self, port, command):
        proc = self.by_port.get(port)
        if proc is None or proc.code is not None or proc.hung or self.now <= self.deaf:
            return None
        if command == "Exit":
            proc.code = 0
        if command == "Reload":
            self.reloaded.append(port)
            return {"result": "Ok"} if self.reload_ok else {"result": {"ConfigValidationError": "no"}}
        if isinstance(command, dict):
            if "GetCaptureSignalPeakSince" in command:
                return {"result": "Ok", "value": [self.peak, self.peak]}
            self.sent.append((port, command))
            return {"result": "Ok"}
        return {"result": "Ok", "value": {"GetState": self.state, "GetStopReason": "PlaybackError"}.get(command)}

    def running(self):
        """Devices that running engines play to."""
        return sorted(p.device for p in self.by_port.values() if p.code is None)

    def run(self, sup, seconds):
        for _ in range(int(seconds)):
            self.now += 1.0
            sup.check()


def setup(tmp_path, monkeypatch, devices=("LG TV (HDMI)", "USB DAC")):
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    files = []
    for i, device in enumerate(devices):
        files.append(tmp_path / ("camilladsp.yml" if i == 0 else f"camilladsp_{i + 1}.yml"))
        files[-1].write_text(yaml.safe_dump({"devices": {"playback": {"type": "Wasapi", "device": device}}}))
    world = World(devices)
    sup = supervisor.Supervisor(files, spawn=world.spawn, ask=world.ask, outputs=lambda: world.outputs,
                                clock=lambda: world.now)
    return world, sup


def statuses(sup):
    return [e["status"] for e in sup.status()["engines"]]


@pytest.mark.parametrize("devices, old_period, expected", [
    (("Main", "Sub"), 1, engine.DUAL_ADJUST_PERIOD),
    (("Main", "Sub"), 2, engine.DUAL_ADJUST_PERIOD),
    (("Main", "Sub"), 3, engine.DUAL_ADJUST_PERIOD),
    (("Main",), 2, 2),
])
def test_legacy_period_on_start_and_preset_reload(tmp_path, monkeypatch, devices, old_period, expected):
    world, sup = setup(tmp_path, monkeypatch, devices)
    for startup in (True, False):
        for path in sup.files:
            conf = yaml.safe_load(path.read_text())
            conf["title"] = "roomfix"
            conf["devices"].update(adjust_period=old_period, target_level=1024, enable_rate_adjust=True)
            path.write_text(yaml.safe_dump(conf))
        if startup:
            world.run(sup, 3)
        else:
            sup.reload(files=sup.files)
        for path in sup.files:
            assert yaml.safe_load(path.read_text())["devices"]["adjust_period"] == expected


def test_buffer_window_resets_on_missing_data_and_rejects_overshoot():
    window = engine.BufferWindow()
    for delta in [460, 412, 126, 40, 4, -10, -31, -71, -82]:
        assert not window.update([1024, 1024 + delta])
    for _ in range(4):
        assert not window.update([1024, 1024])
    assert not window.update([None, 1024])
    for _ in range(4):
        assert not window.update([1024, 1024])
    assert window.update([1024, 1024])
    assert not window.update([1170, 1170])


def test_verification_tolerates_one_jittery_reading_and_shows_progress(monkeypatch):
    session = engine.session([])
    readings = iter([(1021, 1013), (1012, 1003), (977, 965), (977, 943), (1002, 977)])
    session.buffers = lambda: dict(zip(("TV", "USB"), next(readings)))
    elapsed = 0

    def wait(seconds):
        nonlocal elapsed
        elapsed += seconds

    from types import SimpleNamespace
    monkeypatch.setattr(engine, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=wait))
    progress = []
    assert session.settle(on_wait=lambda *args: progress.append(args))
    assert progress[-1] == (4, 90, [977, 943])
    assert elapsed == 5


@pytest.mark.parametrize("gaps", [
    [45, -45, 45, -45, 45],  # alternating errors
    [40, 30, 20, 10, 0],     # still converging
    [0, 0, 0, 0, 55],        # latest reading out of tolerance
    [0, 0, 180, 0, 0],       # major discontinuity
    [52, 52, 0, 0, 0],       # repeated offsets
])
def test_verification_rejects_unstable_window(gaps):
    window = engine.BufferWindow()
    for gap in gaps:
        assert not window.update([1024, 1024 + gap])


def test_timing_history_expires_outliers_and_resets_on_missing_data():
    from roomfix.monitor import TimingHistory
    history = TimingHistory()
    for now in range(21):
        stats = history.update(now, {"buffer_difference_ms": -5 if now == 0 else -0.5,
                                     "outputs": [{"rate_ppm": now}, {"rate_ppm": -now}]})
    assert stats == {"seconds": 20, "count": 21, "gap_p95_ms": 0.5, "mean_rate_ppm": [10, -10]}
    assert history.update(90, {"buffer_difference_ms": 0, "outputs": [{"rate_ppm": 0}] * 2}) is None
    assert len(history.rows) == 1
    assert history.update(91, None) is None and not history.rows


def test_monitor_tracks_buffer_difference_and_invalidates_restarted_pair(tmp_path, monkeypatch):
    from roomfix import monitor

    world, sup = setup(tmp_path, monkeypatch)
    world.run(sup, 3)
    outputs = monitor.pair(sup)
    samples = [monitor.Reading(1000, 0.99999), monitor.Reading(1048, 1.00002)]
    reading = monitor.read_pair(outputs, lambda slot, port: samples[slot])
    assert reading["buffer_difference_ms"] == 1
    assert [r["rate_ppm"] for r in reading["outputs"]] == [-10, 20]
    sup.timing = (outputs, dict(reading, timestamp=time.time()))
    assert sup.status()["timing"]["buffer_difference_ms"] == 1
    sup.engines[0].proc.code = 1
    world.run(sup, 6)
    assert statuses(sup) == ["running", "running"]
    assert sup.status()["timing"] is None
    assert monitor.read_pair(outputs, lambda slot, port: monitor.Reading()) is None


SPDIF = "SPDIF In (2–Sound BlasterX G5)"  # as Windows names it: with an en dash


def setup_tv(tmp_path, monkeypatch, spdif=SPDIF):
    """The PC source on a TV and a USB DAC (the subwoofer), and the TV App source: the TV's
    sound arrives at an S/PDIF input, and only the subwoofer's engine runs."""
    world, sup = setup(tmp_path, monkeypatch)
    path = tmp_path / "tvapp.yml"
    path.write_text(yaml.safe_dump({"devices": {"capture": {"type": "Wasapi", "device": spdif},
                                                "playback": {"type": "Wasapi", "device": "USB DAC"}}}))
    world.inputs = ["CABLE Output (VB-Audio Virtual Cable)", spdif]
    sup = supervisor.Supervisor(sup.files, spawn=world.spawn, ask=world.ask, outputs=lambda: world.outputs,
                                inputs=lambda: world.inputs, clock=lambda: world.now, tv_app=path)
    return world, sup


def test_tv_app_source_runs_only_the_subwoofer(tmp_path, monkeypatch):
    world, sup = setup_tv(tmp_path, monkeypatch)
    status = sup.status()
    assert status["source"] == "pc" and status["sources"] == {"pc": "PC", "tv_app": "TV App"}
    world.run(sup, 3)
    assert world.running() == ["LG TV (HDMI)", "USB DAC"]
    assert sup.set_source("tv_app")["source"] == "tv_app"
    world.run(sup, 3)
    assert world.running() == ["USB DAC"] and world.spawned[-1][0] == "tvapp.yml"
    assert statuses(sup) == ["running"] and [e["device"] for e in sup.status()["engines"]] == ["USB DAC"]
    # the volume, mute and on/off are the same for both sources
    sup.set_volume(value=-24)
    assert (sup.engines[0].port, {"SetVolume": -24.0}) in world.sent
    sup.set_source("pc")
    world.run(sup, 3)
    assert world.running() == ["LG TV (HDMI)", "USB DAC"] and statuses(sup) == ["running", "running"]
    assert world.spawned[-2:] == [("camilladsp.yml", -24.0, False), ("camilladsp_2.yml", -24.0, False)]
    # the subwoofer's DAC is opened for one engine alone: the other source's engine has
    # always stopped before the next one starts
    assert world.clashes == []
    sup.set_source("tv_app")
    sup.set_enabled(False)
    world.run(sup, 3)
    assert world.running() == []
    sup.set_enabled(True)
    world.run(sup, 3)
    assert world.running() == ["USB DAC"]


def test_tv_app_source_plays_the_same_speakers_from_the_tv(tmp_path, monkeypatch):
    """Speakers on their own DAC: the TV App source runs an engine on every output device,
    all of them taking the S/PDIF input; one of them says whether sound arrives."""
    world, sup = setup(tmp_path, monkeypatch)
    paths = []
    for name, out in (("tvapp.yml", "LG TV (HDMI)"), ("tvapp_2.yml", "USB DAC")):
        paths.append(tmp_path / name)
        paths[-1].write_text(yaml.safe_dump({"devices": {"capture": {"type": "Wasapi", "device": SPDIF},
                                                         "playback": {"type": "Wasapi", "device": out}}}))
    world.inputs = ["CABLE Output (VB-Audio Virtual Cable)", SPDIF]
    sup = supervisor.Supervisor(sup.files, spawn=world.spawn, ask=world.ask, outputs=lambda: world.outputs,
                                inputs=lambda: world.inputs, clock=lambda: world.now, tv_app=paths)
    world.run(sup, 3)
    assert world.running() == ["LG TV (HDMI)", "USB DAC"]
    sup.set_source("tv_app")
    world.run(sup, 3)
    assert world.running() == ["LG TV (HDMI)", "USB DAC"] and world.clashes == []
    assert [s[0] for s in world.spawned[-2:]] == ["tvapp.yml", "tvapp_2.yml"]
    assert [e.listen for e in sup.engines] == [True, False]
    # a reload with the same files keeps them running; the TV's own speakers instead (one
    # engine) start the group anew
    assert sup.reload(sup.files, paths)["source"] == "tv_app"
    assert sup.reload(sup.files, paths[:1])["source"] == "tv_app" and len(sup.engines) == 1


def test_source_survives_a_restart_and_falls_back_to_pc(tmp_path, monkeypatch):
    world, sup = setup_tv(tmp_path, monkeypatch)
    sup.set_source("tv_app")
    sup.set_source("tv_app")  # idempotent
    again = supervisor.Supervisor(sup.files, spawn=world.spawn, ask=world.ask, outputs=lambda: world.outputs,
                                  inputs=lambda: world.inputs, tv_app=sup.tv_app)
    assert again.status()["source"] == "tv_app"  # e.g. after the next login
    world.run(again, 3)
    assert world.running() == ["USB DAC"]
    # a correction applied without the TV App source: back to the PC
    plain = supervisor.Supervisor(sup.files, spawn=world.spawn, ask=world.ask, outputs=lambda: world.outputs)
    assert plain.status()["source"] == "pc" and plain.status()["sources"] == {"pc": "PC"}
    with pytest.raises(ValueError, match="TV App is not set up"):
        plain.set_source("tv_app")
    with pytest.raises(ValueError, match="no source"):
        sup.set_source("radio")


def test_renamed_spdif_input_is_followed(tmp_path, monkeypatch):
    world, sup = setup_tv(tmp_path, monkeypatch)
    sup.set_source("tv_app")
    world.inputs = ["CABLE Output (VB-Audio Virtual Cable)"]  # the sound card is unplugged
    world.run(sup, 5)
    tv = sup.status()["engines"][0]
    assert tv["status"] == "waiting" and f"{SPDIF} is not connected" in tv["detail"] and world.running() == []
    world.inputs.append("SPDIF In (3- Sound BlasterX G5)")  # back, renumbered by Windows
    world.run(sup, 3)
    assert statuses(sup) == ["running"] and world.running() == ["USB DAC"]
    conf = yaml.safe_load((tmp_path / "tvapp.yml").read_text(encoding="utf-8"))
    assert conf["devices"]["capture"]["device"] == "SPDIF In (3- Sound BlasterX G5)"
    assert conf["devices"]["playback"]["device"] == "USB DAC"


def test_no_sound_from_the_tv_is_shown(tmp_path, monkeypatch):
    from roomfix import tray
    world, sup = setup_tv(tmp_path, monkeypatch)
    world.peak = -1000.0  # nothing arrives: the TV is off, or sends Dolby instead of PCM
    world.run(sup, 5)
    assert all(e["signal"] is None for e in sup.status()["engines"])  # silence from the PC is normal
    assert tray.summary(sup.status())[0] == "on"
    sup.set_source("tv_app")
    world.run(sup, 5)
    assert sup.status()["engines"][0]["signal"] is True  # not yet: the TV may just be quiet
    world.run(sup, supervisor.QUIET_S)
    tv = sup.status()["engines"][0]
    assert tv["status"] == "running" and tv["signal"] is False and "PCM" in tv["detail"]
    state, text = tray.summary(sup.status())
    assert state == "waiting" and text.startswith("roomfix (TV App): ") and "PCM" in text and len(text) < 128
    world.peak = -35.0  # sound
    world.run(sup, 1)
    assert sup.status()["engines"][0]["signal"] is True and sup.status()["engines"][0]["detail"] == ""
    sup.set_volume(value=-20)
    assert tray.summary(sup.status()) == ("on", "roomfix (TV App): -20.0 dB")
    sup.set_source("pc")
    assert tray.summary(sup.status()) == ("on", "roomfix (PC): -20.0 dB")


def test_engine_restarts_when_its_device_comes_back(tmp_path, monkeypatch):
    world, sup = setup(tmp_path, monkeypatch)
    world.run(sup, 3)
    assert statuses(sup) == ["running", "running"] and len(world.spawned) == 2
    # the TV is switched off: its device disappears and the engine exits
    world.outputs.remove("LG TV (HDMI)")
    world.by_port[sup.engines[0].port].code = 0
    world.run(sup, 600)
    tv = sup.status()["engines"][0]
    assert tv["status"] == "waiting" and "LG TV (HDMI)" in tv["detail"]
    assert statuses(sup)[1] == "running"
    assert len(world.spawned) == 2  # nothing is launched while the device is away
    # switched on again, hours later: sound is back within a few seconds
    world.outputs.append("LG TV (HDMI)")
    world.run(sup, 4)
    assert statuses(sup) == ["running", "running"] and len(world.spawned) == 3


def test_device_renamed_by_windows_is_followed(tmp_path, monkeypatch):
    world, sup = setup(tmp_path, monkeypatch, devices=("1 - LG TV (HDMI)",))
    world.outputs[:] = ["Speakers (Other)", "2 - LG TV (HDMI)"]  # replugged: Windows renumbers it
    world.run(sup, 3)
    assert statuses(sup) == ["running"]
    conf = yaml.safe_load((tmp_path / "camilladsp.yml").read_text())
    assert conf["devices"]["playback"]["device"] == "2 - LG TV (HDMI)"
    assert sup.status()["engines"][0]["device"] == "2 - LG TV (HDMI)"


def test_stopped_or_hung_engine_is_restarted_with_growing_pauses(tmp_path, monkeypatch):
    world, sup = setup(tmp_path, monkeypatch, devices=("USB DAC",))
    world.state = "Inactive"  # the process lives, but CamillaDSP gave up on the device
    world.run(sup, 120)
    assert "PlaybackError" in sup.status()["engines"][0]["detail"]
    assert 4 <= len(world.spawned) <= 9  # retried, but not once a second for ever
    world.state = "Running"
    world.run(sup, 40)
    assert statuses(sup) == ["running"]


def test_an_unanswered_question_does_not_restart_the_engine(tmp_path, monkeypatch, caplog):
    """Now and then a question to an engine goes unanswered for a second or a few while the
    engine plays on. Each restart for it was a dropout of the sound (24.11.: the subwoofer's
    engine every 30 to 180 minutes)."""
    caplog.set_level("INFO", logger="roomfix.engine")
    world, sup = setup(tmp_path, monkeypatch)
    world.run(sup, 120)
    procs = [e.proc for e in sup.engines]
    for gap in (1, 1, 2, 5, 1):  # seconds without an answer, half an hour apart
        world.deaf = world.now + gap
        world.run(sup, 1800)
    assert [e.proc for e in sup.engines] == procs and len(world.spawned) == 2
    assert statuses(sup) == ["running", "running"]
    assert "answers again, after 5 unanswered question(s) in 6 s" in caplog.text
    assert "did not answer" not in caplog.text


def test_engine_that_stops_answering_is_restarted(tmp_path, monkeypatch):
    world, sup = setup(tmp_path, monkeypatch, devices=("USB DAC",))
    world.run(sup, 120)
    hung = sup.engines[0].proc
    hung.hung = True
    world.run(sup, supervisor.HUNG_S)
    assert sup.engines[0].proc is hung  # (it may still answer)
    world.run(sup, 6)
    assert hung.code is not None and sup.engines[0].proc is not hung  # killed, started again
    assert statuses(sup) == ["running"] and len(world.spawned) == 2
    # a computer that answers nothing at all for a long while: the engines are started
    # again, but not once a second
    world.deaf = world.now + 120
    world.run(sup, 120)
    assert "did not answer for" in sup.status()["engines"][0]["detail"]
    assert 3 <= len(world.spawned) - 2 <= 8


def test_engine_whose_port_is_taken_gets_another(tmp_path, monkeypatch):
    """CamillaDSP plays on without its API when another program holds its websocket port
    (and says so in its log only). Started again on that port, it would be deaf again."""
    world, sup = setup(tmp_path, monkeypatch, devices=("USB DAC",))
    eng = sup.engines[0]
    holder = socket.socket()  # (so that no new port can be this one)
    holder.bind(("127.0.0.1", eng.port))
    try:
        world.taken.add(eng.port)
        world.run(sup, 30)
        assert eng.port not in world.taken and statuses(sup) == ["running"] and len(world.spawned) == 2
    finally:
        holder.close()


def test_an_answer_counts_even_if_the_goodbye_fails():
    """engine._request: the answer is in once its frame has arrived. A connection reset
    while saying goodbye afterwards does not lose it."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()

    def serve():
        conn, _ = server.accept()
        with conn:
            stream = conn.makefile("rb")
            while stream.readline().strip():  # the handshake
                pass
            conn.sendall(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")
            head = stream.read(2)
            stream.read(4 + (head[1] & 0x7F))  # mask and question
            answer = json.dumps({"GetState": {"result": "Ok", "value": "Running"}}).encode()
            conn.sendall(bytes([0x81, len(answer)]) + answer)
            stream.read(2)  # the goodbye: answered with a reset instead of a goodbye
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        assert engine._request(server.getsockname()[1], "GetState") == {"result": "Ok", "value": "Running"}
    finally:
        thread.join(5)
        server.close()


def test_volume_goes_to_all_engines_and_survives_restarts(tmp_path, monkeypatch):
    world, sup = setup(tmp_path, monkeypatch)
    world.run(sup, 2)
    assert sup.set_volume(value=-20)["volume"] == -20
    ports = [e.port for e in sup.engines]
    assert [(p, c) for p, c in world.sent if "SetVolume" in c] == [(p, {"SetVolume": -20.0}) for p in ports]
    assert sup.set_volume(delta=-2.5)["volume"] == -22.5
    assert sup.set_volume(value=12)["volume"] == 0  # never amplifies: the measured levels are the limit
    assert sup.set_volume(value=-500)["volume"] == supervisor.MIN_DB
    sup.set_volume(value=-30)
    assert sup.set_mute(True)["mute"] is True and (ports[1], {"SetMute": True}) in world.sent
    assert sup.set_mute()["mute"] is False  # toggles
    sup.set_mute(True)
    assert sup.set_volume(delta=2)["mute"] is False  # turning it up unmutes, like a volume key
    # an engine that restarts starts at the volume in force, not at full level
    world.by_port[ports[0]].code = 0
    world.run(sup, 5)
    assert world.spawned[-1] == ("camilladsp.yml", -28.0, False)
    # and so does a new supervisor, e.g. after the next login
    again = supervisor.Supervisor(sup.files, spawn=world.spawn, ask=world.ask, outputs=lambda: world.outputs)
    assert again.status()["volume"] == -28 and again.status()["mute"] is False


def test_volume_set_while_an_engine_was_down_reaches_it_later(tmp_path, monkeypatch):
    world, sup = setup(tmp_path, monkeypatch, devices=("USB DAC",))
    world.run(sup, 2)
    real, world.ask = world.ask, lambda port, command: None  # the engine does not answer for a moment
    sup.ask = world.ask
    sup.set_volume(value=-12)
    sup.ask = real
    world.run(sup, 2)
    assert (sup.engines[0].port, {"SetVolume": -12.0}) in world.sent


def test_correction_can_be_switched_off_and_on(tmp_path, monkeypatch):
    world, sup = setup(tmp_path, monkeypatch)
    world.run(sup, 3)
    assert sup.set_enabled(False)["enabled"] is False
    world.run(sup, 30)
    assert statuses(sup) == ["stopped", "stopped"] and len(world.spawned) == 2
    assert all(p.code is not None for p in world.by_port.values())  # no sound passes: engines are down
    # it stays off over a restart of the supervisor (next login)...
    again = supervisor.Supervisor(sup.files, spawn=world.spawn, ask=world.ask, outputs=lambda: world.outputs)
    assert again.status()["enabled"] is False
    # ...until switched on, from the tray icon or by applying a correction
    supervisor.switch_on()
    again = supervisor.Supervisor(sup.files, spawn=world.spawn, ask=world.ask, outputs=lambda: world.outputs)
    assert again.status()["enabled"] is True
    sup.set_enabled(True)
    world.run(sup, 3)
    assert statuses(sup) == ["running", "running"] and len(world.spawned) == 4


def test_tray_icon_tells_the_state(tmp_path, monkeypatch):
    from roomfix import tray
    world, sup = setup(tmp_path, monkeypatch)
    world.run(sup, 3)
    sup.set_volume(value=-20)
    assert tray.summary(sup.status()) == ("on", "roomfix: -20.0 dB")
    sup.set_mute(True)
    assert tray.summary(sup.status())[0] == "muted"
    world.outputs.remove("LG TV (HDMI)")
    world.by_port[sup.engines[0].port].code = 0
    world.run(sup, 5)
    state, text = tray.summary(sup.status())
    assert state == "waiting" and "LG TV (HDMI) is not connected" in text
    sup.set_enabled(False)
    assert tray.summary(sup.status())[0] == "off"
    for state in tray.COLORS:  # every state has a valid Windows icon with several sizes
        ico = tray.icon_file(state)
        assert ico[:4] == bytes([0, 0, 1, 0]) and ico[4] >= 3 and b"PNG" in ico
    assert tray.icon_file("on") != tray.icon_file("muted")
    from roomfix import logo
    for size in (192, 512):  # and the phone page has one for the home screen: the logo
        png = logo.png(size, full=True)
        assert png[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", png[16:24]) == (size, size)
    ico = logo.ico()  # roomfix.exe's icon, from 16 to 256 pixels
    assert ico[:4] == bytes([0, 0, 1, 0]) and struct.unpack("<H", ico[4:6])[0] == len(logo.ICO_SIZES)
    assert ico[6 + 16 * (len(logo.ICO_SIZES) - 1)] == 0  # (256 is written as 0)


def test_async_volume_push_coalesces_without_blocking(tmp_path, monkeypatch):
    world, sup = setup(tmp_path, monkeypatch)
    world.run(sup, 2)
    orig_ask = world.ask

    def slow_ask(port, command):
        if isinstance(command, dict) and "SetVolume" in command:
            time.sleep(0.08)
        return orig_ask(port, command)

    sup.ask = slow_ask
    try:
        t0 = time.monotonic()
        for _ in range(15):
            sup.set_volume(delta=-2.0, sync=False)
        elapsed = time.monotonic() - t0
        # 15 rapid key repeats must not block on slow engine IPC
        assert elapsed < 0.05 and sup.status()["volume"] == pytest.approx(-30.0)
        # Background worker catches up and coalesces to the final volume
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if all(e.sent == (-30.0, False) for e in sup._all()):
                break
            time.sleep(0.02)
        assert all(e.sent == (-30.0, False) for e in sup._all())
    finally:
        sup.quit.set()
        sup.stop()
    saved = json.loads((tmp_path / "volume.json").read_text(encoding="utf-8"))
    assert saved["volume"] == pytest.approx(-30.0)


def test_osd_renders_apple_pill_states():
    import numpy as np
    from roomfix import osd

    vol = osd.render_osd("-18.0 dB", 0.72, scale=1.0, muted=False)
    muted = osd.render_osd("Muted", 0.0, scale=1.0, muted=True)
    toast = osd.render_osd("Source: TV App", None, scale=1.0)
    for img in (vol, muted, toast):
        assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 4
        # Premultiplied alpha invariant required by Win32 UpdateLayeredWindow (AC_SRC_ALPHA)
        assert np.all(img[..., :3] <= img[..., 3:4])
        # Rounded pill leaves outer canvas corners fully transparent
        assert img[0, 0, 3] == 0 and img[0, -1, 3] == 0
        # Center of the translucent glass card is visibly opaque
        assert img[img.shape[0] // 2, img.shape[1] // 2, 3] > 180
    # Active volume bar contains luminous emerald green (G strongly exceeds R), distinct from muted
    assert not np.array_equal(vol, muted)
    assert int((vol[..., 1].astype(int) - vol[..., 2].astype(int)).max()) > 80
    # Toast pill is shorter than the volume pill
    assert toast.shape[0] < vol.shape[0]


@pytest.mark.skipif(os.name != "nt", reason="the notification area is a Windows thing")
def test_tray_icon_appears_and_goes_away(tmp_path, monkeypatch):
    import ctypes
    from roomfix import tray
    world, sup = setup(tmp_path, monkeypatch)
    sup.set_keys(False)  # leave the volume keys of this computer alone
    has_tray = bool(ctypes.WinDLL("user32").FindWindowW("Shell_TrayWnd", None))
    icon = tray.Tray(sup)
    icon.start()
    try:
        assert icon.ready.wait(10) and icon.hwnd
        if has_tray:
            assert icon.shown == tray.summary(sup.status())
        assert all(icon.icons.values())  # Windows could load the generated icon
        icon._show("-20.0 dB", 0.66)  # the volume display can be drawn
        time.sleep(0.3)
        sup.set_volume(value=-24)
        sup.notify()  # as after a change from the phone: shown like a volume key
        for _ in range(50):
            if icon.osd_text == "-24.0 dB":
                break
            time.sleep(0.05)
        assert icon.osd_text == "-24.0 dB" and icon.osd_bar == pytest.approx(0.6)
        world.run(sup, 2)
        shown = {}
        icon.u.AppendMenuW = lambda menu, flags, ident, text: shown.update({text: ident}) or 1
        icon.u.TrackPopupMenu = lambda *args: shown["Mute"]  # the user picks "Mute"
        icon._menu()
        assert sup.status()["mute"] is True
        assert "Correction on" in shown and "Stop correction and close" in shown and "Volume" in shown
        assert any("LG TV (HDMI): running" in text for text in shown if text)
    finally:
        icon.close()
    assert not icon.thread.is_alive() and not sup.listeners


def test_http_api_and_shutdown(tmp_path, monkeypatch):
    world, sup = setup(tmp_path, monkeypatch)
    thread = threading.Thread(target=supervisor.run, args=(sup, 0), daemon=True)
    thread.start()
    for _ in range(50):
        if supervisor.request("/api/status"):
            break
        time.sleep(0.1)
    port = json.loads((tmp_path / "engine.json").read_text())["port"]
    assert supervisor.request("/api/volume", {"value": -15})["volume"] == -15
    assert supervisor.request("/api/mute", {"mute": True})["mute"] is True
    assert supervisor.request("/api/mute", {"mute": "toggle"})["mute"] is False
    assert supervisor.request("/api/mute", {})["mute"] is True
    assert supervisor.request("/api/power", {"on": False})["enabled"] is False
    assert supervisor.request("/api/power", {"on": "toggle"})["enabled"] is True
    status = supervisor.request("/api/status")
    assert status["volume"] == -15 and [e["device"] for e in status["engines"]] == ["LG TV (HDMI)", "USB DAC"]
    # another website cannot turn the volume up: a form post is refused
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/volume", data=b'{"value": 0}',
                                 headers={"Content-Type": "text/plain"})
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(req)
    assert supervisor.request("/api/status")["volume"] == -15
    supervisor.stop()
    thread.join(10)
    assert not thread.is_alive() and not (tmp_path / "engine.json").exists()
    assert all(p.code is not None for p in world.by_port.values())  # the engines were stopped too
    assert supervisor.request("/api/status") is None


def test_stop_waits_until_the_supervisor_has_closed(tmp_path, monkeypatch):
    """engine.json goes first; the supervisor still closes its API and its tray icon. The
    installer ends every roomfix.exe right after stopping it: not one halfway through."""
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    info = tmp_path / "engine.json"
    waited = []
    monkeypatch.setattr(engine, "wait_exit", lambda pid, timeout: waited.append(pid) or True)

    def quits(path, body=None, timeout=1.5):
        assert path == "/api/quit"
        info.unlink()
        return {"ok": True}

    monkeypatch.setattr(supervisor, "request", quits)
    for pid in (4242, os.getpid()):  # (one in this very process is a test's thread)
        info.write_text(json.dumps({"port": 1, "pid": pid, "started": time.time()}))
        supervisor.stop()
    assert waited == [4242]
    # one that does not answer is dismissed as before, without waiting for its process
    monkeypatch.setattr(supervisor, "request", lambda *args, **kwargs: None)
    info.write_text(json.dumps({"port": 1, "pid": 4243, "started": time.time()}))
    supervisor.stop(timeout=0.2)
    assert waited == [4242] and not info.exists()


@pytest.mark.skipif(os.name != "nt", reason="waits for a Windows process")
def test_stop_returns_once_the_supervisor_process_has_ended(tmp_path, monkeypatch):
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    monkeypatch.setattr(engine, "WINDOWS", True)  # (a demo App earlier in the run switched it off)
    info = tmp_path / "engine.json"
    # a stand-in supervisor: removes engine.json, then takes a second to close
    script = ("import pathlib, sys, time\n"
              "time.sleep(0.3)\n"
              "for _ in range(50):\n"
              "    try:\n"
              "        pathlib.Path(sys.argv[1]).unlink(); break\n"
              "    except PermissionError:\n"
              "        time.sleep(0.02)\n"
              "time.sleep(1.0)\n")
    child = subprocess.Popen([sys.executable, "-c", script, str(info)])
    try:
        info.write_text(json.dumps({"port": 1, "pid": child.pid, "started": time.time()}))
        monkeypatch.setattr(supervisor, "request", lambda *args, **kwargs: {"ok": True})
        supervisor.stop()
        assert child.poll() == 0 and not info.exists()
    finally:
        child.kill()
        child.wait()


PHONE_HOST = "living-room-pc.tail1234.ts.net"  # what `tailscale serve` passes on from the phone


def test_only_this_computer_and_its_tailscale_name_are_served():
    for host in ("127.0.0.1", "127.0.0.1:8136", "localhost", "LOCALHOST:8136", PHONE_HOST,
                 PHONE_HOST + ":443", PHONE_HOST.upper(), PHONE_HOST + "."):
        assert supervisor.allowed_host(host), host
    # a website that points its own name at 127.0.0.1 (DNS rebinding) sends its own name
    for host in (None, "", "evil.example", "127.0.0.1.evil.example", "localhost.evil.example",
                 PHONE_HOST + ".evil.example", "evil.example/.ts.net", "ts.net", ".ts.net", "a_b.ts.net",
                 "192.168.1.20:8136", "[::1]:8136", "127.0.0.1:8136:1", PHONE_HOST + ":http", " 127.0.0.1"):
        assert not supervisor.allowed_host(host), host
    assert supervisor.local_host("127.0.0.1:8136") and supervisor.local_host("localhost")
    assert not supervisor.local_host(PHONE_HOST)


def _serve(tmp_path, monkeypatch, make=setup):
    """A supervisor with its API, and a way to call it under any Host name."""
    world, sup = make(tmp_path, monkeypatch)
    thread = threading.Thread(target=supervisor.run, args=(sup, 0), daemon=True)
    thread.start()
    for _ in range(50):
        if supervisor.request("/api/status"):
            break
        time.sleep(0.1)
    port = json.loads((tmp_path / "engine.json").read_text())["port"]

    def call(path, body=None, host=PHONE_HOST, kind="application/json"):
        """(HTTP status, content type, reply)"""
        data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                     headers={"Host": host, "Content-Type": kind})
        try:
            with urllib.request.urlopen(req, timeout=5) as reply:
                code, kind, raw = reply.status, reply.headers["Content-Type"], reply.read()
        except urllib.error.HTTPError as exc:
            code, kind, raw = exc.code, exc.headers["Content-Type"], exc.read()
        return code, kind, json.loads(raw) if kind == "application/json" else raw

    return world, sup, thread, call


def test_phone_page_works_through_tailscale_serve(tmp_path, monkeypatch):
    world, sup, thread, call = _serve(tmp_path, monkeypatch)
    try:
        for host in ("127.0.0.1", PHONE_HOST):
            code, kind, page = call("/", host=host)
            assert code == 200 and kind.startswith("text/html") and b"/api/volume" in page
        code, _, manifest = call("/manifest.webmanifest")
        assert code == 200 and json.loads(manifest)["start_url"] == "/"
        for icon in json.loads(manifest)["icons"]:  # installable on the home screen
            code, kind, png = call(icon["src"])
            assert code == 200 and kind == "image/png" and png[:4] == b"\x89PNG"
        code, _, status = call("/api/status")
        assert code == 200 and status["enabled"] is True and len(status["engines"]) == 2
        assert call("/nothing")[0] == 404 and call("/../supervisor.py")[0] == 404
        # nothing at all for a website that points its own name at this computer
        assert call("/", host="evil.example")[0] == 403
        assert call("/api/status", host="evil.example")[0] == 403
    finally:
        supervisor.stop()
        thread.join(10)


def test_phone_api_is_idempotent_and_tells_the_tray(tmp_path, monkeypatch):
    world, sup, thread, call = _serve(tmp_path, monkeypatch)
    told = []
    sup.listeners.append(lambda: told.append(sup.status()["volume"]))
    try:
        # the same request twice (the phone sends it again when the network dropped the
        # reply) gives the same result: absolute volume, mute on or off
        for _ in range(2):
            assert call("/api/volume", {"value": -25})[2]["volume"] == -25
            assert call("/api/mute", {"mute": True})[2]["mute"] is True
        code, _, status = call("/api/volume", {"value": -23, "unmute": True})  # "+" on the phone
        assert code == 200 and status["volume"] == -23 and status["mute"] is False
        assert call("/api/volume", {"value": -25})[2]["mute"] is False  # "−" leaves mute alone
        assert call("/api/power", {"on": False})[2]["enabled"] is False
        assert call("/api/power", {"on": True})[2]["enabled"] is True
        assert told == [-25, -25, -25, -25, -23, -25, -25, -25]  # the tray shows every change
        assert call("/api/restart", {})[0] == 200
        assert sup._restart is True
        del told[:]
        # refused, and nothing changes:
        assert call("/api/volume", {"value": 0}, host="evil.example")[0] == 403  # another website
        assert call("/api/volume", b'{"value": 0}', kind="text/plain")[0] == 403  # a form post
        assert call("/api/volume", b'{"value": NaN}')[0] == 400
        assert call("/api/volume", {"value": True})[0] == 400
        assert call("/api/volume", {"value": "loud"})[0] == 400
        assert call("/api/volume", {})[0] == 400
        assert call("/api/volume", [0])[0] == 400
        assert call("/api/mute", {"mute": "yes"})[0] == 400
        assert call("/api/power", {"on": "off"})[0] == 400
        assert call("/api/quit", {})[0] == 403  # the phone could not start it again
        status = call("/api/status")[2]
        assert status["volume"] == -25 and status["mute"] is False and status["enabled"] is True
        assert told == [] and thread.is_alive()
    finally:
        supervisor.stop()  # from this computer it may quit
        thread.join(10)
    assert not thread.is_alive()


def test_source_is_switched_from_the_phone(tmp_path, monkeypatch):
    world, sup, thread, call = _serve(tmp_path, monkeypatch, setup_tv)
    told = []
    sup.listeners.append(lambda: told.append(sup.status()["source"]))
    try:
        code, _, page = call("/")
        assert code == 200 and b"/api/source" in page
        for _ in range(2):  # sent again after a lost reply: the same result
            code, _, status = call("/api/source", {"name": "tv_app"})
            assert code == 200 and status["source"] == "tv_app"
        assert call("/api/status")[2]["sources"] == {"pc": "PC", "tv_app": "TV App"}
        assert call("/api/source", {"name": "pc"})[2]["source"] == "pc"
        assert told == ["tv_app", "tv_app", "pc"]  # the tray shows it
        del told[:]
        for bad in ({}, {"name": 1}, {"name": "radio"}, {"name": None}):
            assert call("/api/source", bad)[0] == 400, bad
        assert call("/api/source", {"name": "tv_app"}, host="evil.example")[0] == 403
        assert call("/api/source", b'{"name": "tv_app"}', kind="text/plain")[0] == 403
        assert call("/api/status")[2]["source"] == "pc" and told == []
    finally:
        supervisor.stop()
        thread.join(10)


@pytest.mark.skipif(os.name != "nt", reason="the notification area is a Windows thing")
def test_tray_menu_switches_the_source(tmp_path, monkeypatch):
    from roomfix import tray
    world, sup = setup_tv(tmp_path, monkeypatch)
    sup.set_keys(False)  # leave the volume keys of this computer alone
    icon = tray.Tray(sup)
    icon.start()
    try:
        assert icon.ready.wait(10) and icon.hwnd
        shown = {}
        icon.u.AppendMenuW = lambda menu, flags, ident, text: shown.update({text: (ident, flags)}) or 1
        icon.u.TrackPopupMenu = lambda *args: shown[tray.SOURCE_ITEMS["tv_app"]][0]  # the user picks TV App
        icon._menu()
        assert sup.status()["source"] == "tv_app" and icon.osd_text == "Source: TV App"
        assert shown[tray.SOURCE_ITEMS["pc"]][1] & tray.MF_CHECKED  # (it was PC when the menu opened)
        icon.u.TrackPopupMenu = lambda *args: 0  # closed without a choice
        icon._menu()
        assert shown[tray.SOURCE_ITEMS["tv_app"]][1] & tray.MF_CHECKED
    finally:
        icon.close()


def test_tray_menu_has_no_source_without_tv_app(tmp_path, monkeypatch):
    from roomfix import tray
    _, sup = setup(tmp_path, monkeypatch)
    assert tray.source_name(sup.status()) == "" and tray.summary(sup.status())[1].startswith("roomfix: ")


def test_api_keeps_its_port_for_tailscale_serve(tmp_path, monkeypatch):
    handler = supervisor._handler(setup(tmp_path, monkeypatch)[1])
    port = supervisor._free_ports(1)[0]
    holder = socket.socket()
    holder.bind(("127.0.0.1", port))  # the supervisor before this one, still closing
    threading.Timer(0.4, holder.close).start()
    server = supervisor._bind(handler, port, tries=40, pause=0.05)
    assert server.server_address[1] == port  # waited for it
    other = supervisor._bind(handler, port, tries=2, pause=0)  # taken for good: any free port
    assert other.server_address[1] not in (0, port)
    server.server_close()
    other.server_close()


def test_status_is_asked_again_when_the_connection_is_reset(tmp_path, monkeypatch):
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    (tmp_path / "engine.json").write_text(json.dumps({"port": 8136, "pid": 1, "started": time.time()}))
    calls = []

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b'{"volume": -3}'

    def urlopen(req, timeout=None):
        calls.append(req.data)
        if len(calls) < 3:
            raise urllib.error.URLError(ConnectionResetError(10054, "reset by a network filter"))
        return Reply()

    monkeypatch.setattr(supervisor.urllib.request, "urlopen", urlopen)
    assert supervisor.request("/api/status") == {"volume": -3}
    assert len(calls) == 3
    del calls[:]
    assert supervisor.request("/api/mute", {}) is None  # a toggle is not sent twice
    assert len(calls) == 1 and (tmp_path / "engine.json").exists()


def test_roomfix_page_shows_and_sets_the_volume(tmp_path, monkeypatch):
    world, sup = setup(tmp_path, monkeypatch)
    threading.Thread(target=supervisor.run, args=(sup, 0), daemon=True).start()
    from roomfix.server import App, serve
    app = App(demo=True)
    monkeypatch.setattr(engine, "WINDOWS", True)  # as on a real computer with engines running
    monkeypatch.setattr(engine, "camilla_running", lambda: True)
    server = serve(app, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(path, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}{path}",
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={"X-Roomfix": "1"})
        return json.loads(urllib.request.urlopen(req).read())

    for _ in range(50):
        if call("/api/state")["playback"]:
            break
        time.sleep(0.1)
    state = call("/api/volume", {"value": -18})["state"]
    assert state["playback"]["volume"] == -18 and len(state["playback"]["engines"]) == 2
    assert call("/api/mute", {"mute": True})["state"]["playback"]["mute"] is True
    assert call("/api/source", {"name": "pc"})["state"]["playback"]["source"] == "pc"
    supervisor.stop()
    assert call("/api/state")["playback"] is None
    with pytest.raises(urllib.error.HTTPError):
        call("/api/volume", {"value": -18})
    server.shutdown()


def test_real_engine_is_restarted_and_obeys_the_volume(tmp_path, monkeypatch):
    exe = os.environ.get("CAMILLADSP") or shutil.which("camilladsp")
    if not exe:
        pytest.skip("camilladsp binary not available")
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    monkeypatch.setattr(engine, "_exe", lambda: exe)
    path = tmp_path / "camilladsp.yml"
    path.write_text(yaml.safe_dump({"devices": {
        "samplerate": 48000, "chunksize": 1024,
        "capture": {"type": "SignalGenerator", "channels": 2, "signal": {"type": "Sine", "freq": 1000, "level": -40}},
        "playback": {"type": "File", "channels": 2, "format": "S16_LE", "filename": os.devnull}}}))
    sup = supervisor.Supervisor([path])
    sup.set_volume(value=-33)
    try:
        def wait(done):
            for _ in range(100):
                sup.check()
                if done():
                    return True
                time.sleep(0.2)
        port = sup.engines[0].port
        volume = lambda: (engine._request(port, "GetVolume") or {}).get("value")
        # (without a sound device CamillaDSP stays "starting", but it lives and answers)
        alive = lambda: statuses(sup)[0] in ("starting", "running") and volume() is not None
        assert wait(alive)
        assert volume() == -33  # started at the stored volume
        sup.set_volume(value=-21)
        assert volume() == -21
        first = sup.engines[0].proc
        first.kill()
        first.wait(5)
        assert wait(lambda: alive() and sup.engines[0].proc is not first)
        assert volume() == -21
        log = path.with_suffix(".log").read_text(errors="replace")
        assert "Lost connection" not in log  # asking the engine does not fill its log
    finally:
        sup.stop()
    assert sup.engines[0].proc is None


def test_real_engine_whose_port_is_taken_gets_another(tmp_path, monkeypatch):
    exe = os.environ.get("CAMILLADSP") or shutil.which("camilladsp")
    if not exe:
        pytest.skip("camilladsp binary not available")
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    monkeypatch.setattr(engine, "_exe", lambda: exe)
    monkeypatch.setattr(supervisor, "HUNG_S", 1.0)
    path = tmp_path / "camilladsp.yml"
    path.write_text(yaml.safe_dump({"devices": {
        "samplerate": 48000, "chunksize": 1024,
        "capture": {"type": "SignalGenerator", "channels": 2, "signal": {"type": "Sine", "freq": 1000, "level": -40}},
        "playback": {"type": "File", "channels": 2, "format": "S16_LE", "filename": os.devnull}}}))
    sup = supervisor.Supervisor([path])
    taken = sup.engines[0].port
    holder = socket.socket()
    holder.bind(("127.0.0.1", taken))
    holder.listen()
    try:
        end = time.monotonic() + 30
        while time.monotonic() < end and not (sup.engines[0].port != taken and statuses(sup)[0] != "waiting"
                                              and engine._request(sup.engines[0].port, "GetState")):
            sup.check()
            time.sleep(0.2)
        assert sup.engines[0].port != taken
        assert engine._request(sup.engines[0].port, "GetState") is not None
    finally:
        sup.stop()
        holder.close()


# ---- saved corrections: switching without stopping ---------------------------
def other_processing(files, gain=-3.0):
    """The same output devices, other filters: as a different correction would be."""
    for path in files:
        conf = yaml.safe_load(path.read_text())
        conf["filters"] = {"g": {"type": "Gain", "parameters": {"gain": gain}}}
        path.write_text(yaml.safe_dump(conf))


def test_new_configuration_is_taken_up_without_stopping(tmp_path, monkeypatch):
    world, sup = setup(tmp_path, monkeypatch)
    sup.set_volume(value=-30)
    world.run(sup, 3)
    procs = [e.proc for e in sup.engines]
    other_processing(sup.files)
    del world.sent[:]
    sup.reload()
    assert sorted(world.reloaded) == sorted(e.port for e in sup.engines)
    world.run(sup, 3)
    assert [e.proc for e in sup.engines] == procs and len(world.spawned) == 2  # nothing stopped or started
    assert {(port, json.dumps(cmd)) for port, cmd in world.sent} >= {(e.port, '{"SetVolume": -30.0}') for e in sup.engines}
    # a saved correction names a device as it was called then: today's name goes in first
    world.outputs[0] = "2 - LG TV (HDMI)"
    sup.reload()
    assert yaml.safe_load(sup.files[0].read_text())["devices"]["playback"]["device"] == "2 - LG TV (HDMI)"
    assert len(world.reloaded) == 4 and len(world.spawned) == 2
    # an engine that refuses the new file is started again, with it
    world.reload_ok = False
    sup.reload()
    world.run(sup, 3)
    assert len(world.spawned) == 4 and statuses(sup) == ["running", "running"]


def test_other_output_devices_start_the_engines_anew(tmp_path, monkeypatch):
    world, sup = setup(tmp_path, monkeypatch)
    world.run(sup, 3)
    (tmp_path / "camilladsp_2.yml").unlink()  # say the subwoofer is now on the DAC's own channel
    sup.reload()
    world.run(sup, 3)
    assert world.running() == ["LG TV (HDMI)"] and len(sup.engines) == 1 and not world.clashes
    with pytest.raises(ValueError):
        sup.reload(files=[])  # nothing applied: nothing to reload


def test_saved_correction_is_switched_from_the_phone(tmp_path, monkeypatch):
    from roomfix import corrections
    world, sup, thread, call = _serve(tmp_path, monkeypatch)
    told = []
    sup.listeners.append(lambda: told.append(sup.status()["correction"]))
    try:
        earlier = corrections.presets()[0]["id"]  # what was applied: kept the first time
        other_processing(sup.files)
        movie = corrections.record(corrections.live_files(), name="Movie")
        corrections.use(earlier)
        code, _, status = call("/api/status")
        assert [(c["name"], c["active"]) for c in status["corrections"]] == [("Movie", False),
                                                                              ("Earlier correction", True)]
        for _ in range(2):  # sent again when the reply was lost: the same
            code, _, status = call("/api/correction", {"id": movie})
            assert code == 200 and status["correction"] == movie
            assert [c["active"] for c in status["corrections"]] == [True, False]
        assert "filters" in yaml.safe_load((tmp_path / "camilladsp.yml").read_text())
        assert len(world.reloaded) == 4 and len(world.spawned) == 2  # (no engine stopped)
        assert told == [movie, movie] and sup.switched[0] == movie  # the tray says which
        for bad in ({"id": "../settings"}, {"id": 5}, {}):
            assert call("/api/correction", bad)[0] == 400
        assert call("/api/correction", {"id": earlier}, host="evil.example")[0] == 403
        assert call("/api/status")[2]["correction"] == movie
    finally:
        supervisor.stop()
        thread.join(10)


@pytest.mark.skipif(os.name != "nt", reason="the notification area is a Windows thing")
def test_tray_menu_switches_the_saved_correction(tmp_path, monkeypatch):
    from roomfix import corrections, tray
    world, sup = setup(tmp_path, monkeypatch)
    sup.set_keys(False)  # leave the volume keys of this computer alone
    corrections.ensure()
    earlier = corrections.active()
    other_processing(sup.files)
    corrections.record(corrections.live_files())  # in use, without a name
    icon = tray.Tray(sup)
    icon.start()
    try:
        assert icon.ready.wait(10) and icon.hwnd
        shown = {}
        icon.u.AppendMenuW = lambda menu, flags, ident, text: shown.update({text: (ident, flags)}) or 1
        icon.u.TrackPopupMenu = lambda *args: shown["Earlier correction"][0]  # the user picks the preset
        icon._menu()
        assert "Unnamed (in use)" in shown and shown["Unnamed (in use)"][1] & tray.MF_CHECKED
        for _ in range(50):
            if sup.status()["correction"] == earlier and icon.osd_text == "Correction: Earlier correction":
                break
            time.sleep(0.05)
        assert sup.status()["correction"] == earlier and icon.osd_text == "Correction: Earlier correction"
        corrections.rename(earlier, "")  # no presets left: no menu for them
        shown.clear()
        icon.u.TrackPopupMenu = lambda *args: 0
        icon._menu()
        assert "Saved corrections" not in shown
    finally:
        icon.close()


def test_apply_reloads_running_engines_and_keeps_the_old_files_when_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    monkeypatch.setattr(engine, "WINDOWS", True)
    monkeypatch.setattr(engine, "_download", lambda: None)
    monkeypatch.setattr(engine, "_startup_file", lambda: tmp_path / "roomfix.lnk")
    monkeypatch.setattr(engine, "_legacy_startup_file", lambda: tmp_path / "roomfix.vbs")
    if sys.platform != "win32":
        monkeypatch.setattr(engine, "_write_startup", lambda path=None: (tmp_path / "roomfix.lnk").write_bytes(b"lnk"))
    monkeypatch.setattr(engine, "camilla_stop", lambda: pytest.fail("the engines were stopped"))
    running = {"enabled": True, "source": "pc", "engines": [{"device": "DAC", "status": "running", "detail": ""}]}
    monkeypatch.setattr(supervisor, "reload", lambda: running)
    checked = []
    monkeypatch.setattr(engine, "_check", lambda files: checked.extend(p.name for p in files))
    cfg = dict(engine.config.DEFAULT, capture_device="CABLE Output", output_device="DAC")
    files = {tmp_path / "camilladsp.yml": "new: 1\n"}
    monkeypatch.setattr(engine, "engine_files", lambda *args: files)
    (tmp_path / "camilladsp.yml").write_text("old: 1\n")
    (tmp_path / "camilladsp_2.yml").write_text("old: 2\n")
    written = []
    assert engine.apply(cfg, None, written=written.extend) == "Correction is active (CamillaDSP)."
    assert checked == ["camilladsp.yml.new"]  # checked before it replaced anything
    assert written == list(files) and sorted(p.name for p in engine._yamls()) == ["camilladsp.yml"]
    assert (tmp_path / "camilladsp.yml").read_text() == "new: 1\n" and (tmp_path / "roomfix.lnk").exists()

    def refuse(paths):
        raise RuntimeError("CamillaDSP rejected the configuration")
    monkeypatch.setattr(engine, "_check", refuse)
    files = {tmp_path / "camilladsp.yml": "broken\n", tmp_path / "camilladsp_2.yml": "broken\n"}
    with pytest.raises(RuntimeError, match="rejected"):
        engine.apply(cfg, None)
    assert (tmp_path / "camilladsp.yml").read_text() == "new: 1\n"  # what plays is left alone
    assert sorted(p.name for p in tmp_path.iterdir() if ".new" in p.name) == []


def test_page_from_the_tray_has_no_window_and_closes_when_idle():
    from roomfix import __main__
    exe, *args = supervisor.command(page=True)
    assert args[-1] == "--from-tray"
    if os.name == "nt":
        assert os.path.basename(exe).lower() == "pythonw.exe"  # no console window

    class App:
        job, seen = {"running": True}, time.monotonic() - 3600

    class Server:
        closed = False

        def shutdown(self):
            Server.closed = True

    app = App()
    done = threading.Thread(target=__main__._close_when_idle, args=(Server(), app, 0.2, 0.05), daemon=True)
    done.start()
    time.sleep(0.3)
    assert not Server.closed  # a measurement runs
    app.job = {"running": False}
    app.seen = time.monotonic()
    time.sleep(0.1)
    assert not Server.closed  # the page asked a moment ago
    done.join(2)
    assert Server.closed


def test_real_engine_takes_up_a_new_configuration_without_stopping(tmp_path, monkeypatch):
    exe = os.environ.get("CAMILLADSP") or shutil.which("camilladsp")
    if not exe:
        pytest.skip("camilladsp binary not available")
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    monkeypatch.setattr(engine, "_exe", lambda: exe)
    path = tmp_path / "camilladsp.yml"
    path.write_text(yaml.safe_dump({"devices": {
        "samplerate": 48000, "chunksize": 1024,
        "capture": {"type": "SignalGenerator", "channels": 2, "signal": {"type": "Sine", "freq": 1000, "level": -40}},
        "playback": {"type": "File", "channels": 2, "format": "S16_LE", "filename": os.devnull}}}))
    sup = supervisor.Supervisor([path])
    sup.set_volume(value=-27)
    try:
        port = sup.engines[0].port
        for _ in range(100):
            sup.check()
            if engine._request(port, "GetVolume"):
                break
            time.sleep(0.2)
        first = sup.engines[0].proc
        other_processing([path], gain=-7.5)
        sup.reload(files=[path])
        config = yaml.safe_load(engine._ws(port, "GetConfig"))
        assert config["filters"]["g"]["parameters"]["gain"] == -7.5
        assert sup.engines[0].proc is first and first.poll() is None  # the same process, still running
        assert engine._ws(port, "GetVolume") == -27
        # a file CamillaDSP refuses: the engine keeps what it had until it is started again
        path.write_text("devices: nonsense\n")
        sup.reload(files=[path])
        assert sup.engines[0].proc is None
    finally:
        sup.stop()


def test_supervisor_api_rejects_oversized_and_negative_body(tmp_path, monkeypatch):
    world, sup = setup(tmp_path, monkeypatch)
    server = supervisor._Server(("127.0.0.1", 0), supervisor._handler(sup))
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/api/volume", body=b"{}", headers={
            "Host": f"127.0.0.1:{port}", "Content-Type": "application/json",
            "Content-Length": str(supervisor.MAX_BODY + 1)})
        assert conn.getresponse().status == 413
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/api/volume", body=b"", headers={
            "Host": f"127.0.0.1:{port}", "Content-Type": "application/json",
            "Content-Length": "-5"})
        assert conn.getresponse().status == 400
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_websocket_request_handles_extended_payload_lengths():
    import socket
    import struct
    received = []
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def peer():
        conn, _ = srv.accept()
        with conn:
            stream = conn.makefile("rb")
            while stream.readline().strip():
                pass
            conn.sendall(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")
            hdr = stream.read(2)
            size = hdr[1] & 0x7F
            if size == 126:
                size = struct.unpack(">H", stream.read(2))[0]
            mask = stream.read(4)
            data = bytes(b ^ mask[i % 4] for i, b in enumerate(stream.read(size)))
            received.append(json.loads(data))
            reply = json.dumps({"Echo": {"result": "Ok", "value": "x" * 200}}).encode()
            conn.sendall(bytes([0x81, 126]) + struct.pack(">H", len(reply)) + reply)

    t = threading.Thread(target=peer, daemon=True)
    t.start()
    try:
        big = {"LongCommand": "a" * 200}
        res = engine._request(port, big)
        assert res == {"result": "Ok", "value": "x" * 200}
        assert received == [big]
    finally:
        t.join(2)
        srv.close()


def test_camilladsp_download_verifies_sha256(tmp_path, monkeypatch):
    import io
    import zipfile
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("camilladsp.exe", b"tampered-binary")

    class FakeResp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr(engine.urllib.request, "urlopen", lambda *a, **kw: FakeResp(buf.getvalue()))
    with pytest.raises(RuntimeError, match="SHA-256"):
        engine._download()
    assert not engine._exe().exists()
    assert not list(tmp_path.glob("*.new"))


def test_paused_stops_waiting_supervisor(tmp_path, monkeypatch):
    import copy
    from roomfix import config
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    monkeypatch.setattr(engine, "WINDOWS", True)
    monkeypatch.setattr(engine, "camilla_running", lambda: False)
    monkeypatch.setattr(supervisor, "request", lambda path, *a, **kw: {"engines": []})
    events = []
    monkeypatch.setattr(engine, "camilla_stop", lambda: events.append("stop"))
    monkeypatch.setattr(engine, "correction_start", lambda: events.append("start"))
    cfg = copy.deepcopy(config.DEFAULT)
    with engine.paused(cfg):
        assert events == ["stop"]
    assert events == ["stop", "start"]


def test_startup_shortcut_migrates_legacy_vbs_and_syncs_autostart(tmp_path, monkeypatch):
    import copy
    from roomfix import config
    if sys.platform != "win32":
        pytest.skip("Windows shortcut test")
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    lnk, vbs = tmp_path / "roomfix.lnk", tmp_path / "roomfix.vbs"
    monkeypatch.setattr(engine, "WINDOWS", True)
    monkeypatch.setattr(engine, "_startup_file", lambda: lnk)
    monkeypatch.setattr(engine, "_legacy_startup_file", lambda: vbs)
    (tmp_path / "camilladsp.yml").write_text("title: roomfix\n")
    vbs.write_text("old vbs\n")
    engine.startup_here()
    assert lnk.exists() and not vbs.exists()
    assert (tmp_path / "roomfix.ico").exists()
    cfg = copy.deepcopy(config.DEFAULT)
    cfg["autostart"] = False
    engine.sync_autostart(cfg)
    assert not lnk.exists()
    cfg["autostart"] = True
    engine.sync_autostart(cfg)
    assert lnk.exists()


def test_bypass_keeps_running_supervisor_alive(tmp_path, monkeypatch):
    import copy
    from roomfix import config
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    monkeypatch.setattr(engine, "WINDOWS", True)
    calls = []
    monkeypatch.setattr(supervisor, "request", lambda path, body=None, **kw: calls.append((path, body)) or {"enabled": False})
    monkeypatch.setattr(engine, "camilla_stop", lambda: pytest.fail("supervisor should stay running"))
    msg = engine.bypass(copy.deepcopy(config.DEFAULT))
    assert calls == [("/api/power", {"on": False})]
    assert "off" in msg.lower()


def test_session_settle_cancels_immediately():
    from roomfix import measure
    cancel = threading.Event()
    sess = engine.session([], cancel=cancel)
    sess.ports = {"DAC": 0}
    cancel.set()
    t0 = time.monotonic()
    with pytest.raises(measure.Cancelled):
        sess.settle(timeout=30.0)
    assert time.monotonic() - t0 < 0.5


def test_check_update_reports_newer_and_current_versions(monkeypatch):
    import io
    from roomfix import server

    def fake_open(tag):
        body = json.dumps({"tag_name": tag, "html_url": "https://example.com/rel"}).encode()
        class Resp(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): return False
        return lambda req, timeout=6: Resp(body)

    monkeypatch.setattr(urllib.request, "urlopen", fake_open("v99.0.0"))
    res = server.check_update()
    assert res["update"] is True and res["latest"] == "99.0.0" and "99.0.0" in res["message"]
    monkeypatch.setattr(urllib.request, "urlopen", fake_open("v" + server.__version__))
    res = server.check_update()
    assert res["update"] is False and "Up to date" in res["message"]


def test_reload_mutes_and_reports_clipped_samples(tmp_path, monkeypatch):
    world, sup = setup(tmp_path, monkeypatch)
    events = []
    orig_ask = world.ask

    def spy_ask(port, cmd):
        events.append((port, cmd))
        if cmd == "GetClippedSamples":
            return {"result": "Ok", "value": 17}
        return orig_ask(port, cmd)

    sup.ask = spy_ask
    world.run(sup, 3)
    assert sup.status()["engines"][0]["clipped"] == 17
    events.clear()
    sup.reload()
    cmds = [cmd for _, cmd in events]
    assert {"SetMute": True} in cmds and "Reload" in cmds and {"SetMute": False} in cmds
    assert cmds.index({"SetMute": True}) < cmds.index("Reload") < cmds.index({"SetMute": False})
    assert sup.status()["engines"][0]["clipped"] == 0


def test_session_settle_stable_only(monkeypatch):
    sess = engine.session([])
    sess.ports = {"DAC1": 1, "DAC2": 2}
    # Startup can look steady between rate adjustments despite a large relative delay.
    seq = iter([362, 362, 376, 376, 348, 302, 162, 70, 19, -3, 8, -8, -30, -32, -31, -24])
    sess.buffers = lambda: {"DAC1": 1100, "DAC2": 1100 + next(seq)}
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    assert sess.settle(timeout=5.0, stable_only=True) is True
    assert next(seq, None) is None


@pytest.mark.parametrize(("settle", "sub_buffer", "expected"), [
    (True, None, "playback buffers near 1024 samples"),
    ("stable", 0, "steady playback buffers"),
])
def test_dual_output_measurement_skips_sweep_when_buffers_do_not_settle(monkeypatch, settle, sub_buffer, expected):
    from types import SimpleNamespace
    from roomfix.audio import Audio

    stops = []
    ticks = iter([0.0, 0.0, 1.0, 2.0, 90.0])
    monkeypatch.setattr(engine, "time", SimpleNamespace(monotonic=lambda: next(ticks), sleep=lambda _: None))
    monkeypatch.setattr(engine.session, "__enter__", lambda self: self)
    monkeypatch.setattr(engine.session, "__exit__", lambda self, *exc: stops.append(True))
    monkeypatch.setattr(engine.session, "buffers", lambda self: {"Speakers": 1024, "Sub": sub_buffer})
    audio = SimpleNamespace(system_output=lambda: "VB-CABLE", cancel=None,
                            playrec=lambda *args: pytest.fail("Played a sweep before the buffers settled"))

    with pytest.raises(TimeoutError, match=expected) as exc:
        Audio.system_playrec(audio, [], [object()], settle=settle)

    assert "Speakers: 1024 samples" in str(exc.value)
    assert ("Sub: no reading" if sub_buffer is None else "Sub: 0 samples") in str(exc.value)
    assert stops == [True]


def test_runaway_rate_watchdog_recovers_only_wedged_engine_with_cooldown(tmp_path, monkeypatch):
    """If one CamillaDSP engine gets trapped in a -5000 ppm underrun limit cycle, the
    supervisor restarts ONLY that engine while leaving the healthy engine untouched,
    ignoring startup warmup, brief recoverable spikes, active verifications, and cooldown."""
    from roomfix import monitor
    world, sup = setup(tmp_path, monkeypatch)
    world.run(sup, 2)  # starts both engines cleanly at t = 0..2
    main_eng, sub_eng = sup.engines
    main_proc_0, sub_proc_0 = main_eng.proc, sub_eng.proc
    assert main_eng.status == "running" and sub_eng.status == "running"

    def feed_timing(main_s, main_ppm, sub_s, sub_ppm):
        pair = monitor.pair(sup)
        sup.timing = (pair, {
            "timestamp": time.time(),
            "outputs": [
                {"device": main_eng.device, "samples": main_s, "rate_ppm": main_ppm},
                {"device": sub_eng.device, "samples": sub_s, "rate_ppm": sub_ppm},
            ],
        })

    # 1. During warmup (< 30 s): high startup rate_ppm must NOT trigger recovery
    world.now = 10.0
    for dt in range(0, 16, 2):
        world.now = 10.0 + dt
        feed_timing(1600, -4500.0, 1500, -4500.0)
        sup.check()
    assert main_eng.proc is main_proc_0 and sub_eng.proc is sub_proc_0

    # 2. After warmup, a brief recoverable spike (14 s at -5000 ppm on high buffer) clears without restart
    world.now = 50.0
    feed_timing(1024, 15.0, 1024, 12.0)
    sup.check()
    for dt in range(0, 15, 2):
        world.now = 52.0 + dt
        feed_timing(3500, -5000.0, 1020, 20.0)
        sup.check()
    world.now = 68.0
    feed_timing(1010, -50.0, 1020, 10.0)
    sup.check()
    assert main_eng.proc is main_proc_0 and sub_eng.proc is sub_proc_0

    # 3. Wrong-sign underrun limit cycle (samples < 1024 while commanding -5000 ppm) restarts ONLY main after 8 s
    world.now = 100.0
    feed_timing(500, -5000.0, 1018, 25.0)
    sup.check()
    assert main_eng.proc is main_proc_0
    world.now = 109.0  # > 8 s later, still wedged on main; sub is healthy
    feed_timing(450, -5000.0, 1022, 15.0)
    sup.check()
    assert main_eng.proc is not main_proc_0  # main was restarted cleanly!
    assert sub_eng.proc is sub_proc_0        # healthy sub engine was untouched!

    # 4. Cooldown (90 s): even if main is forced past warmup, no immediate re-restart inside cooldown
    main_proc_1 = main_eng.proc
    main_eng.status = "running"
    main_eng.started = world.now - 40.0
    world.now = 140.0
    feed_timing(400, -5000.0, 1020, 10.0)
    sup.check()
    world.now = 165.0
    feed_timing(400, -5000.0, 1020, 10.0)
    sup.check()
    assert main_eng.proc is main_proc_1

    # 5. Active verification guard: never restart while a verification reservation is active
    world.now = 260.0  # past 90 s cooldown
    sup._verification = {"until": world.now + 30.0}
    feed_timing(400, -5000.0, 1020, 10.0)
    sup.check()
    world.now = 285.0
    feed_timing(400, -5000.0, 1020, 10.0)
    sup.check()
    assert main_eng.proc is main_proc_1
    sup._verification = None

    # 6. Once verification ends and saturation persists >= 20 s (high buffer stuck), recovers main alone
    world.now = 300.0
    feed_timing(6600, -5000.0, 1020, 10.0)
    sup.check()
    world.now = 321.0
    feed_timing(6500, -5000.0, 1020, 10.0)
    sup.check()
    assert main_eng.proc is not main_proc_1
    assert sub_eng.proc is sub_proc_0


def test_dual_adjust_period_always_on_vs_temp_fallback(tmp_path, monkeypatch):
    """Always-on dual-DAC configs use adjust_period=10 s to integrate out packet-size noise,
    while cold temporary fallback engines (sync_configs / engine.session) use 2 s for fast settle."""
    import copy
    from roomfix import config, design, measure, sim

    assert engine.DUAL_ADJUST_PERIOD == 10
    assert engine.SYNC_ADJUST_PERIOD == 2

    cfg = copy.deepcopy(config.demo())
    cfg["capture_device"] = "CABLE Output"
    cfg["sub"] = {"enabled": True, "device": "Sub USB DAC", "channel": 0, "crossover": 100.0, "max_level_db": -12.0}
    audio = sim.SimAudio(cfg)
    meas = measure.Measurer(cfg, audio).measure()
    des = design.design(cfg, meas)
    ch = {cfg["output_device"]: 4, "Sub USB DAC": 2, "CABLE Output": 2}

    # Always-on playback configs -> DUAL_ADJUST_PERIOD (10 s)
    playback = engine.camilladsp_configs(cfg, des, ch)
    assert len(playback) == 2
    for _, conf in playback:
        assert conf["devices"]["adjust_period"] == engine.DUAL_ADJUST_PERIOD == 10

    # Cold temporary sync configs -> SYNC_ADJUST_PERIOD (2 s)
    m = measure.Measurer(cfg, audio)
    sync_cfgs = engine.sync_configs(cfg, m.ref, m.sub, -20.0, -20.0, ch)
    assert len(sync_cfgs) == 2
    for _, conf in sync_cfgs:
        assert conf["devices"]["adjust_period"] == engine.SYNC_ADJUST_PERIOD == 2

    # engine.session converts 10 s -> 2 s only in temporary measure_*.yml files without mutating playback
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    monkeypatch.setattr(engine, "_download", lambda: None)
    monkeypatch.setattr(engine, "camilla_stop", lambda: None)
    written = []

    def fake_start(files, ports, **kw):
        for path in files:
            written.append(path.read_text(encoding="utf-8"))

    monkeypatch.setattr(engine, "camilla_start", fake_start)
    with engine.session(playback):
        pass
    assert len(written) == 2
    for raw in written:
        assert yaml.safe_load(raw)["devices"]["adjust_period"] == engine.SYNC_ADJUST_PERIOD == 2
    # Original playback dicts remain at 10 s
    for _, conf in playback:
        assert conf["devices"]["adjust_period"] == engine.DUAL_ADJUST_PERIOD == 10


def test_calibration_reservation_and_failsafe_reload(tmp_path, monkeypatch):
    """Supervisor `mode='calibrate'` allows unapplied edits, blocks volume raises, rejects
    mismatched devices or muted playback, and automatically reloads PC engines from disk if
    the reservation expires without a clean end."""
    world, sup = setup(tmp_path, monkeypatch)
    world.run(sup, 3)
    sup.set_volume(value=-20)
    procs = [e.proc for e in sup.engines]

    # Rejects mismatched devices
    with pytest.raises(ValueError, match="differ from Setup"):
        sup.verification({"action": "begin", "mode": "calibrate", "devices": ["LG TV (HDMI)", "Other DAC"]})

    # Rejects muted playback
    sup.set_mute(True)
    with pytest.raises(ValueError, match="unmute"):
        sup.verification({"action": "begin", "mode": "calibrate", "devices": ["LG TV (HDMI)", "USB DAC"]})
    sup.set_mute(False)

    # Succeeds even when no active correction id is present (unapplied designs/full calibration)
    rep = sup.verification({"action": "begin", "mode": "calibrate", "devices": ["LG TV (HDMI)", "USB DAC"]})
    token = rep["token"]
    assert rep["volume"] == -20.0
    assert [o["device"] for o in rep["outputs"]] == ["LG TV (HDMI)", "USB DAC"]

    # Volume increases are silently blocked while calibrating (never raise volume!)
    assert sup.set_volume(value=-10)["volume"] == -20.0
    assert sup.set_volume(delta=2)["volume"] == -20.0
    assert sup.volume == -20.0

    # Heartbeat check keeps reservation alive without reloading
    world.now += 5.0
    chk = sup.verification({"action": "check", "mode": "calibrate", "token": token})
    assert chk["volume"] == -20.0

    # Clean end clears reservation without forcing a disk reload
    world.reloaded.clear()
    sup.verification({"action": "end", "mode": "calibrate", "token": token})
    assert sup._verification is None
    assert world.reloaded == []

    # Crash/timeout failsafe: begin again and let 10 s reservation expire without calling "end"
    sup.verification({"action": "begin", "mode": "calibrate", "devices": ["LG TV (HDMI)", "USB DAC"]})
    world.reloaded.clear()
    world.now += 15.0
    sup.check()
    assert sup._verification is None
    assert sorted(world.reloaded) == sorted([e.port for e in sup.engines])
    assert [e.proc for e in sup.engines] == procs  # engines stayed running, never restarted!

    # Lowering volume interrupts an active calibration and triggers failsafe reload too
    sup.verification({"action": "begin", "mode": "calibrate", "devices": ["LG TV (HDMI)", "USB DAC"]})
    world.reloaded.clear()
    assert sup.set_volume(value=-26)["volume"] == -26.0
    sup.check()
    assert sup._verification is None
    assert sorted(world.reloaded) == sorted([e.port for e in sup.engines])
    assert [e.proc for e in sup.engines] == procs


def test_native_rust_supervisor_lifecycle_hot_reload_and_pll_telemetry(tmp_path, monkeypatch):
    """Verify Supervisor running `engine_backend='rust'` starts one unified multi-DAC engine,
    reports hardware-clock PLL telemetry via monitor.read_pair, hot-reloads in-place without
    changing pair identity, supports /api/native_route swaps + failsafe reload, and loads
    existing CamillaDSP-saved presets seamlessly."""
    import copy
    from roomfix import corrections, monitor

    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    files = []
    for i, dev in enumerate(("LG TV (HDMI)", "USB DAC")):
        p = tmp_path / ("camilladsp.yml" if i == 0 else f"camilladsp_{i + 1}.yml")
        p.write_text(yaml.safe_dump({
            "title": "roomfix",
            "devices": {
                "samplerate": 48000, "target_level": 1024,
                "capture": {"type": "Wasapi", "channels": 2, "device": "CABLE Output"},
                "playback": {"type": "Wasapi", "channels": 2, "device": dev, "exclusive": True},
            },
            "mixers": {"in": {"channels": {"in": 2, "out": 2}, "mapping": []}},
            "filters": {},
            "pipeline": [{"type": "Mixer", "name": "in"}],
        }), encoding="utf-8")
        files.append(p)

    state = {"running": False, "gen": 0, "vol": -20.0, "mute": False, "confs": [], "swaps": [], "starts": 0}

    def fake_start(spec):
        state["starts"] += 1
        same = state["running"] and [o["device"] for o in state["confs"]] == [o["device"] for o in spec["outputs"]]
        state["running"] = True
        if not same:
            state["gen"] += 1
        state["vol"] = spec["volume_db"]
        state["mute"] = spec["mute"]
        state["confs"] = spec["outputs"]
        return 1 if same else 0

    def fake_swap(slot, conf):
        state["swaps"].append((slot, conf))
        state["confs"][slot]["config"] = conf
        return True

    def fake_vol(v, m):
        state["vol"], state["mute"] = v, bool(m)
        return True

    def fake_status():
        if not state["running"]:
            return {"running": False, "generation": state["gen"], "outputs": []}
        return {
            "running": True, "generation": state["gen"], "pid": 7777, "samplerate": 48000,
            "volume_db": state["vol"], "mute": state["mute"],
            "capture": {"device": "CABLE Output", "status": "running", "detail": "", "peak_db": -30.0,
                        "drift_ppm": 0.0, "clock_locked": True},
            "outputs": [
                {
                    "slot": i, "device": o["device"], "status": "running", "detail": "",
                    "format": "I24In32 48000Hz exclusive (480f)",
                    "samples": 1024.0 + (0.2 if i == 1 else 0.0),
                    "rate_ppm": 17.92 if i == 0 else 17.76,
                    "hw_drift_ppm": 17.92 if i == 0 else 17.76,
                    "clock_watch": dict(epoch=1, pending=False, time_s=now[0]+1, phase_time_s=now[0]+1,
                                        phase_us=(now[0]+1) * (17.92 if i == 0 else 17.76)),
                    "phase_trim_ppm": 0.0, "clock_valid": True, "clipped": 0,
                    "config_json": json.dumps(o["config"]),
                }
                for i, o in enumerate(state["confs"])
            ],
        }

    def fake_stop():
        state["running"] = False

    now = [0.0]
    sup = supervisor.Supervisor(
        files,
        outputs=lambda: ["LG TV (HDMI)", "USB DAC"],
        inputs=lambda: ["CABLE Output"],
        clock=lambda: now[0],
        engine_backend="rust",
        native_api=(fake_start, fake_swap, fake_vol, fake_status, fake_stop),
    )
    sup.check()
    st = sup.status()
    assert st["engine_backend"] == "rust"
    assert [e["status"] for e in st["engines"]] == ["running", "running"]
    assert all("I24In32" in e.get("format", "") for e in st["engines"])

    # monitor.pair + monitor.read_pair expose Kalman PLL telemetry cleanly
    p0 = monitor.pair(sup)
    assert p0 is not None and len(p0) == 2
    reading = monitor.read_pair(p0, lambda *_: pytest.fail("WebSocket sample must not be called"))
    assert reading["engine_backend"] == "rust"
    assert reading["outputs"][0]["hw_drift_ppm"] == 17.92
    assert reading["outputs"][1]["clock_valid"] is True
    assert abs(reading["buffer_difference_ms"] - 0.004) < 0.002

    # Native supervision learns from hardware telemetry across polling rounds.
    for _ in range(181):
        now[0] += 1
        sup.check()
    assert sup.status()["engines"][0]["saved_ppm"] == 17.92

    # Atomic volume update reaches native engine directly
    sup.set_volume(value=-24.0)
    assert state["vol"] == -24.0 and state["mute"] is False

    # Hot-reload keeps same generation so pair identity never resets!
    sup.reload()
    assert state["gen"] == 1
    assert monitor.pair(sup) == p0
    assert state["confs"][1]["clock_seed"]["ppm"] == 17.76

    # Calibration reservation + native_route get / buffers / swap + failsafe reload
    rep = sup.verification({"action": "begin", "mode": "calibrate", "devices": ["LG TV (HDMI)", "USB DAC"]})
    tok = rep["token"]
    assert rep["engine_backend"] == "rust"
    got = sup.native_route({"action": "get", "token": tok})
    assert len(got["outputs"]) == 2
    bufs = sup.native_route({"action": "buffers", "token": tok})["buffers"]
    assert bufs["LG TV (HDMI)"] == 1024.0
    reading = sup.native_route({"action": "reading", "token": tok})["reading"]
    assert reading["buffer_difference_ms"] == 0.004
    assert reading["outputs"][1]["rate_ppm"] == 17.76
    swapped_conf = copy.deepcopy(got["outputs"][0]["config"])
    swapped_conf["title"] = "roomfix measurement route"
    assert sup.native_route({"action": "swap", "token": tok, "configs": {"LG TV (HDMI)": swapped_conf}}) == {"ok": True}
    assert len(state["swaps"]) == 1

    # Expired reservation triggers automatic on-disk reload in sup.check()
    starts_before = state["starts"]
    now[0] += 15.0
    sup.check()
    assert sup._verification is None
    assert state["starts"] == starts_before + 1
    assert state["gen"] == 1  # hot-reloaded without restarting streams!

    # Restarting the shared native host must not stop it again for slot 1.
    starts_before = state["starts"]
    sup.restart()
    sup.check()
    assert state["running"] and state["gen"] == 2
    assert state["starts"] == starts_before + 1
    assert [o["clock_seed"]["ppm"] for o in state["confs"]] == [17.92, 17.76]
    assert monitor.pair(sup) != p0
    sup.check()
    assert state["starts"] == starts_before + 1

    # Existing CamillaDSP preset is seamlessly usable under backend="rust"
    cid = corrections.record(files, settings={"target": {}}, name="Saved Camilla preset")
    assert corrections.use(cid, backend="rust")["name"] == "Saved Camilla preset"
    sup.stop()
    assert state["running"] is False
