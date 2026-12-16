"""Persistent hardware estimates must be optional, specific and independent of phase trim."""
import json
import time

import pytest

from roomfix import clock_memory, supervisor


def setup(tmp_path):
    mem = clock_memory.ClockMemory(tmp_path / "clock-estimates.json", supervisor._write_atomic)
    spec = dict(samplerate=48000, target_level=1024, capture=dict(device="Cable", loopback=False, channels=2),
                outputs=[dict(device=d, channels=2, exclusive=True) for d in ("TV", "USB")])
    mem.prepare("pc", spec)
    state = dict(generation=1, capture=dict(status="running", clock_locked=True),
                 outputs=[dict(device=d, slot=i, status="running", clock_valid=True, format="480f",
                               phase_trim_ppm=8, hw_drift_ppm=18+i, rate_ppm=26+i)
                          for i, d in enumerate(("TV", "USB"))])
    return mem, spec, state


def observe(mem, state, now, **kwargs):
    for output in state["outputs"]:
        stamp = now + 1
        output["clock_watch"] = dict(time_s=stamp, phase_time_s=stamp, pending=False, epoch=1,
                                     phase_us=stamp * output["hw_drift_ppm"])
    mem.observe(state, now, **kwargs)


def test_restart_remembers_hardware_only(tmp_path):
    mem, spec, st = setup(tmp_path)
    for t in range(180):
        observe(mem, st, t)
    assert not mem.path.exists()
    observe(mem, st, 180)
    assert mem.saved(0, "480f") == 18
    assert mem.saved(0, "512f") is None
    other = clock_memory.ClockMemory(mem.path, supervisor._write_atomic)
    spec["outputs"].reverse()
    spec["volume_db"] = -35
    other.prepare("pc", spec)
    assert [o["clock_seed"]["ppm"] for o in spec["outputs"]] == [19, 18]
    other.prepare("tv_app", spec)
    assert all("clock_seed" not in o for o in spec["outputs"])
    for k, v in (("samplerate", 44100), ("target_level", 2048), ("capture", {"device": "Mic"})):
        other.prepare("pc", dict(spec, **{k: v}))
        assert all("clock_seed" not in o for o in spec["outputs"])
    spec["outputs"][0]["exclusive"] = False
    other.prepare("pc", spec)
    assert "clock_seed" not in spec["outputs"][0]
    assert "clock_seed" in spec["outputs"][1]


@pytest.mark.parametrize("event", ["generation", "disconnect", "unlock", "measurement", "sleep", "noise", "trim"])
def test_learning_requires_continuity(tmp_path, event):
    mem, spec, st = setup(tmp_path)
    for t in range(200):
        if t == 130 and event == "generation":
            st["generation"] += 1
        if t == 130 and event == "disconnect":
            st["outputs"][0]["status"] = "waiting"
        if t == 131:
            st["outputs"][0]["status"] = "running"
        if event == "noise":
            st["outputs"][0]["hw_drift_ppm"] = 20 + (-1)**t * 15
        if event == "trim":
            st["outputs"][0]["phase_trim_ppm"] = 90
        st["capture"]["clock_locked"] = not (t == 130 and event == "unlock")
        observe(mem, st, t + (300 if event == "sleep" and t >= 130 else 0),
                    measuring=t == 130 and event == "measurement")
    assert mem.saved(0, "480f") is None
    if event in ("noise", "trim", "disconnect"):
        assert mem.saved(1, "480f") == 19


def test_bad_cache_or_failed_write_is_harmless(tmp_path):
    mem, spec, st = setup(tmp_path)
    key = mem.keys[0][0]
    valid = dict(saved=time.time(), ppm=18, std=1, count=120, format="480f")
    for bad in [dict(saved=1), dict(saved=time.time()+3600), dict(ppm=101), dict(std=10),
                dict(count=1), dict(ppm=float("nan")), dict(std="oops")]:
        mem.path.write_text(json.dumps({key: valid | bad}))
        mem.prepare("pc", spec)
        assert "clock_seed" not in spec["outputs"][0]
    mem.path.write_text("invalid json")
    mem.prepare("pc", spec)
    def denied(*_):
        raise OSError("read-only")
    mem.write = denied
    for t in range(181):
        observe(mem, st, t)
    assert mem.saved(0, "480f") is None
    mem.write = supervisor._write_atomic
    observe(mem, st, 211)
    assert mem.saved(1, "480f") is None  # gap resets window


def test_native_timing_separates_phase_and_integral(tmp_path):
    from roomfix.monitor import native_reading

    _, _, state = setup(tmp_path)
    state["running"] = True
    for o in state["outputs"]:
        o["samples"] = 1024
    state["outputs"][1].update(clock_valid=False, integral_trim_ppm=-3.716)
    tv, usb = native_reading(state, [(0, "TV"), (1, "USB")])["outputs"]
    assert tv["integral_trim_ppm"] == 0
    assert usb["phase_trim_ppm"] == 8
    assert usb["integral_trim_ppm"] == -3.72
    assert not usb["clock_valid"]

@pytest.mark.parametrize("event", ["epoch", "pending", "missing", "legacy", "stale", "inject",
                                   "rate_change", "format", "capture_reset", "lost_phase"])
def test_unobserved_or_dirty_interval_cannot_replace_seed(tmp_path, event):
    mem, spec, st = setup(tmp_path)
    for t in range(181):
        observe(mem, st, t)
    # New process, so the existing 15-minute write throttle cannot mask failures.
    fresh = clock_memory.ClockMemory(mem.path, supervisor._write_atomic)
    fresh.prepare("pc", spec)
    usb = st["outputs"][1]
    for t in range(240):
        watch = dict(time_s=t+1, phase_time_s=t+1, phase_us=(t+1)*-29.09, epoch=1, pending=False)
        usb.update(hw_drift_ppm=-29.09, clock_watch=watch)
        if t >= 150:
            if event == "epoch":
                watch["epoch"] += 1  # fault between polls
            if event == "pending":
                watch["pending"] = t == 150
            if event == "missing":
                usb["missing_frames"] = 48
            if event == "legacy":
                usb.pop("clock_watch")
            if event == "stale":
                watch["phase_time_s"] = 150
            if event == "inject":
                st["capture"]["inject_active"] = t == 150
            if event == "rate_change":
                st["samplerate"] = 44100
            if event == "format":
                usb["format"] = "512f"
            if event == "capture_reset":
                st["capture"]["pos_skips"] = 1
            if event == "lost_phase":
                watch["phase_us"] = None
        fresh.observe(st, t)
    fresh.prepare("pc", spec)
    assert fresh.saved(1, "480f") == 19


def test_repeated_slips_then_consistently_changed_clock(tmp_path):
    mem, spec, st = setup(tmp_path)
    usb = st["outputs"][1]
    for t in range(181):
        usb["hw_drift_ppm"] = 11.5
        observe(mem, st, t)
    assert mem.saved(1, "480f") == 11.5
    new = clock_memory.ClockMemory(mem.path, supervisor._write_atomic)
    new.prepare("pc", spec)
    for t in range(600):
        # +48 queue frames = -1000 us of playback advance. The filtered
        # hardware rate can look perfectly stable throughout a train of steps.
        usb.update(hw_drift_ppm=-29.09 if t < 300 else -16.34,
                   clock_watch=dict(epoch=1 + t//20, pending=False, time_s=t+1,
                                    phase_time_s=t+1, phase_us=11.5*t - 1000*(t//20)))
        new.observe(st, t)
    assert new.saved(1, "480f") == 11.5
    assert json.loads(mem.path.read_text())[new.keys[1][0]] == mem.records[mem.keys[1][0]]
    for t in range(600, 781):
        # A true new frequency is learned even far from the prior. Deliberately
        # leave the Kalman state and the commanded rate at unrelated values.
        usb["clock_watch"] = dict(epoch=31, pending=False, time_s=t+1, phase_time_s=t+1,
                                  phase_us=-23000 - 39*(t-600) + (t%5-2)*12)
        new.observe(st, t)
        if t < 780:
            assert new.saved(1, "480f") == 11.5
    new.prepare("pc", spec)
    assert spec["outputs"][1]["clock_seed"]["ppm"] == pytest.approx(-39., abs=0.25)


def test_frequency_change_inside_window_waits_for_stable_slope():
    rows = [(t, 11.5 * min(t, 60) - 39 * max(t-60, 0)) for t in range(121)]
    assert clock_memory.estimate(rows) is None
