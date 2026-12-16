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


def test_restart_remembers_hardware_only(tmp_path):
    mem, spec, st = setup(tmp_path)
    for t in range(180):
        mem.observe(st, t)
    assert not mem.path.exists()
    mem.observe(st, 180)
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
        mem.observe(st, t + (300 if event == "sleep" and t >= 130 else 0),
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
        mem.observe(st, t)
    assert mem.saved(0, "480f") is None
    mem.write = supervisor._write_atomic
    mem.observe(st, 211)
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
