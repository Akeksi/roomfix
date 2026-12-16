import json

import pytest


def test_events_are_logged_once_across_status_readers_and_generations():
    from roomfix.monitor import clock_events, native_reading

    state = dict(running=True, generation=1, outputs=[
        dict(device=d, slot=i, samples=1984, status="running") for i, d in enumerate(("TV", "USB"))])
    state["outputs"][1]["clock_watch"] = dict(time_s=120, recent_events=[
        dict(events=2, event_s=102, frames=48), dict(events=3, event_s=116, frames=-48)])
    seen = {}

    def read():
        result = native_reading(state, [(0, "TV"), (1, "USB")], include_events=True)
        return list(clock_events(result, seen, 1000))

    first = read()
    assert [row["timestamp"] for row in first] == [982, 996]
    assert first[0]["missed_events"] == 1
    assert not read()
    state["generation"] += 1
    assert read() == first


def test_event_forces_timing_row_without_shifting_30_second_schedule(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from roomfix import monitor

    class Stop:
        tick = 0

        def is_set(self):
            return self.tick > 91

        def wait(self, interval):
            self.tick += interval

    stop = Stop()
    monkeypatch.setenv("ROOMFIX_HOME", str(tmp_path))
    monkeypatch.setattr(monitor, "time", SimpleNamespace(monotonic=lambda: stop.tick,
                                                        time=lambda: 1000 + stop.tick))
    monkeypatch.setattr(monitor, "reader", lambda: (lambda *_: None, "fake"))
    outputs = [(None, 1, "TV"), (None, 2, "USB")]
    monkeypatch.setattr(monitor, "pair", lambda sup: outputs)

    def fake_read(*_):
        recent = [dict(events=1, event_s=67.2, frames=48)] if stop.tick >= 68 else []
        return dict(generation=1, outputs=[dict(device=d, samples=1984, rate_ppm=11.5,
                    clock_watch=dict(time_s=stop.tick, recent_events=recent if i else []))
                    for i, d in enumerate(("TV", "USB"))], buffer_difference_ms=0)

    monkeypatch.setattr(monitor, "read_pair", fake_read)
    monitor.run(SimpleNamespace(quit=stop, source="pc"))
    rows = [json.loads(row) for row in (tmp_path / "timing.log").read_text().splitlines()]
    assert [r["uptime_s"] for r in rows[-3:]] == [60, 68, 90]
    assert rows[-2]["clock_events"][0]["timestamp"] == pytest.approx(1067.2)
    assert "clock_events" not in rows[-1]
