"""Read-only replay of December 2026 RoomFix fixtures. Pass the archive root explicitly."""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


def local(timestamp):
    return datetime.fromtimestamp(timestamp, timezone(timedelta(hours=2))).strftime("%Y-%m-%d %H:%M:%S")


def residuals(rows, scale):
    # These are EMA endpoints. At the long reporting cadence two intervals
    # approximately cover the trailing mean of 60 one-second rate readings.
    def delta(row):
        a, b = row["outputs"]
        return b["samples"] - a["samples"]

    for before, after in zip(rows, rows[2:]):
        dt = after["timestamp"] - before["timestamp"]
        if not (59 <= dt <= 62 and before["pids"] == after["pids"]
                and before.get("outputs") and after.get("outputs")):
            continue
        a, b = after["history"]["mean_rate_ppm"]
        yield after, dt, delta(after) - delta(before) - dt * scale * (b - a)


def sweep_fit(trace):
    # Fit common-mode-cancelled level, linear trend and the steady PLL's
    # 3.5 s exponential step response. No access to raw queue or device time.
    t = np.array([x["elapsed_s"] for x in trace])
    y = np.array([x["outputs"][1]["samples"] - x["outputs"][0]["samples"] for x in trace])

    def fit(onset):
        step = 1 - np.exp(-np.maximum(t - onset, 0) / 3.5)
        design = np.column_stack([np.ones_like(t), t, step])
        params = np.linalg.lstsq(design, y, rcond=None)[0]
        return np.mean((design @ params - y)**2)**0.5, onset, params[2]

    return min(fit(ms / 1000) for ms in range(500, int(1000 * (t[-1] - 0.5))))


def replay(root):
    with np.load(next((root / "corrections").rglob("cece329dfeb51774.npz")), allow_pickle=False) as archive:
        meta = json.loads(str(archive["meta"]))
        assert meta["fs"] == 48000
        assert all(np.isfinite(archive[k]).all() for k in ("s0w0", "s1w0", "sub"))
    scale = meta["fs"] * 1e-6

    def rows(name, start, end):
        with (root / name).open(encoding="utf-8") as src:
            return [r for r in map(json.loads, src) if start <= local(r["timestamp"]) < end]

    s16 = rows("timing.log.1", "2026-12-14 16:12:54", "2026-12-14 20:25")
    s23 = rows("timing.log", "2026-12-15 20:49:14", "2026-12-15 23:52")
    found = []
    late = []
    for r, dt, frames in residuals(s16, scale):
        when = local(r["timestamp"])[-8:]
        if when in ("18:19:28", "19:25:31"):
            print(f"S16 {when}   {frames:+.2f} frames / {dt:.2f} s")
            found.append(frames)
        if r["uptime_s"] >= 7200:
            late.append(abs(frames))
    assert np.allclose(found, [47.33, 53.41], atol=0.02)
    print(f"S16 after 2 h   {sum(v >= 24 for v in late)}/{len(late)} overlapping windows >=24 frames,"
          f" median absolute {np.median(late):.2f} frames")

    windows = list(residuals(s23, scale))[::2]
    for lo, hi in [(2, 10), (10, 30), (30, 60), (60, 120), (120, 180)]:
        rates = [frames * 60 / dt for r, dt, frames in windows if lo*60 <= r["uptime_s"] < hi*60]
        print(f"S23 {lo:3}-{hi:3} min   {np.mean(rates):+.2f} frames/min ({len(rates)} windows)")
        if lo == 2:
            assert 120 < np.mean(rates) < 165
    for save in ("20:56:02", "21:11:03"):
        stamp = datetime.fromisoformat("2026-12-15T" + save + "+02:00").timestamp()
        prior = [frames for r, dt, frames in residuals(s23, scale)
                 if 0 <= stamp - r["timestamp"] <= 120]
        print(f"S23 preceding {save}   {sum(abs(x) >= 24 for x in prior)}/{len(prior)} suspect windows")
        assert any(abs(x) >= 24 for x in prior)

    with np.load(next((root / "verifications").rglob("1797361564549620.npz")), allow_pickle=False) as archive:
        right = json.loads(str(archive["sweeps"]))[1]
        assert right["direct_inject"]
        rms, onset, frames = sweep_fit(right["trace"])
    print(f"Right sweep   {onset:.3f} s, {frames:+.2f} frames, RMS {rms:.3f} frames")
    assert abs(frames - 48.35) < 0.1 and abs(onset - 3.817) < 0.01


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
