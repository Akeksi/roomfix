"""Relate native clock observations to the verification sweep without controlling playback."""
import math

import numpy as np


def _legacy_step(rows):
    """Screen old dual-output EMA traces for a single step on a linear trend."""
    if len(rows) < 9 or not all(r.get("engine_backend") == "rust" for r in rows):
        return None
    t = np.array([r["elapsed_s"] for r in rows])
    gap = np.array([r["outputs"][1]["samples"] - r["outputs"][0]["samples"] for r in rows])
    base = np.column_stack([np.ones_like(t), t])
    clean = np.linalg.norm(gap - base @ np.linalg.lstsq(base, gap, rcond=None)[0])
    if clean < 3 or t[-1] < 3 or np.max(np.diff(t)) > .8:
        return None
    best = None
    for onset in np.arange(.5, t[-1]-.5, .01):
        x = np.column_stack([base, 1 - np.exp(-np.maximum(t-onset, 0) / 3.5)])
        p = np.linalg.lstsq(x, gap, rcond=None)[0]
        best = min(best or (math.inf,), (float(np.linalg.norm(gap-x@p)), float(onset), float(p[2])))
    err, onset, frames = best
    if err < .25 * clean and err < math.sqrt(len(t)) and 24 <= abs(frames) <= 240:
        return onset, frames


def analyze(sweep, fs, delays):
    trace = sweep.get("trace") or []
    playback = sweep.get("playback", {})
    spec = sweep.get("sweep") or dict(lead_frames=.3*fs, frames=3.7*fs, start_hz=15, end_hz=22000)
    lead = spec["lead_frames"] / fs
    rate = spec["frames"] / fs / math.log(spec["end_hz"] / spec["start_hz"])
    rows = [r for r in trace if "elapsed_s" in r and len(r.get("outputs") or []) == 2
            and all(o.get("samples") is not None for o in r["outputs"])]
    direct = ("inject_ack_s" in playback and "inject_request_s" in playback
              and all("qpc_s" in r for r in rows))
    # Event time refers to render, not microphone capture. Bound the fan-out
    # handoff by the injection call plus a packet/endpoint allowance.
    start = playback["inject_request_s"] if direct else 0
    end = playback["inject_ack_s"] if direct else 0
    queues = [o["samples"] for r in rows for o in r["outputs"]]
    earliest = start + (min(queues, default=0) + min(delays))/fs
    # Older direct recordings include capture startup but bypass the virtual
    # cable playback stream. These are assumptions, not timestamp guarantees.
    allowance = .06 if direct else (.25 if sweep.get("direct_inject") else .35)
    latest = end + (max(queues, default=0) + max(delays))/fs + allowance

    def at(hz):
        return lead + rate * math.log(hz / spec["start_hz"])

    window = [earliest + at(32), latest + at(200)]
    events = []
    result = {"events": events, "bass_window_s": window, "timebase": "QPC" if direct else "approximate",
              "status": "unavailable", "bass_at_risk": False, "reference_at_risk": False}
    if "anchor_samples" in sweep:
        # Keep the independent microphone coordinate. The start callback is
        # only an observation of stream readiness, not a capture sample stamp.
        result["capture_bass_frames"] = [round(at(hz)*fs + sweep["anchor_samples"]) for hz in (32, 200)]

    def add(kind, lo, hi, **detail):
        phase = ("before" if hi < window[0] else "after" if lo > window[1] else
                 "during" if lo >= window[0] and hi <= window[1] else "boundary")
        events.append(dict(kind=kind, phase=phase, interval_s=[lo, hi], **detail))
        result["bass_at_risk"] |= phase in ("during", "boundary")
        result["reference_at_risk"] |= hi >= earliest + at(500) and lo <= latest + at(2500)

    if len(rows) < 2:
        return result
    watched = all("events" in (o.get("clock_watch") or {}) for r in rows for o in r["outputs"])
    incomplete = len(rows) != len(trace)
    for prev, row in zip(rows, rows[1:]):
        lo = prev.get("request_qpc_s", prev["qpc_s"]) if direct else prev["elapsed_s"]
        hi = row["qpc_s"] if direct else row["elapsed_s"]
        if hi-lo > .85 or hi < lo:
            incomplete = True
        if prev.get("generation") != row.get("generation"):
            add("engine restart", lo, hi)
            continue
        for key in ("capture_discontinuities", "capture_pos_skips"):
            if prev.get(key) != row.get(key):
                add(key, lo, hi)
        for slot, (a, b) in enumerate(zip(prev["outputs"], row["outputs"])):
            if a.get("missing_frames") != b.get("missing_frames"):
                add("missing frames", lo, hi, slot=slot, total=b.get("missing_frames"))
            old, new = a.get("clock_watch"), b.get("clock_watch")
            if not old or not new or "events" not in old or "events" not in new:
                continue
            for key in ("reconnects", "resets", "capture_stream", "underruns", "dropped", "late_callbacks"):
                if old.get(key) != new.get(key):
                    add(key, lo, hi, slot=slot)
            first = old["events"]
            recent = [e for e in new.get("recent_events", []) if e.get("events", 0) > first and "event_s" in e]
            if new["events"] - first != len(recent):
                add("incomplete clock history", lo-.7, hi, slot=slot)
            for e in recent:
                t = e["event_s"]
                # Detection follows the actual transition by several bins.
                bounds = (t-.15, t+.15) if direct else (lo-.7, hi)
                add("clock discontinuity", *bounds, slot=slot, event_s=t,
                    frames=e.get("frames"), evidence=e.get("confidence"))
    if not watched and not events and (step := _legacy_step(rows)):
        t, frames = step
        origin = rows[0]["qpc_s"] if direct else 0
        add("possible queue step (EMA fit)", origin+t-.5, origin+t+.5, frames=frames)
    result["status"] = ("events" if events else "incomplete" if incomplete else
                        "no recorded events" if watched else "queues only")
    return result
