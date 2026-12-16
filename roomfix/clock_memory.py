"""Learn capture-relative hardware rates on the supervisor thread, never the audio thread."""
import hashlib
import json
import logging
import math
import statistics
import time
from collections import deque

log = logging.getLogger("roomfix.engine")
MAX_AGE = 14 * 86400
MAX_PPM = 100
MAX_STD = 5
SAVE_INTERVAL = 900


def identity(source, spec, output):
    # RoomFix identifies endpoints by their configured Windows names. A rename
    # intentionally starts a new history. Filters, volume and presets are unrelated.
    fields = [source, spec["capture"], spec["samplerate"], spec["target_level"],
              output["device"], output["channels"], output["exclusive"]]
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def usable(record, now):
    if not isinstance(record, dict):
        return False
    try:
        return (all(type(record[k]) in (int, float) and math.isfinite(record[k])
                    for k in ("saved", "ppm", "std", "count"))
                and 0 <= now - record["saved"] <= MAX_AGE
                and abs(record["ppm"]) <= MAX_PPM and 0 <= record["std"] <= MAX_STD
                and 100 <= record["count"] <= 150
                and isinstance(record["format"], str) and 0 < len(record["format"]) <= 128)
    except (KeyError, OverflowError):
        return False


class ClockMemory:
    def __init__(self, path, write):
        self.path, self.write = path, write
        self.records = {}
        self.windows = {}
        self.keys = []
        self.next_save = {}
        self.generation = None

    def prepare(self, source, spec):
        now = time.time()
        try:
            records = json.loads(self.path.read_text("utf8"))
        except (OSError, ValueError, RecursionError):
            records = {}
        self.records = {k: v for k, v in records.items() if usable(v, now)} if isinstance(records, dict) else {}
        keys = []
        for output in spec["outputs"]:
            output.pop("clock_seed", None)
            key = identity(source, spec, output)
            keys.append((key, output["device"]))
            if key in self.records:
                record = self.records[key]
                output["clock_seed"] = {"ppm": record["ppm"], "format": record["format"]}
        if keys != self.keys:
            self.windows.clear()
        self.keys = keys

    def saved(self, slot, fmt):
        keys = self.keys
        if slot >= len(keys):
            return None
        record = self.records.get(keys[slot][0])
        if usable(record, time.time()) and record["format"] == fmt:
            return record["ppm"]
        return None

    def observe(self, st, now, measuring=False):
        cap = st.get("capture") or {}
        if st.get("generation") != self.generation:
            self.generation = st.get("generation")
            self.windows.clear()
        if measuring or cap.get("status") != "running" or not cap.get("clock_locked"):
            self.windows.clear()
            return
        by_slot = {o["slot"]: o for o in st["outputs"]}
        changed = {}
        for slot, (key, name) in enumerate(self.keys):
            output = by_slot.get(slot, {})
            ppm, fmt = output.get("hw_drift_ppm"), output.get("format")
            if (output.get("device") != name or output.get("status") != "running"
                    or not output.get("clock_valid") or not fmt or output.get("swap_pending")
                    or not isinstance(ppm, (float, int)) or not abs(ppm) <= MAX_PPM
                    or abs(output.get("phase_trim_ppm", math.inf)) > 50):
                self.windows.pop(key, None)
                continue
            if key not in self.windows or self.windows[key][0] != fmt or now - self.windows[key][1][-1][0] > 3:
                self.windows[key] = (fmt, deque(maxlen=150), now)
            _, rows, start = self.windows[key]
            if rows and now - rows[-1][0] < 0.9:
                continue
            rows.append((now, ppm))
            if now - start < 180 or now < self.next_save.get(key, 0):
                continue
            # At least 100 fresh observations covering two minutes, excluding
            # the first minute of continuous lock even on a marginal clock.
            rates = [x for t, x in rows if t >= now - 120]
            if len(rates) < 100:
                continue
            self.next_save[key] = now + 30
            spread = statistics.pstdev(rates)
            mid = len(rates) // 2
            if spread > MAX_STD or abs(statistics.median(rates[:mid]) - statistics.median(rates[mid:])) > 5:
                continue
            changed[key] = dict(saved=time.time(), ppm=round(statistics.median(rates), 4),
                                std=round(spread, 4), count=len(rates), format=fmt)
        if changed:
            records = self.records | changed
            recent = sorted(records, key=lambda k: records[k]["saved"], reverse=True)[:32]
            records = {k: records[k] for k in recent}
            try:
                self.write(self.path, json.dumps(records, allow_nan=False))
            except OSError as exc:
                log.warning("Could not save clock estimates: %s", exc)
                return
            self.records = records
            for key in changed:
                self.next_save[key] = now + SAVE_INTERVAL
                log.info("Learned relative hardware drift %.2f ppm for %s", self.records[key]["ppm"],
                         self.records[key]["format"])
