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
CLEAN_SECONDS = 120
WARMUP_SECONDS = 60


def estimate(rows):
    """Median of long-baseline slopes, in microseconds per second (ppm).

    Pair corresponding observations in each half to resist timestamp outliers.
    Also check each half independently so a real frequency change has to settle.
    """
    def slopes(block):
        half = len(block) // 2
        return [(b - a) / (end - start)
                for (start, a), (end, b) in zip(block, block[-half:])]

    mid = len(rows) // 2
    rates = slopes(rows)
    ppm = statistics.median(rates)
    spread = statistics.pstdev(rates)
    first, last = (statistics.median(slopes(part)) for part in (rows[:mid], rows[mid:]))
    if (abs(ppm) <= MAX_PPM and spread <= MAX_STD and abs(first - last) <= 5
            and max(abs(first - ppm), abs(last - ppm)) <= 5):
        return ppm, spread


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
        self.samplerate = None

    def prepare(self, source, spec):
        self.samplerate = spec["samplerate"]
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
        if (measuring or cap.get("inject_active") or cap.get("status") != "running"
                or not cap.get("clock_locked") or st.get("samplerate", self.samplerate) != self.samplerate):
            self.windows.clear()
            return
        by_slot = {o["slot"]: o for o in st["outputs"]}
        changed = {}
        for slot, (key, name) in enumerate(self.keys):
            output = by_slot.get(slot, {})
            fmt = output.get("format")
            watch = output.get("clock_watch") or {}
            stamp, phase = watch.get("phase_time_s"), watch.get("phase_us")
            current = watch.get("time_s")
            # Refuse to learn from a stale/legacy DLL, an unconfirmed edge or
            # any interval that the callback has marked discontinuous.
            if (output.get("device") != name or output.get("status") != "running"
                    or not output.get("clock_valid") or not fmt or output.get("swap_pending")
                    or watch.get("pending", True) or watch.get("injected") or watch.get("epoch") is None
                    or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (stamp, phase, current))
                    or not 0 < stamp <= current <= stamp + 0.5
                    or abs(output.get("phase_trim_ppm", math.inf)) > 50):
                self.windows.pop(key, None)
                continue
            token = (fmt, watch["epoch"], output.get("missing_frames"), cap.get("discontinuities"),
                     cap.get("pos_skips"), cap.get("dropped_frames"))
            old = self.windows.get(key)
            if (not old or old[0] != token or not 0 <= now - old[1] <= 3
                    or not 0 <= stamp - old[2][-1][0] <= 3):
                rows, start = deque(maxlen=150), stamp
            else:
                _, _, rows, start = old
                if stamp - rows[-1][0] < 0.85:
                    continue
            rows.append((stamp, phase))
            self.windows[key] = (token, now, rows, start)
            if stamp - start < WARMUP_SECONDS + CLEAN_SECONDS or now < self.next_save.get(key, 0):
                continue
            # Include the last point BEFORE the cutoff to span a full 120 s.
            while len(rows) > 1 and rows[1][0] <= stamp - CLEAN_SECONDS:
                rows.popleft()
            if len(rows) < 100 or stamp - rows[0][0] < CLEAN_SECONDS:
                continue
            self.next_save[key] = now + 30
            fit = estimate(list(rows))
            if fit is None:
                continue
            ppm, spread = fit
            changed[key] = dict(saved=time.time(), ppm=round(ppm, 4), std=round(spread, 4),
                                count=len(rows), format=fmt)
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
