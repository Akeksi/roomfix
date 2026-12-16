"""Settings: defaults, storage and validation (the safety gate)."""
import copy
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

WAY_NAMES = {1: ["Full range"], 2: ["Woofer", "Tweeter"], 3: ["Woofer", "Midrange", "Tweeter"]}
PIPELINE_BACKENDS = ("camilladsp", "rust")


def is_pipeline_backend(backend):
    """Whether `backend` uses RoomFix's YAML pipeline supervisor (CamillaDSP or Native Rust)."""
    return backend in PIPELINE_BACKENDS

DEFAULT = {
    "sample_rate": 48000,
    "output_device": "",
    "input_device": "",
    "input_channel": 0,
    "mic_cal_name": "",
    "backend": "camilladsp",        # or "equalizerapo"
    "capture_device": "",           # where CamillaDSP picks up system audio
    "capture_loopback": False,
    "autostart": True,
    "fast_level": False,            # skip quiet ramp: start level search at max_level_db
    "max_level_db": -12.0,          # hard ceiling for all test signals (dBFS)
    "positions": 1,
    "speakers": [
        {"name": "Left", "input": 0, "channels": [0]},
        {"name": "Right", "input": 1, "channels": [1]},
    ],
    # one entry per way, lowest first. min_freq = lowest frequency the driver may be crossed at.
    "ways": [{"name": "Full range", "min_freq": 0}],
    "crossover": {"freqs": [], "slope": "LR4"},
    # one subwoofer for the bass of all speakers. device "" = a channel of the DAC above,
    # otherwise another output device (its different latency is measured and compensated).
    "sub": {"enabled": False, "device": "", "channel": 2, "crossover": 80.0,
            "max_level_db": None, "timing_uncertainty_ms": None, "auto_crossover": False},  # None = auto
    # "TV App" source: what the TV's own apps play, from the TV's digital (S/PDIF) output
    # into an input of the PC. device "" = not used. speakers "roomfix": the same speakers
    # and subwoofer as the PC source play it, with the whole correction. speakers "tv": the
    # speakers are the TV's own, which play at once; roomfix adds only the subwoofer, which
    # can then only be later: the measured delay is not used, and delay_ms, invert (against
    # the measured polarity) and gain_db are set by ear.
    "tv_app": {"device": "", "speakers": "roomfix", "delay_ms": 0.0, "invert": False, "gain_db": 0.0},
    "target": {
        "tilt": -0.8,               # dB per octave
        "bass_boost": 3.0,          # dB shelf below bass_freq
        "bass_freq": 100.0,
        "points": [],               # optional custom curve: [[freq, dB], ...] added on top
        "max_boost": 6.0,
        "max_cut": 12.0,
        "f_min": None,              # correction range, None = detect from the speaker
        "f_max": None,
        "natural_hf": False,        # >600 Hz: bounded (-3/+2 dB) smooth natural treble balance
        "n_filters": 12,
    },
    # changes by hand on top of the measured values: {"gain": dB, "delay_ms": ms, "invert":
    # bool} for a whole speaker, each of its drivers ("ways") and the subwoofer. They belong
    # to the measurement: a new one starts without them.
    "adjust": {"speakers": [], "sub": {}},
    "wiring_confirmed": "",
    "correction": "",  # the saved correction these settings belong to (corrections.py)
}
ADJUST_DB = (-20.0, 10.0)
ADJUST_MS = 20.0


def data_dir():
    base = os.environ.get("ROOMFIX_HOME")
    if not base:
        root = os.environ.get("APPDATA") if sys.platform == "win32" else None
        base = Path(root) / "roomfix" if root else Path.home() / ".roomfix"
    path = Path(base)
    path.mkdir(parents=True, exist_ok=True)
    return path


def replace_file(src, dst):
    """os.replace, which Windows refuses for a moment while another program reads dst."""
    for attempt in range(40):
        try:
            return os.replace(src, dst)
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.05)


def write_text(path, text):
    """Write a text file atomically via a unique sibling temp file."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.new")
    try:
        tmp.write_text(text, encoding="utf-8")
        replace_file(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class _InstanceLock:
    """OS-backed single-instance lock (released automatically if the process crashes)."""

    def __init__(self, release):
        self._release = release

    def close(self):
        if self._release is not None:
            rel, self._release = self._release, None
            try:
                rel()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def instance_lock(kind):
    """Acquire an OS-level single-instance lock for `kind` ("engine", "page", or "demo")
    scoped to `data_dir()`. Returns a lock object, or `None` if another instance already holds it."""
    digest = hashlib.sha256(str(data_dir().resolve()).lower().encode("utf-8")).hexdigest()[:16]
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateMutexW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
        k32.CreateMutexW.restype = wintypes.HANDLE
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        k32.CloseHandle.restype = wintypes.BOOL
        handle = k32.CreateMutexW(None, False, f"Local\\roomfix-{kind}-{digest}")
        err = ctypes.get_last_error()
        if not handle:
            return None
        if err == 183:  # ERROR_ALREADY_EXISTS
            k32.CloseHandle(handle)
            return None
        return _InstanceLock(lambda: k32.CloseHandle(handle))
    import fcntl
    f = open(data_dir() / f".{kind}.lock", "a+", encoding="utf-8")
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return _InstanceLock(f.close)


def load():
    cfg = copy.deepcopy(DEFAULT)
    path = data_dir() / "settings.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        cfg.update({k: v for k, v in saved.items() if k in DEFAULT})
        cfg["target"] = {**DEFAULT["target"], **cfg["target"]}
        cfg["sub"] = {**DEFAULT["sub"], **cfg["sub"]}
        cfg["tv_app"] = {**DEFAULT["tv_app"], **cfg["tv_app"]}
        cfg["adjust"] = {**DEFAULT["adjust"], **(cfg["adjust"] or {})}
    return cfg


def adjust_errors(adjust):
    """Problems with the changes by hand."""
    if not isinstance(adjust, dict):
        return ["Changes by hand must be an object."]
    items = [("Subwoofer", adjust.get("sub"))]
    for si, spk in enumerate(adjust.get("speakers") or []):
        items.append((f"Speaker {si + 1}", spk))
        for wi, way in enumerate((spk or {}).get("ways") or [] if isinstance(spk, dict) else []):
            items.append((f"Speaker {si + 1}, driver {wi + 1}", way))
    errors = []
    for name, item in items:
        if item in (None, {}):
            continue
        try:
            gain, delay = float(item.get("gain") or 0), float(item.get("delay_ms") or 0)
        except (AttributeError, TypeError, ValueError):
            errors.append(f"{name}: changes by hand must be numbers.")
            continue
        if not ADJUST_DB[0] <= gain <= ADJUST_DB[1]:
            errors.append(f"{name}: a level change must be between {ADJUST_DB[0]:+g} and {ADJUST_DB[1]:+g} dB.")
        if not -ADJUST_MS <= delay <= ADJUST_MS:
            errors.append(f"{name}: a delay change must be between -{ADJUST_MS:g} and +{ADJUST_MS:g} ms.")
    return errors


def save(cfg):
    write_text(data_dir() / "settings.json", json.dumps(cfg, indent=1))


def default_channels(n_speakers, n_ways):
    """DAC channels per speaker: all woofers first, then the next way, tweeters last.

    Windows plays ordinary stereo to channels 1 and 2 of a device. If that ever happens
    to the DAC, it must reach woofers, not tweeters. (The web UI uses the same layout.)
    """
    return [[wi * n_speakers + si for wi in range(n_ways)] for si in range(n_speakers)]


def guess_capture(inputs):
    """The virtual cable among the recording devices, or "" if there is none."""
    for word in ("cable output", "vb-audio", "virtual"):
        for dev in inputs:
            if word in dev["name"].lower():
                return dev["name"]
    return ""


def demo():
    """A stereo two-way setup for the built-in simulator."""
    cfg = copy.deepcopy(DEFAULT)
    left, right = default_channels(2, 2)
    cfg.update(
        output_device="Simulated 8-channel DAC", input_device="Simulated microphone",
        speakers=[{"name": "Left", "input": 0, "channels": left},
                  {"name": "Right", "input": 1, "channels": right}],
        ways=[{"name": "Woofer", "min_freq": 0}, {"name": "Tweeter", "min_freq": 1500}],
        crossover={"freqs": [2200], "slope": "LR4"},
    )
    return cfg


def sub(cfg):
    """The subwoofer settings, or None without a subwoofer."""
    s = cfg.get("sub") or {}
    return s if s.get("enabled") else None


def sub_device(cfg):
    """Name of the separate output device of the subwoofer, or None if it shares the DAC."""
    s = sub(cfg)
    return s["device"] if s and s["device"] and s["device"] != cfg["output_device"] else None


TV_APP_MAX_DELAY_MS = 50.0
TV_APP_SPEAKERS = ("roomfix", "tv")


def tv_app(cfg):
    """The "TV App" settings, or None when that source is not set up. With the TV's own
    speakers it needs a subwoofer: that is all roomfix adds then."""
    t = cfg.get("tv_app") or {}
    return t if t.get("device") and (sub(cfg) or t.get("speakers", "roomfix") == "roomfix") else None


def wiring_key(cfg):
    """Changes whenever the channel assignment changes, forcing a new wiring check."""
    s = sub(cfg)
    return json.dumps([cfg["output_device"], [s["channels"] for s in cfg["speakers"]]]
                      + ([[s["device"], s["channel"]]] if s else []))


def validate(cfg, n_out=None, n_sub=None):
    """Return a list of problems; an empty list means the setup is safe to use.

    n_out / n_sub: channel counts of the DAC and of a separate subwoofer device, if known.
    """
    errors = []
    ways, xo = cfg["ways"], cfg["crossover"]
    n = len(ways)
    if not 1 <= n <= 3:
        errors.append("Speakers must have 1, 2 or 3 ways.")
    if not cfg["speakers"]:
        errors.append("Add at least one speaker.")
    used = []
    for spk in cfg["speakers"]:
        if len(spk["channels"]) != n:
            errors.append(f"{spk['name']}: needs exactly {n} DAC channel(s).")
        if any(ch < 0 for ch in spk["channels"]):
            errors.append(f"{spk['name']}: DAC channels must be non-negative.")
        used += spk["channels"]
    s = sub(cfg)
    if s:
        if s["channel"] < 0:
            errors.append("Subwoofer channel must be non-negative.")
        if sub_device(cfg) is None:
            used.append(s["channel"])
        elif n_sub is not None and s["channel"] >= n_sub:
            errors.append(f"The subwoofer device only has {n_sub} channels.")
        if not 30 <= s["crossover"] <= 300:
            errors.append("Subwoofer crossover must be between 30 and 300 Hz.")
        if s["max_level_db"] is not None and not -60 <= s["max_level_db"] <= 0:
            errors.append("Maximum subwoofer test level must be between -60 and 0 dBFS.")
        if s.get("timing_uncertainty_ms") is not None:
            try:
                unc = float(s["timing_uncertainty_ms"])
            except (TypeError, ValueError):
                errors.append("Subwoofer timing uncertainty must be a number in milliseconds.")
            else:
                if not 0.0 <= unc <= 5.0:
                    errors.append("Subwoofer timing uncertainty must be between 0 and 5 ms.")
        if not is_pipeline_backend(cfg["backend"]):
            errors.append("A subwoofer requires the RoomFix Rust or CamillaDSP engine.")
        elif sub_device(cfg) and not cfg["capture_device"]:
            errors.append("Select the system audio source: it is needed to measure the delay "
                          "between the two output devices.")
    t = tv_app(cfg)
    if t:
        if t.get("speakers") not in TV_APP_SPEAKERS:
            errors.append('TV App speakers must be "roomfix" (the speakers above) or "tv" (the TV\'s own).')
        if t["device"] == cfg["capture_device"]:
            errors.append("The TV App input must be the S/PDIF input the TV is connected to, "
                          "not the system audio source.")
        if not 0 <= t["delay_ms"] <= TV_APP_MAX_DELAY_MS:
            errors.append(f"TV App subwoofer delay must be between 0 and {TV_APP_MAX_DELAY_MS:g} ms.")
        if not -20 <= t["gain_db"] <= 10:
            errors.append("TV App subwoofer level must be between -20 and +10 dB.")
    if len(set(used)) != len(used):
        errors.append("Each DAC channel can only be used once.")
    if n_out is not None and used and max(used) >= n_out:
        errors.append(f"The DAC only has {n_out} channels.")
    if len(xo["freqs"]) != n - 1:
        errors.append(f"A {n}-way speaker needs {n - 1} crossover frequencies.")
    else:
        if any(a >= b for a, b in zip(xo["freqs"], xo["freqs"][1:])) or any(f < 20 or f > 20000 for f in xo["freqs"]):
            errors.append("Crossover frequencies must be ascending and between 20 and 20000 Hz.")
        for i, f in enumerate(xo["freqs"]):
            way = ways[i + 1]
            if not way.get("min_freq") or way["min_freq"] < 20:
                errors.append(f"{way['name']}: enter the lowest safe crossover frequency of the driver.")
            elif f < way["min_freq"]:
                errors.append(f"Crossover at {f:g} Hz is below the {way['name'].lower()}'s "
                              f"safe limit of {way['min_freq']:g} Hz.")
    if xo["slope"] not in ("LR2", "LR4", "LR8"):
        errors.append("Unknown crossover slope.")
    if cfg.get("backend") not in ("camilladsp", "rust", "equalizerapo"):
        errors.append(f"Unknown playback engine: {cfg.get('backend')!r}.")
    if n > 1 and not is_pipeline_backend(cfg["backend"]):
        errors.append("Active crossovers require the RoomFix Rust or CamillaDSP engine: if Equalizer APO ever "
                      "fails to load, drivers would receive an unfiltered signal.")
    if not -60 <= cfg["max_level_db"] <= 0:
        errors.append("Maximum test level must be between -60 and 0 dBFS.")
    if not 1 <= cfg["positions"] <= 9:
        errors.append("Use 1 to 9 microphone positions.")
    return errors
