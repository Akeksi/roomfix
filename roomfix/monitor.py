"""Sample the two playback clocks independently of the supervisor's control lock."""
import ctypes
import json
import logging
import logging.handlers
import math
import sys
import time
from collections import deque
from pathlib import Path

from . import config, engine


class Reading(ctypes.Structure):
    _fields_ = [("samples", ctypes.c_double), ("rate", ctypes.c_double)]


class Sync(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in ("seconds", "differential_ppm", "weight", "gap_ms")] + [
        ("ready", ctypes.c_uint32), ("count", ctypes.c_uint32),
        ("gaps", ctypes.c_double * 5), ("near", ctypes.c_uint32 * 5),
        ("recent", (ctypes.c_double * 4) * 8), ("centered", ctypes.c_uint32)]


class HistoryEntry(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in ("now_s", "abs_gap_ms", "gap_ms", "main_ppm", "sub_ppm")]


class HistoryState(ctypes.Structure):
    _fields_ = [
        ("ring", HistoryEntry * 65),
        ("head", ctypes.c_uint32),
        ("len", ctypes.c_uint32),
        ("ready", ctypes.c_uint32),
        ("seconds", ctypes.c_double),
        ("count", ctypes.c_uint32),
        ("gap_p95_ms", ctypes.c_double),
        ("gap_rms_ms", ctypes.c_double),
        ("mean_main_ppm", ctypes.c_double),
        ("mean_sub_ppm", ctypes.c_double),
        ("steady_count", ctypes.c_uint64),
        ("long_main_ppm", ctypes.c_double),
        ("long_sub_ppm", ctypes.c_double),
        ("long_diff_ppm", ctypes.c_double),
        ("diff_m2", ctypes.c_double),
        ("long_gap_mean", ctypes.c_double),
        ("gap_m2", ctypes.c_double),
        ("long_diff_std_ppm", ctypes.c_double),
        ("long_gap_std_ms", ctypes.c_double),
    ]


class EnginePoll(ctypes.Structure):
    _fields_ = [
        ("state", ctypes.c_uint32),
        ("has_clipped", ctypes.c_uint32),
        ("clipped", ctypes.c_int64),
        ("has_peak", ctypes.c_uint32),
        ("peak_db", ctypes.c_double),
    ]


class WasapiPlayRecResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("hresult", ctypes.c_int32),
        ("frames_recorded", ctypes.c_uint32),
        ("frames_played", ctypes.c_uint32),
        ("in_discontinuities", ctypes.c_uint32),
        ("in_pos_skips", ctypes.c_uint32),
        ("in_dropped_frames", ctypes.c_uint32),
        ("in_silent_packets", ctypes.c_uint32),
        ("out_underflows", ctypes.c_uint32),
        ("in_raw_mode", ctypes.c_uint32),
        ("out_raw_mode", ctypes.c_uint32),
        ("mmcss_ok", ctypes.c_uint32),
        ("in_buf_frames", ctypes.c_uint32),
        ("out_buf_frames", ctypes.c_uint32),
        ("in_first_qpc", ctypes.c_uint64),
        ("out_start_qpc", ctypes.c_uint64),
    ]


ENGINE_STATES = {1: "Running", 2: "Starting", 3: "Inactive", 4: "Paused", 5: "Stalled"}
_LIB_CACHE = None
_LIB_LOADED = False


def _load_native():
    global _LIB_CACHE, _LIB_LOADED
    if _LIB_LOADED:
        return _LIB_CACHE
    _LIB_LOADED = True
    if sys.platform != "win32":
        return None
    folder = (Path(sys._MEIPASS) if getattr(sys, "frozen", False)
              else Path(__file__).resolve().parents[1] / "native/target/release")
    try:
        lib = ctypes.CDLL(str(folder / "roomfix_monitor.dll"))
        lib.sample.argtypes = [ctypes.c_size_t, ctypes.c_uint16]
        lib.sample.restype = Reading
        lib.sync_step_v2.argtypes = [Sync, ctypes.c_double, Reading, Reading]
        lib.sync_step_v2.restype = Sync
        if hasattr(lib, "history_step_v1"):
            lib.history_step_v1.argtypes = [
                HistoryState, ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_uint32,
            ]
            lib.history_step_v1.restype = HistoryState
        if hasattr(lib, "engine_poll_v1"):
            lib.engine_poll_v1.argtypes = [ctypes.c_size_t, ctypes.c_uint16, ctypes.c_uint32]
            lib.engine_poll_v1.restype = EnginePoll
            lib.engine_set_volume_mute_v1.argtypes = [ctypes.c_size_t, ctypes.c_uint16, ctypes.c_double, ctypes.c_uint32]
            lib.engine_set_volume_mute_v1.restype = ctypes.c_uint32
            lib.engine_command_v1.argtypes = [ctypes.c_size_t, ctypes.c_uint16, ctypes.c_uint32]
            lib.engine_command_v1.restype = ctypes.c_uint32
        if hasattr(lib, "wasapi_list_devices_v1") and hasattr(lib, "wasapi_playrec_v1"):
            lib.wasapi_list_devices_v1.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
            lib.wasapi_list_devices_v1.restype = ctypes.c_int32
            lib.wasapi_playrec_v1.argtypes = [
                ctypes.c_char_p, ctypes.c_size_t,
                ctypes.c_char_p, ctypes.c_size_t,
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ]
            lib.wasapi_playrec_v1.restype = WasapiPlayRecResult
        if hasattr(lib, "wasapi_capture_v1"):
            lib.wasapi_capture_v1.argtypes = [
                ctypes.c_char_p, ctypes.c_size_t,
                ctypes.c_uint32, ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_uint32,
            ]
            lib.wasapi_capture_v1.restype = WasapiPlayRecResult
        if hasattr(lib, "dsp_engine_start_v1"):
            lib.dsp_engine_start_v1.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
            lib.dsp_engine_start_v1.restype = ctypes.c_int32
            lib.dsp_engine_swap_pipeline_v1.argtypes = [ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
            lib.dsp_engine_swap_pipeline_v1.restype = ctypes.c_int32
            if hasattr(lib, "dsp_engine_inject_v1"):
                lib.dsp_engine_inject_v1.argtypes = [
                    ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint32,
                ]
                lib.dsp_engine_inject_v1.restype = ctypes.c_int32
                lib.dsp_engine_inject_clear_v1.argtypes = []
                lib.dsp_engine_inject_clear_v1.restype = ctypes.c_int32
            lib.dsp_engine_set_volume_mute_v1.argtypes = [ctypes.c_double, ctypes.c_int32]
            lib.dsp_engine_set_volume_mute_v1.restype = ctypes.c_int32
            lib.dsp_engine_status_v1.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
            lib.dsp_engine_status_v1.restype = ctypes.c_int32
            lib.dsp_engine_stop_v1.argtypes = []
            lib.dsp_engine_stop_v1.restype = ctypes.c_int32
            lib.dsp_engine_offline_process_v1.argtypes = [
                ctypes.c_char_p, ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
                ctypes.c_double, ctypes.c_double,
                ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
            ]
            lib.dsp_engine_offline_process_v1.restype = ctypes.c_int32
        if hasattr(lib, "osd_render_v1"):
            lib.osd_render_v1.argtypes = [
                ctypes.c_double, ctypes.c_double, ctypes.c_uint32, ctypes.c_uint32,
                ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_ubyte), ctypes.c_size_t,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.POINTER(ctypes.c_ubyte), ctypes.c_size_t,
            ]
            lib.osd_render_v1.restype = ctypes.c_int32
        if hasattr(lib, "tray_icon_rgba_v1"):
            lib.tray_icon_rgba_v1.argtypes = [
                ctypes.c_uint32, ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_ubyte), ctypes.c_size_t,
            ]
            lib.tray_icon_rgba_v1.restype = ctypes.c_int32
        _LIB_CACHE = lib
    except (OSError, AttributeError):
        _LIB_CACHE = None
    return _LIB_CACHE


def native_control():
    """Return the loaded native DLL if it provides persistent engine control FFI, else None."""
    lib = _load_native()
    return lib if (lib is not None and hasattr(lib, "engine_poll_v1")) else None


def native_wasapi():
    """Return the loaded native DLL if it provides native WASAPI audio I/O FFI, else None."""
    lib = _load_native()
    return lib if (lib is not None and hasattr(lib, "wasapi_playrec_v1")) else None


def native_dsp():
    """Return the loaded native DLL if it provides the Rust playback DSP engine FFI, else None."""
    lib = _load_native()
    return lib if (lib is not None and hasattr(lib, "dsp_engine_start_v1")) else None


def native_osd():
    """Return the loaded native DLL if it provides the Rust OSD & icon renderer, else None."""
    lib = _load_native()
    return lib if (lib is not None and hasattr(lib, "osd_render_v1")) else None


def osd_render(bar, scale, muted, accent_kind, w, h, pad, card_w, card_h, text_mask_bytes, text_rect):
    """Render premultiplied BGRA pill into `bytes` via Rust (`roomfix_monitor.dll`), or None."""
    lib = native_osd()
    if lib is None:
        return None
    n_bytes = int(w) * int(h) * 4
    out = (ctypes.c_ubyte * n_bytes)()
    if text_mask_bytes:
        m_len = len(text_mask_bytes)
        m_buf = (ctypes.c_ubyte * m_len).from_buffer_copy(text_mask_bytes)
        m_ptr = ctypes.cast(m_buf, ctypes.POINTER(ctypes.c_ubyte))
    else:
        m_len = 0
        m_ptr = ctypes.POINTER(ctypes.c_ubyte)()
    tl, tt, tr, tb = text_rect
    rc = lib.osd_render_v1(
        -1.0 if bar is None else float(bar),
        float(scale),
        1 if muted else 0,
        int(accent_kind),
        int(w), int(h), int(pad), int(card_w), int(card_h),
        m_ptr, m_len,
        int(tl), int(tt), int(tr), int(tb),
        out, n_bytes,
    )
    return bytes(out) if rc == 0 else None


def tray_icon_rgba(state_idx, size):
    """Render straight RGBA `[size, size, 4]` icon bytes via Rust, or None."""
    lib = native_osd()
    if lib is None or not hasattr(lib, "tray_icon_rgba_v1"):
        return None
    n_bytes = int(size) * int(size) * 4
    out = (ctypes.c_ubyte * n_bytes)()
    rc = lib.tray_icon_rgba_v1(int(state_idx), int(size), out, n_bytes)
    return bytes(out) if rc == 0 else None


def dsp_start(spec):
    """Start or hot-reload the native Rust multi-DAC engine. Returns 1 (hot-reloaded), 0 (started), or <0 (error)."""
    lib = native_dsp()
    if lib is None:
        return -99
    raw = json.dumps(spec).encode("utf-8")
    return int(lib.dsp_engine_start_v1(raw, len(raw)))


def dsp_swap_pipeline(slot, conf):
    """Atomically hot-swap one output slot's DSP pipeline without restarting WASAPI or resetting PLL."""
    lib = native_dsp()
    if lib is None:
        return False
    raw = json.dumps(conf).encode("utf-8")
    return int(lib.dsp_engine_swap_pipeline_v1(int(slot), raw, len(raw))) == 0


def dsp_inject(samples_f32_bytes, frames, channels, hold_ms=3000):
    """Inject interleaved float32 test audio directly into the running Rust capture fan-out."""
    lib = native_dsp()
    if lib is None or not hasattr(lib, "dsp_engine_inject_v1"):
        return False
    n_floats = int(frames) * int(channels)
    if n_floats <= 0 or len(samples_f32_bytes) != n_floats * 4:
        return False
    buf = (ctypes.c_ubyte * len(samples_f32_bytes)).from_buffer_copy(samples_f32_bytes)
    ptr = ctypes.cast(buf, ctypes.POINTER(ctypes.c_float))
    return int(lib.dsp_engine_inject_v1(ptr, int(frames), int(channels), int(hold_ms))) == 0


def dsp_inject_clear():
    """Smoothly crossfade out of direct test-signal injection back to live capture audio."""
    lib = native_dsp()
    if lib is None or not hasattr(lib, "dsp_engine_inject_clear_v1"):
        return False
    return int(lib.dsp_engine_inject_clear_v1()) == 0


def dsp_set_volume_mute(volume_db, mute):
    """Atomically update master playback volume and mute across all active native Rust outputs."""
    lib = native_dsp()
    if lib is None:
        return False
    return int(lib.dsp_engine_set_volume_mute_v1(float(volume_db), 1 if mute else 0)) >= 0


def dsp_stop():
    """Stop the native Rust playback engine and release all WASAPI devices."""
    lib = native_dsp()
    if lib is not None:
        lib.dsp_engine_stop_v1()


def dsp_status():
    """Read live JSON status + Kalman PLL telemetry from the native Rust playback engine."""
    lib = native_dsp()
    if lib is None:
        return None
    cap = 65536
    for _ in range(3):
        buf = ctypes.create_string_buffer(cap)
        n = int(lib.dsp_engine_status_v1(buf, cap))
        if n > 0:
            try:
                return json.loads(buf.raw[:n].decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return None
        if n < 0:
            cap = -n + 1024
        else:
            return None
    return None


def dsp_offline_process(conf, x, ratio=1.0, volume_db=0.0):
    """Process a 2D float array `x` [frames, in_ch] offline through the compiled Rust DSP graph."""
    import numpy as np
    lib = native_dsp()
    if lib is None:
        raise RuntimeError("Native Rust DSP library is unavailable.")
    arr = np.ascontiguousarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[1] != int(conf["devices"]["capture"]["channels"]):
        raise ValueError("Offline input channels must match the capture configuration.")
    frames = int(arr.shape[0])
    out_ch = int(conf["devices"]["playback"]["channels"])
    out_cap = int(math.ceil(frames * max(float(ratio), 1.0))) + 1024
    out = np.zeros((out_cap, out_ch), dtype=np.float64)
    raw = json.dumps(conf).encode("utf-8")
    written = int(lib.dsp_engine_offline_process_v1(
        raw, len(raw),
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), frames,
        float(ratio), float(volume_db),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), out_cap,
    ))
    if written < 0:
        raise RuntimeError(f"Rust offline DSP failed (code {written}).")
    return out[:written]


def wasapi_devices():
    """Enumerate active Windows WASAPI endpoints via Rust (read-only), or None if unavailable."""
    lib = native_wasapi()
    if lib is None:
        return None
    cap = 65536
    for _ in range(2):
        buf = ctypes.create_string_buffer(cap)
        n = lib.wasapi_list_devices_v1(buf, cap)
        if n > 0:
            try:
                data = json.loads(buf.raw[:n].decode("utf-8"))
                return {
                    "inputs": [dict(d, index=i) for i, d in enumerate(data.get("inputs") or [])],
                    "outputs": [dict(d, index=i) for i, d in enumerate(data.get("outputs") or [])],
                }
            except (UnicodeDecodeError, ValueError):
                return None
        if n < -1:
            cap = -n + 64
        else:
            return None
    return None


class PairSync:
    """Keep the live display and the sweep start decision on the same pair algorithm."""

    def __init__(self, sample, baseline=None):
        self.step = getattr(sample, "sync_step", None)
        self.window = engine.BufferWindow()
        self.state = Sync()
        # Seed the long-term rate estimate independently of the short buffer window.
        if self.step and baseline and baseline["seconds"] >= 5:
            self.state.differential_ppm = baseline["differential_ppm"]
            self.state.weight = 1 - math.exp(-(baseline["seconds"] + 1) / 30)
        self.last = None

    def prime(self, recent, devices, now):
        """Replay a contiguous suffix, leaving space for a new direct observation."""
        rows = []
        end = now
        for timestamp, outputs in reversed(recent):
            if not 0 <= end - timestamp <= 1.9 or [r["device"] for r in outputs] != devices:
                break
            if end - timestamp < .8:
                continue
            rows.append((timestamp, outputs))
            end = timestamp
            if len(rows) == 7:
                break
        for timestamp, outputs in reversed(rows):
            self.update(timestamp, {"outputs": outputs})
        return len(rows)

    def update(self, now, reading):
        dt = 0 if self.last is None else now - self.last
        if not reading or dt > 6 or dt < 0:
            self.window = engine.BufferWindow()
            self.state = Sync()
            self.last = None
            if not reading:
                return False
            dt = 0
        self.last = now
        outputs = reading["outputs"]
        # Both readiness algorithms expect a 1024-frame origin. Translate
        # only a shared reserve, preserving the measured inter-output gap.
        target = outputs[0].get("target_samples", engine.TARGET_LEVEL)
        if any(o.get("target_samples", engine.TARGET_LEVEL) != target for o in outputs):
            return self.update(now, None)
        offset = target - engine.TARGET_LEVEL
        levels = [o["samples"] - offset for o in outputs]
        if self.step is None:
            return self.window.update(levels)
        self.state = self.step(self.state, dt, *(Reading(v, 1 + r["rate_ppm"] / 1e6)
                                                  for v, r in zip(levels, outputs)))
        reading["sync"] = {"ready": bool(self.state.ready), "seconds": round(self.state.seconds, 1),
                           "centered": bool(self.state.centered),
                           "differential_ppm": round(self.state.differential_ppm, 2)}
        return bool(self.state.ready)


def reader():
    lib = _load_native()
    if lib is not None:
        sample = lib.sample
        sample.sync_step = lib.sync_step_v2
        if hasattr(lib, "history_step_v1"):
            sample.history_step = lib.history_step_v1
        return sample, "rust"
    if sys.platform == "win32":
        logging.getLogger("roomfix.engine").info("Using Python playback monitoring")

    def sample(slot, port):
        if not port:
            return Reading()
        return Reading(engine._ws(port, "GetBufferLevel") or 0, engine._ws(port, "GetRateAdjust") or 0)

    return sample, "python"


def pair(sup):
    """Include process identity so a restart invalidates readings even on the same port."""
    engines = sup.engines
    if not sup.enabled or len(engines) != 2:
        return None
    outputs = tuple((e.proc, e.port, e.device) for e in engines)
    if any(e.status != "running" for e in engines) or any(proc is None for proc, _, _ in outputs):
        return None
    return outputs


def native_reading(st, slots, *, include_events=False):
    if not st or not st.get("running") or (st.get("capture") or {}).get("status") in ("waiting", "starting"):
        return None
    by_slot = {int(o.get("slot", -1)): o for o in (st.get("outputs") or [])}
    readings = []
    for slot, device in slots:
        o = by_slot.get(int(slot))
        if not o or o.get("status") != "running" or o.get("device") != device:
            return None
        smp = float(o.get("samples", 0.0))
        rate_ppm = float(o.get("rate_ppm", 0.0))
        if not (math.isfinite(smp) and smp > 0 and math.isfinite(rate_ppm)):
            return None
        readings.append({
            "device": device,
            "samples": round(smp, 1),
            "target_samples": float(o.get("target_samples", engine.TARGET_LEVEL)),
            "missing_frames": int(o.get("missing_frames", 0)),
            "rate_ppm": round(rate_ppm, 2),
            "hw_drift_ppm": round(float(o.get("hw_drift_ppm", 0.0)), 2),
            "phase_trim_ppm": round(float(o.get("phase_trim_ppm", 0.0)), 2),
            "integral_trim_ppm": round(float(o.get("integral_trim_ppm", 0.0)), 2),
            "clock_valid": bool(o.get("clock_valid")),
            "startup_seed_ppm": o.get("startup_seed_ppm"),
            "startup_shift_ms": o.get("startup_shift_ms"),
        })
        if watch := o.get("clock_watch"):
            readings[-1]["clock_watch"] = {k: v for k, v in watch.items()
                                            if include_events or k != "recent_events"}
    delta = readings[1]["samples"] - readings[0]["samples"]
    out = {
        "generation": st.get("generation"),
        "outputs": readings,
        "buffer_difference_ms": round(delta * 1000 / config.DEFAULT["sample_rate"], 3),
        "engine_backend": "rust",
    }
    cap = st.get("capture") or {}
    if "discontinuities" in cap or "pos_skips" in cap:
        out["capture_discontinuities"] = int(cap.get("discontinuities") or 0)
        out["capture_pos_skips"] = int(cap.get("pos_skips") or 0)
    if "raw_mode" in cap:
        out["capture_raw_mode"] = bool(cap.get("raw_mode"))
    return out


def read_pair(outputs, sample):
    if outputs and outputs[0][1] == 0 and getattr(outputs[0][0], "native_slot", None) is not None:
        status_fn = getattr(outputs[0][0], "read_status", None) or dsp_status
        st = status_fn()
        return native_reading(st, [(p.native_slot, d) for p, _, d in outputs], include_events=True)
    readings = []
    for slot, (_, port, device) in enumerate(outputs):
        value = sample(slot, port)
        if not (math.isfinite(value.samples) and value.samples > 0 and math.isfinite(value.rate) and value.rate > 0):
            return None
        readings.append({"device": device, "samples": int(value.samples),
                         "rate_ppm": round((value.rate - 1) * 1_000_000, 2)})
    delta = readings[1]["samples"] - readings[0]["samples"]
    return {"outputs": readings, "buffer_difference_ms": round(delta * 1000 / config.DEFAULT["sample_rate"], 3)}


class TimingHistory:
    """Rolling playback observations, never commands to either rate controller."""

    def __init__(self, step=None):
        self.rows = deque(maxlen=65)
        self.step = step
        self.state = HistoryState()

    def update(self, now, reading, uptime_s=None):
        if not reading:
            self.rows.clear()
            self.state = HistoryState()
            return None
        if self.step is not None and uptime_s is not None:
            self.state = self.step(
                self.state,
                float(now),
                float(uptime_s),
                float(reading["buffer_difference_ms"]),
                float(reading["outputs"][0]["rate_ppm"]),
                float(reading["outputs"][1]["rate_ppm"]),
                1,
            )
            if not self.state.ready:
                return None
            out = {
                "seconds": int(round(self.state.seconds)),
                "count": int(self.state.count),
                "gap_p95_ms": round(self.state.gap_p95_ms, 3),
                "gap_rms_ms": round(self.state.gap_rms_ms, 3),
                "mean_rate_ppm": [round(self.state.mean_main_ppm, 2), round(self.state.mean_sub_ppm, 2)],
            }
            if self.state.steady_count >= 10:
                out["long_term"] = {
                    "samples": int(self.state.steady_count),
                    "main_ppm": round(self.state.long_main_ppm, 2),
                    "sub_ppm": round(self.state.long_sub_ppm, 2),
                    "diff_ppm": round(self.state.long_diff_ppm, 2),
                    "diff_std_ppm": round(self.state.long_diff_std_ppm, 2),
                    "gap_std_ms": round(self.state.long_gap_std_ms, 3),
                }
            return out
        while self.rows and now - self.rows[0][0] > 60:
            self.rows.popleft()
        self.rows.append((now, abs(reading["buffer_difference_ms"]),
                          *(r["rate_ppm"] for r in reading["outputs"])))
        n = len(self.rows)
        if n < 5:
            return None
        gaps = sorted(r[1] for r in self.rows)
        return {"seconds": round(now - self.rows[0][0]), "count": n,
                "gap_p95_ms": gaps[math.ceil(0.95 * n) - 1],
                "mean_rate_ppm": [round(sum(r[i] for r in self.rows) / n, 2) for i in (2, 3)]}


def clock_events(reading, seen, timestamp):
    """Drain a copy of the native history. Other status clients cannot consume it."""
    for slot, output in enumerate(reading["outputs"]):
        watch = output.get("clock_watch") or {}
        key = (reading.get("generation"), slot, output["device"])
        for event in watch.pop("recent_events", []):
            last = seen.get(key, 0)
            if event["events"] <= last:
                continue
            seen[key] = event["events"]
            yield dict(event, slot=slot, device=output["device"],
                       timestamp=timestamp - (watch["time_s"] - event["event_s"]),
                       missed_events=event["events"] - last - 1)


def run(sup):
    seen = {}
    sample, backend = reader()
    log = logging.Logger("roomfix.timing", logging.INFO)
    handler = logging.handlers.RotatingFileHandler(config.data_dir() / "timing.log", maxBytes=2_000_000,
                                                  backupCount=2, encoding="utf-8")
    log.addHandler(handler)
    previous = None
    window = PairSync(sample)
    last_sample = None
    recent = deque(maxlen=8)
    try:
        while not sup.quit.is_set():
            outputs = pair(sup)
            now = time.monotonic()
            interval = 2
            if outputs != previous or (outputs and last_sample is not None and now - last_sample > 6):
                sup.timing = None
                recent.clear()
                sup.sync_recent = None
                window = PairSync(sample)
                history = TimingHistory(step=getattr(sample, "history_step", None))
                for slot in range(2):
                    sample(slot, 0)
                previous = outputs
                started = now
                next_log = now
            if outputs:
                last_sample = now
                reading = read_pair(outputs, sample)
                if outputs != pair(sup):
                    continue
                age = round(now - started, 1)
                interval = 1  # track every controller period, including long playback sessions
                data = {"timestamp": time.time(), "source": sup.source, "backend": backend,
                        "uptime_s": age, "pids": [getattr(proc, "pid", None) for proc, _, _ in outputs]}
                data["buffers_settled"] = window.update(now, reading)
                data["history"] = history.update(now, reading, uptime_s=age)
                if reading:
                    events = list(clock_events(reading, seen, data["timestamp"]))
                    if events:
                        data["clock_events"] = events
                    data.update(reading)
                    recent.append((now, reading["outputs"]))
                else:
                    recent.clear()
                sup.sync_recent = (outputs, tuple(recent))
                sup.timing = (outputs, data) if reading else None
                if now >= next_log or "clock_events" in data:
                    log.info(json.dumps(data, ensure_ascii=False))
                if now >= next_log:
                    next_log = now + (1 if age < 60 else 30)
            sup.quit.wait(interval)
    finally:
        for slot in range(2):
            sample(slot, 0)
        handler.close()
