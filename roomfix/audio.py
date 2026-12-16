"""Real audio I/O: native Rust WASAPI (MMCSS Pro Audio + Raw Mode + discontinuity counters)
on Windows, with automatic fallback to sounddevice / PortAudio."""
import ctypes
import sys
from contextlib import contextmanager
import threading
import time


@contextmanager
def sweep_trace(engines):
    """Observe both engines off the audio callback thread during one recording."""
    from . import monitor
    outputs = [(None, port, device) for device, port in engines.ports.items()]
    samples, stop = [], threading.Event()
    start = time.monotonic()

    def read():
        requested = time.perf_counter()
        try:
            row = (engines.native_reading(include_events=True) if getattr(engines, "engine_backend", None) == "rust"
                   else monitor.read_pair(outputs, engines.sample))
        except Exception:
            row = None  # telemetry is optional, even if a device disconnects
        samples.append({"elapsed_s": round(time.monotonic() - start, 3),
                        "request_qpc_s": requested, "qpc_s": time.perf_counter(), **(row or {})})

    def poll():
        try:
            while not stop.wait(0.5):
                read()
        finally:
            for slot in range(len(outputs)):
                engines.sample(slot, 0)  # Rust connections are thread-local

    read()
    thread = threading.Thread(target=poll, name="roomfix-sweep-monitor", daemon=True)
    thread.start()
    try:
        yield samples
    finally:
        stop.set()
        thread.join()
        read()


def _default_sd():
    import sounddevice as sd
    return sd


_sd = _default_sd
_WASAPI_CACHE = None
_WASAPI_LOCK = threading.Lock()


def list_devices(fresh=False):
    """Input and output devices: [{"name", "channels"}], WASAPI only on Windows.

    fresh: ask Windows again. Otherwise returns the cached snapshot so frequent UI polls
    never hammer Windows Audio Service / active exclusive-mode endpoints.
    """
    global _WASAPI_CACHE
    if sys.platform == "win32" and _sd is _default_sd:
        with _WASAPI_LOCK:
            if not fresh and _WASAPI_CACHE is not None:
                return _WASAPI_CACHE
        from . import monitor
        native = monitor.wasapi_devices()
        if native is not None:
            with _WASAPI_LOCK:
                _WASAPI_CACHE = native
            return native
    try:
        sd = _sd()
        if fresh:
            sd._terminate()
            sd._initialize()
        apis = sd.query_hostapis()
        devices = sd.query_devices()
    except Exception:  # no audio system (e.g. a server)
        return {"inputs": [], "outputs": []}
    result = {"inputs": [], "outputs": []}
    for dev in devices:
        api = apis[dev["hostapi"]]["name"]
        if sys.platform == "win32" and "WASAPI" not in api:
            continue
        for kind, key in (("inputs", "max_input_channels"), ("outputs", "max_output_channels")):
            if dev[key] > 0 and dev["name"] not in [d["name"] for d in result[kind]]:
                result[kind].append({"name": dev["name"], "channels": dev[key], "index": dev["index"]})
    return result


class Audio:
    simulated = False

    def __init__(self, cfg, cancel=None):
        self.live_correction = self.live_pair = None
        self.fs = cfg["sample_rate"]
        devs = list_devices()
        self.cfg, self.outputs, self.cancel = cfg, devs["outputs"], cancel
        self.out = self._find(devs["outputs"], cfg["output_device"], "DAC")
        self.inp = self._find(devs["inputs"], cfg["input_device"], "microphone")
        self.in_ch = cfg["input_channel"]
        if self.in_ch >= self.inp["channels"]:
            raise RuntimeError("The selected microphone input channel does not exist.")
        self._last_play = {}
        self.last_io_stats = None

    @staticmethod
    def _find(devs, name, what):
        for dev in devs:
            if dev["name"] == name:
                return dev
        raise RuntimeError(f"The {what} '{name}' was not found. Is it connected and selected in Setup?")

    def device_channels(self):
        return {d["name"]: d["channels"] for d in self.outputs}

    def system_output(self):
        """The output device that feeds the system audio source: where Windows plays music."""
        name = self.cfg["capture_device"]
        if not self.cfg["capture_loopback"]:
            twin = name.replace("Output", "Input", 1)  # VB-CABLE: "CABLE Output" records "CABLE Input"
            if twin == name or twin not in [d["name"] for d in self.outputs]:
                if getattr(self, "live_correction", None):
                    raise RuntimeError("Cannot identify the virtual cable output for live verification.")
                default_out = next((d["name"] for d in self.outputs if d.get("default")), None)
                if default_out:
                    twin = default_out
                else:
                    sd = _sd()
                    api = next((a for a in sd.query_hostapis() if "WASAPI" in a["name"]), None)
                    idx = api["default_output_device"] if api is not None else sd.default.device[1]
                    if idx is None or idx < 0:
                        raise RuntimeError("No default output device found.")
                    twin = sd.query_devices(idx)["name"]
            name = twin
        used = {self.cfg["output_device"], (self.cfg.get("sub") or {}).get("device")}
        if name in used:
            raise RuntimeError("The system audio source must be a virtual cable, not one of the output devices.")
        return name

    def system_playrec(self, configs, outs, extra=1.0, settle=False, on_wait=None, on_sweep=None):
        """Play each of `outs` as system audio through engines running `configs`.

        Returns the recordings and the buffer readings before and after each sweep.
        """
        import numpy as np
        from . import engine, live
        name = self.system_output()
        active = getattr(self, "live_correction", None)
        gain = getattr(self, "test_gain", None)
        if active and (settle is not True or self.cfg["capture_loopback"]):
            raise RuntimeError("Live verification requires a dedicated virtual cable.")
        session = (live.RunningPair(configs, active, self.cancel) if active
                   else engine.session(configs, cancel=self.cancel, gain=gain))
        with session as engines:
            if settle and not active:
                engines.settle(cancel=self.cancel, stable_only=(settle == "stable"), on_wait=on_wait)
            recs, buffers = [], []
            for out in outs:
                if self.cancel and self.cancel.is_set():
                    from .measure import Cancelled
                    raise Cancelled()
                ready = engines.settle(on_wait) if active else None
                if on_sweep:
                    on_sweep(len(recs))
                before = engines.buffers()
                if active:
                    engines.check()
                    out = engines.drive(out)
                    self.live_pair = engines
                elif gain is not None:
                    out = live.cable_signal(out, gain)
                try:
                    with sweep_trace(engines) as trace:
                        recs.append(self.playrec(out, extra, name))
                        after = engines.buffers()
                finally:
                    self.live_pair = None
                info = {"before": before, "after": after, "trace": trace}
                io_stats = getattr(self, "last_io_stats", None)
                if io_stats:
                    info["audio_io"] = dict(io_stats)
                if active or gain is not None:
                    volume = engines.volume if active else gain
                    info.update(mode="fixed", volume_db=volume,
                                sweep_peak_dbfs=round(float(20 * np.log10(np.max(np.abs(out))) + volume), 1))
                if active:
                    engines.finish()
                    info.update(mode="live", pids=[o["pid"] for o in engines.outputs], volume_db=engines.volume,
                                backend=engines.backend, ready=ready)
                buffers.append(info)
        return recs, buffers

    def playrec(self, out, extra=1.0, device=None):
        """Play `out` [samples, channels] on the DAC (or another output device), return the
        mono mic recording."""
        import numpy as np
        dev = self._find(self.outputs, device, "output device") if device else self.out
        com = None
        if sys.platform == "win32":
            # WASAPI streams only start on a thread that has COM initialised; the
            # measurement runs on a worker thread, where nobody has done that yet.
            import ctypes
            com = ctypes.windll.ole32
            if com.CoInitializeEx(None, 0) < 0:  # e.g. thread already uses another COM mode
                com = None
        try:
            # A DAC or HDMI link that was idle, or was just released by the playback
            # engine, can swallow the first half second. Wake it with silence first.
            if time.monotonic() - self._last_play.get(dev["name"], -1e9) > 5:
                self._playrec(np.zeros((int(0.6 * self.fs), out.shape[1])), 0.0, dev)
            rec = self._playrec(out, extra, dev)
            self._last_play[dev["name"]] = time.monotonic()
            return rec
        finally:
            if com:
                com.CoUninitialize()

    def _playrec(self, signal, extra, dev):
        if sys.platform == "win32" and _sd is _default_sd and ("id" in dev or "name" in dev) and (
                "id" in self.inp or "name" in self.inp):
            from . import monitor
            lib = monitor.native_wasapi()
            if lib is not None:
                return self._playrec_rust(lib, signal, extra, dev)
        return self._playrec_sounddevice(signal, extra, dev)

    def _playrec_rust(self, lib, signal, extra, dev):
        import numpy as np
        fs, n_out = int(self.fs), int(dev["channels"])
        if signal.shape[1] > n_out:
            raise RuntimeError(f"{dev['name']} only has {n_out} channels.")
        play = np.ascontiguousarray(signal, dtype=np.float32)
        rec = np.zeros(len(play) + int(extra * fs), dtype=np.float32)
        out_id = (dev.get("id") or dev["name"]).encode("utf-8")
        in_id = (self.inp.get("id") or self.inp["name"]).encode("utf-8")
        cancel_word = ctypes.c_uint32(0)
        timeout_ms = int((len(rec) / fs + 10.0) * 1000)
        holder = {}
        done = threading.Event()

        def worker():
            try:
                holder["res"] = lib.wasapi_playrec_v1(
                    out_id, len(out_id),
                    in_id, len(in_id),
                    fs, int(play.shape[1]), int(self.in_ch),
                    play.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(play),
                    rec.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(rec),
                    ctypes.byref(cancel_word), timeout_ms,
                )
            except BaseException as exc:
                holder["exc"] = exc
            finally:
                done.set()

        thread = threading.Thread(target=worker, name="roomfix-wasapi-io", daemon=True)
        thread.start()
        abort_exc = None
        while not done.wait(0.1):
            try:
                if getattr(self, "live_pair", None):
                    self.live_pair.check()
            except BaseException as exc:
                abort_exc = exc
                cancel_word.value = 1
                break
            if getattr(self, "cancel", None) and self.cancel.is_set():
                from .measure import Cancelled
                abort_exc = Cancelled()
                cancel_word.value = 1
                break
        thread.join(timeout=3.0)
        if abort_exc is not None:
            raise abort_exc
        if "exc" in holder:
            raise holder["exc"]

        res = holder["res"]
        self.last_io_stats = {
            "io_backend": "rust-wasapi",
            "status": int(res.status),
            "in_discontinuities": int(res.in_discontinuities),
            "in_pos_skips": int(res.in_pos_skips),
            "in_dropped_frames": int(res.in_dropped_frames),
            "in_silent_packets": int(res.in_silent_packets),
            "out_underflows": int(res.out_underflows),
            "in_raw_mode": bool(res.in_raw_mode),
            "out_raw_mode": bool(res.out_raw_mode),
            "mmcss_pro_audio": int(res.mmcss_ok) == 3,
            "in_buf_frames": int(res.in_buf_frames),
            "out_buf_frames": int(res.out_buf_frames),
        }
        if res.status == 1:
            from .measure import Cancelled
            raise Cancelled()
        if res.status == 3:
            raise RuntimeError("Audio device stopped responding.")
        if res.status == 2:
            parts = []
            if res.in_discontinuities:
                parts.append(f"{res.in_discontinuities} capture discontinuity flag(s)")
            if res.in_pos_skips:
                parts.append(f"{res.in_pos_skips} capture skip(s) ({res.in_dropped_frames} frames)")
            if res.out_underflows:
                parts.append(f"{res.out_underflows} playback underflow(s)")
            detail = ", ".join(parts) or "buffer over/underrun"
            raise RuntimeError(f"Audio glitch detected by Windows WASAPI during measurement ({detail}). "
                               "Close other audio programs and try again.")
        if res.status < 0:
            raise RuntimeError(f"Windows WASAPI audio error (code {res.status}, "
                               f"HRESULT 0x{res.hresult & 0xFFFFFFFF:08X}).")
        return rec.astype(float)

    def capture_only(self, rec_frames, on_started=None):
        """Record `rec_frames` mono frames from the microphone via native WASAPI capture-only
        (`wasapi_capture_v1`, RAW + MMCSS Pro Audio) without opening any render stream.
        Calls `on_started()` the instant capture starts (to trigger in-engine sweep injection).
        """
        from . import monitor
        import numpy as np

        lib = monitor.native_wasapi()
        if lib is None or not hasattr(lib, "wasapi_capture_v1"):
            raise RuntimeError("Native WASAPI capture-only I/O is unavailable.")
        fs = int(self.fs)
        rec = np.zeros(int(rec_frames), dtype=np.float32)
        in_id = (self.inp.get("id") or self.inp["name"]).encode("utf-8")
        started_word = ctypes.c_uint32(0)
        cancel_word = ctypes.c_uint32(0)
        timeout_ms = int((len(rec) / fs + 10.0) * 1000)
        holder = {}
        done = threading.Event()

        def worker():
            try:
                holder["res"] = lib.wasapi_capture_v1(
                    in_id, len(in_id),
                    fs, int(self.in_ch),
                    rec.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(rec),
                    ctypes.byref(started_word), ctypes.byref(cancel_word), timeout_ms,
                )
            except BaseException as exc:
                holder["exc"] = exc
            finally:
                done.set()

        thread = threading.Thread(target=worker, name="roomfix-wasapi-cap", daemon=True)
        thread.start()
        abort_exc = None
        if on_started is not None:
            wait_end = time.monotonic() + 2.0
            while started_word.value == 0 and not done.is_set() and time.monotonic() < wait_end:
                time.sleep(0.002)
            if started_word.value != 0 and not done.is_set():
                try:
                    on_started()
                except BaseException as exc:
                    abort_exc = exc
                    cancel_word.value = 1
        while abort_exc is None and not done.wait(0.1):
            try:
                if getattr(self, "live_pair", None):
                    self.live_pair.check()
            except BaseException as exc:
                abort_exc = exc
                cancel_word.value = 1
                break
            if getattr(self, "cancel", None) and self.cancel.is_set():
                from .measure import Cancelled
                abort_exc = Cancelled()
                cancel_word.value = 1
                break
        thread.join(timeout=3.0)
        if abort_exc is not None:
            raise abort_exc
        if "exc" in holder:
            raise holder["exc"]

        res = holder["res"]
        self.last_io_stats = {
            "io_backend": "rust-wasapi-direct",
            "status": int(res.status),
            "in_discontinuities": int(res.in_discontinuities),
            "in_pos_skips": int(res.in_pos_skips),
            "in_dropped_frames": int(res.in_dropped_frames),
            "in_silent_packets": int(res.in_silent_packets),
            "out_underflows": 0,
            "in_raw_mode": bool(res.in_raw_mode),
            "out_raw_mode": True,
            "mmcss_pro_audio": int(res.mmcss_ok) == 3,
            "in_buf_frames": int(res.in_buf_frames),
            "out_buf_frames": 0,
        }
        if res.status == 1:
            from .measure import Cancelled
            raise Cancelled()
        if res.status == 3:
            raise RuntimeError("Audio device stopped responding.")
        if res.status == 2:
            parts = []
            if res.in_discontinuities:
                parts.append(f"{res.in_discontinuities} capture discontinuity flag(s)")
            if res.in_pos_skips:
                parts.append(f"{res.in_pos_skips} capture skip(s) ({res.in_dropped_frames} frames)")
            detail = ", ".join(parts) or "buffer over/underrun"
            raise RuntimeError(f"Audio glitch detected by Windows WASAPI during measurement ({detail}). "
                               "Close other audio programs and try again.")
        if res.status < 0:
            raise RuntimeError(f"Windows WASAPI audio error (code {res.status}, "
                               f"HRESULT 0x{res.hresult & 0xFFFFFFFF:08X}).")
        return rec.astype(float)

    def _playrec_sounddevice(self, signal, extra, dev):
        import numpy as np
        sd = _sd()
        fs, n_out = self.fs, dev["channels"]
        if signal.shape[1] > n_out:
            raise RuntimeError(f"{dev['name']} only has {n_out} channels.")
        play = np.zeros((len(signal), n_out), np.float32)
        play[:, :signal.shape[1]] = signal
        rec = np.zeros(len(signal) + int(extra * fs), np.float32)
        pos = {"in": 0, "out": 0, "xrun": False}
        done = threading.Event()

        def on_input(indata, frames, _time, status):
            if status.input_overflow:
                pos["xrun"] = True
            n = min(frames, len(rec) - pos["in"])
            rec[pos["in"]:pos["in"] + n] = indata[:n, self.in_ch]
            pos["in"] += n
            if pos["in"] >= len(rec):
                done.set()

        def on_output(outdata, frames, _time, status):
            if (self.cancel and self.cancel.is_set()) or (self.live_pair and self.live_pair.expired()):
                outdata[:] = 0
                return
            if status.output_underflow and 0 < pos["out"] < len(play):
                pos["xrun"] = True
            n = min(frames, len(play) - pos["out"])
            outdata[:n] = play[pos["out"]:pos["out"] + n]
            outdata[n:] = 0
            pos["out"] += n

        extra_in = extra_out = None
        if sys.platform == "win32":
            # Shared mode: Windows converts to whatever sample rate and bit depth the device
            # is set to. (Exclusive mode is not dependable: on some USB DACs and on virtual
            # cables it plays with gaps, heard as a distorted, robotic sweep.)
            # Raw mode bypasses the Windows audio effects. Without it, microphone noise
            # suppression gates the test signals and output enhancements colour them.
            extra_in, extra_out = sd.WasapiSettings(), sd.WasapiSettings()
            extra_in._streaminfo.streamOption = extra_out._streaminfo.streamOption = 1  # eStreamOptionRaw
        with sd.InputStream(device=self.inp["index"], channels=self.in_ch + 1, samplerate=fs,
                            dtype="float32", callback=on_input, extra_settings=extra_in), \
             sd.OutputStream(device=dev["index"], channels=n_out, samplerate=fs,
                             dtype="float32", callback=on_output, extra_settings=extra_out):
            deadline = time.monotonic() + len(rec) / fs + 10
            while not done.wait(0.1):
                if self.live_pair:
                    self.live_pair.check()
                if self.cancel and self.cancel.is_set():
                    from .measure import Cancelled
                    raise Cancelled()
                if time.monotonic() >= deadline:
                    raise RuntimeError("Audio device stopped responding.")
        self.last_io_stats = {"io_backend": "sounddevice", "xrun": bool(pos["xrun"])}
        if pos["xrun"]:
            raise RuntimeError("Audio glitch (buffer over/underrun) during measurement. "
                               "Close other audio programs and try again.")
        return rec.astype(float)
