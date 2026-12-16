"""Continuous-engine routing and restart-free calibration via CamillaDSP SetConfig.

When `SetConfig` keeps the `devices:` block identical, CamillaDSP 4.1.3 rebuilds only
the processing pipeline without restarting WASAPI exclusive playback streams or
recreating the asynchronous resampler — verified both offline (Stdin/File) and on live
dual-DAC Windows hardware (LG TV HDMI + CS43131 USB DAC).

Safety invariants enforced on every route:
- Every driver with `min_freq > 0` MUST carry its >=4th-order protection high-pass.
- Zero positive digital gain (`gain_db <= 0.0`) inside measurement routes.
- Master playback volume is NEVER raised; mute state is NEVER cleared.
- Supervisor holds a 10 s heartbeat reservation; any crash, timeout, mute, or volume
  reduction triggers immediate silence/abort and automatic on-disk `Reload` rollback.
- Existing temporary-engine calibration remains an automatic fallback when engines are
  not running, muted, bypassed, or when output devices have changed.
"""
import copy
import threading
import time

import numpy as np
import yaml

from . import audio, config, dsp, engine, live, monitor, supervisor

CABLE_CEILING = 10 ** (-3.0 / 20.0)  # never exceed -3 dBFS on VB-CABLE
SUB_PRE_DELAY_S = 0.250  # shifts sub sweep +250 ms so any TV/DAC latency (-230..+150 ms) fits in IR_LEN


def _devices_equal(a, b):
    """Compare CamillaDSP `devices` sections ignoring unset optional None fields."""
    return live._configured(a) == live._configured(b)


def _assert_driver_protected(drv):
    """Hard safety gate: drivers with min_freq > 0 must carry a >=4th-order highpass >= min_freq."""
    min_freq = float(drv.get("min_freq") or 0.0)
    if drv.get("wi", 0) <= 0 and min_freq <= 0:
        return
    if min_freq <= 0:
        return
    hp = [f for f in (drv.get("protect") or []) if f.get("type", "").startswith("Highpass")]
    if len(hp) < 2 or min(float(f["freq"]) for f in hp) < min_freq:
        raise RuntimeError(
            f"Safety stop: {drv.get('name', 'driver')} lacks its required protection high-pass (>= {min_freq:g} Hz)."
        )


def measurement_config(base_conf, routes, title="roomfix measurement route"):
    """Build a CamillaDSP config preserving `base_conf['devices']` verbatim while routing
    only `routes`: list of `{source_ch, dest_ch, gain_db, protect, name, min_freq, wi}`.

    All unrouted output channels receive digital silence. Never changes device
    channels, sample rate, chunksize, capture or playback settings.
    """
    if not isinstance(base_conf, dict) or "devices" not in base_conf:
        raise ValueError("Base CamillaDSP config is missing the devices section.")
    devices = copy.deepcopy(base_conf["devices"])
    n_in = int(devices["capture"]["channels"])
    n_out = int(devices["playback"]["channels"])

    filters = {}
    pipeline = []
    mapping = []
    seen_dest = set()

    for idx, route in enumerate(routes):
        _assert_driver_protected(route)
        src_ch = int(route["source_ch"])
        dst_ch = int(route["dest_ch"])
        gain_db = float(route["gain_db"])
        if not 0 <= src_ch < n_in:
            raise ValueError(f"Source channel {src_ch} out of range for {n_in}-channel capture.")
        if not 0 <= dst_ch < n_out:
            raise ValueError(f"Destination channel {dst_ch} out of range for {n_out}-channel playback.")
        if dst_ch in seen_dest:
            raise ValueError(f"Duplicate destination channel {dst_ch}.")
        if gain_db > 0.0:
            raise RuntimeError("Safety stop: continuous measurement routing never applies positive digital gain.")
        seen_dest.add(dst_ch)
        mapping.append({"dest": dst_ch, "sources": [{"channel": src_ch, "gain": round(gain_db, 2)}]})

        protect = list(route.get("protect") or [])
        if protect:
            names = []
            for fi, flt in enumerate(protect):
                fname = f"meas_{idx}_prot{fi}"
                filters[fname] = {"type": "Biquad", "parameters": dict(flt)}
                names.append(fname)
            pipeline.append({
                "type": "Filter",
                "description": f"{route.get('name', 'driver')}: protection",
                "channels": [dst_ch],
                "names": names,
            })

    mixers = {
        "measure": {
            "channels": {"in": n_in, "out": n_out},
            "mapping": sorted(mapping, key=lambda m: m["dest"]),
        }
    }
    full_pipeline = [{"type": "Mixer", "name": "measure"}] + pipeline
    conf = {
        "title": title,
        "devices": devices,
        "mixers": mixers,
        "filters": filters,
        "pipeline": full_pipeline,
    }
    if not _devices_equal(base_conf["devices"], conf["devices"]):
        raise RuntimeError("Internal safety error: measurement config altered the devices section.")
    return conf


def silent_config(base_conf, title="roomfix measurement mute"):
    """Build a silent routing config with identical `devices` (all output channels muted)."""
    return measurement_config(base_conf, [], title=title)


class ContinuousRoutingGuard:
    """Safely switch running CamillaDSP engines to measurement routes via SetConfig and
    always restore their exact original configs, volume and mute state on exit.

    engines: list of dicts `{device, port, pid}` (e.g. from running supervisor).
    request_fn: callable `(port, command) -> reply_dict | None` (defaults to `engine._request`).
    """

    def __init__(self, engines, request_fn=None, mute_settle_s=0.05, resume=None):
        self.resume = resume
        self.engines = list(engines)
        self.ask = request_fn or engine._request
        self.mute_settle_s = float(mute_settle_s)
        self.originals = {}   # port -> (raw_yaml, parsed_conf, volume, mute)
        self.active = False

    def _ws_val(self, port, cmd):
        rep = self.ask(port, cmd)
        if not rep or rep.get("result") != "Ok":
            return None
        return rep.get("value")

    def __enter__(self):
        for eng in self.engines:
            port = eng["port"]
            raw = self._ws_val(port, "GetConfig")
            vol = self._ws_val(port, "GetVolume")
            mute = self._ws_val(port, "GetMute")
            state = self._ws_val(port, "GetState")
            if raw is None or vol is None or mute is None or state != "Running":
                raise RuntimeError(
                    f"Engine on {eng.get('device', port)} is not ready for continuous routing (state={state})."
                )
            parsed = yaml.safe_load(raw)
            if not isinstance(parsed, dict) or "devices" not in parsed:
                raise RuntimeError(f"Could not read live configuration from {eng.get('device', port)}.")
            self.originals[port] = (raw, parsed, float(vol), bool(mute))
        self.active = True
        return self

    def _verify_intact(self):
        for eng in self.engines:
            port = eng["port"]
            _, _, orig_vol, _ = self.originals[port]
            state = self._ws_val(port, "GetState")
            vol = self._ws_val(port, "GetVolume")
            if state != "Running":
                raise RuntimeError(f"Engine on {eng.get('device', port)} stopped (state={state}).")
            if vol is None or vol > orig_vol + 0.05:
                raise RuntimeError("Playback volume increased unexpectedly during continuous routing.")

    def mute_route(self, port):
        reply = self.ask(port, {"SetMute": True})
        if not reply or reply.get("result") != "Ok":
            raise RuntimeError(f"Could not mute playback on port {port}.")

    def apply_routes(self, routes_by_device):
        """Switch each running engine to its measurement route while keeping devices identical.

        routes_by_device: `{device_name: [route_dict, ...]}`; devices absent or empty are muted
        via `silent_config` so only the intended driver(s) emit sound.
        """
        if not self.active:
            raise RuntimeError("ContinuousRoutingGuard is not active.")
        self._verify_intact()

        # Pre-build and validate EVERY config before touching any running engine
        planned = []
        for eng in self.engines:
            port, dev = eng["port"], eng["device"]
            _, orig_conf, _, _ = self.originals[port]
            routes = routes_by_device.get(dev) or []
            new_conf = (measurement_config(orig_conf, routes) if routes else silent_config(orig_conf))
            if not _devices_equal(orig_conf["devices"], new_conf["devices"]):
                raise RuntimeError(f"Refusing SetConfig on {dev}: devices section changed.")
            planned.append((eng, new_conf))

        # Briefly mute during pipeline swap to prevent switching clicks
        for eng, _ in planned:
            self.mute_route(eng["port"])
        if self.mute_settle_s > 0:
            time.sleep(self.mute_settle_s)

        # Keep partial routes muted until restoration.
        for eng, new_conf in planned:
            port = eng["port"]
            text = yaml.safe_dump(new_conf, sort_keys=False)
            rep = self.ask(port, {"SetConfig": text})
            if not rep or rep.get("result") != "Ok":
                raise RuntimeError(f"CamillaDSP rejected measurement route on {eng['device']}: {rep}")
            live_after = yaml.safe_load(self._ws_val(port, "GetConfig") or "")
            if live._configured(live_after) != live._configured(new_conf):
                raise RuntimeError(f"Live config verification mismatch on {eng['device']}.")
            self._verify_intact()
        self.resume_routes()

    def resume_routes(self):
        if self.resume:
            self.resume()
        else:
            for port, (_, _, _, muted) in self.originals.items():
                self.ask(port, {"SetMute": muted})

    def restore(self):
        """Restore every engine to its exact original live configuration, volume and mute."""
        errors = []
        for eng in self.engines:
            port = eng["port"]
            if port not in self.originals:
                continue
            raw, original, _, _ = self.originals[port]
            try:
                self.mute_route(port)
                if self.mute_settle_s > 0:
                    time.sleep(self.mute_settle_s)
                rep = self.ask(port, {"SetConfig": raw})
                if not rep or rep.get("result") != "Ok":
                    rep = self.ask(port, "Reload")
                # The supervisor owns gain, including any user-initiated volume reduction.
                if not rep or rep.get("result") != "Ok":
                    errors.append(f"{eng.get('device', port)}: restore reply {rep}")
                elif live._configured(yaml.safe_load(self._ws_val(port, "GetConfig") or "")) != live._configured(original):
                    errors.append(f"{eng.get('device', port)}: restored pipeline mismatch")
            except Exception as exc:
                errors.append(f"{eng.get('device', port)}: {exc}")
        if not errors:
            self.resume_routes()
        self.active = False
        return errors

    def __exit__(self, *exc):
        if self.active:
            self.restore()
        return False


def expected_devices(cfg):
    """Output devices that must be running on the PC source for continuous calibration."""
    devs = [cfg["output_device"]]
    sub_dev = config.sub_device(cfg)
    if sub_dev:
        devs.append(sub_dev)
    return devs


def can_calibrate(cfg):
    """Whether full calibration can run through the already-running playback engines
    (CamillaDSP or Native Rust) without stopping or restarting them."""
    if not engine.WINDOWS or not config.is_pipeline_backend(cfg.get("backend")):
        return False
    if cfg.get("capture_loopback") or not cfg.get("capture_device"):
        return False
    status = supervisor.request("/api/status")
    if not status or not status.get("enabled") or status.get("mute") or status.get("source") != "pc":
        return False
    if status.get("engine_backend", cfg["backend"]) != cfg["backend"]:
        return False
    if float(status.get("volume", -60.0)) < -50.0:
        return False
    engines = status.get("engines") or []
    if any(e.get("status") != "running" for e in engines):
        return False
    return [e.get("device") for e in engines] == expected_devices(cfg)


def verify_config(base_conf, design_conf, cfg, is_main=True):
    """Splice a newly designed `mixers`/`filters`/`pipeline` onto `base_conf['devices']`
    verbatim so verification runs in-memory without restarting either engine."""
    if is_main:
        for wi, way in enumerate(cfg.get("ways") or []):
            min_f = float(way.get("min_freq") or 0.0)
            if wi > 0 and min_f > 0:
                # Every protected way's crossover filters in design_conf must carry a Highpass >= min_f
                flts = design_conf.get("filters") or {}
                for si in range(len(cfg.get("speakers") or [])):
                    prefix = f"s{si}w{wi}_xo"
                    hps = [
                        float(v["parameters"]["freq"])
                        for k, v in flts.items()
                        if k.startswith(prefix) and v.get("type") == "Biquad"
                        and str(v.get("parameters", {}).get("type", "")).startswith("Highpass")
                    ]
                    if not hps or min(hps) < min_f:
                        raise RuntimeError("Safety stop: verification config lacks required driver protection high-pass.")
    conf = {
        "title": "roomfix verification route",
        "devices": copy.deepcopy(base_conf["devices"]),
        "mixers": copy.deepcopy(design_conf["mixers"]),
        "filters": copy.deepcopy(design_conf["filters"]),
        "pipeline": copy.deepcopy(design_conf["pipeline"]),
    }
    if not _devices_equal(base_conf["devices"], conf["devices"]):
        raise RuntimeError("Internal safety error: verification config altered the devices section.")
    return conf


class ContinuousCalibration:
    """Manage a restart-free calibration & verification session through running playback engines
    (supports both CamillaDSP WebSocket SetConfig and the in-process Native Rust PLL engine).

    Acquires a supervisor `calibrate` reservation with 0.5 s heartbeat and wraps
    `ContinuousRoutingGuard` (or `/api/native_route` for Rust) so original configs are always
    restored on exit, cancel, volume drop, mute, or crash.
    """

    def __init__(self, cfg, cancel=None, request_fn=None):
        self.cfg = cfg
        self.cancel = cancel
        self._ask = request_fn or engine._request
        self.token = None
        self.engine_backend = "camilladsp"
        self.volume = None
        self.baseline = None
        self.recent = ()
        self.outputs = []
        self.ports = {}
        self.pids = []
        self.guard = None
        self._native_originals = {}  # device -> orig_conf dict (when engine_backend == "rust")
        self.stop = threading.Event()
        self.failure = None
        self.deadline = 0.0
        self.worker = None
        self.sample, self.backend = monitor.reader()
        self._route_key = None
        self._capture_channels = 2
        self._injected = False

    def buffers(self):
        if self.engine_backend == "rust":
            rep = supervisor.request("/api/native_route", {"action": "buffers", "token": self.token})
            if rep and not rep.get("error"):
                return dict(rep.get("buffers") or {})
            return {}
        return engine.session.buffers(self)

    def _sup(self, action):
        body = {"action": action, "mode": "calibrate"}
        if action == "begin":
            body["devices"] = expected_devices(self.cfg)
        else:
            body["token"] = self.token
        rep = supervisor.request("/api/verification", body)
        if not rep:
            raise RuntimeError("The playback supervisor did not answer. Check RoomFix and retry.")
        if rep.get("error"):
            raise RuntimeError(rep["error"])
        return rep

    def _native_req(self, action, **extra):
        rep = supervisor.request("/api/native_route", {"action": action, "token": self.token, **extra})
        if not rep:
            raise RuntimeError("The playback supervisor did not answer during native routing.")
        if rep.get("error"):
            raise RuntimeError(rep["error"])
        return rep

    def __enter__(self):
        info = self._sup("begin")
        self.token = info["token"]
        try:
            self.engine_backend = info.get("engine_backend") or "camilladsp"
            self.volume = float(info["volume"])
            self.baseline = info.get("baseline")
            self.recent = info.get("recent", ())
            self.outputs = info["outputs"]
            if not self.outputs or not -60.0 <= self.volume <= 0.0:
                raise RuntimeError("Running playback engines are not ready for continuous calibration.")
            self.ports = {o["device"]: o["port"] for o in self.outputs}
            self.pids = [o["pid"] for o in self.outputs]
            if self.engine_backend == "rust":
                live_info = self._native_req("get")
                for o in live_info.get("outputs") or []:
                    if o.get("status") != "running" or not isinstance(o.get("config"), dict):
                        raise RuntimeError(f"Native Rust output {o.get('device')} is not ready.")
                    self._native_originals[o["device"]] = copy.deepcopy(o["config"])
                if len(self._native_originals) != len(self.outputs):
                    raise RuntimeError("Could not snapshot all running native Rust pipelines.")
                first_orig = next(iter(self._native_originals.values()))
                self._capture_channels = int(((first_orig.get("devices") or {}).get("capture") or {}).get("channels", 2))
            else:
                self.guard = ContinuousRoutingGuard(self.outputs, request_fn=self._ask,
                                                    resume=lambda: self._sup("unmute_routes"))
                self.guard.__enter__()
            self.deadline = time.monotonic() + 4.0
            self.worker = threading.Thread(target=self._watch, name="roomfix-continuous-cal", daemon=True)
            self.worker.start()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        self.stop.set()
        if self.worker:
            self.worker.join(timeout=2.0)
        if self.engine_backend != "rust":
            for slot in range(len(self.ports)):
                self.sample(slot, 0)
        try:
            if getattr(self, "_injected", False) and self.engine_backend == "rust" and self.token:
                self.inject_clear()
            if self.engine_backend == "rust" and self._native_originals and self.token:
                self._native_req("swap", configs=self._native_originals)
            if self.guard and self.guard.active:
                errors = self.guard.restore()
                if errors:
                    raise RuntimeError(", ".join(errors))
            if self.token:
                self._sup("end")
        except Exception as error:
            if self.token:
                try:
                    self._sup("recover")
                except Exception:
                    pass  # Leave the reservation to expire and trigger supervisor recovery.
            raise RuntimeError(f"Could not confirm playback restoration. Check both outputs. {error}") from error
        finally:
            self.token = None
        return False

    def _watch(self):
        try:
            while not self.stop.wait(0.5):
                if self.expired():
                    raise RuntimeError("Continuous calibration paused too long. Retry.")
                info = self._sup("check")
                if info["outputs"] != self.outputs or info["volume"] != self.volume:
                    raise RuntimeError("Playback changed during calibration. Retry with engines steady.")
                self.baseline = info.get("baseline")
                self.recent = info.get("recent", ())
                self.deadline = time.monotonic() + 4.0
        except Exception as exc:
            self.failure = str(exc)

    def expired(self):
        return self.failure is not None or time.monotonic() >= self.deadline

    def check(self):
        if self.expired():
            raise RuntimeError(self.failure or "Playback monitoring stopped during calibration.")
        if self.cancel and self.cancel.is_set():
            from .measure import Cancelled
            raise Cancelled()

    def max_dac_db(self, drv_max_db):
        """Maximum DAC level achievable without ever raising master playback volume."""
        return min(float(drv_max_db), self.volume - 3.0)

    def drive_to_cable(self, sig):
        """Scale a target DAC-level signal to VB-CABLE input (compensating fixed master volume
        without ever exceeding -3 dBFS on the cable). Returns (cable_sig, actual_scale)."""
        arr = np.asarray(sig, dtype=float)
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if peak <= 0.0:
            return arr, 1.0
        wanted = 10.0 ** (-self.volume / 20.0)
        capped = min(wanted, CABLE_CEILING / peak)
        return arr * capped, capped / wanted

    def apply_routes_cached(self, routes_by_device):
        """Apply measurement routes only when they differ from the currently active route."""
        key = yaml.safe_dump(routes_by_device, sort_keys=True)
        if key == self._route_key:
            self.check()
            return
        if self.engine_backend == "rust":
            self.check()
            planned = {}
            for eng in self.outputs:
                dev = eng["device"]
                orig_conf = self._native_originals[dev]
                routes = routes_by_device.get(dev) or []
                new_conf = measurement_config(orig_conf, routes) if routes else silent_config(orig_conf)
                if not _devices_equal(orig_conf["devices"], new_conf["devices"]):
                    raise RuntimeError(f"Refusing native route on {dev}: devices section changed.")
                planned[dev] = new_conf
            self._native_req("swap", configs=planned)
            time.sleep(0.05)  # allow 15 ms crossfade to complete cleanly
            self._route_key = key
            return
        self.guard.apply_routes(routes_by_device)
        self._route_key = key

    def apply_design_configs(self, design_configs):
        """Load candidate `camilladsp_configs` in-memory without restarting streams or PLLs."""
        self.check()
        by_dev = dict(design_configs)
        if self.engine_backend == "rust":
            planned = {}
            for eng in self.outputs:
                dev = eng["device"]
                orig_conf = self._native_originals[dev]
                if dev not in by_dev:
                    raise RuntimeError(f"Verification config missing device {dev}.")
                planned[dev] = verify_config(orig_conf, by_dev[dev], self.cfg,
                                             is_main=(dev == self.cfg["output_device"]))
            self._native_req("swap", configs=planned)
            time.sleep(0.05)
            self._route_key = None
            return
        planned = []
        for eng in self.outputs:
            port, dev = eng["port"], eng["device"]
            _, orig_conf, _, _ = self.guard.originals[port]
            if dev not in by_dev:
                raise RuntimeError(f"Verification config missing device {dev}.")
            new_conf = verify_config(orig_conf, by_dev[dev], self.cfg, is_main=(dev == self.cfg["output_device"]))
            planned.append((eng, new_conf))

        for eng, _ in planned:
            self.guard.mute_route(eng["port"])
        if self.guard.mute_settle_s > 0:
            time.sleep(self.guard.mute_settle_s)
        # Keep partial routes muted until restoration.
        for eng, new_conf in planned:
            port = eng["port"]
            text = yaml.safe_dump(new_conf, sort_keys=False)
            rep = self._ask(port, {"SetConfig": text})
            if not rep or rep.get("result") != "Ok":
                raise RuntimeError(f"CamillaDSP rejected verification config on {eng['device']}: {rep}")
            actual = yaml.safe_load(self.guard._ws_val(port, "GetConfig") or "")
            if live._configured(actual) != live._configured(new_conf):
                raise RuntimeError(f"Verification route mismatch on {eng['device']}.")
            self.guard._verify_intact()
        self.guard.resume_routes()
        self._route_key = None

    def native_reading(self, *, include_events=False):
        return self._native_req("reading", include_events=include_events).get("reading")

    def inject_play(self, signal_f32, hold_ms=3000):
        """Push float32 interleaved test audio directly into the running Rust capture fan-out."""
        arr = np.ascontiguousarray(signal_f32, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        frames, ch = int(arr.shape[0]), int(arr.shape[1])
        rep = supervisor.request_raw(
            "/api/native_inject",
            arr.tobytes(),
            headers={
                "X-RoomFix-Token": self.token or "",
                "X-RoomFix-Frames": str(frames),
                "X-RoomFix-Channels": str(ch),
                "X-RoomFix-Hold-Ms": str(int(hold_ms)),
            },
        )
        if not rep:
            raise RuntimeError("The playback supervisor did not answer during direct sweep injection.")
        if rep.get("error"):
            raise RuntimeError(rep["error"])
        self._injected = True
        return rep

    def inject_clear(self):
        """Smoothly crossfade out of direct test-signal injection back to live capture audio."""
        if getattr(self, "engine_backend", None) != "rust" or not getattr(self, "token", None):
            self._injected = False
            return
        try:
            supervisor.request("/api/native_route", {"action": "inject_clear", "token": self.token})
        except Exception:
            pass
        finally:
            self._injected = False

    def _can_direct_inject(self, audio_dev, signal):
        if getattr(self, "engine_backend", None) != "rust" or getattr(audio_dev, "simulated", False):
            return False
        if not hasattr(audio_dev, "capture_only"):
            return False
        lib = monitor.native_wasapi()
        if lib is None or not hasattr(lib, "wasapi_capture_v1"):
            return False
        arr = np.asarray(signal)
        ch = 1 if arr.ndim == 1 else int(arr.shape[1])
        return 0 < ch <= getattr(self, "_capture_channels", 2)

    def _playrec_direct(self, audio_dev, signal, extra, timing=None):
        arr = np.ascontiguousarray(signal, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        frames = int(arr.shape[0])
        rec_frames = frames + int(round(float(extra) * audio_dev.fs))
        hold_ms = min(5000, max(1000, int((float(extra) + 1.5) * 1000)))

        def inject():
            # Windows perf_counter shares the native clock watch's QPC timebase.
            started = time.perf_counter()
            self.inject_play(arr, hold_ms=hold_ms)
            if timing is not None:
                timing.update(inject_request_s=started, inject_ack_s=time.perf_counter())

        try:
            if timing is not None:
                timing["capture_request_s"] = time.perf_counter()
            return audio_dev.capture_only(rec_frames, on_started=inject)
        finally:
            if timing is not None:
                timing["capture_return_s"] = time.perf_counter()
            self.inject_clear()

    def play_wake(self, audio_dev, cable_signal, silence_after_s=0.5):
        """Play a brief subwoofer auto-standby wake-up burst without recording."""
        self.check()
        arr = np.ascontiguousarray(cable_signal, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if self._can_direct_inject(audio_dev, arr):
            dur = arr.shape[0] / float(audio_dev.fs) + float(silence_after_s)
            hold_ms = min(5000, max(600, int((float(silence_after_s) + 0.5) * 1000)))
            try:
                self.inject_play(arr, hold_ms=hold_ms)
                end = time.monotonic() + dur
                while time.monotonic() < end:
                    self.check()
                    time.sleep(min(0.05, max(0.0, end - time.monotonic())))
            finally:
                self.inject_clear()
            return
        cable_out = audio_dev.system_output()
        audio_dev.live_pair = self
        try:
            audio_dev.playrec(arr, silence_after_s, cable_out)
        finally:
            audio_dev.live_pair = None

    def settle_pair(self, on_wait=None, timeout=45.0):
        """Wait for dual-DAC buffers to meet readiness criteria (reusing recent history)."""
        if len(self.outputs) != 2:
            return None
        pair = monitor.PairSync(self.sample, self.baseline)
        outputs = [(None, o["port"], o["device"]) for o in self.outputs]
        start = time.monotonic()
        reused = pair.prime(self.recent, [o["device"] for o in self.outputs], start)
        last = []
        while time.monotonic() - start < timeout:
            self.check()
            now = time.monotonic()
            if self.engine_backend == "rust":
                reading = self.native_reading()
            else:
                reading = monitor.read_pair(outputs, self.sample)
            last = [r["samples"] for r in reading["outputs"]] if reading else []
            if pair.update(now, reading):
                return {"wait_s": round(now - start, 2), "reused_samples": reused,
                        "buffer_difference_ms": reading["buffer_difference_ms"]}
            if on_wait:
                on_wait(round(now - start), timeout, last)
            time.sleep(1.0)
        raise TimeoutError(f"Timed out waiting for settled dual-DAC buffers. Last readings: {last}.")

    def playrec_routed(self, audio_dev, routes_by_device, cable_signal, extra=0.3, record_buffers=False):
        """Play `cable_signal` through the running engines (directly into Rust capture fan-out
        when available, bypassing VB-CABLE, or via VB-CABLE on CamillaDSP)."""
        self.check()
        self.apply_routes_cached(routes_by_device)
        direct = self._can_direct_inject(audio_dev, cable_signal)
        cable_out = None if direct else audio_dev.system_output()
        audio_dev.live_pair = self
        try:
            if record_buffers and len(self.outputs) == 2:
                before = self.buffers()
                with audio.sweep_trace(self) as trace:
                    rec = (self._playrec_direct(audio_dev, cable_signal, extra) if direct
                           else audio_dev.playrec(cable_signal, extra, cable_out))
                    after = self.buffers()
                return rec, {"before": before, "after": after, "trace": trace}
            rec = (self._playrec_direct(audio_dev, cable_signal, extra) if direct
                   else audio_dev.playrec(cable_signal, extra, cable_out))
            return rec, None
        finally:
            audio_dev.live_pair = None

    def playrec_verify(self, audio_dev, design_configs, outs, extra=1.0, on_wait=None, on_sweep=None, wake=None):
        """Verify candidate `design_configs` in-memory on the running engines without restarting."""
        self.apply_design_configs(design_configs)
        if wake is not None:
            driven_wake, _ = self.drive_to_cable(wake)
            self.play_wake(audio_dev, driven_wake, silence_after_s=0.5)
        recs, sweeps = [], []
        for out in outs:
            self.check()
            ready = self.settle_pair(on_wait) if len(self.outputs) == 2 else None
            if on_sweep:
                on_sweep(len(recs))
            before = self.buffers() if len(self.outputs) == 2 else {}
            driven, actual_scale = self.drive_to_cable(out)
            direct = self._can_direct_inject(audio_dev, driven)
            playback = {}
            cable_out = None if direct else audio_dev.system_output()
            audio_dev.live_pair = self
            try:
                if len(self.outputs) == 2:
                    with audio.sweep_trace(self) as trace:
                        rec = (self._playrec_direct(audio_dev, driven, extra, playback) if direct
                               else audio_dev.playrec(driven, extra, cable_out))
                        after = self.buffers()
                else:
                    trace, after = [], {}
                    rec = (self._playrec_direct(audio_dev, driven, extra, playback) if direct
                           else audio_dev.playrec(driven, extra, cable_out))
            finally:
                audio_dev.live_pair = None
            recs.append(rec / actual_scale if actual_scale > 0 else rec)
            info = {"before": before, "after": after, "trace": trace, "playback": playback,
                    "mode": "live", "pids": list(self.pids), "volume_db": self.volume,
                    "backend": self.backend, "ready": ready, "direct_inject": bool(direct),
                    "sweep_peak_dbfs": round(float(20 * np.log10(max(float(np.max(np.abs(driven))), 1e-12)) + self.volume), 1)}
            io_stats = getattr(audio_dev, "last_io_stats", None)
            if io_stats:
                info["audio_io"] = dict(io_stats)
            sweeps.append(info)
        return recs, sweeps
