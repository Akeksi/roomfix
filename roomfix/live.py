"""Verify an applied PC correction without owning, reloading or stopping either engine."""
import threading
import time

import numpy as np
import yaml

from . import engine, monitor, supervisor


def _configured(value):
    """CamillaDSP includes unset optional fields in GetConfig."""
    if isinstance(value, dict):
        return {k: _configured(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_configured(v) for v in value]
    return value


def active_check(app, action):
    """Return the applied correction ID only for a matching repeat check."""
    if (action == "verify" and not app.demo and engine.WINDOWS and app.design
            and (app.design.get("sub") or {}).get("device")
            and app.cfg["backend"] == "camilladsp" and not app.unapplied()):
        return app.cfg.get("correction")
    return None


class RunningPair:
    buffers = engine.session.buffers

    def __init__(self, configs, correction, cancel):
        self.configs, self.correction, self.cancel = configs, correction, cancel
        self.token = None
        self.stop = threading.Event()
        self.failure = None
        self.deadline = 0
        self.worker = None
        self.baseline = None
        self.recent = ()
        self.sample, self.backend = monitor.reader()
        self.ports = {}

    def _request(self, action):
        response = supervisor.request("/api/verification", {
            "action": action, "token": self.token, "correction": self.correction})
        if not response:
            raise RuntimeError("The playback supervisor did not answer. Check RoomFix and retry.")
        if response.get("error"):
            raise RuntimeError(response["error"])
        return response

    def __enter__(self):
        info = self._request("begin")
        self.token = info["token"]
        try:
            self.volume = info["volume"]
            self.baseline = info.get("baseline")
            self.recent = info.get("recent", ())
            self.outputs = info["outputs"]
            if (len(self.outputs) != 2 or not -60 <= self.volume <= 0
                    or [o["device"] for o in self.outputs] != [d for d, _ in self.configs]):
                raise RuntimeError("The active devices differ from this correction.")
            self.ports = {o["device"]: o["port"] for o in self.outputs}
            self.clips = {}
            self._validate()
            self.deadline = time.monotonic() + 4
            self.worker = threading.Thread(target=self._watch, name="roomfix-playback-check", daemon=True)
            self.worker.start()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def _validate(self):
        for device, conf in self.configs:
            port = self.ports[device]
            actual = yaml.safe_load(engine._ws(port, "GetConfig") or "")
            if _configured(actual) != _configured(conf):
                raise RuntimeError("Live processing differs from the result. Apply the correction and retry.")
            level = engine._ws(port, "GetVolume")
            clips = engine._ws(port, "GetClippedSamples")
            if (level is None or abs(level - self.volume) > 0.01 or engine._ws(port, "GetMute") is not False
                    or engine._ws(port, "GetState") != "Running"):
                raise RuntimeError("Both engines must be running at the same unmuted playback volume.")
            if clips is None or self.clips.setdefault(port, clips) != clips:
                raise RuntimeError("Clipping or a counter reset during verification. Check playback levels.")

    def _watch(self):
        try:
            while not self.stop.wait(0.5):
                if self.expired():
                    raise RuntimeError("Verification paused too long. Retry.")
                self._refresh()
        except Exception as exc:
            self.failure = str(exc)

    def _refresh(self):
        info = self._request("check")
        if info["outputs"] != self.outputs or info["volume"] != self.volume:
            raise RuntimeError("Playback changed during verification. Retry.")
        self.baseline = info.get("baseline")
        self.recent = info.get("recent", ())
        self.deadline = time.monotonic() + 4

    def expired(self):
        return self.failure is not None or time.monotonic() >= self.deadline

    def check(self):
        if self.expired():
            raise RuntimeError(self.failure or "Playback monitoring stopped. Retry verification.")
        if self.cancel and self.cancel.is_set():
            from .measure import Cancelled
            raise Cancelled()

    def settle(self, on_wait, timeout=45):
        # Only a fresh direct sample may authorize the sweep.
        pair = monitor.PairSync(self.sample, self.baseline)
        outputs = [(None, port, device) for device, port in self.ports.items()]
        start = time.monotonic()
        observations = []
        while time.monotonic() - start < timeout:
            self.check()
            row = monitor.read_pair(outputs, self.sample)
            now = time.monotonic()
            if not observations:
                reused = pair.prime(self.recent, list(self.ports), now)
            ready = pair.update(now, row)
            observations.append({"elapsed_s": round(now - start, 3), **(row or {})})
            if ready:
                self._validate()
                self.check()
                return dict(row, wait_s=round(now - start, 2), reused_samples=reused, observations=observations)
            if on_wait:
                on_wait(round(now - start), timeout, [v["samples"] for v in row["outputs"]] if row else [])
            if self.cancel is None:
                time.sleep(1)
            else:
                self.cancel.wait(1)
        gaps = [abs(o["buffer_difference_ms"]) for o in observations if "buffer_difference_ms" in o]
        reason = (f"Peak buffer difference {max(gaps):.2f} ms." if gaps else "Missing buffer readings.")
        raise TimeoutError(f"No suitable sweep window in {timeout:g} s. {reason} Playback was left on.")

    def drive(self, out):
        return cable_signal(out, self.volume)

    def finish(self):
        self.check()
        self._validate()
        self._refresh()
        self.check()

    def __exit__(self, *_):
        self.stop.set()
        if self.worker and self.worker.ident is not None:
            self.worker.join()
        try:
            for slot in range(len(self.ports)):
                self.sample(slot, 0)
        finally:
            supervisor.request("/api/verification", {"action": "end", "token": self.token})


def cable_signal(out, volume):
    # Compensate only attenuation, preserving the rendered driver ceilings.
    peak = float(np.max(np.abs(out)))
    if not np.isfinite(peak) or peak <= 0:
        raise RuntimeError("Invalid verification signal.")
    factor = min(10 ** (-volume / 20), 10 ** (-3 / 20) / peak)
    return out * factor
