"""Keeps the playback engines running and owns the master volume.

A background process (`roomfix --engine`), started by "Apply correction" and at login:

- starts one CamillaDSP engine per configuration file of the applied correction;
- restarts an engine that exits or stops. When its output device has gone (a TV that was
  switched off), it waits until the device is back, also under the new name Windows may
  have given it, and starts the engine again;
- holds all engines at the same volume and mute, and remembers them;
- switches between the sources: "PC" (what Windows plays, through the virtual cable, to
  every output device) and, if set up, "TV App" (what the TV's own apps play, which the TV
  sends over S/PDIF: the same speakers play it with the correction, or, when they are the
  TV's own, only the subwoofer's engine runs). Only the engines of the chosen source run;
- switches to a saved correction (from the phone, the tray icon or the roomfix page): its
  engine files are put in place and every running engine reloads its configuration,
  which takes effect without a pause while the output devices stay the same;
- serves a small HTTP API on 127.0.0.1 for the roomfix page and for hotkey scripts, and
  a page for the phone, which `tailscale serve` can make reachable from the tailnet.
"""
import functools
import json
import logging
import logging.handlers
import math
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

from . import clock_memory, config, corrections, engine, monitor

PORT = 8136  # of the HTTP API, if free. The one in use is in engine.json.
MIN_DB, MAX_DB = -60.0, 0.0
STEP_DB = 2.0  # of a volume key; half of it with Shift
RETRY_MIN, RETRY_MAX = 2.0, 30.0  # seconds before a failed engine is started again
# An engine counts as hung once it has not answered for this many seconds and this many
# questions in a row. One missed answer is no sign of trouble: a question can be lost on
# the way (AdGuard resets connections to 127.0.0.1) or come back late when the computer is
# busy, and starting the engine again for it cuts the sound for a moment.
HUNG_S, HUNG_MISSES = 10.0, 3
# CamillaDSP's rate controller can wind up its integrator after a large transient capture
# spike (pegging at ±5000 ppm) and get trapped in a repeating ~5 s buffer-underrun cycle
# because underrun restarts do not reset the rate controller. Recover that engine alone
# once it stays saturated well beyond any physical DAC clock error, with cooldown.
RATE_WARMUP_S = 30.0
RATE_SAT_PPM = 2000.0
RATE_SAT_S = 20.0
RATE_WRONG_SIGN_S = 8.0
RATE_COOLDOWN_S = 90.0
SOURCES = {"pc": "PC", "tv_app": "TV App"}
SIGNAL_DB = -80.0  # a peak above this on the S/PDIF input is sound
QUIET_S = 10.0  # seconds without sound before "no signal" is shown
NO_SIGNAL = "no sound from the TV: is it playing, with its optical output set to PCM?"
log = logging.getLogger("roomfix.engine")


def _write_atomic(path, text):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.new")
    try:
        tmp.write_text(text, encoding="utf-8")
        config.replace_file(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _plain(name):
    """A device name without the numbering Windows adds after a replug: "2 - TV", "(3- DAC)"."""
    return re.sub(r"\(\d+\s*[–-]\s*", "(", re.sub(r"^\d+\s*-\s*", "", name))


def find_device(name, available):
    """The current name of a device, or None if it is not connected."""
    if name in available:
        return name
    return next((dev for dev in available if _plain(dev) == _plain(name)), None)


def _spawn(path, port, volume, mute):
    args = [str(engine._exe()), "-p", str(port), f"--gain={volume:.1f}", *(["--mute"] if mute else []),
            "-o", str(path.with_suffix(".log")), str(path)]
    return subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=0x08000000 if sys.platform == "win32" else 0)  # no window


_listed = {"at": -1e9, "devices": None}


def _connected(kind):
    """Names of the devices of a kind ("outputs", "inputs") connected right now, or None if
    they cannot be listed. One listing serves both kinds for a second: it is slow."""
    if time.monotonic() - _listed["at"] > 1.0:
        try:
            from . import audio
            _listed["devices"] = audio.list_devices(fresh=True)
        except Exception:
            _listed["devices"] = None
        _listed["at"] = time.monotonic()
    return [dev["name"] for dev in (_listed["devices"] or {}).get(kind, [])] or None


def _outputs():
    return _connected("outputs")


def _inputs():
    return _connected("inputs")


class Engine:
    """One CamillaDSP process. Only the supervisor's loop starts and stops it."""

    def __init__(self, sup, path, port, listen=False, slot=0):
        self.sup, self.path, self.port, self.slot = sup, path, port, slot
        self.proc, self.status, self.detail = None, "stopped", ""
        self.next_try, self.retry, self.started = 0.0, RETRY_MIN, 0.0
        self.answered, self.misses = 0.0, 0  # when it last answered; questions unanswered since
        self.sent = None  # (volume, mute) the engine has
        self.clipped = 0
        self._rate_sat_since = None
        self._rate_wrong_since = None
        self._last_rate_recovery = -1e9
        # listen: tell when no sound arrives (the TV's S/PDIF input; silence on the virtual
        # cable just means that nothing plays). signal: True, False, or None = not known.
        self.listen, self.signal, self.heard = listen, None, 0.0
        try:
            self.device = self._playback(self._conf()).get("device") or ""
        except Exception:
            self.device = ""

    def _conf(self):
        return yaml.safe_load(self.path.read_text(encoding="utf-8"))

    @staticmethod
    def _playback(conf):
        return conf["devices"]["playback"]

    def _missing(self):
        """The output or input device, if it is not connected. Follows a device that Windows
        renamed ("SPDIF In (2- G5)" to "SPDIF In (3- G5)")."""
        conf = self._conf()
        missing, renamed = None, False
        for key in ("playback", "capture"):
            dev = conf["devices"].get(key) or {}
            if dev.get("type") != "Wasapi" or not dev.get("device"):
                continue
            # a loopback capture records an output device
            available = self.sup.outputs() if key == "playback" or dev.get("loopback") else self.sup.inputs()
            if available is None:
                continue
            found = find_device(dev["device"], available)
            if found is None:
                missing = missing or dev["device"]
            elif found != dev["device"]:
                log.info("%s is now called %s", dev["device"], found)
                dev["device"], renamed = found, True
        # Upgrade only the live copy of RoomFix's older dual-output presets (adjust_period 1/2/3 -> 10).
        devices = conf["devices"]
        upgrade = (len(self.sup.engines) == 2 and conf.get("title") in ("roomfix", "roomfix TV App")
                   and devices.get("target_level") == engine.TARGET_LEVEL
                   and devices.get("adjust_period") in (1, 2, 3)
                   and devices.get("adjust_period") != engine.DUAL_ADJUST_PERIOD
                   and devices.get("enable_rate_adjust") is True)
        if upgrade:
            devices["adjust_period"] = engine.DUAL_ADJUST_PERIOD
        if renamed or upgrade:
            self.device = self._playback(conf).get("device") or ""
            config.write_text(self.path, yaml.safe_dump(conf, sort_keys=False))
        return missing

    def _start(self, now):
        missing = self._missing()
        if missing:
            if self.status != "waiting" or missing not in self.detail:
                log.info("waiting for %s", missing)
            self.status, self.detail = "waiting", f"{missing} is not connected"
            self.next_try, self.retry = now + RETRY_MIN, RETRY_MIN  # start at once when it returns
            return
        log.info("starting the engine for %s", self.device or self.path.name)
        with self.sup.lock:
            volume, mute = self.sup.volume, self.sup.mute
        self.proc = self.sup.spawn(self.path, self.port, volume, mute)
        self.sent, self.started, self.status, self.detail = (volume, mute), now, "starting", ""
        self.answered, self.misses, self.clipped = now, 0, 0  # (it has this long to open its API)
        self.signal, self.heard = None, now
        self._rate_sat_since = self._rate_wrong_since = None

    def _failed(self, now, why):
        log.warning("engine for %s %s; next try in %.0f s", self.device or self.path.name, why, self.retry)
        self.proc, self.status, self.detail = None, "waiting", why
        self.next_try, self.retry = now + self.retry, min(self.retry * 2, RETRY_MAX)

    def _last_error(self):
        try:
            lines = self.path.with_suffix(".log").read_text(errors="replace").splitlines()
            text = next(line for line in reversed(lines) if "ERROR" in line)
            return ": " + re.sub(r"\x1b\[[0-9;]*m", "", text).split("> ", 1)[-1].strip()[:200]
        except (OSError, StopIteration):
            return ""

    def _native(self):
        """Use the persistent Rust WebSocket client unless `sup.ask` was replaced (e.g. tests)."""
        return monitor.native_control() if self.sup.ask is engine._request else None

    def stop(self):
        """Ask CamillaDSP to exit, which closes the audio device properly; kill it if it does not."""
        proc, self.proc, self.sent = self.proc, None, None
        ctrl = self._native()
        if proc is not None and proc.poll() is None:
            if ctrl is not None:
                ctrl.engine_command_v1(self.slot, self.port, 2)  # Exit + close slot
            else:
                self.sup.ask(self.port, "Exit")
            try:
                proc.wait(3)
            except subprocess.TimeoutExpired:
                pass
            if proc.poll() is None:
                proc.kill()
                proc.wait(3)
        elif ctrl is not None:
            ctrl.engine_poll_v1(self.slot, 0, 0)
        self._rate_sat_since = self._rate_wrong_since = None
        self.status, self.detail, self.signal = "stopped", "", None

    def restart(self, now):
        self.stop()
        self.next_try, self.retry = now, RETRY_MIN

    def reload(self, now):
        """Take up the new contents of the configuration file. A running engine swaps its
        processing without stopping; one that refuses the file is started again with it."""
        try:
            self.device = self._playback(self._conf()).get("device") or ""
        except Exception:
            pass
        if self.proc is None or self.proc.poll() is not None:
            self.next_try, self.retry = now, RETRY_MIN  # (starts with the new file)
            return
        # a saved correction names the devices as they were called then: their names of
        # today go into the file first ("1 - TV" is now "2 - TV"), or the engine would let go
        # of its device to look for the old name
        try:
            missing = self._missing()
        except Exception:
            missing = None
        if missing:
            log.info("the new configuration needs %s, which is not connected", missing)
            return self.restart(now)
        with self.sup.lock:
            unmuted = not self.sup.mute
        ctrl = self._native()
        if unmuted:
            if ctrl is not None:
                ctrl.engine_command_v1(self.slot, self.port, 3)  # SetMute(true)
            else:
                self.sup.ask(self.port, {"SetMute": True})
            if self.sup.clock is time.monotonic:
                time.sleep(0.11)
        if ctrl is not None:
            reloaded = bool(ctrl.engine_command_v1(self.slot, self.port, 1))  # Reload
            reply = {"result": "Ok"} if reloaded else {"result": "Error"}
        else:
            reply = self.sup.ask(self.port, "Reload")
        if reply and reply.get("result") == "Ok":
            log.info("engine for %s reloaded its configuration", self.device or self.path.name)
            self.clipped = 0
            self.sent = None  # give it the volume again, to be sure
            self.push()
        else:
            log.warning("engine for %s did not reload (%s): starting it again", self.device or self.path.name,
                        (reply or {}).get("result"))
            self.restart(now)

    def check(self, now):
        if self.proc is not None and self.proc.poll() is not None:
            self._failed(now, "stopped" + self._last_error())
        if self.proc is None:
            if now >= self.next_try:
                self._start(now)
            return
        ctrl = self._native()
        poll = None
        if ctrl is not None:
            poll = ctrl.engine_poll_v1(self.slot, self.port, 1 if self.listen else 0)
            state = monitor.ENGINE_STATES.get(poll.state)
        else:
            state = (self.sup.ask(self.port, "GetState") or {}).get("value")
        if state is None:
            self.misses += 1
            if self.misses >= HUNG_MISSES and now - self.answered > HUNG_S:
                silent = now - self.answered
                why = self._last_error() if self.answered == self.started else ""  # (this run's log)
                self.stop()
                if "websocket server" in why.lower():
                    # another program holds its port: CamillaDSP plays on, but without its
                    # API, and would do so again on the same port
                    self.port = _free_ports(1)[0]
                self._failed(now, f"did not answer for {silent:.0f} s{why}")
            return
        if self.misses and self.answered > self.started:  # (not while it was starting)
            log.info("engine for %s answers again, after %d unanswered question(s) in %.0f s",
                     self.device or self.path.name, self.misses, now - self.answered)
        self.answered, self.misses = now, 0
        if state == "Inactive":
            reason = (self.sup.ask(self.port, "GetStopReason") or {}).get("value")
            self.stop()
            self._failed(now, f"stopped: {reason}")
            return
        self.status, self.detail = ("starting" if state == "Starting" else "running"), ""
        if now - self.started > 60:
            self.retry = RETRY_MIN
        if self.listen:
            if poll is not None:
                if poll.has_peak and poll.peak_db > SIGNAL_DB:
                    self.heard = now
                self.signal = now - self.heard < QUIET_S
                if not self.signal:
                    self.detail = NO_SIGNAL
            else:
                self._hear(now)
        if poll is not None:
            if poll.has_clipped:
                self.clipped = int(poll.clipped)
        else:
            clipped = (self.sup.ask(self.port, "GetClippedSamples") or {}).get("value")
            if isinstance(clipped, (int, float)):
                self.clipped = int(clipped)
        self.push()

    def check_rate_health(self, now, samples, rate_ppm, target=engine.TARGET_LEVEL):
        """Detect a wedged CamillaDSP rate controller (integrator windup / underrun limit
        cycle) and restart only this engine so its resampler resets cleanly to 0 ppm."""
        if (self.proc is None or self.status != "running"
                or now - self.started < RATE_WARMUP_S
                or now - self._last_rate_recovery < RATE_COOLDOWN_S):
            self._rate_sat_since = self._rate_wrong_since = None
            return False
        if not (math.isfinite(rate_ppm) and math.isfinite(samples)):
            self._rate_sat_since = self._rate_wrong_since = None
            return False
        saturated = abs(rate_ppm) >= RATE_SAT_PPM
        # Wrong sign: commanding fast drain (-2000+ ppm) when buffer is ALREADY below target
        # (the signature of CamillaDSP's underrun limit cycle), or fast fill when already above.
        wrong_sign = (rate_ppm <= -RATE_SAT_PPM and samples < target) or (
            rate_ppm >= RATE_SAT_PPM and samples > target
        )
        if saturated:
            if self._rate_sat_since is None:
                self._rate_sat_since = now
        else:
            self._rate_sat_since = None
        if wrong_sign:
            if self._rate_wrong_since is None:
                self._rate_wrong_since = now
        else:
            self._rate_wrong_since = None

        stuck_sat = self._rate_sat_since is not None and (now - self._rate_sat_since >= RATE_SAT_S)
        stuck_wrong = self._rate_wrong_since is not None and (now - self._rate_wrong_since >= RATE_WRONG_SIGN_S)
        if stuck_sat or stuck_wrong:
            dur = now - (self._rate_wrong_since if stuck_wrong else self._rate_sat_since)
            log.warning(
                "engine for %s rate controller wedged (%.0f ppm, buffer %d samples for %.0f s): "
                "restarting to recover sync",
                self.device or self.path.name, rate_ppm, int(samples), dur,
            )
            self._last_rate_recovery = now
            self.restart(now)
            return True
        return False

    def _hear(self, now):
        """Whether sound arrives at the input. An S/PDIF input is silent when the TV is off or
        paused, but also when it sends Dolby or DTS instead of PCM, which is easy to miss."""
        peaks = (self.sup.ask(self.port, {"GetCaptureSignalPeakSince": 2.0}) or {}).get("value")
        if isinstance(peaks, list) and peaks and max(peaks) > SIGNAL_DB:
            self.heard = now  # (no answer: as before. A reset connection is not silence.)
        self.signal = now - self.heard < QUIET_S
        if not self.signal:
            self.detail = NO_SIGNAL

    def push(self):
        """Give the engine the volume in force, unless it already has it."""
        with self.sup.lock:
            want = (self.sup.volume, self.sup.mute)
        if self.proc is None or self.sent == want:
            return
        ctrl = self._native()
        if ctrl is not None:
            if ctrl.engine_set_volume_mute_v1(self.slot, self.port, float(want[0]), 1 if want[1] else 0):
                self.sent = want
            return
        replies = [self.sup.ask(self.port, {"SetVolume": want[0]}), self.sup.ask(self.port, {"SetMute": want[1]})]
        if all(r and r.get("result") == "Ok" for r in replies):
            self.sent = want


def _paths(files):
    """A list of paths from a list, one path, or None."""
    if not files:
        return []
    return [Path(files)] if isinstance(files, (str, os.PathLike)) else [Path(p) for p in files]


class NativeProc:
    """Process-identity token for one output slot of the in-process Rust playback engine."""

    def __init__(self, pid, slot, generation, read_status):
        self.pid = int(pid)
        self.native_slot = int(slot)
        self.generation = int(generation)
        self.read_status = read_status
        self.alive = True

    def poll(self):
        return None if self.alive else 0

    def __eq__(self, other):
        return (isinstance(other, NativeProc) and self.pid == other.pid
                and self.native_slot == other.native_slot and self.generation == other.generation)

    def __hash__(self):
        return hash((self.pid, self.native_slot, self.generation))


class NativeEngineHost:
    """Owns the single in-process multi-DAC Rust WASAPI engine (`roomfix_monitor.dll`)."""

    def __init__(self, sup, api=None):
        self.sup = sup
        if api is None:
            self.api = (monitor.dsp_start, monitor.dsp_swap_pipeline, monitor.dsp_set_volume_mute,
                        monitor.dsp_status, monitor.dsp_stop)
            self.inject_fn = monitor.dsp_inject
            self.inject_clear_fn = monitor.dsp_inject_clear
        else:
            self.api = api
            self.inject_fn = api[5] if len(api) > 5 else None
            self.inject_clear_fn = api[6] if len(api) > 6 else None
        self.clocks = clock_memory.ClockMemory(config.data_dir() / "clock-estimates.json", _write_atomic)
        self.active_group = None
        self.generation = 0
        self.sent = None
        self._last_start_err = ""

    def _build_spec(self, engines, volume, mute):
        confs = []
        for eng in engines:
            missing = eng._missing()
            if missing:
                return None, f"{missing} is not connected"
            confs.append((eng, eng._conf()))
        if not confs:
            return None, "No output configurations available."
        dev0 = confs[0][1].get("devices") or {}
        cap = dev0.get("capture") or {}
        outputs = []
        for eng, conf in confs:
            pb = (conf.get("devices") or {}).get("playback") or {}
            outputs.append({
                "device": pb.get("device") or eng.device or "",
                "channels": int(pb.get("channels", 2)),
                "exclusive": bool(pb.get("exclusive", True)),
                "config": conf,
            })
        return {
            "samplerate": int(dev0.get("samplerate", 48000)),
            "target_level": float(dev0.get("target_level") or engine.TARGET_LEVEL),
            "volume_db": float(volume),
            "mute": bool(mute),
            "capture": {
                "device": cap.get("device") or "",
                "channels": int(cap.get("channels", 2)),
                "loopback": bool(cap.get("loopback", False)),
            },
            "outputs": outputs,
        }, ""

    def start_or_reload(self, group_name, engines):
        with self.sup.lock:
            volume, mute = self.sup.volume, self.sup.mute
        spec, err = self._build_spec(engines, volume, mute)
        if spec is None:
            self._last_start_err = err
            for eng in engines:
                eng.status, eng.detail = "waiting", err
                if eng.proc:
                    eng.proc.alive = False
                eng.proc = None
            return False
        self.clocks.prepare(group_name, spec)
        rc = self.api[0](spec)
        if rc < 0:
            self._last_start_err = f"Native Rust engine failed to start (code {rc})"
            log.warning(self._last_start_err)
            for eng in engines:
                eng.status, eng.detail = "waiting", self._last_start_err
                if eng.proc:
                    eng.proc.alive = False
                eng.proc = None
            return False
        self.active_group = group_name
        self.sent = (volume, mute)
        self._last_start_err = ""
        log.info("native Rust engine %s for %s (%d output(s))",
                 "reloaded in-place" if rc == 1 else "started", group_name, len(engines))
        return True

    def stop(self):
        self.api[4]()
        self.active_group = None
        self.sent = None
        for eng in self.sup._all():
            if isinstance(eng, NativeEngine):
                if eng.proc:
                    eng.proc.alive = False
                eng.proc = None
                eng.status, eng.detail, eng.signal = "stopped", "", None

    def push(self):
        if self.active_group is None:
            return
        with self.sup.lock:
            want = (self.sup.volume, self.sup.mute)
        if self.sent == want:
            return
        if self.api[2](want[0], want[1]):
            self.sent = want

    def sync_status(self, group_name, engines, now):
        if self.active_group != group_name:
            return
        st = self.api[3]()
        if not st or not st.get("running"):
            for eng in engines:
                if eng.proc:
                    eng.proc.alive = False
                eng.proc = None
                eng.status = "waiting"
                eng.detail = self._last_start_err or "Native Rust engine stopped"
            self.active_group = None
            return
        self.clocks.observe(st, now, self.sup._verifying())
        gen = int(st.get("generation", 1))
        pid = int(st.get("pid", os.getpid()))
        self.generation = gen
        cap = st.get("capture") or {}
        cap_peak = float(cap.get("peak_db", -1000.0))
        by_slot = {int(o.get("slot", -1)): o for o in (st.get("outputs") or [])}
        for eng in engines:
            o = by_slot.get(eng.slot)
            if not o:
                continue
            prev_status = eng.status
            eng.device = o.get("device") or eng.device
            eng.status = o.get("status") or "waiting"
            if cap.get("status") in ("waiting", "starting"):
                eng.status = cap["status"]
            eng.detail = o.get("detail") or (cap.get("detail") if cap.get("status") == "waiting" else "")
            eng.format = o.get("format") or ""
            eng.saved_ppm = self.clocks.saved(eng.slot, eng.format)
            eng.clipped = int(o.get("clipped") or 0)
            if eng.status == "running" and prev_status != "running":
                log.info("native Rust output running: %s (%s)", eng.device, eng.format or "unknown format")
            elif eng.status == "waiting" and eng.detail and prev_status != "waiting":
                log.warning("native Rust output waiting: %s (%s)", eng.device, eng.detail)
            if eng.status == "running":
                if eng.proc is None or eng.proc.generation != gen or not eng.proc.alive:
                    eng.proc = NativeProc(pid, eng.slot, gen, self.api[3])
                if eng.listen:
                    if cap_peak > SIGNAL_DB:
                        eng.heard = now
                    eng.signal = now - eng.heard < QUIET_S
                    if not eng.signal:
                        eng.detail = NO_SIGNAL
            else:
                if eng.proc:
                    eng.proc.alive = False
                eng.proc = None
                eng.signal = None


class NativeEngine:
    """Slot adapter representing one output DAC inside the unified Rust playback engine."""

    def __init__(self, sup, host, group_name, path, listen=False, slot=0):
        self.sup, self.host, self.group_name = sup, host, group_name
        self.path, self.port, self.listen, self.slot = Path(path), 0, listen, int(slot)
        self.proc = None
        self.status, self.detail, self.signal, self.clipped, self.format = "stopped", "", None, 0, ""
        self.heard = 0.0
        self.started = 0.0
        try:
            self.device = Engine._playback(self._conf()).get("device") or ""
        except Exception:
            self.device = ""

    def _conf(self):
        return yaml.safe_load(self.path.read_text(encoding="utf-8"))

    def _missing(self):
        """Resolve renamed capture/playback devices in YAML just like Engine._missing()."""
        conf = self._conf()
        devices = conf.get("devices") or {}
        renamed, missing = False, None
        for role, names in (("playback", self.sup.outputs), ("capture", self.sup.inputs)):
            sec = devices.get(role) or {}
            name = sec.get("device")
            if not name:
                continue
            avail = self.sup.outputs() if role == "capture" and sec.get("loopback") else names()
            if avail is None:
                continue
            found = find_device(name, avail)
            if found is None:
                missing = missing or name
            elif found != name:
                log.info("%s device is now called %s (was %s)", role, found, name)
                sec["device"] = found
                renamed = True
        if renamed:
            self.device = Engine._playback(conf).get("device") or ""
            config.write_text(self.path, yaml.safe_dump(conf, sort_keys=False))
        return missing

    def check(self, now):
        group = self.sup.groups.get(self.group_name) or []
        if self.slot == 0:
            if self.host.active_group != self.group_name:
                self.heard = now
                self.started = now
                self.host.start_or_reload(self.group_name, group)
            self.host.sync_status(self.group_name, group, now)
            self.host.push()

    def reload(self, now):
        if self.slot == 0 and self.group_name == self.sup.source and self.sup.enabled:
            group = self.sup.groups.get(self.group_name) or []
            self.host.start_or_reload(self.group_name, group)
            self.host.sync_status(self.group_name, group, now)

    def restart(self, now):
        if self.host.active_group == self.group_name:
            self.host.stop()

    def stop(self):
        if self.host.active_group == self.group_name:
            self.host.stop()
        else:
            if self.proc:
                self.proc.alive = False
            self.proc = None
            self.status, self.detail, self.signal = "stopped", "", None

    def push(self):
        if self.slot == 0:
            self.host.push()

    def check_rate_health(self, now, samples, rate_ppm, target=engine.TARGET_LEVEL):
        # Native Rust bounds its fallback integrator internally. Skip CamillaDSP rate checks.
        return False


class Supervisor:
    def __init__(self, files, spawn=_spawn, ask=None, outputs=_outputs, clock=time.monotonic, tv_app=None,
                 inputs=_inputs, engine_backend=None, native_api=None):
        """files: one configuration per output device of the PC source; tv_app: those of the
        TV App source, if it is set up (a list, or one path)."""
        self.files = list(files)
        self.tv_app = _paths(tv_app)
        self.spawn, self.ask, self.outputs, self.inputs, self.clock = spawn, ask or engine._request, outputs, inputs, clock
        self._explicit_backend = engine_backend
        if engine_backend is not None:
            self.engine_backend = engine_backend
        elif spawn is _spawn and config.load().get("backend") == "rust" and monitor.native_dsp() is not None:
            self.engine_backend = "rust"
        else:
            self.engine_backend = "camilladsp"
        self._native_host = NativeEngineHost(self, api=native_api)
        self.lock = threading.Lock()  # volume and mute
        self.quit = threading.Event()
        try:
            saved = json.loads(self._volume_file().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
        self.volume = self._clamp(saved.get("volume", 0.0))
        self.mute = bool(saved.get("mute", False))
        self.enabled = bool(saved.get("enabled", True))  # off: engines stopped, the tray icon stays
        self.keys = bool(saved.get("keys", True))  # the volume keys of the keyboard set this volume
        self.engine_lock = threading.RLock()  # the loop and a reload both change the engines
        self._build(self.files, tv_app)
        # the source chosen last time; PC if the TV App source is no longer set up
        self.source = saved.get("source") if saved.get("source") in self.groups else "pc"
        self._restart = False
        self.switched = None  # (id, when) of the last switch to a saved correction
        self.listeners = []  # told when the API changed the volume, mute or power: the tray shows it
        self._push_event = threading.Event()
        self._save_dirty = False
        self._push_thread = None
        self.timing = None
        self.sync_recent = None
        self._verification = None

    def _verifying(self):
        return self._verification is not None and self.clock() < self._verification["until"]

    def _running_pc_outputs(self):
        if not self.enabled or self.source != "pc" or not self.engines:
            return None
        outputs = tuple((e.proc, e.port, e.device) for e in self.engines)
        if any(e.status != "running" for e in self.engines) or any(proc is None for proc, _, _ in outputs):
            return None
        return outputs

    def verification(self, body):
        """Short local reservation for live verification or continuous-engine calibration.
        No volume increases, preset switches, or persistent flags."""
        with self.engine_lock, self.lock:
            action = body.get("action")
            active = self._verification
            if action == "begin":
                if self._verifying() or (active and active.get("mode") == "calibrate"):
                    raise ValueError("A live measurement or verification is already running.")
                mode = body.get("mode") or "verify"
                if mode not in ("verify", "calibrate"):
                    raise ValueError("Invalid reservation mode.")
                if mode == "verify":
                    outputs = monitor.pair(self)
                    if not outputs or self.source != "pc" or self.mute or self._restart:
                        raise ValueError("Select PC, unmute and wait for both engines before verifying.")
                    cid = corrections.active()
                    if not cid or cid != body.get("correction"):
                        raise ValueError("The active correction changed. Refresh and retry.")
                else:
                    outputs = self._running_pc_outputs()
                    if not outputs or self.mute or self._restart:
                        raise ValueError("Select PC, unmute and wait for the playback engines before calibrating.")
                    want_devs = body.get("devices")
                    if want_devs is not None and [d for _, _, d in outputs] != list(want_devs):
                        raise ValueError("Running playback devices differ from Setup.")
                    cid = None
                active = {"token": secrets.token_hex(16), "mode": mode, "pair": outputs,
                          "volume": self.volume, "correction": cid, "until": self.clock() + 10,
                          "interrupted": False}
                self._verification = active
                log.info("%s on running engines %s",
                         "calibrating" if mode == "calibrate" else "verifying",
                         [p.pid for p, _, _ in outputs])
            elif not active or body.get("token") != active["token"]:
                raise ValueError("The verification reservation ended.")
            if action == "recover" and active["mode"] == "calibrate":
                if self.engine_backend == "rust" and self._native_host.inject_clear_fn:
                    self._native_host.inject_clear_fn()
                active["interrupted"] = True
                self._restart = True
                return {"recovering": True}
            if action == "end":
                if self.engine_backend == "rust" and self._native_host.inject_clear_fn:
                    self._native_host.inject_clear_fn()
                if active["mode"] == "calibrate" and active["interrupted"]:
                    self._restart = True
                self._verification = None
                return {"ended": True}
            if action not in ("begin", "check", "unmute_routes"):
                raise ValueError("Invalid verification operation.")
            outputs = active["pair"]
            mode = active.get("mode", "verify")
            current = monitor.pair(self) if mode == "verify" else self._running_pc_outputs()
            corr_changed = mode == "verify" and active["correction"] != corrections.active()
            if (not self._verifying() or active["interrupted"] or self.quit.is_set()
                    or self.mute or self.volume != active["volume"] or self.source != "pc"
                    or outputs != current or any(p.poll() is not None for p, _, _ in outputs)
                    or corr_changed):
                raise ValueError("Playback changed during measurement. Retry with the engines running.")
            if action == "unmute_routes":
                if mode != "calibrate" or self.engine_backend != "camilladsp":
                    raise ValueError("Invalid calibration unmute.")
                for _, port, _ in outputs:
                    reply = self.ask(port, {"SetMute": False})
                    if not reply or reply.get("result") != "Ok":
                        raise ValueError("Failed to unmute a calibration route.")
            active["until"] = self.clock() + 10
            timing = self.timing
            baseline = (timing[1].get("sync") if timing and timing[0] == outputs
                        and 0 <= time.time() - timing[1]["timestamp"] < 6 else None)
            return {"token": active["token"], "volume": self.volume,
                    "engine_backend": self.engine_backend,
                    "recent": (self.sync_recent[1] if self.sync_recent and self.sync_recent[0] == outputs else ()),
                    "baseline": baseline,
                    "outputs": [{"device": device, "port": port, "pid": proc.pid,
                                 "slot": getattr(proc, "native_slot", idx)}
                                for idx, (proc, port, device) in enumerate(outputs)]}

    def native_route(self, body):
        """Local-only in-memory pipeline swap & status API for continuous calibration on the
        in-process Rust playback engine. Requires an active `calibrate` reservation token."""
        with self.engine_lock, self.lock:
            if self.engine_backend != "rust":
                raise ValueError("Native routing is only active when using the Rust playback engine.")
            active = self._verification
            if (not active or active.get("mode") != "calibrate"
                    or body.get("token") != active.get("token") or not self._verifying()
                    or active.get("interrupted")):
                raise ValueError("Calibration reservation is not active.")
            action = body.get("action")
            st = self._native_host.api[3]()
            if not st or not st.get("running"):
                raise ValueError("Native Rust playback engine is not running.")
            by_dev = {o["device"]: o for o in (st.get("outputs") or [])}
            if action == "get":
                return {
                    "volume": float(st.get("volume_db", self.volume)),
                    "mute": bool(st.get("mute", self.mute)),
                    "outputs": [
                        {
                            "device": o["device"],
                            "slot": o["slot"],
                            "status": o["status"],
                            "config": json.loads(o["config_json"]) if o.get("config_json") else None,
                        }
                        for o in (st.get("outputs") or [])
                    ],
                }
            if action == "reading":
                slots = [(p.native_slot, d) for p, _, d in active["pair"]]
                if len(slots) != 2:
                    raise ValueError("A timing reading requires two outputs.")
                reading = monitor.native_reading(st, slots, include_events=bool(body.get("include_events")))
                # Avoid copying sixteen full historical render snapshots per slot into each poll.
                for output in (reading or {}).get("outputs", []):
                    watch = output.get("clock_watch") or {}
                    if "recent_events" in watch:
                        watch["recent_events"] = [
                            {k: e[k] for k in ("events", "event_s", "frames", "confidence") if k in e}
                            for e in watch["recent_events"]]
                return {"reading": reading}
            if action == "buffers":
                return {"buffers": {o["device"]: float(o.get("samples", 0.0)) for o in (st.get("outputs") or [])}}
            if action == "inject_clear":
                if self._native_host.inject_clear_fn:
                    self._native_host.inject_clear_fn()
                return {"ok": True}
            if action == "swap":
                if self.mute or self.volume != active["volume"]:
                    raise ValueError("Playback volume or mute changed during calibration.")
                configs = body.get("configs") or {}
                for dev, conf in configs.items():
                    o = by_dev.get(dev)
                    if not o:
                        raise ValueError(f"Unknown native output device: {dev}")
                    if not self._native_host.api[1](int(o["slot"]), conf):
                        raise ValueError(f"Native Rust engine rejected route for {dev}.")
                # Worker threads acknowledge after the fade-out and pointer exchange.
                deadline = time.monotonic() + 0.6
                while True:
                    state = self._native_host.api[3]() or {}
                    current = {o["device"]: o for o in state.get("outputs", [])}
                    if any(current.get(d, {}).get("status") != "running" for d in configs):
                        raise ValueError("An output stopped during calibration.")
                    if not any(current[d].get("swap_pending") for d in configs):
                        break
                    if time.monotonic() >= deadline:
                        raise ValueError("Playback did not acknowledge the calibration route.")
                    time.sleep(.005)
                return {"ok": True}
            raise ValueError(f"Invalid native route action: {action!r}")

    def native_inject(self, token, raw_bytes, frames, channels, hold_ms=3000):
        """Local-only direct float32 sweep injection into the running native Rust engine."""
        with self.engine_lock, self.lock:
            if self.engine_backend != "rust":
                raise ValueError("Direct injection requires the native Rust playback engine.")
            active = self._verification
            if (not active or active.get("mode") != "calibrate"
                    or token != active.get("token") or not self._verifying()
                    or active.get("interrupted")):
                raise ValueError("Calibration reservation is not active.")
            if self.mute or self.volume != active["volume"]:
                raise ValueError("Playback volume or mute changed during calibration.")
            if not self._native_host.inject_fn:
                raise ValueError("Direct injection is not supported by this native engine.")
            frames_i, ch_i, hold_i = int(frames), int(channels), max(0, min(int(hold_ms), 5000))
            if frames_i <= 0 or ch_i <= 0 or len(raw_bytes) != frames_i * ch_i * 4:
                raise ValueError("Invalid injected audio buffer dimensions.")
            if not self._native_host.inject_fn(raw_bytes, frames_i, ch_i, hold_i):
                raise ValueError("Native Rust engine rejected direct sweep injection.")
            return {"ok": True}

    def _interrupt_verification(self):
        if self._verifying():
            self._verification["interrupted"] = True
            if self.engine_backend == "rust" and self._native_host.inject_clear_fn:
                try:
                    self._native_host.inject_clear_fn()
                except Exception:
                    pass

    def _build(self, files, tv_app):
        self.files, self.tv_app = list(files), _paths(tv_app)
        if self.engine_backend == "rust":
            self.groups = {"pc": [NativeEngine(self, self._native_host, "pc", path, slot=i)
                                  for i, path in enumerate(self.files)]}
            if self.tv_app:
                self.groups["tv_app"] = [NativeEngine(self, self._native_host, "tv_app", path,
                                                      listen=i == 0, slot=i)
                                         for i, path in enumerate(self.tv_app)]
            return
        ports = _free_ports(len(self.files) + len(self.tv_app))
        self.groups = {"pc": [Engine(self, path, port, slot=i)
                              for i, (path, port) in enumerate(zip(self.files, ports))]}
        if self.tv_app:  # (they all hear the same input: one says whether sound arrives)
            self.groups["tv_app"] = [Engine(self, path, port, listen=i == 0, slot=i)
                                     for i, (path, port) in enumerate(zip(self.tv_app, ports[len(self.files):]))]

    @property
    def engines(self):
        """The engines of the chosen source: the ones that run."""
        return self.groups[self.source]

    @staticmethod
    def _volume_file():
        return config.data_dir() / "volume.json"

    @staticmethod
    def _clamp(value):
        try:
            return round(max(MIN_DB, min(MAX_DB, float(value))), 1)
        except (TypeError, ValueError):
            return 0.0

    def _all(self):
        return [eng for group in self.groups.values() for eng in group]

    def check(self):
        """One round of the supervisor's loop: look after every engine."""
        with self.engine_lock:
            self._check()

    def _check(self):
        now = self.clock()
        restart, self._restart = self._restart, False
        source, freed = self.source, False  # (the API may switch the source meanwhile)
        # First stop what must not run: the engines of the other source hold the same
        # output devices, which an engine opens for itself alone.
        for name, group in self.groups.items():
            if self.enabled and name == source:
                continue
            for eng in group:
                try:
                    if eng.proc is not None or eng.status != "stopped":
                        eng.restart(now)  # stops it; starts at once when chosen or switched on again
                        freed = True
                except Exception:
                    log.exception("engine stop failed")
        if not self.enabled or freed:  # give Windows a moment to release the devices
            return
        # Failsafe: if a continuous-calibration client crashed or was interrupted without
        # restoring its SetConfig routes, reload the saved on-disk configs automatically.
        with self.lock:
            cal = self._verification
            stale_cal = (cal is not None and cal.get("mode") == "calibrate"
                         and (now >= cal["until"] or cal["interrupted"]))
            if stale_cal:
                self._verification = None
        if stale_cal and not restart:
            log.warning("continuous calibration reservation ended unexpectedly: reloading saved configs")
            if self.engine_backend == "rust" and self._native_host.inject_clear_fn:
                try:
                    self._native_host.inject_clear_fn()
                except Exception:
                    pass
            for eng in self.groups.get("pc", []):
                try:
                    eng.reload(now)
                    if isinstance(eng, Engine):
                        eng.sent = None
                        eng.push()
                except Exception:
                    self._restart = True
                    log.exception("failsafe reload failed")
        for eng in self.groups[source]:
            try:
                # Slot zero owns the shared native host. Restarting slot one
                # would tear down both streams just opened by slot zero.
                if restart and (not isinstance(eng, NativeEngine) or eng.slot == 0):
                    eng.restart(now)
                eng.check(now)
            except Exception:
                log.exception("engine check failed")
        # Watchdog: recover any single dual-output engine wedged in a saturated rate-controller loop
        if not restart and not self._verifying():
            timing = self.timing
            engines = self.groups[source]
            if (timing and timing[0] == monitor.pair(self)
                    and len(engines) == len(timing[1].get("outputs") or ())
                    and time.time() - timing[1].get("timestamp", 0) < 8):
                for eng, out in zip(engines, timing[1]["outputs"]):
                    try:
                        if eng.check_rate_health(now, out["samples"], out["rate_ppm"]):
                            eng.check(now)
                    except Exception:
                        log.exception("engine rate health check failed")

    def stop(self):
        self._push_event.set()
        with self.lock:
            if self._save_dirty:
                self._save_dirty = False
                self._changed()
        with self.engine_lock:
            for eng in self._all():
                eng.stop()

    def reload(self, files=None, tv_app=None):
        """The applied correction's files have changed: every engine takes up its new
        configuration. Without a pause, unless the output devices are no longer the same
        set of files (say a subwoofer on its own device was added): then they start anew."""
        if files is None:
            files, tv_app = engine._yamls(), engine._tv_app_files()
        if not files:
            raise ValueError("no correction has been applied")
        with self.engine_lock:
            if self._verifying():
                raise ValueError("Finish verification before reloading the correction.")
            now = self.clock()
            want_backend = self.engine_backend
            if self._explicit_backend is None and self.spawn is _spawn:
                cfg_be = config.load().get("backend")
                if cfg_be == "rust" and monitor.native_dsp() is not None:
                    want_backend = "rust"
                elif cfg_be == "camilladsp":
                    want_backend = "camilladsp"
            same_files = (list(map(Path, files)) == list(map(Path, self.files))
                          and _paths(tv_app) == self.tv_app and want_backend == self.engine_backend)
            if same_files:
                for eng in self._all():
                    eng.reload(now)
            else:
                log.info("rebuilding engines (backend=%s)", want_backend)
                backend_changed = want_backend != self.engine_backend
                for eng in self._all():
                    eng.stop()
                if backend_changed and self.clock is time.monotonic:
                    time.sleep(0.35)  # let Windows release exclusive WASAPI handles cleanly
                self.engine_backend = want_backend
                self._build(files, tv_app)
                if self.source not in self.groups:
                    with self.lock:
                        self.source = "pc"
                        self._changed()
                if backend_changed and self.enabled:
                    self._check()
        return self.status()

    def use_correction(self, cid):
        """Switch to a saved correction: its engine files in place, and the engines reload."""
        if not isinstance(cid, str):
            raise ValueError('send {"id": "<id of a saved correction>"}')
        with self.engine_lock:
            if self._verifying():
                raise ValueError("Finish verification before switching corrections.")
            meta = corrections.use(cid, backend=self.engine_backend)
            log.info("using the saved correction %s", meta.get("name") or cid)
            self.switched = (cid, time.monotonic())  # the tray icon says which
            return self.reload()

    def _changed(self):
        _write_atomic(self._volume_file(), json.dumps({"volume": self.volume, "mute": self.mute,
                                                       "enabled": self.enabled, "keys": self.keys,
                                                       "source": self.source}))

    def _push_all(self):
        with self.engine_lock:
            for eng in self._all():
                eng.push()

    def _schedule_push(self):
        """Wake the coalescing background pusher so keyboard hotkeys never block the Win32 UI thread."""
        with self.lock:
            if self._push_thread is None or not self._push_thread.is_alive():
                self._push_thread = threading.Thread(target=self._push_loop, daemon=True)
                self._push_thread.start()
        self._push_event.set()

    def _push_loop(self):
        while not self.quit.is_set():
            if not self._push_event.wait(0.25):
                if self._save_dirty:
                    with self.lock:
                        if self._save_dirty:
                            self._save_dirty = False
                            self._changed()
                continue
            self._push_event.clear()
            if self.quit.is_set():
                break
            try:
                self._push_all()
            except Exception:
                log.exception("volume push failed")

    def set_source(self, name):
        """Play from the PC ("pc") or from the TV's apps ("tv_app"). The engines of the other
        source stop, those of this one start, at the volume in force."""
        if name not in self.groups:
            if name in SOURCES:
                raise ValueError(f"{SOURCES[name]} is not set up: choose its input in roomfix's Setup "
                                 "and apply the correction")
            raise ValueError(f"no source {name!r}: use one of {', '.join(map(repr, self.groups))}")
        with self.lock:
            if self._verifying() and name != self.source:
                raise ValueError("Finish verification before switching sources.")
            if name != self.source:
                log.info("source: %s", SOURCES[name])
            self.source = name
            self._changed()
        self._push_all()
        return self.status()

    def set_enabled(self, on=None):
        """Switch the correction off (engines stopped: no sound through it) or on again."""
        with self.lock:
            self._interrupt_verification()
            self.enabled = (not self.enabled) if on is None else bool(on)
            log.info("switched %s", "on" if self.enabled else "off")
            self._changed()
        self._push_all()
        return self.status()

    def set_keys(self, on=None):
        with self.lock:
            self.keys = (not self.keys) if on is None else bool(on)
            self._changed()
        self._push_all()
        return self.status()

    def set_volume(self, value=None, delta=None, unmute=False, sync=True):
        with self.lock:
            level = self._clamp(self.volume + float(delta) if delta is not None else value)
            if self._verifying() and (level > self.volume or (self.mute and (unmute or (delta or 0) > 0))):
                return self.status()
            if level != self.volume:
                self._interrupt_verification()
            self.volume = level
            if unmute or (delta is not None and float(delta) > 0):
                self.mute = False  # turning it up unmutes, like a volume key
            if sync:
                self._save_dirty = False
                self._changed()
            else:
                self._save_dirty = True
        if sync:
            self._push_all()
        else:
            self._schedule_push()
        return self.status()

    def set_mute(self, mute=None, sync=True):
        with self.lock:
            self._interrupt_verification()
            self.mute = (not self.mute) if mute is None else bool(mute)
            if sync:
                self._save_dirty = False
                self._changed()
            else:
                self._save_dirty = True
        if sync:
            self._push_all()
        else:
            self._schedule_push()
        return self.status()

    def restart(self):
        with self.lock:
            self._interrupt_verification()
            self._restart = True
        return self.status()

    def notify(self):
        """Tell the listeners that the API changed something (from the phone page, a hotkey
        script), so the tray can show the new volume like it does for a volume key."""
        for listener in list(self.listeners):
            try:
                listener()
            except Exception:
                log.exception("listener failed")

    def status(self):
        """engines: those of the chosen source. signal: False while no sound arrives at an
        input that should have it (TV App), else True or None (not known)."""
        timing = self.timing
        fresh = timing and timing[0] == monitor.pair(self) and time.time() - timing[1]["timestamp"] < 8
        return {"volume": self.volume, "mute": self.mute, "min_db": MIN_DB, "max_db": MAX_DB,
                "engine_backend": self.engine_backend,
                "timing": timing[1] if fresh else None,
                "enabled": self.enabled, "keys": self.keys, "step_db": STEP_DB,
                "source": self.source, "sources": {name: SOURCES[name] for name in self.groups},
                "correction": corrections.active(),
                "engines": [{"device": e.device, "status": e.status, "detail": e.detail, "signal": e.signal,
                             "clipped": e.clipped,
                             **({"saved_ppm": e.saved_ppm} if getattr(e, "saved_ppm", None) is not None else {}),
                             **({"format": e.format} if getattr(e, "format", "") else {})}
                            for e in self.engines]}


def _free_ports(n):
    import socket
    socks = [socket.socket() for _ in range(n)]
    try:
        for sock in socks:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in socks]
    finally:
        for sock in socks:
            sock.close()


# ---- the background process ----------------------------------------------
def _info_file():
    return config.data_dir() / "engine.json"


def _info():
    try:
        return json.loads(_info_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _forget():
    for _ in range(20):
        try:
            return _info_file().unlink(missing_ok=True)
        except OSError:  # Windows: someone is reading it right now
            time.sleep(0.05)


# ---- the HTTP API and the phone page --------------------------------------
PHONE = Path(__file__).parent / "web" / "phone"
FILES = {"/": ("index.html", "text/html; charset=utf-8"),
         "/manifest.webmanifest": ("manifest.webmanifest", "application/manifest+json")}
_LOCAL = r"(?:127\.0\.0\.1|localhost)"
_TAILSCALE = r"(?:[a-z0-9-]+\.)+ts\.net\.?"  # the name `tailscale serve` passes on: pc.tailnet.ts.net
MAX_BODY = 256 * 1024
MAX_INJECT_BODY = 16 * 1024 * 1024  # <= 16 MB raw float32 direct sweep injection (local calibrate only)


def local_host(host):
    """Whether a Host header names this computer."""
    return re.fullmatch(_LOCAL + r"(?::\d{1,5})?", host or "", re.I) is not None


def allowed_host(host):
    """Whether a Host header names this computer or its Tailscale name. A website that points
    its own name at 127.0.0.1 (DNS rebinding) sends its own name, and is refused."""
    return re.fullmatch(f"(?:{_LOCAL}|{_TAILSCALE})" + r"(?::\d{1,5})?", host or "", re.I) is not None


def _number(value):
    if isinstance(value, bool) or not math.isfinite(number := float(value)):
        raise ValueError(f"not a number of dB: {value!r}")
    return number


def _switch(value):
    """true or false; None for "toggle", or when not given."""
    if value is None or value == "toggle":
        return None
    if isinstance(value, bool) or value in (0, 1):
        return bool(value)
    raise ValueError(f'expected true, false or "toggle", not {value!r}')


@functools.lru_cache(maxsize=None)
def _icon(size):
    path = Path(__file__).with_name("icons") / f"icon-{size}.png"
    if path.is_file():
        return path.read_bytes()
    from . import logo
    return logo.png(size, full=True)  # the phone rounds the corners itself


def _file(path):
    """(data, type) of a file of the phone page, or None."""
    if path in FILES:
        name, kind = FILES[path]
        return (PHONE / name).read_bytes(), kind
    if path in ("/icon-192.png", "/icon-512.png"):
        return _icon(int(path[6:9])), "image/png"
    return None


def _with_presets(status):
    """The status, with the saved corrections that can be switched to: the presets (those
    with a name) and the one in use."""
    try:
        status["corrections"] = [{"id": e["id"], "name": e["name"], "active": e["active"]}
                                 for e in corrections.presets() if config.is_pipeline_backend(e["backend"])]
    except OSError:
        log.exception("saved corrections could not be listed")
        status["corrections"] = []
    return status


def _handler(sup):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, kind="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")  # no other site frames it
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if not allowed_host(self.headers.get("Host")):
                return self._send(403, {"error": "forbidden"})
            path = self.path.split("?")[0]
            if path == "/api/status":
                return self._send(200, _with_presets(sup.status()))
            file = _file(path)
            if file:
                return self._send(200, *file)
            self._send(404, {"error": "not found"})

        def do_POST(self):
            # A web page cannot send JSON to another site without asking first (CORS), and
            # nothing here answers that question: other websites cannot touch the volume.
            host = self.headers.get("Host")
            path = self.path.split("?")[0]
            ctype = self.headers.get("Content-Type") or ""
            if path == "/api/native_inject":
                if not local_host(host) or not ctype.startswith("application/octet-stream"):
                    return self._send(403, {"error": "Native injection is local octet-stream only."})
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    if length <= 0 or length > MAX_INJECT_BODY:
                        return self._send(413, {"error": "injected buffer too large or empty"})
                    raw = self.rfile.read(length)
                    res = sup.native_inject(
                        self.headers.get("X-RoomFix-Token") or "",
                        raw,
                        int(self.headers.get("X-RoomFix-Frames") or 0),
                        int(self.headers.get("X-RoomFix-Channels") or 0),
                        int(self.headers.get("X-RoomFix-Hold-Ms") or 3000),
                    )
                    return self._send(200, res)
                except (ValueError, TypeError) as exc:
                    return self._send(400, {"error": str(exc)})
            if not allowed_host(host) or not ctype.startswith("application/json"):
                try:
                    n = min(int(self.headers.get("Content-Length") or 0), MAX_BODY)
                    if n > 0:
                        self.rfile.read(n)
                except (OSError, ValueError):
                    pass
                return self._send(403, {"error": "forbidden: send application/json"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length < 0:
                    raise ValueError("invalid Content-Length")
                if length > MAX_BODY:
                    return self._send(413, {"error": "request too large"})
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("send a JSON object")
                if path == "/api/verification":
                    if not local_host(host):
                        return self._send(403, {"error": "Verification is local only."})
                    try:
                        result = sup.verification(body)
                    except ValueError as exc:
                        result = {"error": str(exc)}
                elif path == "/api/native_route":
                    if not local_host(host):
                        return self._send(403, {"error": "Native routing is local only."})
                    try:
                        result = sup.native_route(body)
                    except ValueError as exc:
                        result = {"error": str(exc)}
                elif path == "/api/volume":
                    unmute = body.get("unmute") is True
                    if "delta" in body:
                        result = sup.set_volume(delta=_number(body["delta"]), unmute=unmute)
                    else:
                        result = sup.set_volume(value=_number(body["value"]), unmute=unmute)
                elif path == "/api/mute":
                    result = sup.set_mute(_switch(body.get("mute")))
                elif path == "/api/restart":
                    result = sup.restart()
                elif path == "/api/power":
                    result = sup.set_enabled(_switch(body.get("on")))
                elif path == "/api/source":
                    if not isinstance(body.get("name"), str):
                        raise ValueError('send {"name": "pc"} or {"name": "tv_app"}')
                    result = sup.set_source(body["name"])
                elif path == "/api/correction":
                    result = sup.use_correction(body.get("id"))
                elif path == "/api/reload":
                    result = sup.reload()
                elif path == "/api/quit":
                    if not local_host(host):  # from the phone there would be no way to start it again
                        return self._send(403, {"error": "forbidden: quit from this computer"})
                    sup.quit.set()
                    result = {"ok": True}
                else:
                    return self._send(404, {"error": "not found"})
                if path in ("/api/volume", "/api/mute", "/api/power", "/api/source", "/api/correction"):
                    sup.notify()
                self._send(200, _with_presets(result) if "engines" in result else result)
            except (ValueError, KeyError, TypeError) as exc:
                self._send(400, {"error": str(exc)})
            except OSError as exc:  # a file of the correction could not be written
                log.exception("request %s failed", self.path)
                self._send(500, {"error": str(exc)})

    return Handler


class _Server(ThreadingHTTPServer):
    allow_reuse_address = False  # on Windows the default would let two processes share the port
    daemon_threads = True

    def server_bind(self):
        import socket
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def _bind(handler, port, tries=10, pause=0.5):
    """The API's server, on the usual port if at all possible: `tailscale serve` sends the
    phone there. A supervisor that was just dismissed can hold it a moment longer."""
    for attempt in range(tries):
        try:
            return _Server(("127.0.0.1", port), handler)
        except OSError:
            if attempt + 1 < tries:
                time.sleep(pause)
    log.warning("port %d is taken by another program: the API is on another port, and the phone "
                "page cannot be reached through tailscale serve", port)
    return _Server(("127.0.0.1", 0), handler)


def run(sup, port=PORT):
    """Serve the API and look after the engines until told to quit."""
    server = _bind(_handler(sup), port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    me = {"port": server.server_address[1], "pid": os.getpid(), "started": time.time()}
    _write_atomic(_info_file(), json.dumps(me))
    log.info("looking after %d engine(s), source %s, API at http://127.0.0.1:%d", len(sup._all()),
             SOURCES[sup.source], me["port"])
    sampler = threading.Thread(target=monitor.run, args=(sup,), daemon=True)
    sampler.start()
    try:
        # engine.json names the supervisor in charge. If it is removed or replaced, this one
        # has been dismissed, even if the request to quit never arrived.
        while _info() == me:
            sup.check()
            if sup.quit.wait(1.0):
                break
    finally:
        sup.quit.set()
        sampler.join(timeout=2)
        sup.stop()
        if _info() == me:
            _forget()
        server.shutdown()
        server.server_close()
        log.info("stopped")


def main():
    """Entry point of `roomfix --engine`."""
    handler = logging.handlers.RotatingFileHandler(config.data_dir() / "engine.log", maxBytes=500_000,
                                                   backupCount=1, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    files = engine._yamls()
    if not files:
        return  # no correction has been applied
    engine_lock = config.instance_lock("engine")
    if engine_lock is None:
        return  # another supervisor is already starting or running
    try:
        if request("/api/status") is not None:
            return
        # Clean up any orphaned roomfix-owned CamillaDSP left by a crashed/killed supervisor
        engine._terminate_own_camilla()
        corrections.ensure()  # the correction applied before there was a history: a preset
        sup = Supervisor(files, tv_app=engine._tv_app_files())
        icon = None
        if sys.platform == "win32":
            from . import tray
            icon = tray.Tray(sup)  # the icon in the notification area, and the volume keys
            icon.start()
        try:
            run(sup)
        finally:
            if icon:
                icon.close()
    except Exception:
        log.exception("supervisor failed")
        raise
    finally:
        engine_lock.close()


# ---- talking to the background process ------------------------------------
def request(path, body=None, timeout=1.5):
    """Call the running supervisor's API. Returns the reply, or None if there is none."""
    port = _info().get("port")
    if not port:
        return None
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    # Network filters (AdGuard) sometimes reset a connection to 127.0.0.1. Asking again is
    # safe for a question, not for a change such as "toggle mute"; and a supervisor that
    # seems to be missing would be started a second time.
    for attempt in range(3 if body is None else 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as reply:
                return json.loads(reply.read())
        except (OSError, ValueError) as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, ConnectionRefusedError):
                if time.time() - _info().get("started", 0) > 30:  # left behind by one that died
                    _forget()
                return None
            if not isinstance(reason, (ConnectionResetError, ConnectionAbortedError)):
                return None
    return None


def request_raw(path, data, headers, timeout=5):
    """Send raw binary payload to a local-only supervisor endpoint and return parsed JSON."""
    port = _info().get("port")
    if not port:
        return None
    req_headers = {"Content-Type": "application/octet-stream", **(headers or {})}
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as reply:
            return json.loads(reply.read())
    except urllib.error.HTTPError as exc:
        try:
            return json.loads(exc.read())
        except Exception:
            return {"error": f"HTTP {exc.code}"}
    except (OSError, ValueError):
        return None


def command(page=False):
    """The command line that starts the supervisor, or (page=True) the roomfix page from the
    tray icon: without a window, closing by itself once the page has been closed a while."""
    args = ["--from-tray"] if page else ["--engine"]
    if getattr(sys, "frozen", False):  # roomfix.exe
        return [sys.executable, *args]
    exe = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
    return [exe if os.path.exists(exe) else sys.executable, "-m", "roomfix", *args]


def switch_on():
    """Before a start: a correction that was switched off from the tray icon is on again."""
    try:
        saved = json.loads(Supervisor._volume_file().read_text(encoding="utf-8"))
        if saved.get("enabled") is False:
            _write_atomic(Supervisor._volume_file(), json.dumps(dict(saved, enabled=True)))
    except (OSError, ValueError):
        pass


def start(timeout=25.0):
    """Start the supervisor in the background. Returns its status once the engines are up
    or waiting for their devices."""
    flags = 0x00000008 | 0x00000200 if sys.platform == "win32" else 0  # detached, own process group
    subprocess.Popen(command(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     creationflags=flags, close_fds=True)
    return wait_ready(timeout)


def _ready(status):
    return bool(status) and all(e["status"] in ("running", "waiting") or e.get("signal") is False
                                for e in status["engines"])  # (a TV that is off sends nothing)


def wait_ready(timeout=25.0, status=None):
    """The supervisor's status once its engines are up or waiting for their devices (or
    the last one seen, when that takes longer than timeout)."""
    end = time.monotonic() + timeout
    while not _ready(status) and time.monotonic() < end:
        time.sleep(0.3)
        status = request("/api/status") or status
    return status


def reload():
    """Tell a running supervisor that the applied correction's files have changed, and switch
    the correction on. Returns its status once the engines are ready, or None if no
    supervisor answers."""
    status = request("/api/reload", {}, timeout=15)
    if status is None:
        return None
    if not status.get("enabled"):
        status = request("/api/power", {"on": True}) or status
    return wait_ready(status=status)


def stop(timeout=8.0, closing=5.0):
    """Stop the supervisor and, with it, the engines. Returns once its process has ended
    (or after `closing` more seconds): it removes engine.json first, then closes its API and
    its tray icon. Whoever stops it may end every roomfix.exe next (the installer does), and
    one ended halfway would leave its icon behind in the notification area."""
    info = _info()
    if not info:
        return
    answered = request("/api/quit", {}) is not None
    end = time.monotonic() + timeout
    while _info() and time.monotonic() < end:
        time.sleep(0.1)
    if _info():  # it does not answer: dismiss it, and give it a moment to notice
        _forget()
        time.sleep(1.5)
    elif answered and info.get("pid") and info["pid"] != os.getpid():  # (in tests it is a thread)
        engine.wait_exit(info["pid"], closing)
