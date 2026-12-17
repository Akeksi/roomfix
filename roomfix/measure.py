"""Automatic measurement: level finding, sweeps and timing.

Safety rules enforced here:
* every signal for a driver with a lower limit passes a 4th-order high-pass at
  that limit, so a tweeter never receives low frequencies;
* levels start very low and rise only until the microphone hears enough;
* nothing louder than the configured maximum level is ever played (the
  subwoofer can have its own, lower maximum).

Timing: each sweep is preceded by a short chirp from one fixed reference
driver. All impulse responses are stored relative to the arrival of that
chirp, which makes delays comparable between drivers without a loopback cable.

A subwoofer on a second output device cannot be timed that way: two devices do
not start together and the playback engine adds a different latency to each.
Its response is measured on its own, and its delay is then measured through
the playback engines themselves (`_sync`): chirp and subwoofer sweep enter the
system audio path together, exactly as music will.
"""
import numpy as np
from scipy import fft, signal

from . import config, diagnostics, dsp, engine

PRE = 0.02          # seconds kept before the reference arrival in each IR
IR_LEN = 1 << 15
START_DB = -54.0
TARGET_SNR = 35.0


def verification_anchor(ir, fs):
    """Earliest strong mid/high-frequency arrival close to the dominant one.

    This only locates a recording window. Never derive DAC delay from it.
    """
    sos = signal.butter(2, [500, 8000], fs=fs, btype="bandpass", output="sos")
    env = np.abs(signal.hilbert(signal.sosfiltfilt(sos, ir)))
    peak = int(np.argmax(env))
    start = max(0, peak - round(0.015 * fs))
    region = env[start:peak + round(0.002 * fs)]
    if env[peak] <= 0 or env[peak] < 10 * np.median(env):
        return int(np.argmax(np.abs(ir)))
    candidates = signal.find_peaks(region, height=0.45 * env[peak], distance=round(0.001 * fs))[0]
    return start + int(candidates[0]) if len(candidates) else peak


class Cancelled(Exception):
    pass


def drivers(cfg):
    """All drivers with their protection filter, level limit and usable sweep range."""
    out = []
    multi = len(cfg["ways"]) > 1
    for si, spk in enumerate(cfg["speakers"]):
        for wi, way in enumerate(cfg["ways"]):
            low = way.get("min_freq", 0) if wi > 0 else 0
            out.append({
                "key": f"s{si}w{wi}", "si": si, "wi": wi, "channel": spk["channels"][wi], "device": None,
                "name": f"{spk['name']} {way['name'].lower()}" if multi else spk["name"],
                "protect": dsp.butterworth4("Highpass", low) if low else [],
                "f1": low / 3 if low else 15.0, "f2": 22000.0, "max_db": cfg["max_level_db"],
            })
    sub = config.sub(cfg)
    if sub:  # last, so that the speakers are measured first
        xo = float(sub["crossover"])
        out.append({
            "key": "sub", "si": None, "wi": 0, "channel": sub["channel"], "device": config.sub_device(cfg),
            "name": "Subwoofer", "protect": [], "f1": 15.0, "f2": 4 * xo, "sub": True,
            "band": [xo / 2, xo * 2],
            "max_db": cfg["max_level_db"] if sub["max_level_db"] is None else sub["max_level_db"],
        })
    return out


def protect_response(cfg, wi, f):
    low = cfg["ways"][wi].get("min_freq", 0) if wi > 0 else 0
    if not low:
        return np.ones(len(f), complex)
    return dsp.response(dsp.butterworth4("Highpass", low), cfg["sample_rate"], f)


class Measurer:
    def __init__(self, cfg, audio, progress=None, prompt=None, previous=None, cancel=None,
                 continuous_session=None):
        """previous: the test levels the last measurement with this setup found. The level
        search starts 12 dB below them instead of at START_DB: fewer, no inaudible, bursts."""
        self.previous = previous or {}
        self.cancel = cancel
        self.continuous = continuous_session
        errors = config.validate(cfg)
        if errors:
            raise RuntimeError(" ".join(errors))
        self.cfg, self.audio, self.fs = cfg, audio, cfg["sample_rate"]
        self.progress = progress or (lambda frac, msg, active=None: None)
        self.prompt = prompt or (lambda msg: True)
        self.drivers = drivers(cfg)
        self.sub = next((d for d in self.drivers if d.get("sub")), None)
        self.n_out = {}  # channels needed per output device (None = the DAC)
        for d in self.drivers:
            self.n_out[d["device"]] = max(self.n_out.get(d["device"], 0), d["channel"] + 1)
        self.limit = 10 ** (max(d["max_db"] for d in self.drivers) / 20)
        self.ref = [d for d in self.drivers if d["si"] == 0][-1]  # top driver of first speaker
        hi_cap = self.fs * 0.45
        top_min = float(cfg["ways"][-1].get("min_freq") or 0)
        # Single-way full-range speakers use a mid/upper-mid probe so direct sound dominates
        # ceiling/off-axis reflections; active multi-way tweeters keep safe high-pass bounds.
        floor = 600.0 if len(cfg["ways"]) == 1 else 2000.0
        lo = min(max(floor, 2.0 * top_min), hi_cap * 0.75)
        if lo < 1200.0:
            hi = min(max(8.0 * lo, 4800.0), 6000.0, hi_cap)
            probe_dur = 0.12
        else:
            hi = min(4.0 * lo, max(16000.0, lo * 1.25), hi_cap)
            probe_dur = 0.10
        self.probe = dsp.log_sweep(self.fs, lo, hi, probe_dur)
        self.ambient = None
        self._sync_clipped = False

    # ---- low level -------------------------------------------------------
    def _check_cancel(self):
        if self.cancel and self.cancel.is_set():
            raise Cancelled()

    def _play(self, out, extra=1.0, device=None):
        self._check_cancel()
        peak = np.max(np.abs(out)) if len(out) else 0.0
        if peak > self.limit * 1.0001:
            raise RuntimeError("Safety stop: test signal above the maximum level.")
        rec = self.audio.playrec(out, extra, device) if device else self.audio.playrec(out, extra)
        self._check_cancel()
        return rec

    def _driver_signal(self, drv, x, amp):
        """Signal for one driver: band-protected, scaled, never above the driver's limit."""
        y = dsp.apply(drv["protect"], self.fs, x) * amp
        scale = min(1.0, 10 ** (drv["max_db"] / 20) / max(np.max(np.abs(y)), 1e-12))
        return y * scale, amp * scale

    def _band_rms(self, x, band):
        sos = signal.butter(4, band, "bandpass", fs=self.fs, output="sos")
        y = signal.sosfilt(sos, x)
        return np.sqrt(np.mean(y[len(y) // 5:] ** 2))

    def _cont_route(self, drv, source_ch=0):
        dev = drv["device"] or self.cfg["output_device"]
        min_f = 0.0 if drv.get("sub") else float(self.cfg["ways"][drv["wi"]].get("min_freq") or 0.0)
        return dev, {
            "source_ch": int(source_ch),
            "dest_ch": int(drv["channel"]),
            "gain_db": 0.0,
            "protect": list(drv["protect"]),
            "name": drv["name"],
            "min_freq": min_f,
            "wi": int(drv.get("wi", 0)),
        }

    def _cont_safe_amp(self, drv, x, amp):
        """Scale `x` for CamillaDSP continuous routing where `drv['protect']` runs inside CamillaDSP."""
        y_peak = float(np.max(np.abs(dsp.apply(drv["protect"], self.fs, x)))) if len(x) else 1.0
        max_lin = 10 ** (self.continuous.max_dac_db(drv["max_db"]) / 20)
        safe = min(amp, max_lin / max(y_peak, 1e-12))
        return safe

    def _play_continuous_one(self, drv, x, amp, extra=0.5):
        dev, route = self._cont_route(drv, source_ch=0)
        safe_amp = self._cont_safe_amp(drv, x, amp)
        cable_sig, actual_scale = self.continuous.drive_to_cable(x * safe_amp)
        out = np.zeros((len(cable_sig), 2), dtype=float)
        out[:, 0] = cable_sig
        rec, _ = self.continuous.playrec_routed(self.audio, {dev: [route]}, out, extra=extra)
        self._check_cancel()
        return rec, safe_amp * actual_scale

    def _auto_level(self, drv, band, start_db, target_snr=TARGET_SNR):
        """Raise the level in 6 dB steps until the mic hears the driver well."""
        if self.ambient is None:
            if self.continuous is not None:
                self.ambient, _ = self.continuous.playrec_routed(
                    self.audio, {}, np.zeros((int(0.4 * self.fs), 2), dtype=float), extra=0.2
                )
            else:
                self.ambient = self._play(np.zeros((int(0.4 * self.fs), self.n_out[None])), extra=0.2)
        noise = max(self._band_rms(self.ambient, band), 1e-12)
        burst = dsp.log_sweep(self.fs, band[0], band[1], 1.0 if drv.get("sub") else 0.4)
        ceiling = self.continuous.max_dac_db(drv["max_db"]) if self.continuous is not None else drv["max_db"]
        level = min(max(start_db, START_DB), ceiling)
        last_step = 0
        while True:
            if self.continuous is not None:
                rec, _ = self._play_continuous_one(drv, burst, 10 ** (level / 20), extra=0.5)
            else:
                out = np.zeros((len(burst), self.n_out[drv["device"]]))
                out[:, drv["channel"]] = self._driver_signal(drv, burst, 10 ** (level / 20))[0]
                rec = self._play(out, 0.5, drv["device"])
            snr = dsp.db(self._band_rms(rec, band) / noise)
            if np.max(np.abs(rec)) > 0.7:
                ceiling = level - 6
                if last_step == 6 or level <= START_DB:
                    return max(level - 6, START_DB), snr - 6
                level = max(level - 6, START_DB)
                last_step = -6
                continue
            if snr >= target_snr or level >= ceiling:
                return level, snr
            step = 6 if snr > target_snr - 12 else 12
            nxt = min(level + step, ceiling)
            last_step = nxt - level
            level = nxt

    def _band(self, drv):
        if drv.get("sub"):
            return drv["band"]
        hi_cap = self.fs * 0.45
        lo = min(max(drv["f1"] * 3, 100.0), hi_cap * 0.75)
        return [lo, min(max(8 * lo, 3000.0), max(12000.0, lo * 1.25), hi_cap)]

    def _silent(self, drv):
        if self.continuous is not None:
            return RuntimeError(
                f"No sound detected from {drv['name']} (DAC channel {drv['channel'] + 1}) at current "
                f"playback volume ({self.continuous.volume:.1f} dB). Raise playback volume slightly "
                "or check cables and microphone."
            )
        return RuntimeError(f"No sound detected from {drv['name']} (DAC channel {drv['channel'] + 1}). "
                            "Check cables, amplifier volume and microphone.")

    # ---- steps -----------------------------------------------------------
    def identify(self):
        """Wiring check: a hiss that is safe for any driver (a rumble for the subwoofer)."""
        hi_cap = self.fs * 0.45
        lo = min(max(2000.0, 2 * max(w.get("min_freq") or 0 for w in self.cfg["ways"])), hi_cap * 0.75)
        hi = min(3 * lo, max(16000.0, lo * 1.25), hi_cap)
        rng = np.random.default_rng(0)
        for i, drv in enumerate(self.drivers):
            self.progress(i / len(self.drivers), f"Now playing: {drv['name']}", drv["key"])
            band = drv["band"] if drv.get("sub") else [lo, hi]
            sos = signal.butter(6, band, "bandpass", fs=self.fs, output="sos")
            noise = signal.sosfilt(sos, rng.standard_normal(int(1.2 * self.fs)))
            noise = dsp.fade(noise / np.max(np.abs(noise)), self.fs, 0.1, 0.1)
            safe = drv if drv.get("sub") else dict(drv, protect=dsp.butterworth4("Highpass", lo))
            level, snr = self._auto_level(safe, band, START_DB, target_snr=25.0)
            if snr < 10:
                raise self._silent(drv)
            if self.continuous is not None:
                self._play_continuous_one(safe, noise, 10 ** (min(level, drv["max_db"]) / 20), extra=0.3)
            else:
                out = np.zeros((len(noise), self.n_out[drv["device"]]))
                out[:, drv["channel"]] = noise * 10 ** (min(level, drv["max_db"]) / 20)
                self._play(out, 0.3, drv["device"])
        if self.continuous is not None:
            self.continuous.apply_routes_cached({})

    def _sub_wake_tone(self, dur=1.2, freq=50.0):
        """Gentle faded 50 Hz wake-up burst to engage auto-standby subwoofer amplifiers."""
        t = np.arange(int(round(dur * self.fs))) / self.fs
        return dsp.fade(np.sin(2 * np.pi * float(freq) * t), self.fs, 0.15, 0.15)

    def _wake_sub_driver(self, drv):
        """Wake an auto-standby subwoofer gently before level search so the first probe is heard."""
        if getattr(self.audio, "simulated", False):
            return
        wake = self._sub_wake_tone()
        wake_db = min(float(drv["max_db"]), -16.0)
        if self.continuous is not None:
            wake_db = self.continuous.max_dac_db(wake_db)
            amp = 10 ** (wake_db / 20)
            dev_name = drv["device"] or self.cfg["output_device"]
            route = {
                "source_ch": 0, "dest_ch": drv["channel"], "gain_db": 0.0,
                "protect": [], "name": drv["name"], "min_freq": 0, "wi": drv["wi"],
            }
            self.continuous.apply_routes_cached({dev_name: [route]})
            sig, _ = self.continuous.drive_to_cable(wake * amp)
            cable = np.zeros((int(0.1 * self.fs) + len(sig), 2))
            cable[int(0.1 * self.fs):, 0] = sig
            self.continuous.play_wake(self.audio, cable, silence_after_s=0.5)
        else:
            amp = 10 ** (wake_db / 20)
            out = np.zeros((len(wake), self.n_out[drv["device"]]))
            out[:, drv["channel"]] = wake * amp
            self._play(out, 0.5, drv["device"])

    def find_levels(self):
        levels, start = {}, START_DB
        for i, drv in enumerate(self.drivers):
            sub = drv.get("sub")
            if sub:
                self.progress(0.1 * i / len(self.drivers), "Waking subwoofer", drv["key"])
                self._wake_sub_driver(drv)
            self.progress(0.1 * i / len(self.drivers), f"Setting level: {drv['name']}", drv["key"])
            # a subwoofer has its own amplifier: start from the bottom again. Rooms are
            # noisiest in the bass, so it may end up at its limit with less than the others.
            known = self.previous.get(drv["key"])
            if self.cfg.get("fast_level"):
                begin = drv["max_db"]
            elif known is not None:  # 12 dB below what was needed last time; still rises from there
                begin = max(START_DB, float(known) - 12)
            else:
                begin = START_DB if sub else start
            level, snr = self._auto_level(drv, self._band(drv), begin)
            if snr < (10 if sub else 15):
                raise self._silent(drv)
            levels[drv["key"]] = level
            if not sub:
                start = min(levels.values()) - 12
        return levels

    def _taper(self, ir):
        ir = ir[:IR_LEN].copy()
        ir[-IR_LEN // 8:] *= np.linspace(1, 0, IR_LEN // 8) ** 2
        return ir

    def _capture(self, sweep, placed, ref_amp, f1=15.0, f2=22000.0):
        """Play reference chirp + sweep signals, return the IR relative to the reference.

        placed: list of (channel, signal) of the same length as `sweep`.
        """
        fs = self.fs
        lead, gap = int(0.05 * fs), int(0.3 * fs)
        start = lead + len(self.probe) + gap
        out = np.zeros((start + len(sweep) + int(0.3 * fs), self.n_out[None]))
        chirp = self._driver_signal(self.ref, self.probe, ref_amp)[0]
        out[lead:lead + len(chirp), self.ref["channel"]] = chirp
        for ch, sig in placed:
            out[start:start + len(sweep), ch] += sig
        rec = self._play(out)
        ref_info = diagnostics.analyze_timing_reference(rec[:start + int(0.5 * fs)], self.probe, fs)
        t_ref, snr = ref_info["arrival"], ref_info["snr_db"]
        if snr < 12:
            raise RuntimeError("Timing reference not detected. Reduce background noise or "
                               "raise the amplifier volume.")
        s0 = int(round(t_ref)) + (start - lead) - int(PRE * fs)
        n_seg = len(sweep) + IR_LEN
        seg = rec[max(s0, 0):s0 + n_seg]
        if s0 < 0 or len(seg) < n_seg - fs // 10:
            raise RuntimeError("Recording misaligned; audio latency is too high.")
        n = 1 << int(np.ceil(np.log2(n_seg)))
        h = dsp.deconvolve(seg, sweep, n)
        h *= np.exp(-2j * np.pi * np.fft.rfftfreq(n) * (round(t_ref) - t_ref))
        full = np.fft.irfft(h, n)
        self._last_capture_quality = {
            "clip": diagnostics.detect_clipping(rec),
            "discontinuity": diagnostics.detect_sweep_discontinuity(rec, sweep, start, fs, f1=f1, f2=f2),
            "timing_ref": {k: v for k, v in ref_info.items() if k != "arrival"},
        }
        io_stats = getattr(self.audio, "last_io_stats", None)
        if io_stats:
            self._last_capture_quality["audio_io"] = dict(io_stats)
        return self._taper(full), float(np.max(np.abs(rec))), self._taper(np.roll(full, -n // 2))

    def _capture_continuous(self, drv, sweep, target_amp, ref_amp):
        """Capture one driver (including a dual-DAC subwoofer) directly through the running
        CamillaDSP engines without stopping or restarting either engine."""
        from . import continuous as cont_mod
        fs = self.fs
        is_other = bool(drv["device"])
        if is_other:
            def _wait_sub(elapsed, timeout, samples):
                gap = "Waiting for both readings"
                if len(samples) == 2 and None not in samples:
                    gap = f"Buffer difference {abs(samples[1] - samples[0]) * 1000 / fs:.2f} ms"
                self.progress(0.5, f"Waiting for dual-DAC buffers · {elapsed} of {timeout:g} s · {gap}", drv["key"])
            self.continuous.settle_pair(on_wait=_wait_sub)
        lead, gap = int(0.15 * fs), int(0.3 * fs)
        start = lead + len(self.probe) + gap
        pre_delay = int(round(cont_mod.SUB_PRE_DELAY_S * fs)) if is_other else 0

        ref_safe = self._cont_safe_amp(self.ref, self.probe, ref_amp)
        drv_safe = self._cont_safe_amp(drv, sweep, target_amp)
        ref_cable, _ = self.continuous.drive_to_cable(self.probe * ref_safe)
        drv_cable, drv_scale = self.continuous.drive_to_cable(sweep * drv_safe)
        actual_amp = drv_safe * drv_scale

        ref_dev, ref_route = self._cont_route(self.ref, source_ch=0)
        same_ch = (not is_other) and (drv["channel"] == self.ref["channel"])
        if same_ch:
            routes = {ref_dev: [ref_route]}
            out = np.zeros((start + len(sweep) + int(0.35 * fs), 2), dtype=float)
            out[lead:lead + len(ref_cable), 0] = ref_cable
            out[start:start + len(drv_cable), 0] += drv_cable
        else:
            drv_dev, drv_route = self._cont_route(drv, source_ch=1)
            routes = {ref_dev: [ref_route]}
            routes.setdefault(drv_dev, []).append(drv_route)
            out = np.zeros((start + pre_delay + len(sweep) + int(0.45 * fs), 2), dtype=float)
            out[lead:lead + len(ref_cable), 0] = ref_cable
            out[start + pre_delay:start + pre_delay + len(drv_cable), 1] = drv_cable

        rec, buf_info = self.continuous.playrec_routed(
            self.audio, routes, out, extra=1.0, record_buffers=is_other
        )
        self._check_cancel()
        ref_info = diagnostics.analyze_timing_reference(rec[:start + int(0.5 * fs)], self.probe, fs)
        t_ref, ref_snr = ref_info["arrival"], ref_info["snr_db"]
        if ref_snr < 12:
            raise RuntimeError("Timing reference not detected through running playback engines. "
                               "Pause other audio and check playback volume and microphone.")
        s0 = int(round(t_ref)) + (start - lead) - int(PRE * fs)
        n_seg = len(sweep) + IR_LEN + pre_delay
        seg = rec[max(s0, 0):s0 + n_seg]
        if s0 < 0 or len(seg) < n_seg - fs // 10:
            raise RuntimeError("Recording misaligned; audio latency is too high.")
        n = 1 << int(np.ceil(np.log2(n_seg)))
        h = dsp.deconvolve(seg, sweep, n)
        h *= np.exp(-2j * np.pi * np.fft.rfftfreq(n) * (round(t_ref) - t_ref))
        full = np.fft.irfft(h, n)

        self._last_capture_quality = {
            "clip": diagnostics.detect_clipping(rec),
            "discontinuity": diagnostics.detect_sweep_discontinuity(
                rec, sweep, start + pre_delay, fs, f1=drv["f1"], f2=drv["f2"]
            ),
            "timing_ref": {k: v for k, v in ref_info.items() if k != "arrival"},
        }
        io_stats = getattr(self.audio, "last_io_stats", None)
        if io_stats:
            self._last_capture_quality["audio_io"] = dict(io_stats)

        peak = float(np.max(np.abs(rec)))
        if is_other:
            # Peak-align the subwoofer IR to PRE (20 ms) for full 480 ms room decay and store
            # exact buffer-compensated arrival offset relative to the main speaker reference.
            band = drv.get("band") or [25.0, 200.0]
            sos = signal.butter(2, band, "bandpass", fs=fs, output="sos")
            seen = signal.sosfiltfilt(sos, full[:IR_LEN + pre_delay])
            k_sub = int(np.argmax(np.abs(seen)))
            shift = k_sub - int(PRE * fs)
            ir_aligned = self._taper(np.roll(full, -shift))
            noise_aligned = self._taper(np.roll(full, -shift - n // 2))
            # Measure noise strictly from the quiet -n/2 segment (clear of taper edges and the
            # subwoofer's slow low-frequency pre-rise before `k_sub`).
            noise_seen = signal.sosfiltfilt(sos, noise_aligned)
            q_lo, q_hi = len(noise_seen) // 4, (3 * len(noise_seen)) // 4
            idle = noise_seen[q_lo:q_hi] if q_hi > q_lo else noise_seen
            snr = float(dsp.db(np.abs(seen[k_sub]) / max(np.sqrt(np.mean(idle ** 2)), 1e-12)))

            devices = (self.cfg["output_device"], drv["device"])
            before = [(buf_info or {}).get("before", {}).get(d) for d in devices]
            after = [(buf_info or {}).get("after", {}).get(d) for d in devices]
            if None in before or None in after:
                raise RuntimeError("The running playback engine did not report its buffer level.")
            before_delta, after_delta = before[1] - before[0], after[1] - after[0]
            raw_offset = float(shift - pre_delay)
            adjusted_offset = float(raw_offset - (before_delta + after_delta) / 2.0)
            timing = {
                "continuous": True,
                "pids": list(self.continuous.pids),
                "buffer_samples": {"before": buf_info["before"], "after": buf_info["after"]},
                "relative_buffer_change_ms": (after_delta - before_delta) * 1000.0 / fs,
                "raw_offset_ms": raw_offset * 1000.0 / fs,
                "adjusted_offset_ms": adjusted_offset * 1000.0 / fs,
            }
            return ir_aligned / actual_amp, peak, snr, noise_aligned / actual_amp, adjusted_offset, timing

        ir = self._taper(full) / actual_amp
        noise = self._taper(np.roll(full, -n // 2)) / actual_amp
        snr = 99.0 if drv.get("sub") else float(
            dsp.db(np.max(np.abs(ir)) / max(np.sqrt(np.mean(ir[:int(PRE * fs / 2)] ** 2)), 1e-12))
        )
        return ir, peak, snr, noise, None, None

    def _peak_ir(self, rec, sweep, start, band=None, verification=None):
        """IR from a recording without timing reference: its strongest arrival is put at PRE.

        band: where the driver plays; the arrival is searched there only, so that rumble
        or hiss elsewhere cannot be mistaken for it.
        Returns the IR, the delay (samples after the sweep started) of its first sample,
        the signal-to-noise ratio in dB, and the noise floor: a stretch of the same length
        from where no sound of the driver is.
        """
        n = 1 << int(np.ceil(np.log2(len(rec) + IR_LEN)))
        h = np.fft.irfft(dsp.deconvolve(rec, np.concatenate([np.zeros(start), sweep]), n), n)
        seen = h
        if band:
            sos = signal.butter(2, band, "bandpass", fs=self.fs, output="sos")
            seen = signal.sosfiltfilt(sos, h)
        k = int(np.argmax(np.abs(seen[:len(rec) - start])))
        idle = np.roll(seen, -k)[n // 2:n - self.fs // 2]  # long after the arrival, well before it
        snr = float(dsp.db(np.abs(seen[k]) / max(np.sqrt(np.mean(idle ** 2)), 1e-12)))
        if verification is not None:
            anchor = verification_anchor(h[:len(rec) - start], self.fs)
            verification["anchor_samples"] = int(anchor)
            verification["peak_minus_anchor_ms"] = round((k - anchor) * 1000 / self.fs, 3)
            k = anchor
        s0 = k - int(PRE * self.fs)
        return self._taper(np.roll(h, -s0)), s0, snr, self._taper(np.roll(h, -s0 - n // 2))

    def _capture_alone(self, drv, sweep, sig):
        """Measure a driver on a second output device: no reference, timing comes from `_sync`."""
        lead = int(0.1 * self.fs)
        out = np.zeros((lead + len(sweep) + int(0.3 * self.fs), self.n_out[drv["device"]]))
        out[lead:lead + len(sweep), drv["channel"]] = sig
        rec = self._play(out, 1.0, drv["device"])
        ir, _, snr, noise = self._peak_ir(rec, sweep, lead, drv.get("band"))
        self._last_capture_quality = {
            "clip": diagnostics.detect_clipping(rec),
            "discontinuity": diagnostics.detect_sweep_discontinuity(
                rec, sweep, lead, self.fs, f1=drv["f1"], f2=drv["f2"]),
        }
        io_stats = getattr(self.audio, "last_io_stats", None)
        if io_stats:
            self._last_capture_quality["audio_io"] = dict(io_stats)
        return ir, float(np.max(np.abs(rec))), snr, noise

    def _chirp_level(self, rec):
        """How strongly the timing chirp arrives in a recording (matched filter)."""
        c = signal.correlate(rec, self.probe, "valid")
        return float(np.max(np.abs(signal.hilbert(c, fft.next_fast_len(len(c))))))

    def _sync(self, levels, direct_ir):
        """Delay of the subwoofer's device relative to the speakers' device, through the
        playback engines. Returns where `direct_ir` belongs on the common time axis
        (samples to add to its index), and how much louder (dB) the subwoofer is relative
        to the speakers through the engines than when both are played directly, and the
        timing readings used to compensate for differences between playback buffers."""
        fs, sub, cfg = self.fs, self.sub, self.cfg
        sweep = dsp.log_sweep(fs, 20.0, 2 * sub["band"][1], 4.0)
        lead = int(0.3 * fs)
        start = lead + len(self.probe) + int(0.3 * fs)
        out = np.zeros((start + len(sweep) + int(0.3 * fs), 2))
        # full-scale into the system audio path; the engines attenuate to the test levels,
        # so that nothing else arriving on that path can be louder than a test signal
        out[lead:lead + len(self.probe), 0] = self.probe * 0.9
        out[start:start + len(sweep), 1] = sweep * 0.9
        chirp, ref_amp = self._driver_signal(self.ref, self.probe, 10 ** (levels[self.ref["key"]] / 20))
        alone = np.zeros((lead + len(chirp) + int(0.3 * fs), self.n_out[None]))
        alone[lead:lead + len(chirp), self.ref["channel"]] = chirp
        direct_ref = self._chirp_level(self._play(alone, 0.5)) / ref_amp
        configs = engine.sync_configs(cfg, self.ref, sub, levels[self.ref["key"]], levels["sub"],
                                      self.audio.device_channels())
        # engines that have just started still drift towards their working latency, each at
        # its own pace: a few milliseconds within this measurement. Wait until they stop drifting.
        recs, buffers = self.audio.system_playrec(configs, [out], 1.0, settle="stable")
        if float(np.max(np.abs(recs[0]))) > 0.95:
            self._sync_clipped = True
        ref_info = diagnostics.analyze_timing_reference(recs[0][:start + int(0.5 * fs)], self.probe, fs)
        t_ref, snr = ref_info["arrival"], ref_info["snr_db"]
        if snr < 12:
            raise RuntimeError("Timing reference not detected through the system audio path. Check that "
                               "the system audio source in Setup is the virtual cable, that it is the "
                               "default Windows output with its volume at 100 % while measuring, and that "
                               "nothing else is playing.")
        ir, s0 = self._peak_ir(recs[0], sweep, start, sub["band"])[:2]
        sos = signal.butter(2, sub["band"], "bandpass", fs=fs, output="sos")
        a, b = signal.sosfiltfilt(sos, ir), signal.sosfiltfilt(sos, direct_ir)
        corr = signal.correlate(a, b, "full")
        k = int(np.argmax(corr))
        if corr[k] < 0.5 * np.sqrt(np.sum(a * a) * np.sum(b * b)):
            raise RuntimeError("Could not measure the delay between the two output devices. Reduce "
                               "background noise, set the Windows volume of the virtual cable to 100 % "
                               "while measuring, or allow a higher subwoofer test level.")
        offset = s0 + (k - (len(b) - 1)) - (t_ref - lead) + int(PRE * fs)
        # an engine that has just started has not yet settled its buffer; what it holds
        # too much now is latency that will be gone in normal use
        readings = buffers[0]
        devices = (cfg["output_device"], sub["device"])
        before = [readings["before"].get(device) for device in devices]
        after = [readings["after"].get(device) for device in devices]
        if None in before or None in after:
            raise RuntimeError("The playback engine did not report its buffer level.")
        before_delta, after_delta = before[1] - before[0], after[1] - after[0]
        adjusted_offset = float(offset - (before_delta + after_delta) / 2)
        timing = {"buffer_samples": readings,
                  "relative_buffer_change_ms": (after_delta - before_delta) * 1000 / fs,
                  "raw_offset_ms": float(offset * 1000 / fs),
                  "adjusted_offset_ms": adjusted_offset * 1000 / fs,
                  "timing_ref": {k: v for k, v in ref_info.items() if k != "arrival"}}
        engine_ref = self._chirp_level(recs[0][:start]) / (0.9 * 10 ** (levels[self.ref["key"]] / 20))
        engine_sub = corr[k] / np.sum(b * b) / (0.9 * 10 ** (levels["sub"] / 20))  # direct_ir is per unit level
        gain = dsp.db(engine_sub) - dsp.db(engine_ref / direct_ref)
        return adjusted_offset, float(gain), timing

    def measure(self):
        """Measure every driver at every microphone position."""
        fs, n_pos = self.fs, self.cfg["positions"]
        levels = self.find_levels()
        ref_amp = 10 ** (levels[self.ref["key"]] / 20)
        meas = {"fs": fs, "levels": levels, "irs": {d["key"]: [] for d in self.drivers}, "warnings": [],
                "offsets": {}, "gains": {}, "quality": {d["key"]: [] for d in self.drivers}}
        total, step = n_pos * len(self.drivers), 0
        for pos in range(n_pos):
            if pos > 0:
                if self.continuous is not None:
                    self.continuous.apply_routes_cached({})
                if not self.prompt(
                        f"Move the microphone to position {pos + 1} of {n_pos} "
                        "(30-50 cm away from the previous one), then continue."):
                    raise Cancelled()
            if hasattr(self.audio, "position"):
                self.audio.position = pos
            for drv in self.drivers:
                where = f" (position {pos + 1}/{n_pos})" if n_pos > 1 else ""
                self.progress(0.1 + 0.9 * step / total, f"Measuring {drv['name']}" + where, drv["key"])
                octaves = np.log2(drv["f2"] / drv["f1"])
                # bass needs time: few cycles per octave otherwise, and the room rumbles
                sweep = dsp.log_sweep(fs, drv["f1"], drv["f2"],
                                      max(1.5, (1.3 if drv.get("sub") else 0.35) * octaves))
                self._last_capture_quality = None
                cont_offset = cont_timing = None
                if self.continuous is not None:
                    ir, peak, snr, noise, cont_offset, cont_timing = self._capture_continuous(
                        drv, sweep, 10 ** (levels[drv["key"]] / 20), ref_amp
                    )
                else:
                    sig, amp = self._driver_signal(drv, sweep, 10 ** (levels[drv["key"]] / 20))
                    if drv["device"]:
                        ir, peak, snr, noise = self._capture_alone(drv, sweep, sig)
                    else:
                        ir, peak, noise = self._capture(sweep, [(drv["channel"], sig)], ref_amp,
                                                        f1=drv["f1"], f2=drv["f2"])
                        # (a subwoofer's slow rise fills the time before its peak: no noise to read there)
                        snr = 99.0 if drv.get("sub") else dsp.db(np.max(np.abs(ir)) / max(np.sqrt(np.mean(ir[:int(PRE * fs / 2)] ** 2)), 1e-12))
                    ir /= amp
                    noise = noise / amp
                cap_q = self._last_capture_quality or {}
                cap_q["snr_db"] = round(float(snr), 1)
                meas["quality"][drv["key"]].append(cap_q)
                if peak > 0.95 or (cap_q.get("clip") or {}).get("clipped"):
                    meas["warnings"].append(f"{drv['name']}: microphone clipped.")
                elif snr < 25:
                    meas["warnings"].append(f"{drv['name']}: noisy measurement.")
                if (cap_q.get("discontinuity") or {}).get("discontinuity"):
                    meas["warnings"].append(f"{drv['name']}: {cap_q['discontinuity']['reason']}")
                meas["irs"][drv["key"]].append(ir.astype(np.float32))
                if drv.get("sub"):  # the room is noisiest in the bass: keep the noise floor too
                    meas["irs"].setdefault("noise_sub", []).append(noise.astype(np.float32))
                if drv["device"]:
                    if self.continuous is not None:
                        meas["offsets"].setdefault(drv["key"], []).append(cont_offset)
                        meas["gains"].setdefault(drv["key"], []).append(0.0)
                        meas.setdefault("dual_output_timing", []).append({"position": pos + 1, **cont_timing})
                    else:
                        self.progress(0.1 + 0.9 * (step + 0.7) / total,
                                      "Measuring the delay between the output devices" + where, drv["key"])
                        self._sync_clipped = False
                        offset, gain, timing = self._sync(levels, ir)
                        if self._sync_clipped:
                            meas["warnings"].append("Microphone clipped while measuring the delay between output devices.")
                            self._sync_clipped = False
                        meas["offsets"].setdefault(drv["key"], []).append(offset)
                        meas["gains"].setdefault(drv["key"], []).append(gain)
                        meas.setdefault("dual_output_timing", []).append({"position": pos + 1, **timing})
                step += 1
            # Every capture recorded the same reference chirp: one finding per position, not per driver.
            # (A pair close to the selection limit that every capture decided alike is informational;
            # the quality audit lists it.)
            refs = [(d["name"], (meas["quality"][d["key"]][-1] or {}).get("timing_ref")) for d in self.drivers]
            refs += [("Subwoofer delay sync", t.get("timing_ref")) for t in meas.get("dual_output_timing", [])
                     if t.get("position") == pos + 1]
            summary = diagnostics.consolidate_timing_reference(refs, self.ref["name"], fs)
            if summary["warning"]:
                meas["warnings"].append((f"Position {pos + 1}: " if n_pos > 1 else "") + summary["warning"])
        self.progress(1.0, "Measurement finished")
        return meas

    def verify(self, design, levels, previous_irs=None):
        """Measure each speaker through the complete correction, at position 1."""
        from .design import render, render_sub
        self.verification_sweeps = []
        fs, sub = self.fs, design.get("sub")
        ref_amp = 10 ** (levels[self.ref["key"]] / 20)
        sweep = dsp.log_sweep(fs, 15.0, 22000.0, 3.7)
        system = bool((sub and sub["device"]) or self.continuous is not None)
        irs, outs, gains = [], [], []
        if hasattr(self.audio, "position"):
            self.audio.position = 0
        for si, spk in enumerate(design["speakers"]):
            for way, cfg_way in zip(spk["ways"], self.cfg["ways"]):
                hp = [f["freq"] for f in way["filters"] if f["type"].startswith("Highpass")]
                if cfg_way.get("min_freq") and way is not spk["ways"][0] and (
                        not hp or min(hp) < cfg_way["min_freq"]):
                    raise RuntimeError("Safety stop: correction lacks the driver protection filter.")
            amp = 10 ** (min(levels[d["key"]] for d in self.drivers if d["si"] == si) / 20)
            rendered = render(spk, sweep * amp, fs)
            scale = min(1.0, 10 ** (self.cfg["max_level_db"] / 20) / max(np.max(np.abs(rendered)), 1e-12))
            placed = [(way["channel"], rendered[:, wi] * scale) for wi, way in enumerate(spk["ways"])]
            if sub:
                bass = render_sub(design, si, sweep * amp, fs)
                scale2 = min(1.0, 10 ** (self.sub["max_db"] / 20) / max(np.max(np.abs(bass)) * scale, 1e-12))
                placed = [(ch, sig * scale2) for ch, sig in placed] + [(sub["channel"], bass * scale * scale2)]
                scale *= scale2
            gains.append(amp * scale)
            if system:
                lead = int(0.3 * fs)
                out = np.zeros((lead + len(sweep) + int(0.3 * fs), max(s["input"] for s in design["speakers"]) + 1))
                out[lead:lead + len(sweep), spk["input"]] = sweep * amp * scale
                outs.append(out)
            else:
                self.progress(si / len(design["speakers"]), f"Verifying {spk['name']}", f"s{si}w0")
                ir, peak, _ = self._capture(sweep, placed, ref_amp)
                cap_q = self._last_capture_quality or {}
                if (cap_q.get("clip") or {}).get("clipped") or peak >= 0.95:
                    raise RuntimeError("Microphone clipped during verification. Reduce the test level and retry.")
                if (cap_q.get("discontinuity") or {}).get("discontinuity"):
                    raise RuntimeError(
                        f"Unreliable verification: {cap_q['discontinuity'].get('reason', 'audio discontinuity')}. "
                        "Previous result was kept."
                    )
                irs.append((ir / gains[-1]).astype(np.float32))
        if system:
            active = getattr(self.audio, "live_correction", None) or (self.continuous is not None)
            self.progress(0.0, "Checking running playback engines" if active else "Starting the playback engines and letting them settle")
            configs = engine.camilladsp_configs(self.cfg, design, self.audio.device_channels())
            completed = 0

            def waiting(elapsed, timeout, samples):
                gap = "Waiting for both readings"
                if len(samples) == 2 and None not in samples:
                    gap = f"Buffer difference {abs(samples[1] - samples[0]) * 1000 / fs:.2f} ms"
                fraction = 0.5 * min(elapsed / timeout, 1)
                if active:
                    fraction = (completed + fraction) / len(outs)
                label = (f"Waiting to verify {design['speakers'][completed]['name']}" if active
                         else "Synchronizing outputs")
                self.progress(fraction, f"{label} · {elapsed} of {timeout:g} s · {gap}")

            def verifying(index):
                nonlocal completed
                completed = index + 1
                fraction = (index + 0.5) / len(outs) if active else 0.5 + 0.5 * index / len(outs)
                self.progress(fraction, f"Verifying {design['speakers'][index]['name']}", f"s{index}w0")

            try:
                if self.continuous is not None:
                    wake_out = None
                    if sub and not getattr(self.audio, "simulated", False):
                        self.progress(0.0, "Waking subwoofer")
                        tone = self._sub_wake_tone()
                        wake_amp = 10 ** (min(float(self.sub["max_db"]), -16.0) / 20)
                        main_w = render(design["speakers"][0], tone * wake_amp, fs)
                        w_scale = min(1.0, 10 ** (self.cfg["max_level_db"] / 20) / max(np.max(np.abs(main_w)), 1e-12))
                        bass_w = render_sub(design, 0, tone * wake_amp, fs)
                        w_scale = min(w_scale, 10 ** (self.sub["max_db"] / 20) / max(np.max(np.abs(bass_w)), 1e-12))
                        w_lead = int(0.1 * fs)
                        wake_out = np.zeros((w_lead + len(tone), max(s["input"] for s in design["speakers"]) + 1))
                        wake_out[w_lead:w_lead + len(tone), design["speakers"][0]["input"]] = tone * wake_amp * w_scale
                    recs, self.verification_sweeps = self.continuous.playrec_verify(
                        self.audio, configs, outs, 1.0, on_wait=waiting, on_sweep=verifying, wake=wake_out
                    )
                else:
                    recs, self.verification_sweeps = self.audio.system_playrec(
                        configs, outs, 1.0, settle=True, on_wait=waiting, on_sweep=verifying)
            except TimeoutError as exc:
                raise RuntimeError("Verification timed out. Your measurement is saved. "
                                   f"Choose “Measure result again” under Result to retry. {exc}") from exc
            for si, (rec, g, timing) in enumerate(zip(recs, gains, self.verification_sweeps, strict=True)):
                ir, _, snr, _ = self._peak_ir(rec, sweep, int(0.3 * fs), verification=timing)
                timing["sweep"] = dict(lead_frames=int(.3 * fs), frames=len(sweep),
                                       start_hz=15., end_hz=22000.)
                prev_ir = previous_irs[si] if previous_irs is not None and si < len(previous_irs) else None
                enforced = bool(active or timing.get("mode") == "fixed")
                check = diagnostics.check_verification_sweep(
                    rec, ir, sweep, int(0.3 * fs), fs, prev_ir=prev_ir,
                    snr_db=snr if enforced else None, timing=timing,
                )
                timing["ir_snr_db"] = round(float(snr), 1)
                timing["quality"] = {
                    "ok": check["ok"],
                    "warnings": check["warnings"],
                    "clip": check["clip"],
                    "discontinuity": check["discontinuity"],
                    "ir_quality": check["ir_quality"],
                    "repeatability": check["repeatability"],
                }
                if enforced and not check["ok"]:
                    spk_name = design["speakers"][si]["name"]
                    raise RuntimeError(f"{spk_name}: {check['fatal_reason']}")
                irs.append((ir / g).astype(np.float32))
        self.progress(1.0, "Verification finished")
        return irs
