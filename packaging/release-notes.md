roomfix as a Windows program: install it, start it from the Start menu.

**Download `roomfix-setup-0.4.9.exe`** and run it. It installs roomfix for your Windows user
(no administrator rights needed) with a Start menu entry. roomfix opens its page in your
browser. Windows may warn that the installer is from an unknown publisher (it is not code
signed): choose "More info", then "Run anyway". Without installing:
`roomfix-0.4.9-portable.zip`, unpack it and run `roomfix.exe`.

**Updating from 0.3.x or an earlier 0.4.x build** — run the new installer. It stops roomfix, replaces it and starts the
correction again; your measurements, archived verifications and saved corrections stay as they are.
Check **Setup → Playback engine** after updating. Both Native Rust and CamillaDSP can use your saved presets. Repeat acoustic timing calibration after changing playback backends.

You also need [VB-CABLE](https://vb-audio.com/Cable/) (for the CamillaDSP engine) and a
measurement microphone. See the README for the setup.

## New in 0.4.9

- **Natural Treble** limits the influence of broad peaks and dips. Bass-only curves with a constant offset from 300 Hz upward can keep Natural Treble active. Custom treble points take priority, so review any saved points before applying a new correction.
- **High sample rates** skip the treble noise estimate when the impulse response is shorter than half a second. This avoids treating lingering room sound as noise at 88.2 and 96 kHz.
- **Parametric EQ** reduces redundant filters and opposing boosts and cuts. The requested filter count is a maximum.
- **Timing** now favors the earlier direct arrival when it can be distinguished from a nearby reflection. RoomFix checks whether captures used different arrivals and keeps individual driver warnings visible alongside shared timing notes.
- **Native playback** logs suspected clock discontinuities and protects learned clock rates during unstable periods.
- **Verification** reports frequency response errors, estimated subwoofer timing and level, fit confidence and audio stream events. Timing estimates do not change playback automatically.

After updating, review your target and the new correction preview. Run a fresh verification after applying a changed design.

## Previously in 0.4.8

- **Direct in-engine sweep injection for Native Rust mode:** Calibration and verification sweeps are now injected directly into the running Rust capture fan-out (`dsp_engine_inject_v1`) while `wasapi_capture_v1` records the microphone only — bypassing `VB-CABLE Input → Output` completely while keeping VB-CABLE's clock cadence and the dual-DAC Kalman PLL undisturbed. Eliminates `~10 ms` VB-CABLE mid-sweep playback stalls and silences Windows system notifications during sweeps.
- **Automatic subwoofer auto-standby wake-up:** Plays a gentle, smoothly faded `1.2 s` `50 Hz` wake-up burst (strictly within safety and volume ceilings) plus `0.5 s` silence before the subwoofer level search and before verification Sweep 0, so auto-standby subwoofers wake up before the sweep rather than halfway through Left.
- **Auto-invalidating verification keys:** Bumped `verification.FORMAT` to `"0.4.8"` and included a deterministic fingerprint of the designed filters, gains, delays, and subwoofer crossover (`design.signature`) in the verification cache key so algorithm updates never overlay older checks onto a newer design.
- **Post-rounding `>= 0.5 dB` FFT digital headroom check:** Evaluates the final rounded main-way and worst-phase summed subwoofer transfer functions on a 65,536-point FFT grid and trims speaker gains equally if sine margin falls below `0.5 dB`.
- **Sleep/resume freshness guard & capture telemetry:** Guarded `StreamClockSnap` against stale pre-sleep timestamps (`> 0.25 s`), removed a duplicate `capture_paused` block in `playback.rs`, requested `AUDCLNT_STREAMOPTIONS_RAW` on capture, surfaced capture discontinuity/skip counters in engine telemetry and `timing.log`, and added the speaker name (`Left` / `Right`) to verification failure messages.

## Previously in 0.4.7

- **Room-mode-resistant subwoofer level matching:** `_sub_level_offset` now determines the subwoofer's usable passband from a 75th-percentile active-band reference instead of a single peak bin, and matches level using the passband median (bounded within PEQ cut range). Strong room-mode peaks (such as `+10` to `+12 dB` around `75–85 Hz`) no longer exclude the `35–55 Hz` passband or leave deep bass `7–9 dB` below target.
- **Tighter TV power-cycle reconnect alignment:** Dual-DAC exclusive reconnects now run the same 10-period (`100 ms`) cadence alignment used on cold start, reducing reconnect buffer step offsets (e.g. `0.65 ms` seen on HDMI wake) while preserving the `0.4.5` synchronization baseline.
- **Arrival transparency in Results:** The Results acoustic timing section now displays per-speaker midband direct arrival times and applied delays alongside dual-DAC calibration timing.

## Previously in 0.4.6

- **Timing-reference and direct-arrival accuracy:** Full-range 1-way measurements now use a midband-capable timing chirp (`600-4800 Hz`) instead of high-frequency-only chirps that can be overtaken by ceiling/wall reflections. Both `analyze_timing_reference` and speaker delay estimation (`_earliest_direct_peak`) lock onto the earliest distinct direct wavefront rather than jumping `+7` to `+10 ms` onto late HF reflections, and surface direct-arrival metrics in `quality.arrivals_ms`.
- **Subwoofer integration and SNR accuracy:** Continuous dual-DAC subwoofer capture now measures noise floor from the quiet `-N/2` segment instead of wrapping the sub's slow pre-peak rise, eliminating false "noisy measurement" warnings. Auto-crossover selection anchors at a non-rolled-off band, checks crossover-zone speaker rolloff (`0.85..1.15 * fc`), and penalizes full-cycle (`360°`) wrapped delay solutions.
- **Lower always-on RAM and Rust OSD migration:** Migrated glass pill OSD and tray icon SDF rendering to compiled Rust (`osd_render_v1` / `tray_icon_rgba_v1` in `roomfix_monitor.dll`) and set `OPENBLAS_NUM_THREADS=1` at entry, keeping NumPy/OpenBLAS unloaded in the always-on `--engine` process (~22 MB private commit vs ~540 MB).
- **Disconnect, TV power-cycle, and sleep/resume resilience:** Native Rust WASAPI endpoint lookup now falls back to stripped base device names across Windows HDMI/USB renumbering (`"2 - ..."`), handles `AUDCLNT_E_RESOURCES_INVALIDATED` (`0x88890026`), preserves learned hardware drift across reconnects, and freezes controller stepping cleanly if capture pauses mid-stream. Preserves the `0.4.5` synchronization baseline.

## Previously in 0.4.5

- Restores the 0.4.3 proportional response while hardware clocks are locked. The PI fallback remains available during sustained clock loss.
- Native Rust dual-output PC playback reserves another 20 ms of audio on both outputs at the default settings. This increases playback latency equally to tolerate late capture packets. Saved speaker delays stay unchanged.
- The live timing panel and log show the queue target and cumulative missing output frames since each stream opened. A rising counter indicates that the resampler ran short of input. The verification gap thresholds stay unchanged.

## Previously in 0.4.4

- Native Rust temporarily increases proportional correction when the filtered queue error exceeds 1 ms. Normal locked gains and verification thresholds stay unchanged.
- During sustained clock loss, stronger proportional feedback and slower integration damp oscillations. Brief missed readings hold the last applied drift. Clock lock clears the integral correction.
- The timing panel and log show P and I separately for each output. I should read zero with both clocks locked.
- To check startup, keep both outputs connected, pause other audio and use **Restart engines** three times about 90 seconds apart. No microphone is needed.

## Previously in 0.4.3

- **Dual-DAC startup test.** On the first open of each native exclusive output with a period up to 15 ms, RoomFix uses ten silent periods within the normal capture warm-up to estimate regular output timing. It aligns the first audio block to the common capture timeline. A missed period or excessive jitter falls back to the current event.
- **Clearer status.** The timing headline reports current verification readiness. The rolling statistics below it can include startup. Controller gains, verification thresholds, saved clock estimates and acoustic delays are unchanged.
- **Hardware check.** With both outputs connected, pause other audio, leave the TV on and choose **Restart engines** twice at least 60 seconds apart. Each run records the per-output change from the first predicted wake in `timing.log` as `startup_shift_ms`. No microphone is needed for this check.

## Previously in 0.4.2

- **Native Rust learns each output clock.** After at least three minutes of stable hardware tracking, RoomFix saves a drift estimate for each matching source and output. It skips measurements, temporary phase adjustments and unstable readings. Saved values expire after 14 days.
- **Faster initial alignment.** On a normal cold start, RoomFix collects about a quarter second of capture history before aligning the queues. It applies stronger bounded phase correction at startup, then gradually returns to the previous steady-state response. Reconnecting an output while the capture clock remains locked keeps the existing reconnect response.
- **One restart for both DACs.** The tray command now restarts the shared native engine once. The second output previously could shut it down again.
- **Test without a microphone.** Keep both devices on, pause other audio, and check **Result → Applied settings → Dual-DAC timing**. Once both show **Saved for next start**, choose **Restart engines** from the tray and look for **Started with** on both. A reload of the same preset can keep the current streams running and will not test startup.
- The first launch learns from new readings. The update leaves saved corrections, acoustic delay, playback gain and the CamillaDSP rate controller unchanged.

## Previously in 0.4.1

- Faster stereo playback with a shared 128-tap, 1024-phase table, AVX2/FMA detection and portable fallback. The filter length is unchanged.
- Native playback centers the initial queue at the first render event and waits for a more reliable clock estimate. Failed writes and stalled outputs trigger reopening.
- Native verification uses fresh readings and waits for route changes. A failed restoration requests supervisor recovery. CamillaDSP checks the restored pipeline and respects intervening user volume reductions and mute.
- Packaged tray icons load without NumPy. After the last page poll the windowless UI exits after roughly five idle minutes, provided no job is running. Playback stays active.
- This is a hardware test build. Keep your 0.4.0 measurements for comparison. See [the engineering review](../REVIEW-0.4.1.md) for measurements and test steps.

## Previously in 0.4.0

- **Native Rust dual-DAC playback engine with hardware-clock `IAudioClock` Kalman PLL.** Choose **Setup → Playback engine → RoomFix Native Rust (IAudioClock PLL)** (with CamillaDSP retained as a 1-click fallback sharing all saved presets). Runs **one** shared WASAPI capture stream (`CABLE Output` or S/PDIF) fanning out to dedicated MMCSS `"Pro Audio"` WASAPI exclusive playback threads (auto-negotiating `F32` / `I32` / `I24In32` / `I24` / `I16` with TPDF dither and automatic MSDN buffer-alignment retry).
- **Eliminates packet-quantization sawtooth & PI integrator windup.** Each stream's hardware clock is tracked directly from Windows `IAudioClock::GetPosition` (`dev_pos`, `qpc_pos` in 100-ns units) via a 2-state Kalman filter (outlier-gated, immune to `480`-sample vs `1024`-sample `gcd = 32` beat quantization) feeding a 128-tap 256-phase Kaiser-Bessel `AsyncSinc` resampler (`> 110 dB` SNR) and 64-bit TDF-II DSP graph (`< 1e-10` numerical parity with RoomFix's DSP reference). Buffer phase centering uses a race-free, packet-free capture-stream conservation law (`n_cap_smooth(now_qpc) - n_consumed - 0.5·wf`) backed by a dedicated capture `StreamClockSnap` Kalman predictor — eliminating both `480/480/480` packet-coincidence crossing glitches and capture/playback thread races — driving a critically damped, integrator-free proportional trim (`0.31 ppm` simulated steady-state jitter and `< 0.08 ms` max inter-DAC gap across 25-minute crossing stress tests, zero windup possible, zero sample drops on `AUDCLNT_E_BUFFER_TOO_LARGE`).
- **Glitch-free in-memory pipeline swaps & post-settle telemetry.** Switching presets, **Apply correction**, and restart-free **Measure and correct** / **Measure result again** hot-swap pipelines atomically via a 15 ms crossfade without stopping WASAPI exclusive streams or resetting the Kalman PLLs. Post-warmup `long_term` rate telemetry now gates out startup ringing transients on both engines, and **Dual-DAC timing** displays the active engine, exclusive DAC format, hardware clock drift (`HW`), phase trim, and PLL lock status.
- **Timing-robust subwoofer crossover optimization.** Dual-DAC subwoofer delay, polarity, and optional automatic crossover selection (`60–160 Hz`) are now optimized across relative timing offsets (`0, ±0.25, ±0.5, ±1, ±2 ms`, configurable timing uncertainty, default `1 ms` for dual-DAC and `0 ms` on the same DAC). Left and Right speakers are evaluated separately across all valid microphone positions, penalizing deep cancellations, excessive boost, and fragile solutions while preserving all driver protection limits and manual adjustments.
- **Predicted timing uncertainty envelopes and crossover explanation.** Result charts now render the predicted timing-variation band alongside the nominal prediction and clearly separate predicted curves from latest and earlier microphone measurements. A new crossover analysis panel explains the chosen frequency, polarity, and delay (including per-speaker summation and alternative polarity) and provides a preview-only candidate table.
- **Measurement quality and repeatability diagnostics.** Raw sweeps and impulse responses are audited for clipping, silence dropouts, high-frequency click/step discontinuities, causal pre-arrival glitch energy, low SNR, and timing-reference reflections. Comparing two verification checks now reports band-by-band timing lags across 30–6000 Hz, distinguishing uniform recording anchor shifts, subwoofer timing shifts, and mid-sweep stream discontinuities (such as a silent 10 ms Windows audio packet drop). Unreliable verification sweeps are rejected while keeping the previous successful check intact; severely corrupted positions in multi-position measurements are excluded automatically.
- **Expanded Rust monitoring, persistent WebSocket supervision, and native Rust WASAPI audio I/O.** Added zero-allocation rolling 60-second and post-warmup long-term observational telemetry (`history_step_v1`), a persistent thread-local WebSocket health/control client (`engine_poll_v1`, `engine_set_volume_mute_v1`, `engine_command_v1`), and a native Windows WASAPI measurement/verification I/O layer (`wasapi_list_devices_v1`, `wasapi_playrec_v1`) in `roomfix_monitor.dll`. Measurement and verification sweeps now run on dedicated Rust MMCSS `"Pro Audio"` threads outside the Python GIL with Raw Mode, 50 ms shared buffers, and explicit Windows `AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY` + `pu64DevicePosition` frame-skip detection (with automatic PortAudio fallback), while leaving CamillaDSP as the sole asynchronous rate controller.
- **Calm dual-DAC synchronization (`adjust_period: 10` s) & runaway-rate watchdog.** Always-on dual-output engines now use CamillaDSP's designed `10` s averaging period (upgrading existing `1`/`2`/`3` s presets automatically on start/reload), integrating out `480`-sample Windows packet vs `1024`-sample chunk beat noise and eliminating `±120 ppm` 1-second rate hunting while cutting integrator windup risk. Temporary cold-start fallback engines still use `2` s for fast convergence. If an extreme OS stall ever wedges one engine's rate controller (`|rate_ppm| >= 2000` for 20 s, or 8 s against buffer error), the supervisor restarts only that engine (with a 90 s cooldown, never during verification).
- **Restart-free continuous engine calibration & unapplied verification.** When your PC CamillaDSP engines are already running and unmuted on the configured devices, **Measure and correct** (driver sweeps, subwoofer timing capture with a 250 ms pre-delay window, and verification) and **Measure result again** on unapplied previews now run directly through the already-running engines via in-memory `SetConfig` (keeping `devices:` identical so WASAPI exclusive streams and hours-settled `AsyncSinc` resamplers never restart). Hard tweeter protection, zero positive digital gain, unchanged master volume, a 0.5 s supervisor heartbeat, and automatic on-disk `Reload` rollback on crash/timeout/volume-drop are enforced on every step. The temporary-engine path remains an automatic fallback when engines are stopped, muted, or devices change.
- **UX and reliability fixes.** Fixed a stale-UI edge case when cancelling or switching views during measurement, preserved the Setup microphone position count cleanly across edits and restarts, and ensured measurement failure never overwrites previous successful results.

## Previously in 0.3.2

- **Reuse settled playback.** Each live check can use up to seven recent readings from the same two running processes. RoomFix takes a fresh reading before every sweep and retains the existing Rust timing thresholds.
- **See verification levels.** Sweep details show the estimated input peak before correction and how many earlier readings were used.
- **Optional fixed level.** With the applied dual-output PC correction, choose **Check at −24 dBFS** for an independent sweep level. Pause other audio and silence notifications first. Temporary engines take over both devices and can make other PC sounds louder. RoomFix restarts regular playback afterwards. Use **Measure result again** to keep both engines running.

## Previously in 0.3.1

- **Shorter waits for live verification.** The Rust monitor accepts a quiet five-reading window or eight readings with bounded variation around the target. Each speaker gets up to 45 seconds. The latest gap must still be within 0.75 ms.
- **Clearer status.** The playback display separates recent buffer behaviour from whether a sweep could start now. Verification names the speaker it is waiting for and records the wait time. A timing warning appears if the reported difference spans more than 2 ms during a sweep.
- **Playback is unchanged.** CamillaDSP still controls both resamplers. No correction settings or stored delays change during the update.

## Previously in 0.3.0

- **Keep both engines running.** With an applied dual-DAC PC correction and virtual cable, choose Result → Measure result again. RoomFix verifies through the existing CamillaDSP pair at the current master volume. Pause other audio first. Full measurements and unapplied designs still use temporary engines.
- **Check both clocks before each speaker.** Rust tracks relative rate adjustments and waits for a stable buffer window before each sweep. CamillaDSP continues adjusting each resampler.
- **Verify what played.** Latest sweep timing includes the running process IDs, volume, timing backend and impulse signal-to-noise ratio. Changes in playback, clipping and weak recordings stop the check without replacing the previous result.

## Previously in 0.2.9

- **Compare microphone checks.** Under Result, select an earlier verification of the same measurement and settings. The graph overlays both recordings and shows the largest change and RMS difference from 40 to 200 Hz for each speaker.
- **Sweep timing.** New dual-output checks record both buffer levels and rate adjustments approximately twice per second. Open Latest sweep timing to inspect the readings.
- **Recording alignment.** Dual-output verification now uses an early strong midrange and treble arrival to position the response window. This leaves correction delays unchanged.

## Previously in 0.2.8

- **Polarity and verification.** The result graph shows predictions alongside microphone measurements. Undoing a polarity change restores the last matching check and clears the pending-change flag. Roomfix saves one verification locally, starting with this version.
- **Dual-DAC timing.** The display now includes each engine's average resampler adjustment and the 95th percentile of the absolute buffer difference over up to one minute.

## Previously in 0.2.7

- **Dual-DAC verification.** Roomfix shows elapsed time and the buffer difference while waiting for both outputs. A single noisy reading can pass if the latest reading is good and the overall timing is stable. Initial timing calibration still uses the stricter check.
- **Retry after a timeout.** Keep the microphone at the first position and choose Result → Measure result again to verify the saved measurement.

## Previously in 0.2.6

- **Dual-DAC startup and reconnects.** Roomfix now adjusts playback rates every second on dual-output systems. The same timing applies when recalling earlier Roomfix presets.
- **Buffer stability.** Open Result → Applied settings → Dual-DAC timing to check whether the playback buffers have settled. Roomfix now uses persistent Rust connections for timing measurements as well as playback monitoring.

## Previously in 0.2.5

- **Dual-DAC timing.** Open Result → Applied settings → Dual-DAC timing to see live buffer levels and rate adjustments. New measurements also show the timing offset at each microphone position and how much the buffer difference changed during the sweep.
- **Measurement reliability.** Roomfix saves the selected position count before starting. If the two engines fail to settle, the measurement stops and shows their last buffer readings.

## Previously in 0.2.4

- **Apply & GUI responsiveness fixes.** Fixed `"send a JSON object"` when clicking **Apply
  correction** or **Turn correction off**; buttons now show immediate progress feedback while
  applying or switching corrections; and clicking **Stop** during a measurement or engine
  settling cancels immediately.
- **Sticky toolbar, quick on/off, and version / update check.** The top toolbar stays visible
  while scrolling; the top-right status badge works as a quick **Apply / Turn on** button when
  correction is off, with a **Turn off** button right beside it when on; and the page and tray
  menu display the running version with an on-demand **Check for updates** button.
- **Automatic startup & Windows Startup shortcut with logo.** Starting `roomfix` now
  automatically starts your earlier applied correction and tray icon if not already running.
  Replaced the legacy `roomfix.vbs` startup script with a proper `roomfix.lnk` shortcut with
  the roomfix logo, added **Start correction with Windows** directly in the Result bar and
  the tray icon menu, and made **Turn correction off** pause the supervisor instead of closing
  the tray icon.
- **Refreshed logo & high-DPI installer polish.** Updated the roomfix app and tray icons,
  and improved the Windows installer layout and checkbox rendering on high-DPI displays.

## What it does

- Measures your speakers (and subwoofer) with one button, computes the room correction,
  time alignment, crossovers and subwoofer integration, and applies it to everything
  Windows plays.
- A background process keeps the correction running, also after a device was switched off
  and on, with its own volume on the keyboard's volume keys and an icon in the notification
  area.
- **Saved corrections**: every applied correction is kept; name the ones you like and switch
  between them without a pause, from the page, the tray icon or the phone.
- **Changes by hand**: level, delay and polarity of each speaker, driver and the subwoofer,
  on top of what was measured.
- **Phone page** (over Tailscale): volume, mute, on/off, source, saved corrections.
- **TV App source**: what the TV's own apps play, from its optical output, through the same
  speakers and correction; or, when the speakers are the TV's own, roomfix adds the
  subwoofer.
