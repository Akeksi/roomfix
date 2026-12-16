# Passive clock diagnostics and ClockMemory review

The native playback path is in `native/src/playback.rs`. The separate measurement client in `wasapi.rs` has its own packet tracking. Direct injection traverses the playback path. The diagnostics observe the original render loop and never command the PLL, a buffer edit or an acoustic offset.

## Accounting at the pre-render boundary

All queue quantities are frames. The snapshot is published after successful ReleaseBuffer. Produced, submitted and consumed totals refer to the **start** of that request. Starvation for the current request is flagged immediately.

- `raw` is the ring plus fractional sinc input remaining. Packet arrivals can move it by hundreds of frames. The predicted capture timeline replaces packet edges in `continuous`, which also subtracts half the requested block. `smoothed` is the controller's EMA. The historical `samples` field already contains this EMA.
- Let A be predicted capture frames less dropped frames, the initial ring read offset and intentional discards, plus startup padding. Let U be cumulative fractional input consumption including initial alignment L, P actual sinc output produced, W the requested block, and H independently observed shared-mode padding. Exclusive event mode writes a full period and has no padding measurement in this path. Its log value is null and H is omitted.
- The controller sees B = A − U − W/2. For each produced frame U advances by 1/ratio, with ratio = 1 + ppm × 10⁻⁶. Integrated correction C = P − (U − L) is positive when the resampler consumes less input. At 48 kHz, +1 ppm adds approximately 0.048 frames/s.
- The diagnostic coordinate R = B + W/2 + H − C = A − L − P + H. The relative movement is Δ(R1 − R0). Only changes within uninterrupted streams are meaningful. O1 uses the latest O0 coordinate within 50 ms, so the pair is asynchronous. H is in endpoint frames. Its use here is a nominal frame equivalent, with variable-block and starvation exclusions. Submitted frames include priming and silence. Device position is converted using the reported device frequency and compared independently against its own 100 ns QPC timestamp.
- A positive R step means more backlog relative to production. Compare the event's `relative_step`, `scheduling_step` (elapsed nominal frames minus submitted plus padding), `device_step` (QPC minus device time, in frames), raw, EMA and padding changes. Common capture motion can cancel in the pair. A queue-only event can reflect callback phase. Even agreement with device position is evidence about the driver timeline only.

## Detection and persistence

Every valid render contributes to fixed-size median bins of roughly 125–140 ms at 10 ms cadence. Three quiet bins per side and one transition bin must show at least 24 frames of change, at most 20 frames of spread on either side and at least 16 frames of separation. Agreement within 12 frames raises confidence. A magnitude within 0.25 ms of a positive integer is tagged as a possible multiple. Both signs count. Event time is the transition bin center, with roughly one bin of uncertainty. Closely spaced steps can merge or fail the plateau test.

Startup has a five-second guard. Gaps, missing frames, capture faults, swaps, changes in injection, resets and lost prediction interrupt observation. An exclusive wake later than 1.8 periods is treated as a gap. Large device-time jumps over 8 ms are conservatively treated as resets. Software underruns are observable. The endpoint does not expose a separate acoustic underrun counter here.

`clock_watch` publishes counters and the latest observation via atomic snapshots. Sixteen recent confirmed events per slot survive independent status reads. While the pair is monitored, new events force a `timing.log` row without shifting regular reporting. `missed_events` indicates overwritten history. Session counts, signed and absolute frames and events per monitored minute survive output reopens. An engine generation starts a new session. A stop before polling can lose the last events.

ClockMemory uses the slope of playback advance minus capture advance, each relative to its own QPC time. Microseconds per second equal ppm. A callback epoch change invalidates a window even between polls. Capture-only steps also invalidate learning. The 60-second settling period precedes at least 120 clean seconds and 100 observations. The median of paired slopes across half-window spans must pass dispersion and half-window agreement checks (5 ppm). No comparison to the old rate is required. Existing device, format, age, ±100 ppm and write-interval safeguards remain. Missing telemetry prevents new learning. Legacy seeds still pass the original validation and cannot be retrospectively certified.

## Offline results

| Check | Result |
| --- | --- |
| ±48, +96 and −144 frames, 100 ms reversals, unchanged EMA | 118/118 detected, no extra events |
| −36 and +60 frames with simulated 250 µs RMS latch noise | 59/59 detected |
| +48 every 20 seconds then decreasing frequency | 19/19 at each of 1, 30 and 60 second status reads |
| Ten minutes at +11.5 ppm then ten at −39 ppm, callback jitter | Zero events, both phase slopes within 0.25 ppm |
| Synthetic save/reload starting at +11.5 ppm with repeated steps and biased filtered rates | Original learner saved −29.09 and −16.34 ppm in separate runs. New learner retained +11.5 ppm and accepted a clean −39 ppm |
| December 14 S16, 18:19:28 and 19:25:31 | Logged O1 changes +38.8 and +43.1. Relative conservation over about 60.6 s gives +47.33 and +53.41 frames |
| December 15 S23, minutes 2–10 through 120–180 | Mean residual +142.81, +92.99, +42.66, +10.43 and +1.19 frames/min across successive bands |
| Right sweep archived at 21:06:04 | Relative 3.5 s EMA fit +48.35 frames at 3.817 s, 0.179 frame RMS error |

Four of 251 overlapping late S16 windows exceeded the screening threshold. Median absolute movement was 0.53 frames. All four overlapping windows in the two minutes preceding each suspicious S23 save exceeded the threshold. Historical estimates use rounded EMA endpoints and trailing mean commands. They cannot establish exact step counts, callback false-positive rates, actual sinc consumption or whether those saves would have been blocked on real hardware. USB SOF timing and acoustic phase movement remain unproven. Establishing them requires independent transport timing or a simultaneous acoustic reference across a confirmed event.

Run from the repository root with the archived files still present. The replay only reads the specified archive. The test target is isolated from the installed application.

```powershell
cargo test --manifest-path native/Cargo.toml --offline --locked --target-dir build/clock-check -- --skip passive_wasapi_device_enumeration_works
python tests/replay_clock.py "$env:APPDATA\roomfix"
$env:ROOMFIX_HOME = "$PWD\build\clock-home"
python -m pytest -q tests/test_clock_memory.py tests/test_clock_logging.py tests/test_supervisor.py::test_native_rust_supervisor_lifecycle_hot_reload_and_pll_telemetry tests/test_supervisor.py::test_monitor_tracks_buffer_difference_and_invalidates_restarted_pair tests/test_supervisor.py::test_timing_history_expires_outliers_and_resets_on_missing_data tests/test_robust_and_diagnostics.py::test_native_reading_surfaces_capture_discontinuities_and_raw_mode
```
