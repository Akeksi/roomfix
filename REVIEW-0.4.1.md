# RoomFix 0.4.1 engineering review

This build keeps the saved YAML format, both playback backends and the independent DAC clocks. All new audio tests ran offline. Hardware figures below refer to 0.4.0 only.

## Findings and changes

Locations refer to the 0.4.1 working tree. The Rust files are in native/src and Python files are in roomfix.

| Area | Finding and action |
|---|---|
| Shared audio | playback.rs lines 26–96 wrote through a pointer derived from shared immutable storage. The ring now stores atomic sample bits, bounds copies by slice capacity, and publishes completed frames with release/acquire ordering. This also removes the manual Send and Sync implementations. |
| WASAPI | playback.rs lines 970, 1020, 1064, 1145–1259, 1426, 1485 and 1695. Buffer size, capture query, priming, padding and release failures could be ignored. Failures now unwind into the retry loop. Two seconds without successful render progress reopens a stalled output. Event handles outlive the clients. The silent capture buffer is sized before draining packets. |
| Worker lifetime | playback.rs lines 1882–1910. Thread creation failure previously panicked across the C boundary. A partial launch now stops and joins the workers it created. |
| Native routes | playback.rs lines 1334, 1659 and 2033, supervisor.py line 845. Clearing a swap flag outside its mutex could lose a new request. The supervisor now checks for worker acknowledgement after fade-out, with a bounded 600 ms wait. Outputs still swap independently. This does not guarantee simultaneous acoustic switching or completion of fade-in. |
| Calibration recovery | continuous.py lines 172–245, 399–431 and 529–540, supervisor.py lines 752–782. Previously, cleanup could overwrite a volume reduction or mute, ignore a rejected restore and clear the recovery reservation. CamillaDSP route changes now check mute replies and read back configurations. The supervisor authorizes unmute under the reservation. Failed restores report errors and request restart. If the supervisor cannot be reached its expiry watchdog remains responsible for recovery. |
| Telemetry | audio.py line 20, monitor.py line 359, continuous.py lines 543–559, supervisor.py lines 560 and 820. Native sweep logging used zero WebSocket ports and readiness reused a cached status snapshot. Both now sample the native engine, validate the device order and reject unavailable capture. |
| Input bounds | monitor.py line 236. The offline C call derives sample count from the configured channels. A narrower array could lead to an out-of-bounds read. The Python wrapper now rejects incompatible dimensions before passing a pointer. |
| Verification level | continuous.py line 276, server.py line 456, web/app.js line 884. A disabled, muted, low-volume or mismatched native pair could silently fall back to temporary playback for an ordinary repeat check. Native dual-output cable verification now requires an eligible running pair. Fixed-level checks are still separate. |
| Startup | playback.rs lines 7 and 1557–1577, resampler.rs align_start, pll.rs lines 77–100 and 191. Previously each output centered a discrete packet queue before Start. The new code pads or advances once at the first render event against a continuous capture frame estimate. It preserves lookahead and accounts for skipped frames. A two-second hardware warm-up precedes slope fitting. Lock requires drift uncertainty below 10 ppm, with an additional early plausibility check. Re-anchoring clears sample counts. |
| Memory | packaging/build.py line 57, tray.py lines 56 and 365, supervisor.py line 1225, audio.py line 147, __main__.py line 12. Packaged icons are generated at build time. Device discovery avoids eager NumPy loading. Windowless UI idle timeout changed from 30 to 5 minutes. An open polling page or active job keeps it alive. |

## Results and limitations

### Resampling

At 48 kHz, two stereo outputs, 480-frame blocks and +18 ppm, the standalone optimized Rust harness measured 161.39 ns per stereo frame before and 41.21 ns after, or 3.92 times faster. These are medians of three alternating runs, each taking the median of seven 1,000-block loops including input history pushes. That projects to 1.55% and 0.40% of one core for the two resamplers alone. This is a wall-time estimate. It excludes the ring, filters, packing, Windows callbacks, supervisor and logging. The full-process CPU target remains unverified.

The accuracy test uses stereo sine and cosine at 20, 1000, 5000, 10000, 15000, 18000, 19000 and 20000 Hz, +250 ppm, with the initial transient excluded. Error is relative to the analytic waveform. These are sampled passband tests, not complete stopband, distortion or analog measurements.

| Taps | Phases | Lowest tested SNR | Largest absolute gain error |
|---:|---:|---:|---:|
|128 original|256|99.83 dB|0.0001213 dB|
|64|1024|85.88 dB|0.0004518 dB|
|96|1024|116.48 dB|0.0000186 dB|
|128 selected|1024|117.75 dB|0.0000149 dB|

The 128-tap filter preserves existing lookahead. Both DACs share one immutable table. The stereo path blends coefficients once using runtime-selected AVX2/FMA or portable four-lane accumulation. No dependencies were added. The new kernel allocates nothing per frame. Exceptional backlog, DSP resizing and pipeline replacement may still allocate or free storage. The audio path still uses short mutex sections. No full hard real-time guarantee was established.

Run the included benchmark with `cargo test --manifest-path native/Cargo.toml --release --locked stereo_throughput -- --ignored --nocapture`. The accuracy and PLL tests print results with `--nocapture`.

### Clock tracking

The existing 0.4.0 log already showed a 3.023 ms gap at the first logged observation, rising to 4.873 ms at logged uptime 7.1 s. The two initial hardware estimates were +499.42 and +441.03 ppm. Their difference alone cannot establish the cause. The first 61 available logged observations after 180 s through 1997.4 s showed median absolute gap 0.013 ms, p95 0.048 ms and max 0.056 ms. Sparse samples can miss short excursions. These figures describe estimated queues. HDMI, TV processing, converters, acoustics and loudspeaker filters all add latency.

| Deterministic stress case | Before | 0.4.1 |
|---|---:|---:|
| First accepted slope with synthetic 2 ms decaying timestamp bias |1.51 s|6.22 s|
| Peak accepted absolute slope during first 30 s, same test |999.65 ppm|0.00 ppm|
| Quantized USB slope mean, true +18 ppm, 120–600 s |17.678 ppm|17.543 ppm|
| Quantized USB slope standard deviation |0.755 ppm|0.616 ppm|
| 25-minute 480-frame crossing, main/sub rate standard deviation |0.309 / 0.318 ppm|0.289 / 0.301 ppm|
| Maximum simulated crossing gap after 60 s |0.0725 ms|0.0725 ms|

The synthetic 1 ms quantizer cannot resolve the first accumulated millisecond of +18 ppm until about 56 s. A zero early slope means the startup artifact was rejected, not that the crystal was measured exactly. The steady mean bias worsened slightly. The 10 ppm covariance gate alone still admitted a 457 ppm transient in this stress case. The hardware warm-up and plausibility check address that failure. Startup feedforward begins later. A slower phase model for the packet timeline reduces simulated jitter modestly. Actual common-mode wander and startup settling need hardware confirmation. The PLL still uses wake timestamps for the packet timeline. A change to packet QPC needs evidence of reliable timestamps and alignment to packet end.

### Background footprint

A fresh Python interpreter importing supervisor, tray and audio dropped from 35.4 to 27.0 MiB working set. SciPy and Matplotlib were absent in both. The installed 0.4.0 processes were about 77 and 128 MiB during inspection. These are different measurements. The overlay still loads NumPy on demand, and the open UI loads SciPy to reconstruct designs. The native table occupies about 1 MiB. No claim is made for under 40 MiB overall. Keep the 1 Hz HTTP supervision and log rotation in Python for now. Moving those alone leaves the tray, volume controls, UI and interpreter resident. Profile the installed engine after closing the UI and again after the first volume overlay before deciding on a Rust tray host.

## Hardware validation

1. Preserve the current preset and record backend, playback gain, crossover, polarity, delay and microphone location. With audio paused, install 0.4.1. Choose PC and Native Rust, confirm both devices are running and keep gain and test limits unchanged. Silence other programs and notifications.
2. Keep the mic at position 1. Run **Measure result again** twice using the ordinary live option. Compare sweep details for two valid traces, no clipping or discontinuities, wait times, retained engine identity and the 70–150 Hz response. The two slots normally share one supervisor PID.
3. At a separate idle restart, record timing.log for the first 90 seconds and then at least 25 minutes. Compare the startup peak, time to stable readiness, later gap distribution and rate variation. A release test should include multiple cold starts. Check CPU over a full minute and working sets with the page open, five to six minutes after closing it, then after a volume overlay.
4. With other sources paused, disconnect and reconnect the USB DAC. Repeat separately with the TV powered off for several minutes, then Windows sleep and resume. Confirm waiting and recovery, correct device assignment, unchanged preset, volume and mute. Check the traces after each recovery. Stop testing on unexpected sound, missing protection or a failed restore.
5. For absolute timing, save the baseline and run a one-position calibration with automatic application disabled. Record raw relative main/sub delay. Repeat with CamillaDSP using the same preset, mic, physical levels and TV sound mode. Return to the preferred backend and verify its own timing. The 1024-frame CamillaDSP block spans 21.33 ms and a 480-frame WASAPI period spans 10 ms. Their difference is not a valid correction offset. A shared buffer target cannot measure downstream TV latency.
6. During a separate calibration test, cancel once and then test mute or a volume reduction. Confirm the saved processing returns and the quieter user setting persists. A failed restoration can deliberately restart playback. Check preset switching on both backends only outside calibration.
