<img src="docs/logo.png" width="96" alt="roomfix logo: a loudspeaker whose response curve ends flat" align="right">

# roomfix

Fully automatic speaker and room correction for Windows. One button measures your speakers, computes the correction, and applies it to everything you play.

- **Room correction** to a target curve you choose (not just flat), with measured, target, and corrected curves on screen.
- **Time alignment** of speakers and of individual drivers inside each active speaker.
- **Active 2-way and 3-way crossovers** on a multichannel DAC (e.g. Topping DM7), with driver protection built in.
- **Subwoofer integration** with automatic bass management, level, delay, and polarity — even when the subwoofer is on a **different output device** than the speakers (e.g. speakers on a TV over HDMI and subwoofer on a USB DAC).
- **TV App mode**: play the TV's own apps (via optical S/PDIF) through the same corrected speakers and subwoofer — or add only the corrected subwoofer alongside the TV's built-in speakers.
- **Always-on control**: Windows tray icon, keyboard volume keys with on-screen display, saved presets, and a mobile remote over Tailscale.

![roomfix result page: before, after and target curves](docs/screenshot.png)

## Contents

- [What you need](#what-you-need)
- [Install](#install)
- [Use](#use)
- [Saved corrections and changes by hand](#saved-corrections-and-changes-by-hand)
- [Subwoofer and a second output device](#subwoofer-and-a-second-output-device)
- [TV App source](#tv-app-source-the-tvs-own-apps-through-the-same-speakers)
- [Always on: tray icon, volume keys, and phone remote](#always-on-tray-icon-volume-keys-and-phone-remote)
- [HTTP API and CLI](#http-api-and-cli)
- [Active crossovers and driver safety](#active-crossovers-and-driver-safety)
- [How it works](#how-it-works)
- [Troubleshooting](#troubleshooting)
- [Limits](#limits)
- [Development](#development)

## What you need

- **Windows 10 or 11** (for live audio playback; `--demo` mode runs anywhere for testing).
- **A DAC / audio output** (stereo DAC, HDMI TV, or multichannel DAC for active crossovers).
- **A measurement microphone** (e.g. miniDSP UMIK-1; calibration files supported).
- **[VB-CABLE](https://vb-audio.com/Cable/)** (free) if using the default CamillaDSP engine.
- *Optional (from source):* Python 3.10+.

No hardware at hand? Run `roomfix --demo` to try the entire workflow against simulated speakers and a simulated room.

## Install

1. Download `roomfix-setup-<version>.exe` from [Releases](https://github.com/Akeksi/roomfix/releases) and run it.
   - Installs for your Windows user (no administrator rights needed) and adds **roomfix** to the Start menu.
   - Starting **roomfix** opens the page in your browser without a console window; it closes itself 5 minutes after the tab is closed while the correction keeps running.
   - Uninstall anytime from **Windows Settings → Apps**; your settings, measurements, and saved corrections remain in `%APPDATA%\roomfix`.
   - *(Portable option: unpack `roomfix-<version>-portable.zip` and run `roomfix.exe`. From source: `pip install .` then `roomfix`.)*
2. Choose a playback engine:

| Feature | RoomFix Native Rust *(PLL)* | CamillaDSP | Equalizer APO |
|---|---|---|---|
| Passive speakers (room EQ & alignment) | Yes | Yes | Yes |
| Active 2-way / 3-way crossovers | Yes | Yes | No |
| Subwoofer & bass management | Yes | Yes | No |
| Second output device (e.g. TV + USB sub) | Yes (single capture + `IAudioClock` PLL) | Yes (2 processes) | No |
| TV App (S/PDIF) source | Yes | Yes | No |
| Tray icon, volume keys & phone remote | Yes | Yes | No |
| Separate install needed | Built in | Downloaded automatically | Install & enable manually |
| Virtual audio cable needed | Yes ([VB-CABLE](https://vb-audio.com/Cable/)) | Yes ([VB-CABLE](https://vb-audio.com/Cable/)) | No |

* **CamillaDSP setup:** Install [VB-CABLE](https://vb-audio.com/Cable/) and set **CABLE Input** as your default Windows playback device. In Windows Sound Settings, set **both** sides of VB-CABLE (`CABLE Input` and `CABLE Output`) and your DAC(s) to **48 kHz**. roomfix downloads and manages CamillaDSP automatically.
* **Equalizer APO setup:** Install Equalizer APO and enable it for your DAC in its Configurator. No virtual cable is needed.

## Use

1. **Setup:** Choose your DAC, measurement microphone, and optional calibration file, then assign DAC channels to each speaker (or driver).
2. **Measure and correct:** Place the microphone at ear height in the listening position (pointing at the ceiling for a 90° calibration file) and press **Measure and correct**. roomfix finds safe levels, measures every driver, designs the correction, verifies the result, and switches it on.
3. **Result:** Adjust the target curve (tilt, bass boost, boost/cut limits, frequency range, or custom points) or crossover frequency. The correction updates live without re-measuring. Press **Apply correction** to activate changes.
4. **Saved corrections:** Every applied correction is saved automatically. Name your favorites as presets to switch between them from the web UI, tray icon, or phone.

> [!TIP]
> Setting **Microphone positions** to 3–5 in Setup prompts you to move the microphone around the seating area (30–50 cm apart), producing a correction that works across a whole sofa rather than a single point.

## Saved corrections and changes by hand

- **Saved corrections (section 4):** Every applied correction is stored along with its target curve, crossover settings, manual adjustments, and underlying measurement.
  - Give a correction a **name** to keep it permanently as a preset (switchable from the web page, tray menu, and phone remote).
  - Of unnamed corrections, the **last 20** are kept as history.
  - Pressing **Use** switches back to a saved correction and reloads its settings on screen for further editing.
  - A correction applied before roomfix kept a history is preserved automatically as the preset **"Earlier correction"**.
- **Changes by hand (under Result):** Fine-tune level (dB), delay (ms), and polarity on top of the measured values for each speaker, each active driver, or the subwoofer.
  - Changed values are highlighted and can be reset individually or all at once.
  - The EQ is not re-fitted to manual changes, so it will not undo them; the predicted curves update to reflect them.
  - Raising a level attenuates everything else by the same amount so loud passages never clip; making a driver earlier delays the others instead.
  - Starting a new measurement resets manual adjustments, while previously saved corrections retain theirs.
- **Gapless switching:** With CamillaDSP, **Apply correction** and preset switching reload running engines without pausing playback (only changing output devices restarts engines). CamillaDSP validates every new configuration first — a rejected config never replaces what is currently playing.

## Subwoofer and a second output device

Tick **Use a subwoofer** in Setup and select either a free channel on the main DAC or a **separate output device**. All speakers are high-passed at the subwoofer crossover (Linkwitz-Riley 24 dB/oct) and the subwoofer plays the summed bass.

```mermaid
flowchart LR
  subgraph PC["PC source (dual output devices)"]
    W["Windows Apps"] --> VB["VB-CABLE (48 kHz)"]
    VB --> E1["CamillaDSP (Speakers)"]
    VB --> E2["CamillaDSP (Subwoofer)"]
    E1 --> SPK["DAC / TV HDMI (Speakers)"]
    E2 --> SUB1["USB DAC (Subwoofer)"]
  end

  subgraph TV["TV App source (TV optical PCM -> PC S/PDIF)"]
    APP["TV Streaming / Antenna"] -. "Optical (PCM)" .-> SPDIF["PC S/PDIF In"]
    SPDIF --> E3["CamillaDSP (TV App)"]
    E3 --> OUT["Same Speakers + Sub\n(or Sub only w/ TV speakers)"]
  end
```

Two output devices never share the same latency (an HDMI TV is often 70+ ms slower than a USB DAC). roomfix runs one playback engine per device, plays a timing chirp to a speaker and a sweep to the subwoofer through the system audio path — exactly as music travels — and delays the faster device by the difference, then measures each speaker together with the subwoofer through the running engines.

- Set the subwoofer's own crossover knob to **LFE** or its highest setting.
- The subwoofer has its own **Loudest allowed test signal** setting because it uses a separate amplifier.
- **Timing-robust crossover optimization:** On dual-output systems, RoomFix optimizes subwoofer delay, polarity, and optional automatic crossover frequency (60–160 Hz) across a configurable timing uncertainty window (default `σ = 1 ms`, evaluated over `0, ±0.25, ±0.5, ±1, ±2 ms`) for Left and Right speakers separately, avoiding solutions that cancel deeply under small relative timing shifts. The Result charts show the **predicted timing range** alongside nominal predictions and microphone checks, plus a candidate crossover table that previews frequencies without auto-applying them.
- **Leave hardware & Windows device volumes fixed after measuring:** they set the speaker-to-subwoofer balance. Control overall listening volume with your keyboard volume keys, the web slider, or the phone remote.
- After engines start (login, device reconnect, or device change), allow up to a minute for buffers to settle into exact alignment.
- *Known limit:* Device latency can vary slightly across engine restarts. roomfix verifies the combined response through the running engines, checks for deep crossover dips or mid-sweep stream discontinuities, and preserves the previous verification if a new check is unreliable.

Test signals play in Windows shared mode (raw) via RoomFix's native Rust WASAPI layer (using MMCSS `"Pro Audio"` real-time thread priority, generous 50 ms buffering, and hardware `DATA_DISCONTINUITY` / device-position skip detection, with automatic PortAudio fallback), so device sample rate / bit depth settings do not block measurement. In noisy rooms, the subwoofer is only corrected down to the frequency where it stands clearly above the room's own rumble.

### TV App source: the TV's own apps, through the same speakers

What a TV's own apps play (streaming, broadcast) never passes through the PC. Connect the TV's optical output to an S/PDIF input on your PC and roomfix can play it through the same correction — for example, active monitors on a USB DAC lined up with a subwoofer exactly as measured:

1. In Setup, under **TV App source**, choose the **TV's S/PDIF input** and the speakers for this source (see below), then press **Apply correction**. A source switcher appears at the top of the web page, in the tray menu, and on the phone remote.
2. On the TV, set Digital Audio Output to **PCM** (not Dolby, DTS, or Auto/Bitstream).
3. Switch the source to **TV App**. roomfix stops the PC engines and runs the same engines fed from S/PDIF. Switch back to **PC** anytime. If sound lags behind the TV's picture, check the TV's AV sync setting.

**When the speakers are the TV itself (over HDMI):** choose **"The TV's own speakers"** for this source (feeding the TV's sound back into the TV would loop). The TV plays its apps on its built-in speakers, and roomfix runs a single low-latency engine (256-sample chunks with async rate adjustment following the TV's clock) driving only the subwoofer from S/PDIF L+R with its measured EQ, level, crossover, and polarity (not the PC-path delay). Tune extra delay (`0–50 ms`), polarity, and level by ear in Setup and press **Apply correction**.

Volume, mute, power, and the chosen source are shared and remembered across restarts. If no audio arrives on S/PDIF for 10 seconds, the tray icon turns red and the UI reports *"no sound from the TV"*. Renamed S/PDIF inputs (e.g. `SPDIF In (2- USB Card)` → `SPDIF In (3- USB Card)`) are tracked automatically.

## Native Rust clock learning

For each DAC, RoomFix estimates the hardware sampling rate relative to the capture stream. A positive estimate means the DAC consumes samples faster. A 20 ppm difference at 48 kHz is about 0.96 samples per second. RoomFix uses that estimate as a starting point for resampling. The buffer correction and the acoustic delay remain separate.

The first run uses fresh measurements. The supervisor collects about one observation per second, waits for three continuous minutes of usable clock readings and estimates the median over the last two minutes. It rejects excessive spread, changing trends, large queue corrections, interruptions and measurement sessions. After a successful save it waits at least 15 minutes before refreshing the same entry. The optional local file `clock-estimates.json` keeps up to 32 entries for 14 days. The source, configured Windows device names, sample rate, channel counts, target buffer, access mode and negotiated playback format including period must match. A device rename starts a new history.

At startup the Rust controller limits saved values to ±100 ppm. It starts blending toward measured hardware drift at six seconds and uses the live estimate exclusively from 16 seconds when available. It tracks buffer phase more quickly during the first 20 seconds, then fades to the regular response by 35 seconds. Only during sustained clock loss can a filtered queue error above 1 ms re-enable the faster response until the error drops below 0.25 ms. With valid clocks, I stays at zero. During sustained clock loss the controller holds the last applied drift and blends in PI feedback (Kp = 1/12 per second, Ki = 1/600 per second squared, using queue error in seconds). It freezes integration during the first 20 seconds of a large disturbance and limits accumulated correction to +/-500 ppm. The timing panel shows raw hardware drift, P and I in ppm. During startup the applied drift blends the saved and live estimates, so the displayed terms can differ from the total rate. A fresh clock lock requires live observations.

Native Rust with two non-loopback PC outputs uses a shared minimum queue target of 1984 frames at 48 kHz. This adds 20 ms to the standard 1024-frame target on both outputs so the resampler can tolerate late capture packets. The timing panel reports actual queue depths and counts output frames filled with silence because input was unavailable since each stream opened. The timing log records these as `target_samples` and `missing_frames`. Verification checks use the same gap and target tolerances as before.

Under **Result → Applied settings → Dual-DAC timing**, **Saved for next start** reports the stored estimate. **Started with** reports the value actually accepted at the most recent stream start. A TV reconnect with the capture clock still locked uses live tracking. To test a full restart, pause other audio and choose **Restart engines** from the tray. Check the first minute in `timing.log` and compare the peak absolute buffer difference and time to stable readiness. The microphone is still needed to check the downstream acoustic delay.

For dual native exclusive outputs with periods up to 15 ms, the first open uses ten silent periods during capture warm-up. RoomFix projects event times onto the first audio block, discards the first two observations and takes the median of the next nine. If scheduling is inconsistent it uses the current event. The per-output `startup_shift_ms` in `timing.log` reports how far this reference moved from the first event extrapolated to that block. It is null when priming was skipped. It does not change acoustic delay settings. Reconnecting a single device skips priming.

## Always on: tray icon, volume keys, and phone remote

With CamillaDSP, a lightweight background supervisor (`roomfix --engine`) runs the correction. roomfix starts it on **Apply correction** and — when **Start correction with Windows** is checked — at login. The browser page does not need to stay open.

- **Automatic device recovery:** If an output device disappears (TV turned off, USB DAC unplugged), its engine pauses and automatically restarts within seconds of the device returning — even if Windows renames it (`1 - LG TV` → `2 - LG TV`). Unexpected engine exits retry with exponential backoff.
- **Volume keys & OSD:** Because Windows volume on a virtual cable does not control exclusive-mode output, roomfix intercepts your keyboard's volume and mute keys (`2 dB` per press, `1 dB` with `Shift`) and shows an on-screen display. Volume is identical across all output devices, capped at `0 dB`, and persisted across restarts.
- **Notification area tray icon:** Click the tray icon for mute, volume presets, saved corrections, source switching, **Open roomfix**, **Restart engines**, **Correction on/off**, releasing volume keys back to Windows, **Open log folder**, or **Stop correction and close**. Opening the web UI from the tray runs without a console window and exits automatically 5 minutes after the browser tab is closed.

| Tray icon colour | Meaning |
|---|---|
| **Green** | Correction is active and running |
| **Amber** | Muted |
| **Red** | Waiting for a disconnected device, or no S/PDIF signal in TV App mode |
| **Grey** | Correction switched off (engines stopped) |

- **Phone remote (via Tailscale):** The supervisor serves a mobile-friendly PWA at `http://127.0.0.1:8136/` with volume slider, `±` buttons, mute, on/off, source switch, named presets, and per-device engine status.
  1. Put your PC and phone on the same [Tailscale](https://tailscale.com) tailnet.
  2. Run once on the PC:
     ```
     tailscale serve --bg 8136
     ```
  3. Open `https://<pc>.<tailnet>.ts.net` on your phone and use **Add to Home Screen**.

  > [!WARNING]
  > Use **`tailscale serve`** (private to your tailnet), **never** `tailscale funnel` (public internet). The phone remote has no password authentication; it restricts `Host` headers to `localhost` / `127.0.0.1` / `*.ts.net` to block DNS rebinding, and keeps `Stop correction and close` restricted to the PC itself.

## HTTP API and CLI

### Supervisor HTTP API

Hotkey scripts and automation tools can talk to the supervisor API on `127.0.0.1` (default port `8136`; the active port is written to `%APPDATA%\roomfix\engine.json`). All `POST` requests require `Content-Type: application/json`. Absolute values are idempotent and safe to retry.

| Method & Endpoint | Request Body | Description |
|---|---|---|
| `GET /api/status` | — | Returns volume, mute, enabled, source, presets (`corrections`), and engine states. |
| `POST /api/volume` | `{"value": -20}` or `{"delta": -2}` | Set absolute dB (`-60` to `0`) or relative step. Add `"unmute": true` to unmute. |
| `POST /api/mute` | `{"mute": true}` or `{}` | Set mute (`true`/`false`), or omit/`"toggle"` to toggle. |
| `POST /api/power` | `{"on": false}` or `{}` | Switch correction on/off (or toggle). |
| `POST /api/source` | `{"name": "tv_app"}` | Switch source (`"pc"` or `"tv_app"`). |
| `POST /api/correction` | `{"id": "<id>"}` | Switch to a saved correction (IDs are listed in `GET /api/status`). |
| `POST /api/restart` | `{}` | Restart active engines. |
| `POST /api/reload` | `{}` | Reload engine configs from disk without stopping if devices are unchanged. |
| `POST /api/quit` | `{}` | Stop engines and exit supervisor (*localhost `Host` only*). |

### CLI options

| Flag / Env Var | Description |
|---|---|
| `roomfix` | Launch the local web UI (default port `8137`, or next free port) and open the browser. |
| `--demo` | Run against simulated speakers and room in a temporary folder (no real audio hardware touched). |
| `--port <N>` | Bind the web UI to a specific port on `127.0.0.1`. |
| `--no-browser` | Start the web UI without automatically opening a browser tab. |
| `--engine` | Run the background supervisor + tray icon + phone remote directly. |
| `--version` | Print version and exit. |
| `ROOMFIX_HOME` | Override the data directory (defaults to `%APPDATA%\roomfix` on Windows, `~/.roomfix` elsewhere). |

## Active crossovers and driver safety

For each driver above the woofer, enter its **lowest safe crossover frequency** from the driver's data sheet:

- Every test signal for that driver passes a 24 dB/oct high-pass at that frequency — a tweeter never receives a full-range sweep.
- Crossovers below the driver's safe limit are rejected.
- Before the first measurement, a wiring check plays a gentle, driver-safe hiss one channel at a time and asks you to confirm each channel matches the right driver.
- Auto-leveling starts very quietly (`-54 dBFS`) and rises only until the microphone has sufficient SNR, never exceeding the configured ceiling. A later measurement with the same setup starts 12 dB below the previous run's levels and rises from there.
- With CamillaDSP, audio reaches the DAC only through the crossover: if the engine stops, the speakers stay silent.

> [!CAUTION]
> Keep your amplifier volume low for the first run. No software can protect against a miswired amplifier; a protection capacitor in series with each tweeter is cheap insurance.

## How it works

| Step | Method |
|---|---|
| **Measure** | Log sine sweep per driver preceded by a short chirp from one reference driver, giving exact relative timing without a loopback cable. |
| **Crossover** | Linkwitz-Riley 12 / 24 / 48 dB/oct. Driver levels are matched; delay and polarity are chosen so drivers sum in phase at the crossover. |
| **Speakers** | Delay and level align all speakers to arrive together at equal loudness. Speakers wired in reverse polarity are detected and fixed; when reflections make polarity unclear (e.g. a microphone far off-centre), the speaker is left as connected and roomfix notes it. |
| **Subwoofer** | Linkwitz-Riley 24 dB/oct against all speakers. Level-matched and optimized for timing-robust delay, polarity, and optional crossover frequency across relative DAC timing uncertainty (Left and Right evaluated separately), with predicted uncertainty envelopes. |
| **Two devices** | Choose **RoomFix Native Rust (IAudioClock PLL)** for a single shared capture stream with hardware-clock `IAudioClock::GetPosition` Kalman PLL + 128-tap Kaiser `AsyncSinc` resampling per DAC (eliminating packet-quantization sawtooths and PI windup), or **CamillaDSP** (`adjust_period: 10` s + runaway-rate watchdog). All saved presets work on both engines. Residual device latency difference is measured through the running engine and compensated with a delay. |
| **EQ** | Up to 20 peaking filters per speaker. Peaks are cut precisely; only broad dips are filled; boost is capped; nothing is corrected outside the speaker's usable range. |
| **Apply** | Exported to CamillaDSP or Equalizer APO configs. Automated tests verify exported filters match the built-in DSP simulation. |

Settings, measurements, saved corrections, and logs are stored in `%APPDATA%\roomfix`.

## Troubleshooting

- **Why is verification quiet?** A live check at −28 dB playback can reach at most −31 dBFS before correction. For a separate level, select PC, apply the dual-output correction, unmute and choose **Result → Check at −24 dBFS**. Pause all other audio and silence notifications first. Temporary engines also process other Windows sounds at a different gain. Use **Stop** to cancel. RoomFix resumes normal playback at the saved volume. The measured levels and driver limits can reduce either sweep further. Sweep details show the estimated digital peak before correction, excluding Windows volume and hardware gain.
- **Can a check start immediately?** Live checks reuse up to seven recent readings from the same running pair and require a fresh reading before each speaker. A missing reading, gap in monitoring or engine restart breaks the history. Use the live check to compare timing without restarting the devices.

- **CamillaDSP fails to start / sample rate error:** Open Windows Sound Settings and verify that **CABLE Input** (playback), **CABLE Output** (recording), your main DAC, and any second subwoofer device are all set to **48 kHz**.
- **"No sound from the TV" in TV App mode:** Check that the TV's digital/optical audio output is set to **PCM** (not Dolby Digital, DTS, or Auto/Bitstream), and that the TV is playing audio.
- **Weak bass or hollow crossover with a subwoofer:** Make sure the subwoofer's physical crossover dial is turned to **LFE / maximum**, and that you have not changed Windows device volumes or amplifier knobs since measuring.
- **Why did the measured line disappear?** The green line predicts the response from individual sweeps. The blue line comes from a microphone check of the combined system. Roomfix shows the latest successful check for the matching measurement, processing settings, microphone calibration and compatible rendering version. Undoing a flip restores that result. Use **Measure result again** after a physical change to check the existing correction, or repeat the full calibration for a new placement.
- **How do I measure and verify without restarting the running engines?** Select PC with your CamillaDSP engine(s) running and unmuted on the configured output device(s), pause other audio, and keep the microphone at position 1. **Result → Measure result again** (both applied corrections and unapplied previews) and **Measure and correct** (including driver sweeps, dual-DAC subwoofer timing capture, and verification) run directly through the already-running CamillaDSP processes via in-memory `SetConfig` — keeping `devices:` identical so WASAPI exclusive streams and hours-settled resamplers never restart. The sweep input compensates for master attenuation up to a peak of −3 dBFS on the virtual cable while master playback volume stays fixed. Muting, lowering volume, or disconnecting a device cancels the run and restores the previous configuration automatically; volume increases are blocked, and a 10-second supervisor heartbeat triggers automatic on-disk `Reload` rollback if the UI exits unexpectedly. Temporary-engine calibration and **Check at −24 dBFS** remain automatic/explicit fallbacks when engines are stopped, muted, or devices change.
- **How do I compare checks?** Under **Result → Compare with an earlier check**, select a timestamp. Purple shows the earlier recording. The difference is latest minus earlier. Results include the RMS difference, largest change among the plotted 40–200 Hz points, and band-by-band timing repeatability (`30–100`, `100–220`, `220–500`, `500–1500`, `1500–6000 Hz`) that distinguishes uniform anchor shifts, subwoofer timing shifts, and mid-sweep stream discontinuities (such as a silent 10 ms Windows audio packet skip). Keep the microphone fixed and use **Measure result again** to add checks. Roomfix saves impulse responses in `%APPDATA%\roomfix\verifications`, including available 0.2.8 recordings. They remain on disk even if a preset is deleted. A new full calibration starts a separate history.
- **What happens when a measurement or check has dropouts or clipping?** RoomFix checks raw sweeps and impulse responses for microphone clipping, silence dropouts, high-frequency discontinuity clicks, acausal pre-arrival energy, low SNR, and timing-reference reflections. Unreliable verification sweeps are rejected while keeping the previous successful verification intact. In multi-position calibrations, severely corrupted positions are excluded automatically while preserving at least one position.
- **What do the sweep readings mean?** For new dual-DAC recordings, **Latest sweep timing** shows both buffer levels and resampling commands before, during and after recording. Elapsed time includes any device warm-up. Sampling runs on a separate thread approximately every half second. Missing readings are marked unavailable. The strongest impulse peak can occur after an earlier strong arrival. The reported difference helps identify changes in the recording reference and must not be added to a DAC delay.
- **What do the clock readings mean?** Each CamillaDSP engine independently regulates its playback buffer. The Rust monitor reports rolling 60-second buffer gap percentiles/RMS, mean resampler commands, and long-term post-warmup (after 60 s) online statistics. History resets after missing data or a restart. These observational statistics never interfere with CamillaDSP's resampler and cannot determine physical oscillator frequencies or absolute acoustic delay.
- **Where are the logs?** Open **Open log folder** from the tray icon, or go to `%APPDATA%\roomfix\`:
  - `timing.log` — dual-output buffer levels in samples and resampler adjustments in ppm, every second for the first minute after both engines start and every 30 seconds thereafter. The live view under **Result → Applied settings → Dual-DAC timing** updates every few seconds. A positive buffer difference means the subwoofer has more audio queued. The Rust monitor samples once per second. RoomFix reports the 95th percentile of the absolute buffer difference separately from whether the current readings qualify for verification. A live check waits at most 45 seconds per speaker. It can start after five quiet readings or eight readings with bounded variation. The longer window requires a mean signed difference within ±0.35 ms, RMS difference at most 1.1 ms, no individual gap above 2.25 ms, and limits on drift, average buffer levels and rate changes. Both paths require the latest gap within ±0.75 ms and the latest rate difference within 250 ppm of zero and 150 ppm of its smoothed average. The Python fallback uses the five-reading buffer check. Use a microphone measurement to check the complete acoustic delay.
  - `engine.log` — supervisor lifecycle, device reconnects, and API errors.
  - `camilladsp*.log` / `tvapp.log` — CamillaDSP engine output.
  - `page.log` — web UI output when launched from the tray icon.

## Limits

- Stereo or multi-speaker setups with 1 to 3 ways per speaker, plus one subwoofer.
- Only the subwoofer can sit on a second output device (requires CamillaDSP).
- 48 kHz processing, minimum-phase (IIR) correction.

## Development

The Windows installer build requires Rust and Cargo for the native playback monitor. To use the monitor when running from source, run `cargo build --manifest-path native/Cargo.toml --release --locked`. Source installations use Python polling when the native library is unavailable.

```bash
pip install -e .[dev]
pytest
```

The test suite runs the full pipeline against a simulated room ([`roomfix/sim.py`](roomfix/sim.py)). To also run the integration tests that execute the real CamillaDSP binary, set `CAMILLADSP=/path/to/camilladsp` (or put `camilladsp` on `PATH`).

MIT license. CamillaDSP and Equalizer APO are separate projects under their own licenses.
