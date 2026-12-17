<img src="docs/logo.png" width="82" alt="" align="right">

# RoomFix

**Automatic speaker and room correction for Windows.** Play through your TV over HDMI and send the bass to a powered subwoofer on a USB DAC. RoomFix measures both paths at your seat, sets the crossover, and tracks each output’s clock while you listen.

[Download for Windows](https://github.com/Akeksi/roomfix/releases/latest) · [Quick start](#quick-start) · [Dual-DAC playback](#dual-dac-playback) · [User guide](docs/guide.md) · [Troubleshooting](docs/guide.md#troubleshooting)

![Windows audio passes through VB-CABLE to RoomFix. HDMI carries the speaker channels to the TV and a USB DAC feeds the subwoofer. A microphone checks both at the listening position.](docs/dual-dac.svg)

## Choose your setup

| Your hardware | What RoomFix does |
|---|---|
| Stereo speakers or powered monitors | Matches levels and arrival times, then fits parametric EQ to your target curve. |
| Speakers and a sub on one interface | Sends summed bass to a spare channel and high-passes the speakers. |
| Speakers and a sub on different devices | Measures the relative delay, checks for cancellation around the crossover and manages independent playback clocks. |
| Active two-way or three-way speakers | Splits each speaker into driver channels on a multichannel DAC. [Read the wiring and driver safety guide first.](docs/guide.md#active-crossovers-and-driver-safety) |

**Watching apps on the TV itself?** Their sound bypasses the PC. [TV App mode](docs/guide.md#tv-app-source) accepts stereo PCM through a PC optical input. With the TV’s own speakers, RoomFix adds only the subwoofer. The PC cannot delay those speakers, so this mode has separate timing controls.

## Quick start

1. **Install RoomFix.** Download the [latest installer or portable ZIP](https://github.com/Akeksi/roomfix/releases/latest) for Windows 10 or 11. For Native Rust or CamillaDSP, install [VB-CABLE](https://vb-audio.com/Cable/). Set **CABLE Input** as the default Windows playback device. Set both cable endpoints and your physical outputs to **48 kHz**.
2. **Route your sound.** In **Setup → Playback engine**, choose **RoomFix Native Rust** for the dual-output setup above. Choose the HDMI TV as the main **DAC**. Enable **Use a subwoofer** and select the USB DAC under **Connected to**. Set the sub’s physical crossover to **LFE** or its highest setting.
3. **Measure at your seat.** Select your measurement microphone and load its calibration file if available. Place it at ear height, oriented for that file. Pause other audio and choose **Measure and correct**. Clear **Apply when finished** if you want to review the result first.
4. **Listen and compare.** In **Result**, adjust the target curve and preview the prediction. Choose **Apply correction** to hear the changes. Keep hardware volume fixed and use RoomFix for everyday volume control so the speaker-to-sub balance stays the same.

No hardware handy? Run `roomfix --demo` to try the workflow in a simulated room.

## Dual-DAC playback

Two devices set to 48 kHz can still play out of sync. A TV can take longer to process audio than a USB DAC, and the two devices can consume samples at slightly different rates.

![Calibration delays the earlier sound to align arrivals. During playback, each device consumes samples at its own rate and RoomFix adjusts the stream feeding it.](docs/timing.svg)

**At calibration**, a reference chirp ties the sweeps to the same acoustic event. RoomFix looks for direct sound even when a nearby reflection is stronger. It checks for inconsistent arrival choices across captures and uses the measured responses to choose delay, polarity and level.

**During playback**, Native Rust captures PC audio once. It reads each output’s hardware clock through WASAPI, estimates its rate relative to the input, and resamples each output independently. A difference of just 20 parts per million at 48 kHz amounts to nearly one sample per second.

- **On restart**, RoomFix can reuse a stable clock estimate for the same device and format. Suspected clock jumps interrupt learning.
- **During a live check**, compatible Native Rust sessions inject sweeps into the running engine so the outputs can keep their clock tracking active.
- **After a TV power cycle or sound-mode change**, check **Result → Applied settings → Dual-DAC timing**, then run **Measure result again**. Stable queues tell you about the digital streams. The microphone also catches changes in TV processing and sound travel time.

[Clock learning and reconnects](docs/guide.md#native-rust-clock-learning) · [How RoomFix detects clock discontinuities](docs/clock-discontinuities.md)

## Where the bass goes

Near the crossover, both the speakers and subwoofer play the same frequencies. Their sound can add together or cancel at your seat. The example below shows an ideal 80 Hz crossover.

![Ideal 24 dB per octave Linkwitz–Riley crossover. At 80 Hz both paths are about 6 dB down and sum to full level when aligned in phase.](docs/crossover.svg)

RoomFix checks the sub against **each speaker** across a range of possible timing changes. A separate DAC defaults to 1 ms of timing uncertainty. Choose a fixed frequency or enable **Auto-select timing-robust crossover** to compare candidates from 60 to 160 Hz. The predicted range shows how sensitive the blend is to timing.

## Read the result

- **Target** is the sound you asked for. Set tilt and bass boost, draw a custom curve, or use **Natural Treble** to retain the speakers’ broad tonal character while limiting peaks. Custom treble points take priority.
- **Predicted** is what RoomFix expects from the measured drivers and proposed filters. It limits boosts in deep dips and near the speakers’ usable limits.
- **Verified** is a fresh microphone recording of the combined result. Keep the mic at the first position and choose **Measure result again** after a change.

![Archived bass check. Left and right errors were 0.35 and 0.47 dB against prediction, and 2.18 and 1.87 dB against the target.](docs/verification.svg)

In [this recorded example](docs/verification-diagnostics.md#december-15-replay), playback closely followed the prediction, yet the bass still missed the target. Check the target and correction limits first in that situation. If playback differs from prediction, inspect the raw level, estimated sub delay and sweep warnings before adjusting the crossover.

[View the result screen](docs/screenshot.png) · [Read verification diagnostics](docs/verification-diagnostics.md) · [Save and compare corrections](docs/guide.md#saved-corrections-and-changes-by-hand)

## Playback options

| Engine | Best fit | PC routing |
|---|---|---|
| **Native Rust** | Built-in playback with one shared input and independent clock tracking per output | VB-CABLE |
| **CamillaDSP** | Alternative with a separate process per output, downloaded automatically | VB-CABLE |
| **Equalizer APO** | Passive speakers on one output without subwoofer routing or active crossovers | Install and enable APO on the device |

Native Rust and CamillaDSP support one to three ways per speaker and one subwoofer. Only the subwoofer can use the second device. Repeat acoustic calibration when switching engines.

[Tray, volume keys and phone remote](docs/guide.md#tray-and-phone-controls) · [HTTP API and CLI](docs/guide.md#http-api-and-cli) · [Signal processing](docs/guide.md#how-it-works)

## Development

```bash
pip install -e ".[dev]"
roomfix --demo
pytest
```

Build the native Windows library with `cargo build --manifest-path native/Cargo.toml --release --locked`. Run its tests with `cargo test --manifest-path native/Cargo.toml --locked`. The [Python simulator](roomfix/sim.py) exercises the pipeline without physical speakers. Set `CAMILLADSP` to the executable path to include CamillaDSP integration tests.

[MIT license](LICENSE). CamillaDSP and Equalizer APO are separate projects under their own licenses.
