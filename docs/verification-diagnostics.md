# Verification diagnostics review

## Reading a check

Bass and treble show RMS error against the predicted curve after matching the mean at 200–5000 Hz. The detail table retains both the original and level-matched errors, including the signed mean (measured minus reference). Check the main level and raw columns first. A common gain change can disappear completely from the normalized curves. With a simulated −3 dB change, raw RMS is 3 dB, signed mean is −3 dB and normalized RMS is zero.

The four bands share the design's 24 points per octave, microphone calibration and power smoothing (1/12 octave rising to 1/3). The target is the requested design curve on this grid. Missing, out-of-band and very deep floor bins are excluded for both comparisons. Fewer than 60% usable bins or fewer than four bins leaves a band blank. These are response errors, including frequencies outside the selected EQ range. A large target error alongside a small prediction error points to the design, room limitations or correction limits. Check the prediction-minus-target column before changing hardware.

## December 15 replay

All values are left / right. The original normalized RMS results below are unchanged to 0.001 dB. The previous application did not provide the other columns.

| Check | 40–200 Hz RMS, dB | 1.5–16 kHz RMS, dB | Complex delay, ms | Bass correlation, ms | Relative sub, dB | Main, dB |
| --- | --- | --- | --- | --- | --- | --- |
| 20:50:06 · 56b02b5ddb22a590 | .534 / .442 | .461 / .331 | +.599 / +.910 | +.607 / +.913 | −.130 / −.305 | +.218 / +.267 |
| 21:05:28 · cece329dfeb51774 | .326 / .370 | .527 / .470 | −.359 / −.379 | −.376 / −.351 | −.141 / −.244 | +.202 / +.205 |
| 21:06:04 · cece329dfeb51774 | .349 / .466 | .518 / .492 | −.401 / −.402 | −.394 / −.404 | −.198 / −.383 | +.168 / +.198 |

The two 80 Hz checks differ by .042 / .023 ms and .057 / .139 dB in the sub estimates. Estimated timing uncertainty is .080 / .080 and .080 / .090 ms. Estimated level uncertainty is .171 / .305 and .214 / .240 dB. The 70 Hz check is informational and uses another measurement. Comparing these two designs cannot establish a clock change.

At 21:06:04 the normalized bass target RMS was 2.180 / 1.868 dB with mean −1.042 / −1.187 dB. Raw bass prediction RMS was .349 / .449 dB with mean −.009 / −.153 dB. The prediction is considerably closer to playback than the requested target is.

The replay matched 30 of 45 archived recordings by full key. The others have no reconstructed matching key and were left out. Six matched December 14 checks triggered timing warnings, including +1.408 / +1.444 ms at 16:10:47 and +4.400 / +4.465 ms at 16:26:23. Several earlier checks failed main alignment. Their delay is unknown. Historical recordings have no ground truth for clock slips or false alarm rates.

## Acoustic estimate

- `acoustic_fit.py` combines position 1 driver responses with the final rounded impulse renders, including manual adjustments, IIR phase, polarity and applied delays. It reverses measurement protection using the design's regularization and restores the measured sub offset and gain. Inter-device latency already represented in that offset is counted once. The existing magnitude prediction can be a multi-position average.
- A 500–2500 Hz correlation initializes common alignment. The signed projection over ±12 ms checks for alternate wraps and polarity. A robust complex least-squares fit refines common alignment, main gain, additional sub delay and relative sub gain. A separate 32–55 Hz full-sum correlation gives a cross-check. It can be biased toward zero by main leakage. Positive delay means the sub arrives later than predicted.
- Main gain is an acoustic estimate from the aligned complex response. It can differ from the scalar 200–5000 Hz chart trim. Common alignment includes IR window placement. Absolute TV latency and hardware clock rate cannot be recovered from these anchored IRs.
- Insufficient energy or bandwidth, calibration noise, nulls, ambiguous wraps, poor alignment, polarity reversal, inconsistent bands and disagreement with correlation can withhold the result. Uncertainty uses half the spread from refitting separate bass halves, a residual term and floors of .08 ms and .12 dB. These are practical sensitivity estimates, without statistical coverage guarantees.
- Timing below .5 ms is nominal. From .5 ms the report is informational until the magnitude minus uncertainty exceeds 1 ms (warning) or 2 ms (significant). Relative level uses the same clearance above 1.5 dB. Warnings require a passed sweep and high confidence. More than .5 ms or .8 dB between channels calls for a repeat. Missing quality in old archives suppresses fault warnings. No fitted value is written to the correction or controller.

## Playback evidence

`sweep_events.py` checks clock counters alongside the sweep's queue samples and PLL readings. The direct injection call and trace requests use Windows performance-counter seconds on the native QPC timebase. The render window uses the logarithmic sweep law, injection interval, queue estimates, applied delays and a 60 ms allowance for packet and endpoint timing. The microphone reference is separately stored in capture frames. Neither the injection acknowledgement nor the capture-ready callback timestamps the physical sound.

Native events use the transition time with a ±150 ms allowance. Counter-only changes use the polling interval. The report distinguishes overlap with bass (32–200 Hz) from overlap with the main reference (500–2500 Hz). Events after bass can compromise that reference without invalidating the bass response itself. Missed polls, startup guards and detector settling can hide events.

Older archives use approximate elapsed times with 250 ms startup allowance for direct injection or 350 ms otherwise. A single-step regression on the 3.5 s queue EMA can suggest an event. The 21:06:04 right trace fits +48.4 frames near 3.82 s (±.5 s screening window), after the estimated .73–1.94 s bass window. This supports retaining the bass comparison. A queue step alone does not establish a USB slip.

## Offline validation

The analytic tests cover both signs of .25, .5, 1, 2 and 5 ms, .5, 1, 2 and 3 dB, simultaneous errors, ±31.371 ms common latency, common gain and 60/80/120 Hz crossovers. Across 72 cases the largest absolute errors were .0020 ms and .0046 dB, with no false or withheld warnings. A simulated null and 40 ppm sweep drift stayed below .2 ms. Reversed polarity, very weak bass, heavy noise and 350 ppm drift yielded low confidence. A separate exported-pipeline test exercises manual delay, gain, inversion, calibration, archive reload and event gating.

Replacing the fitted offsets while retaining the six requested channel recordings' modeling residuals gave 132 additional trials. Mean bias was +.0046 ms and +.0145 dB, maximum absolute errors .0526 ms and .1482 dB, and median uncertainty .080 ms and .206 dB. All were inside the sensitivity estimates with zero false or missed warnings. Reusing the fit to separate residuals makes this a conditional test. These results cannot predict performance after a microphone move or a different TV processing mode.

From the repository root, the replay reads only the archive root passed as an argument. It bypasses application startup and archive migration. The existing verification key and archive format remain unchanged. Reports are recomputed from IRs and optional sweep metadata when displayed.

```powershell
$env:ROOMFIX_HOME = "$PWD\build\verification-home"
$env:PYTHONPATH = "$PWD"
$env:OPENBLAS_NUM_THREADS = "1"
python -m pytest -q tests/test_verification_report.py --basetemp=build\verification-pytest
python tests/replay_verification.py "$env:APPDATA\roomfix"
```
