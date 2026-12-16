"""Passive verification against the first microphone position. Positive means sub later."""
import numpy as np
from scipy.optimize import least_squares

from . import dsp
from .measure import protect_response


def paths(result, cfg, meas, si, f, mic):
    """Render the final rounded chain once, including all manual changes and IIR phase."""
    from .design import render, render_sub

    fs = result["fs"]
    n = 2 * (len(f) - 1)
    impulse = np.zeros(n)
    impulse[0] = 1
    drive = render(result["speakers"][si], impulse, fs)
    main = np.zeros_like(f, complex)
    for wi, signal in enumerate(drive.T):
        protection = protect_response(cfg, wi, f)
        raw = np.fft.rfft(meas["irs"][f"s{si}w{wi}"][0], n) / mic
        main += raw * protection.conj() / (abs(protection)**2 + 1e-4) * np.fft.rfft(signal)
    # The measured offset includes the inter-device path latency. Do not add a queue target.
    offset = (meas.get("offsets", {}).get("sub") or [0])[0]
    gain = (meas.get("gains", {}).get("sub") or [0])[0]
    bass = np.fft.rfft(meas["irs"]["sub"][0], n) / mic
    bass *= np.exp(-2j * np.pi * f * offset / fs) * 10**(gain / 20)
    return main, bass * np.fft.rfft(render_sub(result, si, impulse, fs))


def _lag(y, x, mask, fs, limit_ms):
    """Band-limited circular correlation, parabolic peak interpolation."""
    cc = np.fft.irfft(np.where(mask, y * x.conj(), 0))
    k = min(len(cc) // 2 - 1, round(limit_ms * fs / 1000))
    window = np.r_[cc[-k:], cc[:k+1]]
    i = int(window.argmax())
    frac = dsp._parabola(window, i) if 0 < i < 2*k else 0
    scale = np.linalg.norm(y[mask]) * np.linalg.norm(x[mask])
    return float((i + frac - k) * 1000 / fs), float(window[i] * len(cc) / (2 * max(scale, 1e-30)))


def fit(f, main, bass, measured, fs, fc, noise=None):
    """Estimate common alignment then refine it jointly with sub delay and relative gain."""
    out = {"confidence": "low", "reasons": []}

    def reject(reason):
        out["reasons"].append(reason)
        return out

    mid = (f >= 500) & (f <= 2500)
    ref = np.median(abs(main[mid]))
    if ref < 1e-12:
        return reject("Missing main reference")
    mid &= (abs(main) > ref * .2) & (abs(bass) < .05 * abs(main))
    if mid.sum() < 60 or np.median(abs(measured[mid])) < 1e-12:
        return reject("Weak main response")
    common, coherence = _lag(measured, main, mid, fs, 400)
    out.update(common_ms=common, main_corr=coherence)
    if coherence < .75:
        return reject("Unstable main alignment")
    level = float(np.median(abs(measured[mid] / main[mid])))
    out["main_db"] = float(dsp.db(level))
    low = (f >= 32) & (f <= min(230, max(85, 1.55 * fc)))
    power = np.hypot(abs(main), abs(bass))
    low &= (abs(bass) > .12 * ref) & (abs(bass) > .18 * power)
    low &= (abs(main + bass) > .12 * power) & (abs(measured) > .08 * level * power)
    if noise is not None:
        low &= abs(bass) > 3.16 * abs(noise)
    deep = low & (f <= 55) & (abs(bass) > 2 * abs(main))
    if deep.sum() < 8 or low.sum() < 25 or np.ptp(f[low]) < 30:
        return reject("Too little usable sub bandwidth")
    # Independent full-sum check. A little main leakage biases this toward zero.
    lag, corr = _lag(measured * np.exp(2j*np.pi*f*common/1000), main+bass, deep, fs, 9)
    out.update(correlation_ms=lag, bass_corr=corr, bass_bins=int(low.sum()))

    # Balance the two bands and cap the leverage of room peaks and nulls.
    idx = np.r_[np.flatnonzero(low), np.flatnonzero(mid)[::12]]
    w = 2j * np.pi * f[idx] / 1000
    scale = np.maximum(power[idx], .35 * ref)
    a, b = main[idx] / scale, bass[idx] / scale
    y = measured[idx] / (scale * level) * np.exp(w * common)
    lo = low[idx]
    # Profile signed gain on a broad delay grid to find wraps and reversed polarity.
    grid = np.linspace(-12, 12, 241)
    templates = b[lo] * np.exp(-grid[:, None] * w[lo])
    projection = np.sum(templates.conj() * (y[lo] - a[lo]), axis=1).real
    i = int(np.argmax(abs(projection)))
    if projection[i] < 0:
        return reject("Opposite polarity fits better")
    if np.max(abs(projection[abs(grid-grid[i]) > 4])) > .96 * projection[i]:
        return reject("Multiple plausible phase wraps")
    gain = projection[i] / np.sum(abs(b[lo])**2)
    if not .2 < gain < 5 or abs(grid[i]) >= 11.9:
        return reject("Gain or delay outside the fit range")

    def residual(p):
        dt, trim, delay, db = p
        return (np.exp(-w*dt) * 10**(trim/20) * (a + b*10**(db/20)*np.exp(-w*delay)) - y)

    def solve(start, mask):
        return least_squares(lambda p: residual(p)[mask].view(float), start,
                             bounds=([-.3, -6, -12, -16], [.3, 6, 12, 16]),
                             loss="soft_l1", f_scale=.08, max_nfev=40)

    fit_all = solve([0., 0., grid[i], dsp.db(gain)], slice(None))
    dt, trim, delay, db = map(float, fit_all.x)
    err = abs(residual(fit_all.x))
    # Refit disjoint halves of the bass band. Adjacent FFT bins are correlated,
    # so avoid treating their count as independent observations.
    halves = f[idx] <= np.median(f[low])
    splits = [solve(fit_all.x, ~lo | part) for part in (halves, ~halves)]
    spread = abs(splits[0].x - splits[1].x)
    du = max(.08, float(spread[2]) / 2, float(np.median(err[lo])) * 1.5)
    gu = max(.12, float(spread[3]) / 2, float(np.median(err[lo])) * 4)
    out.update(common_ms=common+dt, main_db=out["main_db"]+trim, delay_ms=delay,
               relative_db=db, uncertainty_ms=du, uncertainty_db=gu,
               bass_residual=float(np.median(err[lo])), main_residual=float(np.median(err[~lo])))
    if not all(r.success for r in [fit_all, *splits]) or abs(delay) > 11.8 or abs(db) > 14:
        return reject("Fit limit reached")
    if out["bass_residual"] > .22 or out["main_residual"] > .3 or coherence < .87:
        return reject("Response varies too much for a constant delay and gain")
    if corr < .85 or abs(delay-lag) > max(.55, .25*abs(delay)):
        return reject("Bass correlation disagrees")
    if du > .35 or gu > .8:
        return reject("Bass bands disagree")
    out["confidence"] = "high" if du <= .2 and gu <= .5 and coherence >= .93 else "medium"
    return out
