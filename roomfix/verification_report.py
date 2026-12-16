"""Derived from archived IRs and optional telemetry. No correction settings are changed."""
import numpy as np

from . import acoustic_fit, sweep_events


BANDS = [(35, 60), (40, 200), (200, 1500), (1500, 16000)]


def accuracy(grid, raw, prediction, target, fs):
    """Use one common mask on the existing calibrated, power-smoothed log grid."""
    valid = np.isfinite(raw + prediction + target) & (grid < fs/2)
    mid = valid & (grid >= 200) & (grid <= 5000)
    if mid.any():
        for curve in (raw, prediction):
            valid &= curve > max(-150, np.median(curve[mid]) - 45)
    mid &= valid
    trim = float(np.mean((prediction-raw)[mid])) if mid.sum() >= 12 else None

    def stats(x):
        return {"rms": float(np.sqrt(np.mean(x*x))), "mean": float(np.mean(x))}

    bands = {}
    for lo, hi in BANDS:
        region = (grid >= lo) & (grid <= hi)
        keep = valid & region
        record = {"bins": int(keep.sum()), "total": int(region.sum())}
        bands[f"{lo}-{hi}"] = record
        if keep.sum() < max(4, .6 * region.sum()):
            continue
        for name, reference in (("prediction", prediction), ("target", target)):
            error = (raw - reference)[keep]
            record[name] = {"raw": stats(error)}
            if trim is not None:
                record[name]["normalized"] = stats(error + trim)
        record["design_target"] = stats((prediction-target)[keep])
    return {"bands": bands, "normalization_db": trim}


def channel(result, cfg, meas, si, f, mic, h, raw, sweep):
    c = result["curves"][si]
    fs, sub = result["fs"], result["sub"]
    row = accuracy(result["freq"], raw, c["predicted"], result["target"], fs)
    delays = [way["delay"] for way in result["speakers"][si]["ways"]]
    if sub:
        delays.append(sub["delay"])
    engine = sweep_events.analyze(sweep, fs, delays)
    quality = sweep.get("quality") or {}
    snr = sweep.get("ir_snr_db")
    bad = (quality.get("ok") is False or (snr is not None and snr < 25)
           or row["normalization_db"] is None or any(
               rows and rows[0]["severe"] for key, rows in result["quality"]["drivers"].items()
               if key == "sub" or key.startswith(f"s{si}w")))
    row.update(name=c["name"], engine=engine,
               validity="invalid" if bad else "passed" if quality.get("ok") else "unverified")
    if sub:
        main, bass = acoustic_fit.paths(result, cfg, meas, si, f, mic)
        noise = None
        irs = meas["irs"]
        if len(irs.get("noise_sub", [])):
            n = 2 * (len(f)-1)
            noise = abs(bass) * abs(np.fft.rfft(irs["noise_sub"][0], n)) / np.maximum(
                abs(np.fft.rfft(irs["sub"][0], n)), 1e-20)
        fit = acoustic_fit.fit(f, main, bass, h, fs, sub["crossover"], noise)
        if bad:
            fit["reasons"].append("Invalid measurement or verification")
        if engine["bass_at_risk"]:
            fit["reasons"].append("Engine event may overlap bass")
        if engine["reference_at_risk"]:
            fit["reasons"].append("Engine event may affect the main alignment reference")
        if fit["reasons"]:
            fit["confidence"] = "low"
        row["fit"] = fit
    return row


def summarize(rows):
    fits = [r["fit"] for r in rows if "fit" in r]
    result = {"channels": rows, "warnings": [], "consistent": None}
    if not fits:
        return result
    warnings = result["warnings"]
    if len(fits) > 1 and all(f["confidence"] != "low" for f in fits):
        result["spread_ms"] = float(np.ptp([f["delay_ms"] for f in fits]))
        result["spread_db"] = float(np.ptp([f["relative_db"] for f in fits]))
        result["consistent"] = result["spread_ms"] <= .5 and result["spread_db"] <= .8
        if not result["consistent"]:
            warnings.append("Channels disagree. Repeat with the microphone fixed at position 1.")
    for row in rows:
        fit = row["fit"]
        fit["timing"] = "inconclusive"
        if fit["confidence"] == "low" or result["consistent"] is False:
            continue
        d, g = abs(fit["delay_ms"]), abs(fit["relative_db"])
        fit["timing"] = "nominal" if d < .5 else "informational"
        if (fit["confidence"] != "high" or row["validity"] != "passed"
                or any(f["confidence"] == "low" for f in fits)):
            continue
        # Require clearance beyond the estimated error, including near threshold ties.
        if d - fit["uncertainty_ms"] > 1:
            fit["timing"] = "significant" if d - fit["uncertainty_ms"] > 2 else "warning"
            warnings.append(f'{row["name"]} sub timing mismatch. Check TV sound mode and repeat.')
        if g - fit["uncertainty_db"] > 1.5:
            warnings.append(f'{row["name"]} sub level mismatch. Check sub volume and repeat.')
    return result
