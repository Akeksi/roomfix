"""Read-only archive replay. Run with PYTHONPATH set to the repo and pass the archive root."""
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

from roomfix import acoustic_fit, corrections, design, dsp, server, verification, verification_report


EXPECTED = {
    "12-15 20:50:06": ("56b02b5ddb22a590", [[.534, .461, .60], [.442, .331, .91]]),
    "12-15 21:05:28": ("cece329dfeb51774", [[.326, .527, -.38], [.370, .470, -.35]]),
    "12-15 21:06:04": ("cece329dfeb51774", [[.349, .518, -.39], [.466, .492, -.40]]),
}


def perturb(result, cfg, meas, cal, si, ir, baseline):
    """Keep the archived modeling error while replacing the fitted sub residual."""
    fs = result["fs"]
    f = np.fft.rfftfreq(design.NFFT, 1/fs)
    mic = dsp.calibration_gain(cal, f)
    a, b = acoustic_fit.paths(result, cfg, meas, si, f, mic)
    w = 2j*np.pi*f/1000
    aligned = np.fft.rfft(ir, design.NFFT) / mic * np.exp(w * baseline["common_ms"])
    aligned /= 10**(baseline["main_db"]/20)
    residual = aligned - a - b*10**(baseline["relative_db"]/20)*np.exp(-w*baseline["delay_ms"])
    for sign in (-1, 1):
        for d, g in ([(v, 0) for v in (.25, .5, 1, 2, 5)] +
                     [(0, v) for v in (.5, 1, 2, 3)] + [(2, -3), (5, 2)]):
            y = a + b*10**(sign*g/20)*np.exp(-w*sign*d) + residual
            fit = acoustic_fit.fit(f, a, b, y, fs, result["sub"]["crossover"])
            warnings = verification_report.summarize([dict(name="test", validity="passed", fit=fit)])["warnings"]
            assert any("timing" in w for w in warnings) == (d > 1)
            assert any("level" in w for w in warnings) == (abs(g) > 1.5)
            yield (fit.get("delay_ms", np.nan)-sign*d, fit.get("relative_db", np.nan)-sign*g,
                   fit.get("uncertainty_ms", np.nan), fit.get("uncertainty_db", np.nan),
                   int(fit["confidence"] != "high"), len(warnings), int(d > 1)+int(abs(g) > 1.5))


def cases(root):
    # Never construct App (startup imports legacy checks and manages corrections).
    mic = root / "mic_cal.txt"
    cal = dsp.load_calibration(mic.read_text(encoding="utf-8", errors="replace"))
    seen = set()
    for path in sorted((root / "corrections").glob("*/meta.json"), reverse=True):
        meta = json.loads(path.read_text(encoding="utf-8"))
        mid = meta.get("measurement")
        source = root / "corrections" / "measurements" / f"{mid}.npz"
        if not source.exists() or not meta.get("settings"):
            continue
        app = object.__new__(server.App)
        app.cfg = json.loads((root / "settings.json").read_text(encoding="utf-8"))
        corrections.restore_settings(app.cfg, meta["settings"])
        if app.layout() != meta["layout"]:
            continue
        app.meas_id = mid
        with np.load(source, allow_pickle=False) as data:
            meas = json.loads(str(data["meta"]))
            meas["irs"] = {k: list(data[k]) for k in data.files if k != "meta"}
        result = design.design(app.cfg, meas, cal)
        with patch.object(server.config, "data_dir", return_value=root):
            key = app._verification_key(result)
        if key in seen:
            continue
        seen.add(key)
        for check in sorted((root / "verifications" / key).glob("*.npz")):
            saved, stamp, irs, sweeps = verification.load(check, len(result["curves"]))
            assert saved == key
            when = datetime.fromtimestamp(stamp, timezone(timedelta(hours=2))).strftime("%m-%d %H:%M:%S")
            yield when, mid, result, app.cfg, meas, cal, irs, sweeps


def replay(root):
    count = 0
    trials = []
    matched = set()
    for when, mid, result, cfg, meas, cal, irs, sweeps in cases(root):
        signature = design.signature(result)
        design.attach_verification(result, cfg, meas, cal, irs, sweeps)
        assert signature == design.signature(result)
        report = result["verification_report"]
        json.dumps(report, allow_nan=False)
        print(when, mid, result["sub"]["crossover"], len(report["warnings"]))
        for si, row in enumerate(report["channels"]):
            fit = row["fit"]
            values = [row["bands"][b]["prediction"]["normalized"]["rms"]
                      for b in ("40-200", "1500-16000")]
            values.extend(fit.get(k) for k in ("delay_ms", "correlation_ms", "uncertainty_ms",
                                                "relative_db", "uncertainty_db", "main_db"))
            print(" ".join(f"{v:+.3f}" if v is not None else "?" for v in values),
                  row["validity"], fit["confidence"], fit["timing"], fit["reasons"], row["engine"]["events"])
            if when in EXPECTED:
                matched.add(when)
                expected_mid, expected_values = EXPECTED[when]
                assert mid == expected_mid and fit["confidence"] == "high"
                np.testing.assert_allclose(values[:2], expected_values[si][:2], atol=.002)
                assert abs(values[2]-expected_values[si][2]) < .05
                assert not report["warnings"]
                if when.endswith("21:06:04") and si == 1:
                    assert row["engine"]["events"][0]["phase"] == "after"
                trials.extend(perturb(result, cfg, meas, cal, si, irs[si], fit))
        count += 1
    print(count, "exact matches")
    assert matched == set(EXPECTED)
    samples = np.asarray(trials)
    err = samples[:, :2]
    assert np.all(abs(err) <= samples[:, 2:4])
    assert np.all(np.max(abs(err), axis=0) < [.08, .2])
    print(len(samples), "trials, bias", np.nanmean(err, axis=0), "max", np.nanmax(abs(err), axis=0),
          "median uncertainty", np.nanmedian(samples[:, 2:4], axis=0),
          "outside uncertainty", (abs(err) > samples[:, 2:4]).sum(axis=0),
          "below high confidence", samples[:, 4].sum(),
          "extra warnings", np.maximum(samples[:, 5]-samples[:, 6], 0).sum(),
          "withheld", np.maximum(samples[:, 6]-samples[:, 5], 0).sum())


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
