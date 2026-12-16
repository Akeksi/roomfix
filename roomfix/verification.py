"""Local verification recordings, grouped by measurement and effective settings."""
import json
import re
import tempfile
import traceback
from pathlib import Path

import numpy as np

from . import config

# Bumped when crossover/design rendering changes so older checks never overlay a new design.
FORMAT = "0.4.8"


def folder(key):
    if not re.fullmatch(r"[a-f0-9]{64}", key):
        raise ValueError("Invalid verification key")
    return config.data_dir() / "verifications" / key


def save(key, timestamp, irs, sweeps):
    root = folder(key)
    root.mkdir(exist_ok=True, parents=True)
    target = root / f"{round(timestamp * 1_000_000)}.npz"
    if target.exists():
        return
    with tempfile.NamedTemporaryFile(dir=root, suffix=".tmp", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, key=key, timestamp=timestamp, irs=irs,
                                sweeps=json.dumps(sweeps, allow_nan=False))
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def load(path, speakers):
    with np.load(path, allow_pickle=False) as data:
        irs = data["irs"]
        timestamp = float(data["timestamp"])
        if (irs.ndim != 2 or irs.shape[0] != speakers or not irs.shape[1]
                or not np.isfinite(irs).all() or not np.isfinite(timestamp)):
            raise ValueError("Invalid verification recording")
        return str(data["key"]), timestamp, irs, json.loads(str(data["sweeps"])) if "sweeps" in data else []


def import_legacy():
    """Keep 0.2.8's single cache and any dated copies intact. Deduplicate by timestamp."""
    for path in config.data_dir().glob("verification*.npz"):
        if path.name != "verification.npz" and not path.name.startswith("verification-"):
            continue
        try:
            with np.load(path, allow_pickle=False) as data:
                key, stamp = str(data["key"]), float(data["timestamp"])
                if not (folder(key) / f"{round(stamp * 1_000_000)}.npz").exists():
                    save(key, stamp, data["irs"], [])
        except Exception:
            traceback.print_exc()


def recordings(key):
    return sorted((p for p in folder(key).glob("*.npz") if p.stem.isdigit()),
                  key=lambda p: int(p.stem), reverse=True)
