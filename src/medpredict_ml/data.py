"""Load M1 (scikit-learn Diabetes) and M2 (NHANES) as numeric tables."""
import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat
from sklearn.datasets import load_diabetes

CDC = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
M2_FEATURES = ["age", "sex", "bmi", "totalCholesterol", "glucose"]
SEX_ENCODING = {"male": 0, "female": 1}

# Development data and the test lock come from different survey cycles.
CYCLES = {
    "development": {
        "year": 2017, "weight": "WTSAFPRP",
        "files": {"demo": "P_DEMO", "bmx": "P_BMX", "tchol": "P_TCHOL", "glu": "P_GLU", "bpxo": "P_BPXO"},
    },
    "test": {
        "year": 2021, "weight": "WTSAF2YR",
        "files": {"demo": "DEMO_L", "bmx": "BMX_L", "tchol": "TCHOL_L", "glu": "GLU_L", "bpxo": "BPXO_L"},
    },
}
READINGS = ["BPXOSY1", "BPXOSY2", "BPXOSY3"]


@dataclass
class Dataset:
    x: np.ndarray
    y: np.ndarray
    w: np.ndarray
    features: list[str]
    flow: dict[str, int]  # how many rows remain after each inclusion step


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download(data_dir: Path) -> None:
    """Download the ten public files from CDC and record their checksums."""
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for cycle in CYCLES.values():
        for name in cycle["files"].values():
            url = f"{CDC}/{cycle['year']}/DataFiles/{name}.xpt"
            path = data_dir / f"{name}.xpt"
            if not path.exists():
                print("Downloading", url)
                with urllib.request.urlopen(url, timeout=120) as response:
                    content = response.read()
                if not content.startswith(b"HEADER RECORD"):
                    raise ValueError(f"{url} did not return an XPT file")
                path.write_bytes(content)
            manifest[path.name] = {"url": url, "sha256": sha256(path)}
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def read_xpt(path: Path, columns: list[str]) -> pd.DataFrame:
    # pandas.read_sas turns a stored 0 into 5.4e-79, so a zero fasting weight looks positive.
    # That bug invalidated model v1. pyreadstat returns an exact 0.
    frame, _ = pyreadstat.read_xport(str(path), encoding="WINDOWS-1252")
    return frame[["SEQN", *columns]]


def load_m2(data_dir: Path, part: str, config: dict) -> Dataset:
    cycle = CYCLES[part]
    weight = cycle["weight"]

    def table(key, columns):
        return read_xpt(Path(data_dir) / f"{cycle['files'][key]}.xpt", columns)

    frame = table("glu", [weight, "LBDGLUSI"])
    for key, columns in [("demo", ["RIDAGEYR", "RIAGENDR"]), ("bmx", ["BMXBMI"]),
                         ("tchol", ["LBDTCSI"]), ("bpxo", READINGS)]:
        frame = frame.merge(table(key, columns), on="SEQN", how="left", validate="one_to_one")

    flow = {"fasting subsample": len(frame)}
    frame = frame[frame[weight] > 0]
    flow["fasted 8 to <24 h (weight > 0)"] = len(frame)
    frame = frame[frame["RIDAGEYR"] >= config["minimumAge"]]
    flow[f"age >= {config['minimumAge']}"] = len(frame)
    frame = frame[frame[READINGS].notna().sum(axis=1) >= config["minimumReadings"]]
    flow[f"at least {config['minimumReadings']} SBP readings"] = len(frame)
    frame = frame.dropna(subset=["RIAGENDR", "BMXBMI", "LBDTCSI", "LBDGLUSI"])
    flow["all five inputs present"] = len(frame)

    x = np.column_stack([frame["RIDAGEYR"], frame["RIAGENDR"].map({1: 0, 2: 1}),
                         frame["BMXBMI"], frame["LBDTCSI"], frame["LBDGLUSI"]]).astype(float)
    y = frame[READINGS].mean(axis=1).to_numpy(float)
    w = frame[weight].to_numpy(float)
    return Dataset(x, y, w / w.mean(), M2_FEATURES, flow)


def load_m1(part: str, config: dict) -> Dataset:
    raw = load_diabetes(scaled=False)  # unscaled: the packaged scaled version used all rows
    order = np.random.default_rng(config["seed"]).permutation(len(raw.target))
    n_test = round(len(order) * config["testFraction"])
    rows = np.sort(order[:n_test] if part == "test" else order[n_test:])
    return Dataset(raw.data[rows], raw.target[rows], np.ones(len(rows)),
                   list(raw.feature_names), {"all rows": len(order), part: len(rows)})


def load(part: str, config: dict, data_dir: Path) -> Dataset:
    return load_m1(part, config) if config["module"] == "m1" else load_m2(data_dir, part, config)
