"""Invented NHANES-shaped files. They test the code and say nothing about real blood pressure."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat
import pytest

from medpredict_ml import data, experiment, export

ROOT = Path(__file__).parents[1]


def write_cycle(folder, part, n, seed):
    rng = np.random.default_rng(seed)
    cycle = data.CYCLES[part]
    seqn = np.arange(n) + 1000.0 + (0 if part == "development" else 100000)
    age = rng.integers(12, 81, n).astype(float)
    sex = rng.integers(1, 3, n).astype(float)
    bmi = rng.normal(28, 5, n).clip(15, 60).round(1)
    glucose = rng.normal(5.8, 1, n).clip(3, 20).round(2)
    weight = rng.uniform(5000, 90000, n)
    weight[:20] = 0  # did not fast
    pressure = 95 + 0.45 * age + 0.4 * (bmi - 28) + rng.normal(0, 11, n)
    readings = {name: (pressure + rng.normal(0, 3, n)).round() for name in data.READINGS}
    readings["BPXOSY2"][20:30] = np.nan
    readings["BPXOSY3"][20:30] = np.nan  # one reading only
    cholesterol = rng.normal(4.9, 1, n).clip(2, 10).round(2)
    cholesterol[30:35] = np.nan
    tables = {"demo": {"RIDAGEYR": age, "RIAGENDR": sex}, "bmx": {"BMXBMI": bmi},
              "tchol": {"LBDTCSI": cholesterol}, "glu": {cycle["weight"]: weight, "LBDGLUSI": glucose},
              "bpxo": readings}
    for key, columns in tables.items():
        name = cycle["files"][key]
        pyreadstat.write_xport(pd.DataFrame({"SEQN": seqn, **columns}), str(folder / f"{name}.xpt"),
                                table_name=name, file_format_version=5)  # CDC publishes version 5


@pytest.fixture(scope="session")
def nhanes(tmp_path_factory):
    folder = tmp_path_factory.mktemp("nhanes")
    write_cycle(folder, "development", 500, 1)
    write_cycle(folder, "test", 300, 2)
    return folder


@pytest.fixture(scope="session")
def m2_config(tmp_path_factory):
    """The real protocol with a smaller search, so the tests stay fast."""
    config = json.loads((ROOT / "configs" / "m2.json").read_text())
    config["grids"] = {name: grid[:2] for name, grid in config["grids"].items()}
    config["bootstrapReplicates"] = 200
    path = tmp_path_factory.mktemp("config") / "m2.json"
    path.write_text(json.dumps(config))
    return path


@pytest.fixture(scope="session")
def trained(nhanes, m2_config, tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    experiment.train(m2_config, nhanes, out)
    return out


@pytest.fixture(scope="session")
def bundle(m2_config, trained):
    return export.export_m2(m2_config, trained)
