import json

import numpy as np
from conftest import ROOT

from medpredict_ml import data


def config(name):
    return json.loads((ROOT / "configs" / f"{name}.json").read_text())


def test_zero_fasting_weight_stays_zero(nhanes):
    # Regression test for the error that invalidated model v1.
    frame = data.read_xpt(nhanes / "P_GLU.xpt", ["WTSAFPRP"])
    assert (frame["WTSAFPRP"] == 0).sum() == 20


def test_cohort_rules(nhanes):
    dataset = data.load_m2(nhanes, "development", config("m2"))
    counts = list(dataset.flow.values())
    assert counts[0] - counts[1] == 20
    assert counts == sorted(counts, reverse=True)
    assert dataset.x[:, 0].min() >= 18
    assert np.isfinite(dataset.x).all() and np.isfinite(dataset.y).all()
    assert set(np.unique(dataset.x[:, 1])) == {0, 1}
    assert np.isclose(dataset.w.mean(), 1)


def test_development_and_test_use_different_files():
    development, test = (set(data.CYCLES[part]["files"].values()) for part in ("development", "test"))
    assert not development & test


def test_m1_parts_do_not_overlap():
    development, test = data.load_m1("development", config("m1")), data.load_m1("test", config("m1"))
    assert len(development.y) + len(test.y) == 442
    rows = {tuple(row) for row in development.x}
    assert not any(tuple(row) in rows for row in test.x)


def test_windows_apostrophe_in_a_label(nhanes, tmp_path):
    # CDC labels can contain byte 0x92, which is not valid UTF-8.
    content = (nhanes / "BMX_L.xpt").read_bytes()
    position = content.index(b"BMXBMI") + 8  # the 40-byte label follows the 8-byte name
    path = tmp_path / "BMX_L.xpt"
    path.write_bytes(content[:position] + b"Person\x92s BMI".ljust(40) + content[position + 40:])
    changed = data.read_xpt(path, ["BMXBMI"])
    assert changed.equals(data.read_xpt(nhanes / "BMX_L.xpt", ["BMXBMI"]))
