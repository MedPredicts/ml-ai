import json
import shutil

import pytest

from medpredict_ml import experiment


def test_test_set_opens_once_and_reproduces(m2_config, nhanes, trained, tmp_path):
    shutil.copytree(trained / "artifacts", tmp_path / "artifacts")
    report = experiment.evaluate(m2_config, nhanes, tmp_path)
    assert set(report["metrics"]) == {"mean", "ridge", "hgb", "mlp"}
    with pytest.raises(experiment.LockError, match="already opened"):
        experiment.evaluate(m2_config, nhanes, tmp_path)
    experiment.train(m2_config, nhanes, tmp_path)
    again = experiment.evaluate(m2_config, nhanes, tmp_path, reproduce=True)
    assert again["metrics"] == report["metrics"]


def test_protocol_cannot_change_after_training(m2_config, nhanes, trained, tmp_path):
    changed = json.loads(m2_config.read_text()) | {"minimumAge": 30}
    path = tmp_path / "m2.json"
    path.write_text(json.dumps(changed))
    with pytest.raises(experiment.LockError, match="protocol changed"):
        experiment.evaluate(path, nhanes, trained)


def test_training_does_not_read_the_test_cycle(m2_config, nhanes, tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    for path in nhanes.glob("P_*.xpt"):
        shutil.copy(path, folder)
    experiment.train(m2_config, folder, tmp_path)  # works although the *_L files are absent
