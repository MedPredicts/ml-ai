"""The same conditions as ModelArtifactMetadataReader, OnnxSessionFactory and OnnxBundleIntegrationTest in the backend."""
import json
import math
import re

import numpy as np
import onnxruntime
import pytest

from medpredict_ml import data, export


@pytest.fixture
def metadata(bundle):
    return json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))


def test_metadata_contract(bundle, metadata):
    assert metadata["schemaVersion"] == 1
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", metadata["modelVersion"])
    assert metadata["sha256"] == data.sha256(bundle / "model.onnx")
    assert (metadata["inputName"], metadata["outputName"]) == ("features", "predictedValue")
    assert metadata["predictionType"] == "estimated_current_measurement" and metadata["demo"] is False
    assert metadata["sexEncoding"] == {"male": 0, "female": 1}
    assert metadata["unit"] == "мм рт. ст." and type(metadata["decimalPlaces"]) is int
    assert metadata["disclaimer"].strip() and metadata["indicatorName"].strip()
    order = ["age", "sex", "bmi", "totalCholesterol", "glucose"]
    units = {"age": "лет", "bmi": "кг/м²", "totalCholesterol": "ммоль/л", "glucose": "ммоль/л"}
    assert metadata["featureOrder"] == order == [f["key"] for f in metadata["fields"]]
    for field in metadata["fields"]:
        assert field["required"] is True and field["label"].strip()
        if field["key"] == "sex":
            assert field["type"] == "select" and [o["value"] for o in field["options"]] == ["male", "female"]
        else:
            assert field["type"] == "number" and field["unit"] == units[field["key"]]
            assert math.isfinite(field["min"]) and field["min"] <= field["max"]
    assert metadata["fields"][0]["integer"] is True


def test_onnx_shape_and_golden_cases(bundle, metadata):
    session = onnxruntime.InferenceSession(str(bundle / "model.onnx"), providers=["CPUExecutionProvider"])
    (inputs,), (outputs,) = session.get_inputs(), session.get_outputs()
    assert (inputs.name, inputs.type, inputs.shape[1]) == ("features", "tensor(float)", 5)
    assert (outputs.name, outputs.type, outputs.shape[1]) == ("predictedValue", "tensor(float)", 1)

    golden = json.loads((bundle / "golden.json").read_text())
    assert 0 < golden["absoluteTolerance"] <= 0.01
    assert golden["featureOrder"] == metadata["featureOrder"] and len(golden["cases"]) >= 20
    limits = {f["key"]: f for f in metadata["fields"]}
    values = set()
    for case in golden["cases"]:
        for name, value in case["input"].items():
            if name != "sex":
                assert limits[name]["min"] <= value <= limits[name]["max"]
        row = np.array([export.encode(case["input"])], dtype=np.float32)  # one row, as in Java
        actual = float(session.run(None, {"features": row})[0][0, 0])
        assert abs(actual - case["expected"]) <= golden["absoluteTolerance"]
        values.add(actual)
    assert len(values) > 1
