"""Write the M2 bundle that the Spring Boot backend loads: model.onnx, metadata.json, golden.json."""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from onnx import TensorProto, helper, numpy_helper

from . import data
from .experiment import load_locked, write_json

TOLERANCE = 0.01  # mmHg, fixed in the evaluation protocol
GOLDEN_CASES = 24  # the backend requires at least 20

LABELS = {"age": ("Возраст", "лет"), "bmi": ("Индекс массы тела", "кг/м²"),
          "totalCholesterol": ("Общий холестерин", "ммоль/л"),
          "glucose": ("Глюкоза плазмы натощак", "ммоль/л")}
DISCLAIMER = ("Исследовательская оценка текущего систолического давления. Не является измерением, диагнозом "
              "или прогнозом, не заменяет тонометр и не служит основанием для изменения лекарств. "
              "Модель обучена на данных NHANES (США); применимость к населению Казахстана не проверена.")


def build_onnx(model) -> onnx.ModelProto:
    """Scaling is part of the graph, so Java sends raw values and cannot scale them differently."""
    nodes, constants = [], []

    def add(operation, left, right, output):
        name = f"{output}_c"
        constants.append(numpy_helper.from_array(np.atleast_1d(np.asarray(right, dtype=np.float32)), name))
        nodes.append(helper.make_node(operation, [left, name], [output]))
        return output

    value = add("Sub", "features", model.x_mean, "centered")
    value = add("Div", value, model.x_std, "scaled")
    for index, (weight, bias) in enumerate(model.layers):
        value = add("MatMul", value, weight, f"product{index}")
        value = add("Add", value, bias, f"layer{index}")
        if index < len(model.layers) - 1:
            nodes.append(helper.make_node("Relu", [value], [f"relu{index}"]))
            value = f"relu{index}"
    value = add("Mul", value, model.y_std, "unscaled")
    add("Add", value, model.y_mean, "predictedValue")

    graph = helper.make_graph(
        nodes, "medpredict_sbp",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", len(model.x_mean)])],
        [helper.make_tensor_value_info("predictedValue", TensorProto.FLOAT, ["batch", 1])], constants)
    result = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(result, full_check=True)
    return result


def golden_inputs(domain: dict, seed: int) -> list[dict]:
    """Invented people inside the training domain. No NHANES participant is copied."""
    rng = np.random.default_rng(seed)
    cases = []
    for index in range(GOLDEN_CASES):
        case = {}
        for name in data.M2_FEATURES:
            low, high = domain[name]
            if name == "sex":
                case[name] = "female" if index % 2 else "male"
            elif name == "age":
                case[name] = int(rng.integers(int(np.ceil(low)), int(np.floor(high)) + 1))
            else:
                margin = 0.02 * (high - low)
                case[name] = round(float(rng.uniform(low + margin, high - margin)), 2)
        cases.append(case)
    return cases


def encode(case: dict) -> list[float]:
    return [data.SEX_ENCODING[case[n]] if n == "sex" else case[n] for n in data.M2_FEATURES]


def field(name: str, domain: dict) -> dict:
    if name == "sex":
        return {"key": "sex", "label": "Пол", "type": "select", "required": True,
                "options": [{"value": "male", "label": "Мужской"}, {"value": "female", "label": "Женский"}]}
    label, unit = LABELS[name]
    result = {"key": name, "label": label, "type": "number", "required": True, "unit": unit,
              "min": domain[name][0], "max": domain[name][1]}
    return result | {"integer": True} if name == "age" else result


def export_m2(config_path: Path, out: Path) -> Path:
    config, saved, lock = load_locked(config_path, out)
    model, domain = saved["models"]["mlp"], saved["domain"]
    bundle = out / "artifacts" / "m2" / "bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "model.onnx").write_bytes(build_onnx(model).SerializeToString(deterministic=True))

    cases = golden_inputs(domain, config["seed"])
    x = np.array([encode(case) for case in cases], dtype=float)
    expected = model.predict(x)
    session = onnxruntime.InferenceSession(str(bundle / "model.onnx"), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"features": x.astype(np.float32)})[0][:, 0]
    gap = float(np.abs(actual - expected).max())
    if gap > TOLERANCE:
        raise ValueError(f"ONNX differs from Python by {gap} mmHg")

    test_path = out / "reports" / "m2_test.json"
    tested = None
    if test_path.exists():
        report = json.loads(test_path.read_text())
        if report["modelsSha256"] == lock["modelsSha256"]:
            tested = report["metrics"]["mlp"]
    write_json(bundle / "metadata.json", {
        "schemaVersion": 1, "modelVersion": config["modelVersion"],
        "sha256": data.sha256(bundle / "model.onnx"),
        "inputName": "features", "outputName": "predictedValue",
        "featureOrder": data.M2_FEATURES, "sexEncoding": data.SEX_ENCODING,
        "indicatorName": "Систолическое давление — оценка текущего значения",
        "unit": "мм рт. ст.", "decimalPlaces": 1,
        "fields": [field(name, domain) for name in data.M2_FEATURES],
        "predictionType": "estimated_current_measurement", "demo": False, "disclaimer": DISCLAIMER,
        "protocolSha256": lock["protocolSha256"], "testMetrics": tested})
    write_json(bundle / "golden.json", {
        "absoluteTolerance": TOLERANCE, "featureOrder": data.M2_FEATURES,
        "cases": [{"input": case, "expected": float(value)} for case, value in zip(cases, expected)]})
    print(f"Bundle: {bundle}\n{len(cases)} golden cases, largest Python-ONNX difference {gap:.8f} mmHg")
    if tested is None:
        print("No matching test result yet: export again after evaluate")
    return bundle
