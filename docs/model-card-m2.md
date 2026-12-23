# Model card: M2, MedPredict-SBP-mlp-v3

**Status: not trained on NHANES yet.** Fields marked TO FILL come from `reports/m2_cv.json` and `reports/m2_test.md` after the run. Do not copy numbers from v2 into this card.

**Purpose:** estimate the current systolic blood pressure of an adult from five inputs, for study and demonstration.

**Not for:** diagnosis, treatment, changing medication, replacing a blood pressure monitor, or predicting future pressure.

| Item | Value |
| --- | --- |
| Inputs | age, sex, BMI, total cholesterol, fasting plasma glucose |
| Output | current SBP, mmHg |
| Architecture | MLP with ReLU; layers TO FILL |
| Training | AdamW, weighted squared error, survey weights; settings TO FILL |
| Development data | NHANES 2017 to March 2020, n = TO FILL |
| Test data | NHANES August 2021 to August 2023, n = TO FILL |
| Input limits | Lowest and highest development values. They are not medical norms; the server rejects values outside them |
| Bundle | `model.onnx`, `metadata.json`, `golden.json`; SHA-256 TO FILL |

## Results

TO FILL: paste the tables from `reports/m2_test.md`, including the group with SBP of 150 mmHg or more, and one sentence with the answer to the research question.

## Earlier version

v2 was tested on 497 people from the development cycle: weighted MAE 11.225 mmHg for the MLP and 11.268 for Ridge. All 42 people with SBP of 150 or more were underestimated. v2 and v3 use different test data, so their errors cannot be compared directly.

## Known limits

- Models trained with squared error move towards the average when the inputs explain little. High pressure is then underestimated.
- Medication, salt intake, stress and family history are not inputs.
- The average error is not an interval for one person.
- US data. Validity for Kazakhstan has not been studied.
