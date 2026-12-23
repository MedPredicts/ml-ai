# Model card: M2, MedPredict-SBP-mlp-v3

**Status:** trained and tested on NHANES on 24 December 2026. The Java parity test with this bundle has not been recorded yet.

**Purpose:** estimate the current systolic blood pressure (SBP) of an adult from five inputs, for study and demonstration.

**Not for:** diagnosis, treatment, changing medication, replacing a blood pressure monitor, or predicting future pressure.

| Item | Value |
| --- | --- |
| Inputs | age, sex, BMI, total cholesterol, fasting plasma glucose |
| Output | current SBP, mmHg |
| Architecture | MLP 5 → 32 → 16 → 1, ReLU |
| Training | AdamW, 30 epochs, weight decay 0.01, weighted squared error, seed 2026 |
| Development data | NHANES 2017 to March 2020, n = 3,504 |
| Test data | NHANES August 2021 to August 2023, n = 2,827 |
| Input limits | Age 18 to 80, BMI 15.4 to 74.8, cholesterol 1.97 to 11.53 mmol/L, glucose 2.61 to 25.0 mmol/L. These are the development data limits, not medical norms; the server rejects values outside them |
| Bundle | [artifacts/m2/bundle](../artifacts/m2/bundle), SHA-256 of `model.onnx`: `8b4effb5b8c7e581be0883cfe0f06ef4949d3b455d1ee11576ec34a5cf060486` |
| Python against ONNX | 24 invented cases, largest difference 0.000011 mmHg, limit 0.01 |

## Answer to the research question

**No advantage of the neural network over Ridge is shown.** The difference in weighted MAE is −0.011 mmHg, 95% interval −0.172 to +0.147. The interval includes zero. The MLP is clearly better than the mean. Gradient boosting has a slightly lower error than the MLP: the difference is 0.157 mmHg, interval 0.021 to 0.294.

The application still serves the MLP, as fixed in the protocol before the test, because the project studies the transfer of a neural network.

## Test results, n = 2,827

| Model | Cross-validation weighted MAE | Test weighted MAE | 95% interval | Weighted bias |
| --- | --- | --- | --- | --- |
| Mean | 13.000 | 12.448 | 12.004 to 12.903 | +1.127 |
| Ridge | 11.214 | 10.917 | 10.507 to 11.336 | +1.332 |
| Gradient boosting | 11.192 | 10.749 | 10.347 to 11.166 | +1.199 |
| MLP | 11.029 | 10.906 | 10.485 to 11.338 | +1.697 |

Errors of the MLP by group:

| Group | n | Weighted MAE | Weighted bias |
| --- | --- | --- | --- |
| SBP of 150 mmHg or more | 189 | 31.818 | −31.818 |
| SBP below 150 mmHg | 2,638 | 9.787 | +3.491 |
| Men | 1,276 | 10.647 | +1.535 |
| Women | 1,551 | 11.163 | +1.859 |
| Age 18-39 | 741 | 7.995 | −0.054 |
| Age 40-59 | 798 | 10.866 | +1.840 |
| Age 60 and older | 1,288 | 14.554 | +3.711 |

**Main safety limit: all 189 people with SBP of 150 mmHg or more were underestimated, by 31.8 mmHg on average.** Ridge underestimated the same 189 people by 33.9. The model must not be used to rule out high blood pressure.

Full output: `reports/m2_test.md`, `reports/m2_test.json`, `reports/m2_cv.json`.

## Notes on the test

- The model and the cross-validation report were committed before the test (`c918ce8`).
- The first test command stopped while reading a file, before any result was calculated: a CDC label contained a Windows-1252 character. Commit `dc3936a` corrects the text encoding. The model, the protocol and the numeric data did not change.
- 3 test rows lie outside the input limits. The test includes them; the application would reject them.

## Earlier version

v2 was tested on 497 people from the development cycle: weighted MAE 11.225 mmHg for the MLP and 11.268 for Ridge. v2 and v3 use different test data, so the lower v3 error does not prove that v3 is better.

## Known limits

- Models trained with squared error move towards the average when the inputs explain little. High pressure is then underestimated.
- Medication, salt intake, stress and family history are not inputs.
- The average error is not an interval for one person.
- The bootstrap does not model the NHANES strata and clusters.
- US data. Validity for Kazakhstan has not been studied.
