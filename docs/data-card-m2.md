# Data card: M2, NHANES

| Item | Description |
| --- | --- |
| Source | National Health and Nutrition Examination Survey, CDC/NCHS, public use files |
| Development | 2017 to March 2020: `P_DEMO`, `P_BMX`, `P_TCHOL`, `P_GLU`, `P_BPXO` |
| Test | August 2021 to August 2023: `DEMO_L`, `BMX_L`, `TCHOL_L`, `GLU_L`, `BPXO_L` |
| One row | One examined participant, joined by `SEQN` |
| Access | `medpredict download`. Files stay in `data/`, which Git ignores; `manifest.json` records SHA-256 |
| Terms | [NCHS Data User Agreement](https://www.cdc.gov/nchs/policy/data-user-agreement.html): statistical use only, no identification or linking of participants |

## Variables

| Field | NHANES variable | Unit | Note |
| --- | --- | --- | --- |
| age | `RIDAGEYR` | years | 80 means 80 or older |
| sex | `RIAGENDR` | 1 male, 2 female | Encoded as male 0, female 1 |
| bmi | `BMXBMI` | kg/m² | Measured, not self-reported |
| totalCholesterol | `LBDTCSI` | mmol/L | |
| glucose | `LBDGLUSI` | mmol/L | Plasma, fasting 8 to under 24 hours |
| target | mean of `BPXOSY1` to `BPXOSY3` | mmHg | At least 2 valid readings |
| weight | `WTSAFPRP`, `WTSAF2YR` | | Fasting subsample weight, divided by its mean |

## Inclusion

Fasting weight above 0, age 18 or older, at least 2 systolic readings, all five inputs present. No values are filled in. The code writes the number of rows after each step to `reports/m2_cv.json` and `reports/m2_test.json`.

## Known limits

- Blood pressure medication is not an input. A treated person can have normal pressure with the same inputs as an untreated person.
- Pregnant participants are not excluded.
- Removing rows with missing values can change the group that the results describe.
- The 2021 to 2023 cycle had a changed sample design and recruitment, so a different error can come from a different sample, not only from the model.
- US data. Validity for Kazakhstan has not been studied.

## Reading error found in v1

`pandas.read_sas` returns 5.4e-79 for a stored 0 in these files. People who had not fasted therefore passed the rule "weight above 0". The pipeline now reads files with `pyreadstat`; `tests/test_data.py` checks this case.
