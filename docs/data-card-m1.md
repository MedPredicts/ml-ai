# Data card: M1, diabetes progression

| Item | Description |
| --- | --- |
| Source | `sklearn.datasets.load_diabetes(scaled=False)`, scikit-learn 1.7.2 |
| Size | 442 people, 10 inputs, no missing values |
| Inputs | age, sex, bmi, bp (average blood pressure), s1 to s6 (blood serum measurements) |
| Target | Measure of disease progression one year after baseline |
| Split | 354 development and 88 test rows, seed 2026 |
| Reference | Efron, Hastie, Johnstone, Tibshirani, "Least Angle Regression", Annals of Statistics, 2004 |

`scaled=False` is used because the default version was already scaled with statistics from all 442 rows, including future test rows.

## Known limits

- The target has no clinical unit. It is not glucose, a probability of diabetes or a diagnosis.
- All people already had diabetes, so the model says nothing about people without it.
- 88 test rows give wide intervals.
- The team ran an earlier local benchmark on this dataset on 23 October 2026, so the test is not fully unseen.
