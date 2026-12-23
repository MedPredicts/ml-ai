# Model card: M1, MedPredict-Diabetes-mlp-v1

**Status:** offline experiment. Not connected to the application; ONNX export and API are planned for Weeks 7-8.

**Purpose:** compare a small neural network with simple models on a public table. Not for diagnosis or treatment.

**Model:** MLP 10 → 32 → 16 → 1, ReLU, AdamW, 60 epochs, weight decay 0.1. Settings were chosen by 5-fold cross-validation. Data: [data-card-m1.md](data-card-m1.md).

## Results, 88 test rows, 24 December 2026

| Model | Cross-validation MAE | Test MAE | 95% interval |
| --- | --- | --- | --- |
| Mean | 66.744 | 65.210 | 57.105 to 73.093 |
| Ridge | 45.967 | 39.361 | 32.875 to 45.947 |
| Gradient boosting | 47.932 | 38.984 | 32.418 to 45.930 |
| MLP | 45.952 | 39.649 | 32.776 to 46.647 |

MLP minus Ridge: **+0.288**, 95% interval −2.890 to +3.506. The interval includes zero, so **no advantage of the neural network is shown**. The MLP is clearly better than the mean.

All models overestimate on this test set: the bias of the MLP is +10.5, of the mean +16.0. The test rows happen to have lower targets than the development rows. With other random starts the cross-validation MAE of the MLP is 46.6 and 47.8, a larger change than its gap to Ridge.

Full output: [m1_test.md](../reports/m1_test.md), [m1_cv.json](../reports/m1_cv.json).
