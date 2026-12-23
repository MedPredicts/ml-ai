"""Error measures and the paired bootstrap."""
import numpy as np


def weighted_mae(y, prediction, w):
    return float(np.average(np.abs(prediction - y), weights=w))


def summary(y, prediction, w):
    error = prediction - y
    return {
        "n": len(y),
        "weighted_mae": weighted_mae(y, prediction, w),
        "mae": float(np.abs(error).mean()),
        "weighted_rmse": float(np.sqrt(np.average(error ** 2, weights=w))),
        "weighted_bias": float(np.average(error, weights=w)),  # below 0: the model underestimates
        "underestimated": int((error < 0).sum()),
    }


def bootstrap(y, predictions, w, replicates, seed, pairs):
    """Resample people with replacement. Every model sees the same resample, so differences are paired."""
    rng = np.random.default_rng(seed)
    n = len(y)
    errors = {name: np.abs(p - y) for name, p in predictions.items()}
    draws = {name: np.empty(replicates) for name in predictions}
    for index in range(replicates):
        rows = rng.integers(0, n, n)
        for name, error in errors.items():
            draws[name][index] = np.average(error[rows], weights=w[rows])

    def interval(values):
        return [float(v) for v in np.percentile(values, [2.5, 97.5])]

    result = {"replicates": replicates, "seed": seed,
              "weighted_mae_ci95": {name: interval(values) for name, values in draws.items()},
              "differences": {}}
    for first, second in pairs:
        difference = weighted_mae(y, predictions[first], w) - weighted_mae(y, predictions[second], w)
        low, high = interval(draws[first] - draws[second])
        result["differences"][f"{first} - {second}"] = {"estimate": difference, "ci95": [low, high]}
    return result
