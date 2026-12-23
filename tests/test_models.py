import numpy as np
import pytest

from medpredict_ml import metrics, models


@pytest.fixture
def sample():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 5))
    return x, 120 + 8 * x[:, 0] + rng.normal(size=300), rng.uniform(0.5, 2, 300)


def test_scaling_uses_training_rows_only(sample):
    x, y, w = sample
    model = models.RidgeModel(alpha=1).fit(x[:200], y[:200], w[:200])
    np.testing.assert_allclose(model.x_mean, x[:200].mean(axis=0))
    assert not np.allclose(model.x_mean, x.mean(axis=0))


def test_mlp_learns_and_repeats_exactly(sample):
    x, y, w = sample
    first, second = (models.MlpModel(seed=1, epochs=40).fit(x, y, w).predict(x) for _ in range(2))
    np.testing.assert_array_equal(first, second)
    mean = models.MeanModel().fit(x, y, w).predict(x)
    assert metrics.weighted_mae(y, first, w) < 0.5 * metrics.weighted_mae(y, mean, w)


def test_metrics_by_hand():
    y, prediction, w = np.array([100., 120.]), np.array([110., 100.]), np.array([3., 1.])
    result = metrics.summary(y, prediction, w)
    assert result["weighted_mae"] == 12.5  # (3*10 + 1*20) / 4
    assert result["mae"] == 15
    assert result["weighted_bias"] == 2.5
    assert result["underestimated"] == 1


def test_bootstrap_is_paired(sample):
    x, y, w = sample
    prediction = y + 5
    result = metrics.bootstrap(y, {"a": prediction, "b": prediction.copy()}, w, 100, 0, [("a", "b")])
    assert result["differences"]["a - b"] == {"estimate": 0, "ci95": [0, 0]}
