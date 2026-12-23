"""Four model families with one interface: fit(x, y, w) and predict(x)."""
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge


class MeanModel:
    """Baseline: always answer with the weighted training mean."""

    def __init__(self, seed=0):
        pass

    def fit(self, x, y, w):
        self.value = np.average(y, weights=w)
        return self

    def predict(self, x):
        return np.full(len(x), self.value)


class BoostingModel:
    def __init__(self, seed=0, **params):
        self.model = HistGradientBoostingRegressor(random_state=seed, early_stopping=False, **params)

    def fit(self, x, y, w):
        self.model.fit(x, y, sample_weight=w)
        return self

    def predict(self, x):
        return self.model.predict(x)


class LayeredModel:
    """Scale the inputs, apply linear layers with ReLU between them, scale the output back.

    Ridge is the case with one layer. Sharing this form keeps the ONNX export small.
    """

    def set_scaling(self, x, y, w):
        # Learned from the rows given to fit() only, so validation and test rows cannot leak in.
        self.x_mean, self.x_std = x.mean(axis=0), x.std(axis=0)
        self.x_std[self.x_std == 0] = 1
        self.y_mean = np.average(y, weights=w)
        self.y_std = np.sqrt(np.average((y - self.y_mean) ** 2, weights=w))
        return (x - self.x_mean) / self.x_std, (y - self.y_mean) / self.y_std

    def predict(self, x):
        value = (x - self.x_mean) / self.x_std
        for index, (weight, bias) in enumerate(self.layers):
            value = value @ weight + bias
            if index < len(self.layers) - 1:
                value = np.maximum(value, 0)
        return value[:, 0] * self.y_std + self.y_mean


class RidgeModel(LayeredModel):
    def __init__(self, seed=0, alpha=1.0):
        self.alpha = alpha

    def fit(self, x, y, w):
        xs, ys = self.set_scaling(x, y, w)
        ridge = Ridge(alpha=self.alpha).fit(xs, ys, sample_weight=w)
        self.layers = [(ridge.coef_.reshape(-1, 1), np.array([ridge.intercept_]))]
        return self


class MlpModel(LayeredModel):
    def __init__(self, seed=0, hidden=(32, 16), weight_decay=0.001, epochs=60,
                 learning_rate=0.003, batch_size=128):
        self.seed, self.hidden, self.weight_decay = seed, list(hidden), weight_decay
        self.epochs, self.learning_rate, self.batch_size = epochs, learning_rate, batch_size

    def fit(self, x, y, w):
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)  # same order of additions, so the same result every run
        xs, ys = self.set_scaling(x, y, w)
        xt, yt, wt = (torch.tensor(np.ascontiguousarray(a), dtype=torch.float64) for a in (xs, ys, w))

        sizes = [x.shape[1], *self.hidden, 1]
        steps = []
        for index in range(len(sizes) - 1):
            steps.append(torch.nn.Linear(sizes[index], sizes[index + 1], dtype=torch.float64))
            if index < len(sizes) - 2:
                steps.append(torch.nn.ReLU())
        network = torch.nn.Sequential(*steps)
        optimizer = torch.optim.AdamW(network.parameters(), lr=self.learning_rate,
                                      weight_decay=self.weight_decay)
        for _ in range(self.epochs):
            order = torch.randperm(len(xt))
            for start in range(0, len(order), self.batch_size):
                rows = order[start:start + self.batch_size]
                error = network(xt[rows])[:, 0] - yt[rows]
                loss = (wt[rows] * error ** 2).sum() / wt[rows].sum()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        # Keep plain arrays: prediction and export then do not need PyTorch.
        self.layers = [(step.weight.detach().numpy().T.copy(), step.bias.detach().numpy().copy())
                       for step in network if isinstance(step, torch.nn.Linear)]
        return self


FAMILIES = {"mean": MeanModel, "ridge": RidgeModel, "hgb": BoostingModel, "mlp": MlpModel}


def fit(family, params, seed, data):
    return FAMILIES[family](seed=seed, **params).fit(data.x, data.y, data.w)
