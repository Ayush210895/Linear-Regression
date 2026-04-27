"""Linear regression solvers from scratch."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .linalg import matmul, matvec, solve, transpose
from .metrics import mean_squared_error


def add_intercept(X: list[list[float]]) -> list[list[float]]:
    return [[1.0, *row] for row in X]


@dataclass
class LinearRegressionNormalEquation:
    l2: float = 0.0
    weights_: list[float] = field(default_factory=list)

    def fit(self, X: list[list[float]], y: list[float]) -> "LinearRegressionNormalEquation":
        x_i = add_intercept(X)
        xt = transpose(x_i)
        xtx = matmul(xt, x_i)
        for idx in range(1, len(xtx)):
            xtx[idx][idx] += self.l2
        xty = matvec(xt, y)
        self.weights_ = solve(xtx, xty)
        return self

    def predict(self, X: list[list[float]]) -> list[float]:
        return matvec(add_intercept(X), self.weights_)


@dataclass
class LinearRegressionGD:
    learning_rate: float = 0.01
    max_iter: int = 2000
    l2: float = 0.0
    weights_: list[float] = field(default_factory=list)
    losses_: list[float] = field(default_factory=list)

    def fit(self, X: list[list[float]], y: list[float]) -> "LinearRegressionGD":
        x_i = add_intercept(X)
        self.weights_ = [0.0 for _ in x_i[0]]
        self.losses_ = []
        for _ in range(self.max_iter):
            preds = matvec(x_i, self.weights_)
            grads = [0.0 for _ in self.weights_]
            for row, pred, target in zip(x_i, preds, y):
                error = pred - target
                for idx, value in enumerate(row):
                    grads[idx] += error * value
            for idx in range(len(grads)):
                grads[idx] = (2 / len(x_i)) * grads[idx]
                if idx > 0:
                    grads[idx] += 2 * self.l2 * self.weights_[idx]
                self.weights_[idx] -= self.learning_rate * grads[idx]
            self.losses_.append(mean_squared_error(y, matvec(x_i, self.weights_)))
        return self

    def predict(self, X: list[list[float]]) -> list[float]:
        return matvec(add_intercept(X), self.weights_)


@dataclass
class LinearRegressionSGD(LinearRegressionGD):
    seed: int = 42

    def fit(self, X: list[list[float]], y: list[float]) -> "LinearRegressionSGD":
        x_i = add_intercept(X)
        self.weights_ = [0.0 for _ in x_i[0]]
        self.losses_ = []
        rng = random.Random(self.seed)
        for _ in range(self.max_iter):
            indices = list(range(len(x_i)))
            rng.shuffle(indices)
            for row_idx in indices:
                row = x_i[row_idx]
                error = sum(w * v for w, v in zip(self.weights_, row)) - y[row_idx]
                for idx, value in enumerate(row):
                    grad = 2 * error * value
                    if idx > 0:
                        grad += 2 * self.l2 * self.weights_[idx]
                    self.weights_[idx] -= self.learning_rate * grad
            self.losses_.append(mean_squared_error(y, matvec(x_i, self.weights_)))
        return self
