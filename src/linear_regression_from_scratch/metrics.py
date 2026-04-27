"""Regression metrics."""

from __future__ import annotations

import math


def sse(y_true: list[float], y_pred: list[float]) -> float:
    return sum((actual - pred) ** 2 for actual, pred in zip(y_true, y_pred))


def mean_squared_error(y_true: list[float], y_pred: list[float]) -> float:
    return sse(y_true, y_pred) / len(y_true) if y_true else 0.0


def rmse(y_true: list[float], y_pred: list[float]) -> float:
    return math.sqrt(mean_squared_error(y_true, y_pred))
