"""CSV loading and preprocessing utilities."""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Dataset:
    features: list[list[float]]
    targets: list[float]
    feature_names: list[str]
    target_name: str = "target"

    @property
    def rows(self) -> int:
        return len(self.targets)


def load_regression_csv(path: str | Path, has_header: bool = False) -> Dataset:
    rows: list[list[float]] = []
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = next(reader) if has_header else None
        if header is not None and not all(_is_number(value) for value in header):
            feature_names = header[:-1]
            target_name = header[-1]
        else:
            if header is not None:
                rows.append([float(value) for value in header])
            feature_names = []
            target_name = "target"
        for row in reader:
            if row:
                rows.append([float(value) for value in row])
    n_features = len(rows[0]) - 1
    if not feature_names:
        feature_names = [f"x{i + 1}" for i in range(n_features)]
    return Dataset([row[:-1] for row in rows], [row[-1] for row in rows], feature_names, target_name)


def train_test_split(dataset: Dataset, test_size: float = 0.3, seed: int = 42) -> tuple[Dataset, Dataset]:
    indices = list(range(dataset.rows))
    random.Random(seed).shuffle(indices)
    test_count = max(1, int(dataset.rows * test_size))
    test_indices = set(indices[:test_count])
    train_x: list[list[float]] = []
    train_y: list[float] = []
    test_x: list[list[float]] = []
    test_y: list[float] = []
    for idx, row in enumerate(dataset.features):
        if idx in test_indices:
            test_x.append(row)
            test_y.append(dataset.targets[idx])
        else:
            train_x.append(row)
            train_y.append(dataset.targets[idx])
    return (
        Dataset(train_x, train_y, dataset.feature_names.copy(), dataset.target_name),
        Dataset(test_x, test_y, dataset.feature_names.copy(), dataset.target_name),
    )


def _is_number(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False
