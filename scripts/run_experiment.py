#!/usr/bin/env python3
"""Run regression experiments on the included datasets."""

from __future__ import annotations

from pathlib import Path

from linear_regression_from_scratch import LinearRegressionNormalEquation, load_regression_csv, rmse, sse, train_test_split


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["housing.csv", "yachtData.csv", "concreteData.csv"]


def main() -> None:
    rows = []
    for name in DATASETS:
        dataset = load_regression_csv(ROOT / name)
        train, test = train_test_split(dataset, test_size=0.3, seed=42)
        model = LinearRegressionNormalEquation(l2=1.0).fit(train.features, train.targets)
        predictions = model.predict(test.features)
        rows.append(
            {
                "dataset": name,
                "rows": dataset.rows,
                "features": len(dataset.feature_names),
                "test_rmse": rmse(test.targets, predictions),
                "test_sse": sse(test.targets, predictions),
            }
        )
    output = ROOT / "outputs/experiment_report.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_report(rows), encoding="utf-8")
    print(output)


def render_report(rows: list[dict[str, float | int | str]]) -> str:
    lines = [
        "# Linear Regression Experiment",
        "",
        "| Dataset | Rows | Features | Test RMSE | Test SSE |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['rows']} | {row['features']} | "
            f"{row['test_rmse']:.4f} | {row['test_sse']:.4f} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
