"""Run with python -m experiments.review_baselines after the standard local run."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from src.data.loader import FEATURES, load_elec2


def main():
    data = load_elec2()
    report = pd.read_csv(Path(".local/reports/experiment_results.csv"))
    if report.batch_index.tolist() != list(range(3, 31)) or len(data) != 45312:
        raise ValueError("Expected the standard 28-batch ELEC2 experiment")
    y = data.target
    price = data.nswprice
    rule = price > price.shift(1).rolling(48).mean()
    evaluated = slice(4320, 44640)
    print("Price-rule mismatches:", (rule.iloc[evaluated] != y.iloc[evaluated]).sum())
    for prefix in ("static", "driftguard"):
        print(prefix, report[prefix + "_accuracy"].mean(), report[prefix + "_f1"].mean())

    # Same initial fit and number of additional fits. Use immediate replacement.
    schedule = set(np.linspace(4, 30, 12, dtype=int))
    scores = {"previous_label": [], "price_rule": [], "scheduled": []}
    for i in range(3, 31):
        stop = 1440 * i
        test = slice(stop, stop + 1440)
        if i == 3 or i in schedule:
            start = max(0, i - 6) * 1440
            train = slice(start, start + int((stop - start) * 0.8))
            model = RandomForestClassifier(
                n_estimators=200, max_depth=12, min_samples_leaf=2,
                n_jobs=-1, random_state=42, class_weight="balanced_subsample",
            ).fit(data[FEATURES].iloc[train], y.iloc[train])
        predictions = {
            "previous_label": y.shift(1).iloc[test],
            "price_rule": rule.iloc[test],
            "scheduled": model.predict(data[FEATURES].iloc[test]),
        }
        for name, pred in predictions.items():
            scores[name].append((accuracy_score(y.iloc[test], pred), f1_score(y.iloc[test], pred)))
    for name, values in scores.items():
        print(name, *np.mean(values, axis=0))


if __name__ == "__main__":
    main()
