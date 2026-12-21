"""Run both future-target experiments without opening the deployment database."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import sklearn

from src.pipeline.forecast import Config, TASKS, POLICIES, build_forecast, splits, run_fold, metrics


def run(source, out, cfg):
    frame = pd.read_csv(source)
    if len(frame) != 45312 or not np.allclose(frame.period, np.arange(len(frame)) % 48 / 47, atol=1e-6):
        raise ValueError("Expected 45,312 ordered half-hour ELEC2 records")
    summaries, folds, blocks, reliability = [], [], [], []
    for task in TASKS:
        data = build_forecast(frame, task)
        windows = list(splits(len(data.X), cfg))
        for policy in POLICIES:
            key = dict(task=task, policy=policy)
            ys, probs = [], []
            costs = []
            for fold, (train, test) in enumerate(windows, 1):
                assert train[-1] + 1 < test[0]
                prob, events, wall, cpu = run_fold(data, test, policy, cfg)
                truth = data.y.iloc[test].to_numpy()
                ys.append(truth)
                probs.append(prob)
                blocks.extend(dict(**key, fold=fold, **e) for e in events)
                cost = dict(wall_s=wall, cpu_s=cpu, fits=sum(e["fit"] for e in events),
                            refits=sum(e["fit"] for e in events[1:]))
                for field in ("monitor_s", "fit_s", "predict_s"):
                    cost[field] = sum(e[field] for e in events)
                costs.append(cost)
                folds.append(dict(**key, fold=fold, **metrics(truth, prob)[0], **cost))
            scores, bins = metrics(np.concatenate(ys), np.concatenate(probs))
            reliability.extend(dict(**key, **b) for b in bins)
            total = {field: sum(c[field] for c in costs) for field in costs[0]}
            summaries.append(dict(**key, **scores, **total))
            print(task, policy, round(scores["macro_f1"], 4), total["refits"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("summary", summaries), ("folds", folds), ("blocks", blocks),
                       ("calibration", reliability)]:
        pd.DataFrame(rows).to_csv(out / (name+".csv"), index=False, float_format="%.8f")
    info = dict(config=asdict(cfg), python=platform.python_version(), sklearn=sklearn.__version__,
                pandas=pd.__version__, numpy=np.__version__, platform=platform.system(),
                data_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (out / "run.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/elec2.csv"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/forecast"))
    args = parser.parse_args()
    run(args.data, args.out, Config())
