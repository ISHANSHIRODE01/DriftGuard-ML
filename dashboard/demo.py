"""Read-only predictions from numeric decision trees, without pickle or a database."""
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def forest():
    with np.load(Path(__file__).with_name("forest.npz"), allow_pickle=False) as data:
        return dict(data)


def preview(record):
    tree = forest()
    x = np.array([record[k] for k in tree["fields"]], dtype=np.float32)
    nodes = tree["roots"].copy()
    while True:
        fields = tree["feature"][nodes]
        active = fields >= 0
        if not active.any():
            break
        current = nodes[active]
        left = x[fields[active]] <= tree["threshold"][current]
        nodes[active] = np.where(left, tree["left"][current], tree["right"][current])
    up = float(tree["up"][nodes].mean())
    return {"model_version": int(tree["version"]),
            "predictions": [{"prediction": int(up > .5), "probability_up": round(up, 4)}]}
