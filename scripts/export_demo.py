"""Export the verified ELEC2 forest and aggregate benchmark data for standalone demos."""
import json
from pathlib import Path

import numpy as np

from src.artifacts import verified
from src.db.repository import DriftRepository
from src.operations import status


def export(repo, dest):
    champion = repo.get_champion()
    forest = verified(champion, load=True)
    trees = [est.tree_ for est in forest.estimators_]
    roots = np.cumsum([0] + [t.node_count for t in trees[:-1]], dtype=np.int32)

    def children(side):
        return np.concatenate([getattr(t, side) + offset for t, offset in zip(trees, roots)]).astype("int32")

    np.savez_compressed(
        dest / "forest.npz", roots=roots, fields=forest.feature_names_in_.astype(str),
        version=champion.version, left=children("children_left"), right=children("children_right"),
        feature=np.concatenate([t.feature for t in trees]).astype("int8"),
        threshold=np.concatenate([t.threshold for t in trees]),
        up=np.concatenate([t.value[:, 0, 1] for t in trees]),
    )
    columns = ("version", "algorithm", "val_accuracy", "val_f1", "is_champion")
    snapshot = dict(timeline=repo.timeline(), features=repo.most_drifted_features(),
                    models=[{k: row[k] for k in columns} for row in repo.model_history()],
                    fixed_share=status(repo)["fixed_share"])
    (dest / "benchmark.json").write_text(json.dumps(snapshot, indent=2), encoding="utf8")


if __name__ == "__main__":
    export(DriftRepository(), Path(__file__).resolve().parents[1] / "dashboard")
