"""Resume the standard chronological ELEC2 run without replaying completed writes."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import pandas as pd
from sqlalchemy import select

from src.artifacts import verified
from src.db.models import BaselineCheck, ModelVersion
from src.models.trainer import train_model
from src.pipeline.monitor import DriftMonitor, MonitorConfig


def resume(repo, batches, initial=3):
    rows = repo.timeline()
    start = initial + len(rows)
    if start > len(batches) or [r["batch_index"] for r in rows] != list(range(initial, start)):
        raise ValueError("Expected consecutive ELEC2 batches starting at 3")
    if start == len(batches):
        return
    cfg = MonitorConfig(artifact_dir=os.getenv("DG_ARTIFACTS", "artifacts"), log_to_mlflow=False)
    monitor = DriftMonitor(repo, cfg)
    champion = repo.get_champion()
    triggers = [r["batch_index"] for r in rows if r["retrain_triggered"]]
    promotions = [r["batch_index"] for r in rows if r["trigger_reason"].endswith(" promoted")]
    end = promotions[-1] - 1 if promotions else initial
    expected = triggers.index(end) + 2 if promotions else 1
    if champion.version != expected or repo.next_version() != len(triggers) + 2:
        raise ValueError("Registry diverges from benchmark history. Review before continuing.")
    monitor.champion = verified(champion, load=True)
    monitor.champion_id = champion.id
    monitor.champion_version = champion.version
    monitor.champion_val_accuracy = champion.val_accuracy
    monitor.fixed = pd.concat([b.raw for b in batches[:initial]], ignore_index=True)
    window = batches[end - champion.trained_on_batches:end]
    monitor.reference = pd.concat([b.raw for b in window], ignore_index=True)
    monitor.history = batches[max(0, start - cfg.retrain_window_batches):start]
    monitor._last_retrain_batch = triggers[-1] if triggers else None
    monitor.pending = None
    with repo.session() as session:
        previous = session.get(BaselineCheck, start - 1)
        monitor.streak = int(previous is not None and previous.share >= cfg.dataset_drift_share)
        if rows and rows[-1]["trigger_reason"].endswith("awaiting second batch"):
            candidate = session.scalar(select(ModelVersion).where(ModelVersion.version == len(triggers) + 1))
            restore_candidate(monitor, candidate, batches, start - 1)
    # The filesystem cannot roll back with SQL. Preserve orphan files from
    # an interrupted candidate before training that same version again.
    root = Path(cfg.artifact_dir)
    next_file = root / f"model_v{repo.next_version()}.joblib"
    leftovers = [p for p in (next_file, next_file.with_suffix(".json")) if p.is_file()]
    if leftovers:
        backup = Path(mkdtemp(prefix="uncommitted-", dir=root))
        for path in leftovers:
            path.rename(backup / path.name)
    for batch in batches[start:]:
        outcome = monitor.process(batch)
        print(f"Recovered batch {batch.index} | v{outcome.champion_version}", flush=True)


def restore_candidate(monitor, candidate, batches, index):
    """Rebuild the unpromoted forest and replay only its first comparison in memory."""
    window = batches[index - candidate.trained_on_batches:index]
    target = Path(monitor.cfg.artifact_dir) / f"model_v{candidate.version}.joblib"
    if target.resolve() != Path(candidate.artifact_path).resolve():
        raise ValueError("Unexpected candidate directory")
    with TemporaryDirectory(dir=target.parent) as temp:
        result = train_model(pd.concat([b.X for b in window], ignore_index=True),
                             pd.concat([b.y for b in window], ignore_index=True),
                             version=candidate.version, artifact_dir=temp, log_to_mlflow=False)
        if (result.val_accuracy, result.val_f1) != (candidate.val_accuracy, candidate.val_f1):
            raise ValueError("Candidate did not reproduce its validation scores")
        source = Path(result.artifact_path)
        if target.exists() and target.with_suffix(".json").exists():
            result.model = verified(candidate, load=True)
        else:
            source.replace(target)
            source.with_suffix(".json").replace(target.with_suffix(".json"))
        result.artifact_path = str(target)
    monitor.pending = (result, candidate.id, window, [])
    monitor._compare(batches[index])
