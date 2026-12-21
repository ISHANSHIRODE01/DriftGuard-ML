"""Causal, one-interval-ahead tasks and walk-forward retraining policies."""
from dataclasses import dataclass
from time import perf_counter, process_time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score, brier_score_loss, log_loss,
    precision_recall_fscore_support, roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit

from src.data.loader import FEATURES, MONITORED_FEATURES
from src.drift.detector import DriftDetector

TASKS = ("rise", "above_mean")
BASELINES = ("persistence", "flat_price")
POLICIES = (*BASELINES, "frozen", "scheduled", "drift", "performance", "combined")
DAY = 48


@dataclass(frozen=True)
class Config:
    folds: int = 5
    blocks: int = 6
    block_size: int = 1200
    window: int = 7200
    trees: int = 64
    seed: int = 42
    interval: int = 2
    drop: float = .05


@dataclass
class Forecast:
    X: pd.DataFrame
    market: pd.DataFrame
    y: pd.Series
    previous: pd.Series
    flat_price: pd.Series


def build_forecast(frame, task):
    """Row t has observed inputs through t, outcome at t+1 and known outcome at t."""
    if task not in TASKS or len(frame) < DAY + 2:
        raise ValueError("Unknown task or insufficient history")
    raw = frame[FEATURES].reset_index(drop=True)
    if not np.isfinite(raw.to_numpy()).all():
        raise ValueError("Missing or non-finite inputs would break the forecast horizon")
    market = raw[MONITORED_FEATURES]
    price = raw.nswprice
    threshold = price if task == "rise" else price.rolling(DAY).mean()
    # Slice away incomplete history and the final row with no next observation.
    valid = slice(DAY, -1)
    target = (price.shift(-1) > threshold).astype(int)
    previous = (price > threshold.shift(1)).astype(int)
    flat_price = (price > threshold).astype(int)

    # Trailing standardization cancels fixed positive affine scaling in ELEC2.
    history = market.rolling(DAY)
    scale = history.std(ddof=0).replace(0, np.nan)
    features = pd.concat([
        ((market - history.mean()) / scale).add_suffix("_level"),
        (market.diff() / scale).add_suffix("_change"),
        raw[["period", "day"]],
    ], axis=1).fillna(0)
    features["last_class"] = previous
    return Forecast(*(x.iloc[valid] for x in (features, market, target, previous, flat_price)))


def splits(n, cfg):
    """Use a one-row embargo so every label precedes the first prediction."""
    if cfg.interval < 1 or n < cfg.folds * cfg.blocks * cfg.block_size + cfg.window + 1:
        raise ValueError("Not enough rows for full training windows or invalid interval")
    cv = TimeSeriesSplit(n_splits=cfg.folds, test_size=cfg.blocks * cfg.block_size,
                         max_train_size=cfg.window, gap=1)
    return cv.split(range(n))


def should_fit(policy, block, since_fit, drift, loss, cfg):
    if policy == "scheduled":
        return block % cfg.interval == 0
    if since_fit < cfg.interval:
        return False
    return ((policy in ("drift", "combined") and drift)
            or (policy in ("performance", "combined") and loss))


def run_fold(data, test, policy, cfg):
    """Fit before a block. Only completed, embargoed rows may drive updates."""
    if policy not in POLICIES:
        raise ValueError(policy)
    if (len(test) != cfg.block_size * cfg.blocks or cfg.block_size < 2
            or test[0] <= cfg.window or not np.all(np.diff(test) == 1)):
        raise ValueError("Expected contiguous blocks with an embargoed training window")
    started, cpu = perf_counter(), process_time()
    detector = DriftDetector()
    scores, records = [], []
    best = None
    fitted = 0
    for block, ix in enumerate(np.split(test, cfg.blocks)):
        start = int(ix[0])
        cutoff = start - 1
        history = slice(cutoff - cfg.window, cutoff)
        drift = loss = False
        fit_time = monitor_time = 0.
        share = None
        if block and policy in ("drift", "performance", "combined"):
            t = perf_counter()
            if policy in ("drift", "combined"):
                report = detector.detect(reference, data.market.iloc[start-cfg.block_size:start])
                drift, share = report.dataset_drift_detected, report.drift_share
            if policy in ("performance", "combined"):
                # Omit the final prediction of the preceding block to keep the same embargo.
                truth = data.y.iloc[start-cfg.block_size:cutoff].to_numpy()
                accuracy = float(((scores[-1][:-1] >= .5) == truth).mean())
                best = accuracy if best is None else max(best, accuracy)
                loss = best - accuracy > cfg.drop + 1e-12
            monitor_time = perf_counter() - t

        fit = policy not in BASELINES and (not block or should_fit(
            policy, block, block - fitted, drift, loss, cfg))
        if fit:
            t = perf_counter()
            model = RandomForestClassifier(n_estimators=cfg.trees, max_depth=12,
                min_samples_leaf=2, random_state=cfg.seed, n_jobs=1)
            model.fit(data.X.iloc[history], data.y.iloc[history])
            reference = data.market.iloc[history]
            fitted, best = block, None
            fit_time = perf_counter() - t
        t = perf_counter()
        if policy == "persistence":
            prob = data.previous.iloc[ix].to_numpy(dtype=float)
        elif policy == "flat_price":
            prob = data.flat_price.iloc[ix].to_numpy(dtype=float)
        elif len(model.classes_) == 1:
            prob = np.full(len(ix), float(model.classes_[0]))
        else:
            prob = model.predict_proba(data.X.iloc[ix])[:, 1]
        predict_time = perf_counter() - t
        scores.append(prob)
        records.append(dict(block=block+1, first_origin=int(data.X.index[start]),
            last_origin=int(data.X.index[ix[-1]]), fit=fit,
            last_training_outcome=int(data.y.index[cutoff-1])+1 if fit else None,
            drift_share=share, performance_alarm=loss, fit_s=fit_time,
            monitor_s=monitor_time, predict_s=predict_time))
    return np.concatenate(scores), records, perf_counter()-started, process_time()-cpu


def metrics(y, prob):
    y, prob = np.asarray(y), np.asarray(prob)
    pred = (prob >= .5).astype(int)
    scores = dict(accuracy=float((pred == y).mean()), brier=brier_score_loss(y, prob),
                  log_loss=log_loss(y, np.clip(prob, 1e-6, 1-1e-6), labels=[0, 1]))
    if np.unique(y).size == 2:
        scores.update(roc_auc=roc_auc_score(y, prob), average_precision=average_precision_score(y, prob))
    precision, recall, f1, counts = precision_recall_fscore_support(
        y, pred, labels=[0, 1], average=None, zero_division=0)
    for c in (0, 1):
        scores.update({f"precision_{c}": precision[c], f"recall_{c}": recall[c],
                       f"f1_{c}": f1[c], f"support_{c}": counts[c]})
    scores["macro_f1"] = f1.mean()
    bins = []
    ids = np.minimum((prob * 10).astype(int), 9)
    for k in range(10):
        mask = ids == k
        if mask.any():
            bins.append(dict(bin=k, count=int(mask.sum()), mean_score=prob[mask].mean(),
                             observed_rate=y[mask].mean()))
    scores["ece"] = sum(b["count"] * abs(b["mean_score"]-b["observed_rate"]) for b in bins) / len(y)
    return scores, bins
