import numpy as np
import pandas as pd
import pytest

from src.data.loader import FEATURES
from src.pipeline.forecast import (
    Config, TASKS, POLICIES, build_forecast, splits, should_fit, run_fold, metrics,
)


@pytest.fixture
def frame():
    df = pd.DataFrame(np.random.default_rng(123).random((500, len(FEATURES))), columns=FEATURES)
    df["target"] = 1
    return df


CFG = Config(folds=3, blocks=4, block_size=20, window=100, trees=3)


@pytest.mark.parametrize("task", TASKS)
def test_target_and_persistence_alignment(frame, task):
    d = build_forecast(frame, task)
    assert d.X.index.tolist() == list(range(48, 499))
    price = frame.nswprice
    for t in (48, 70, 498):
        threshold = price[t] if task == "rise" else price.iloc[t-47:t+1].mean()
        assert d.y[t] == int(price[t+1] > threshold)
    np.testing.assert_array_equal(d.previous.iloc[1:], d.y.iloc[:-1])
    assert "target" not in d.X
    if task == "rise":
        assert d.flat_price.sum() == 0
    else:
        assert d.flat_price.loc[48] == int(price[48] > price.iloc[1:49].mean())


@pytest.mark.parametrize("task", TASKS)
def test_future_changes_cannot_affect_features(frame, task):
    before = build_forecast(frame, task)
    frame.loc[201:, FEATURES] = 1234
    frame["target"] = 0
    after = build_forecast(frame, task)
    pd.testing.assert_frame_equal(before.X.loc[:200], after.X.loc[:200])
    pd.testing.assert_series_equal(before.y.loc[:199], after.y.loc[:199])


def test_missing_rows_fail_instead_of_shortening_horizon(frame):
    frame.loc[202, "nswprice"] = np.nan
    with pytest.raises(ValueError, match="horizon"):
        build_forecast(frame, "rise")


def test_walk_forward_boundaries(frame):
    data = build_forecast(frame, "rise")
    indices = []
    for train, test in splits(len(data.X), CFG):
        assert train[-1] + 1 < test[0]
        assert len(train) == CFG.window
        indices.extend(test)
    assert indices == list(range(len(data.X)-240, len(data.X)))
    with pytest.raises(ValueError):
        splits(340, CFG)


@pytest.mark.parametrize("policy", POLICIES)
def test_predictions_and_actions_are_causal(frame, policy):
    d = build_forecast(frame, "above_mean")
    _, test = next(splits(len(d.X), CFG))
    prob, events, *_ = run_fold(d, test, policy, CFG)
    # Change all observations after the first origin of block 3.
    cutoff = d.X.index[test[40]]
    frame.loc[cutoff+1:, FEATURES] = -123
    alt = build_forecast(frame, "above_mean")
    other, replay, *_ = run_fold(alt, test, policy, CFG)
    np.testing.assert_array_equal(prob[:41], other[:41])
    assert [e["fit"] for e in events[:3]] == [e["fit"] for e in replay[:3]]
    assert all(e["last_training_outcome"] < e["first_origin"] for e in events if e["fit"])
    if policy == "scheduled":
        assert [e["fit"] for e in events] == [True, False, True, False]


def test_trigger_isolation():
    assert should_fit("drift", 3, 2, True, False, CFG)
    assert not should_fit("performance", 3, 2, True, False, CFG)
    assert should_fit("performance", 3, 2, False, True, CFG)
    assert not should_fit("drift", 3, 2, False, True, CFG)
    assert not should_fit("combined", 3, 1, True, True, CFG)
    assert should_fit("combined", 3, 2, False, True, CFG)
    assert not should_fit("frozen", 3, 3, True, True, CFG)


def test_calibration_and_class_counts():
    result, bins = metrics([0, 0, 1, 1], [0, .5, .5, 1])
    assert result["brier"] == .125
    assert result["ece"] == 0
    assert result["recall_0"] == .5 and result["recall_1"] == 1
    assert [b["count"] for b in bins] == [1, 2, 1]
    assert np.isfinite(metrics([1, 1], [0, 0])[0]["log_loss"])
