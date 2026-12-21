# Can drift tell us when to retrain?

The original ELEC2 label can be reconstructed by comparing the current price with
the preceding 48 readings. On the original 40,320 evaluation rows that rule made
zero mistakes. It uses price history the deployed classifier does not see. I
kept this benchmark as a monitoring demo and built a separate forecasting study.

## What a prediction means

Assume that prices, demand and transfers through interval t have been published.
One interval is 30 minutes. There are two binary questions.

* **Rise** asks whether the price at t+1 exceeds the price at t. Ties count as
  no rise, which matters because about 15% of consecutive prices are equal.
* **Above mean** asks whether the price at t+1 exceeds the mean of the 48
  observations ending at t. The reference level is known when predicting.

Neither experiment reads the original target as a feature or outcome. Each
model sees calendar fields, the last resolved class, and the levels and
one-step changes in five market variables standardized using the trailing
48 observations. A constant window gives zero for that signal. The source
already contains normalized values. Trailing standardization cancels fixed
positive affine scaling, but cannot verify the provider's original preprocessing
or publication delays. The simulation assumes no revisions or delayed feeds.

## Evaluation protocol

I used the 45,312 rows in their supplied order. The first 48 rows establish
history and the final row has no future outcome. Five rolling-origin folds
evaluate the last 36,000 forecast origins exactly once per task and policy.
Each fold starts fresh with 7,200 training examples and scores six successive
blocks of 1,200. A one-row gap keeps the latest training outcome strictly
earlier than the first forecast origin. Later folds can train on earlier
folds once their outcomes are known.

This is a sequence of one-step forecasts. Within a block each prediction
can use observations through that time. Model weights change only at block
boundaries. All learned policies use the same 64-tree random forest, seed 42,
maximum depth 12, minimum leaf size 2 and decision threshold 0.5. A refit
uses the most recent 7,200 eligible rows and immediately replaces the prior
forest. This isolates the trigger from the deployed two-batch promotion rule.

| Policy | Rule |
| --- | --- |
| Persistence | Repeat the last observed class for that task. |
| Flat price | Assume the next price equals the latest price. This always predicts no rise for the rise task. |
| Frozen | Fit once per fold and keep the model for all six blocks. |
| Scheduled | Refit before blocks 3 and 5 of each fold. |
| Drift | Compare the previous block of five market inputs against the current training window. Refit if at least three shift. |
| Performance | Refit when the previous block's accuracy falls more than five percentage points below the best block since fitting. |
| Combined | Refit when either trigger fires. |

Adaptive policies wait at least two blocks between fits. The performance
check excludes the last outcome of the preceding block to respect the gap.
The drift detector uses a KS test for continuous inputs and chi-square for
low-cardinality inputs, with p below 0.05 and PSI at least 0.10. The policies
have the same maximum of two refits per fold. They can use fewer.

## Reading the measurements

Macro F1 gives equal weight to the two classes. Scores pool all out-of-fold
predictions. The fold file also shows variability over time. Brier score
measures mean squared probability error. Expected calibration error (ECE)
is the count-weighted absolute gap between mean predicted probability and
observed frequency in ten equal-width bins. Lower is better for both.
Persistence rules output hard 0/1 scores, so their calibration metrics treat
them as fully confident. Log loss clips scores to [0.000001, 0.999999].

CPU and elapsed times cover fitting, monitoring and prediction on one
machine with one forest worker. They exclude shared feature preparation,
report generation and metric calculation. Timings are approximate, especially
for trivial rules, and do not measure HTTP latency or cloud costs.

## Results

### Next price rises

| Policy | Accuracy | Macro F1 | Recall 0 | Recall 1 | Brier | ECE | Refits | Wall seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| persistence | 54.66% | 0.5336 | 61.14% | 45.57% | 0.4534 | 0.4534 | 0 | 0.003 |
| flat_price | 58.35% | 0.3685 | 100.00% | 0.00% | 0.4165 | 0.4165 | 0 | 0.003 |
| frozen | 68.07% | 0.6488 | 84.16% | 45.54% | 0.2083 | 0.0223 | 0 | 3.129 |
| scheduled | 69.29% | 0.6673 | 83.14% | 49.88% | 0.2019 | 0.0156 | 10 | 8.656 |
| drift | 69.10% | 0.6653 | 82.96% | 49.68% | 0.2031 | 0.0154 | 8 | 10.826 |
| performance | 68.36% | 0.6525 | 84.22% | 46.14% | 0.2065 | 0.0184 | 3 | 4.996 |
| combined | 69.26% | 0.6670 | 83.09% | 49.87% | 0.2024 | 0.0164 | 9 | 10.926 |

### Next price exceeds the trailing average

| Policy | Accuracy | Macro F1 | Recall 0 | Recall 1 | Brier | ECE | Refits | Wall seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| persistence | 85.78% | 0.8545 | 87.66% | 83.23% | 0.1422 | 0.1422 | 0 | 0.003 |
| flat_price | 85.78% | 0.8545 | 87.48% | 83.48% | 0.1422 | 0.1422 | 0 | 0.003 |
| frozen | 86.21% | 0.8583 | 89.02% | 82.38% | 0.1048 | 0.0168 | 0 | 3.012 |
| scheduled | 86.25% | 0.8589 | 88.78% | 82.81% | 0.1027 | 0.0135 | 10 | 8.658 |
| drift | 86.24% | 0.8587 | 88.74% | 82.84% | 0.1032 | 0.0138 | 8 | 10.492 |
| performance | 86.24% | 0.8586 | 89.01% | 82.47% | 0.1046 | 0.0169 | 1 | 3.710 |
| combined | 86.24% | 0.8587 | 88.74% | 82.84% | 0.1032 | 0.0138 | 8 | 10.382 |

## What the results support

* **Rise is the harder task.** The best pooled macro F1 was 0.6673 for
  scheduled refits. At the fixed threshold the model missed just over half
  of actual rises. Even the flat-price rule scores 58.35% accuracy by
  always choosing the negative class, which is why both recalls matter.
* **The drift policy saved two fits but cost more overall.** For price
  direction, about 2.48 seconds went into drift checks alone. The scheduled
  and drift policies had identical macro F1 in four of five folds. Their
  narrow pooled difference came from the first fold. These results do not
  establish a reliable advantage for either strategy.
* **Above-mean labels persist.** Repeating the previous class already got
  85.78% accuracy. Scheduled retraining improved accuracy by about 0.47
  percentage points. A frozen forest was close at 86.21%. On the third fold
  the frozen forest beat both scheduled and drift refits on macro F1.
* **Calibration depends on the metric.** Scheduled refits had the lowest
  Brier score on both tasks. Drift alone had marginally lower ECE for rise.
  The measured ECE describes these ten bins and does not guarantee future
  reliability. No post-hoc calibrator was fitted.

For these data, I would use scheduled retraining as a reference for price
direction and keep a frozen forest as a low-cost alternative for above-mean.
The evidence does not justify claiming drift-triggered refits win. The study
covers one historical market, one seed and a fixed cadence. It measures
classification quality and runtime, not financial value. Additional datasets
and independent time periods would be needed to assess generalization.

## Reproduction and evidence

From the repository root with the pinned environment active, run

```sh
python -m scripts.download_data
python -m experiments.forecast
python -m pytest -q
```

The default output goes to `artifacts/forecast/`. For the original current-price
audit, run `python -m experiments.review_baselines` after the original local
experiment has populated `.local/reports`. That audit uses a different target,
window and forest configuration. Its metrics cannot be compared directly.

* [Run metadata and data checksum](../reports/forecast/run.json)
* [Pooled scores, both classes, CPU and wall time](../reports/forecast/summary.csv)
* [Out-of-fold metrics](../reports/forecast/folds.csv)
* [Per-block fit decisions, drift and cost](../reports/forecast/blocks.csv)
* [Reliability bins and observed frequencies](../reports/forecast/calibration.csv)
