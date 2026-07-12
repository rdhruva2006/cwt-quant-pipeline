# Notes on avoiding the three kinds of overfitting

Following the assignment's reading list (Rob Carver's "three kinds of overfitting",
walk-forward validation writeups, and the Kaggle backtesting-CV notebook), this
pipeline explicitly defends against:

1. **Classic in-sample overfitting** — fitting noise instead of signal.
   *Defense*: shallow XGBoost trees (`max_depth<=4`), `n_estimators` capped, and
   early-stopping-style small learning rate; each fold refits fresh so the model never
   sees more than 30 days of history at once, which bounds capacity relative to data.

2. **Look-ahead bias / data leakage** — using information not yet available at
   decision time.
   *Defense*: (a) all macro-proximity features are computed as
   `time_since_last_release` using only events with `release_time <= trade_time`;
   (b) walk-forward split guarantees the test fold's timestamps are strictly after the
   train fold's; (c) the feature builder never merges on the *next* event, only the
   most recent past event.

3. **Selection bias from choosing "the best" strategy after seeing the results**
   (a.k.a. backtest overfitting / trying many permutations until one looks good).
   *Defense*: the matrix output selects a permutation per hour/weekday cell using only
   the model's *out-of-sample* fold predictions — never in-sample P&L — so a
   permutation is only recommended if it generalized to unseen weeks. The equity curve
   is likewise built purely from the out-of-sample prediction stream, not from
   re-running the "winning" permutation on the same data used to pick it.

## Walk-forward schedule

```
day:      0        30       37       44       51  ...
          |--train--|--test--|
                    |--train--|--test--|
                              |--train--|--test--|
```

Train window = 30 days, test window = 7 days, step = 7 days (non-overlapping test
folds tile the full 180-day history). Any fold with fewer than a minimum number of
trades is skipped rather than force-fit.
