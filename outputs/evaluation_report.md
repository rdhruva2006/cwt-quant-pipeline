# CrowdWisdomTrading — Model Evaluation Report

Generated from `21` walk-forward folds (30d train / 7d test / 7d step), `4169` total out-of-sample predictions.

## Performance metrics

| Metric | Model-selected | Baseline (default permutation) |
|---|---|---|
| Total P&L | 380.380 | 954.580 |
| # Trades | 1114 | 733 |
| Win rate | 50.5% | 55.8% |
| Sharpe Ratio (annualized) | 2.278 | 6.879 |
| Sortino Ratio (annualized) | 4.037 | 13.330 |
| Max Drawdown | -191.940 | -75.300 |

## Methodology

- **Walk-forward validation**: 30-day trailing train window, 7-day test window, 7-day step; every prediction in the out-of-sample table is genuinely unseen by the model that produced it (see `docs/overfitting_notes.md`).
- **Model-selected portfolio**: for each (hour-of-day, weekday) cell, trades only the permutation with the highest mean *predicted* out-of-sample P&L; P&L reported here is the *realized* (actual) P&L of those trades.
- **Baseline**: always running the single permutation with the most total trades in the dataset (a proxy for "running one fixed default simulation").
- Sharpe/Sortino computed on **daily aggregated P&L**, annualized with √252. Max Drawdown is the largest peak-to-trough drop in cumulative P&L.

## Data & scope disclosure

This run used synthetic macro-calendar and trading-log data generated in-sandbox (no live Apify credentials / real CWT logs were available in this environment). See `README.md` for how to point the pipeline at real data.
