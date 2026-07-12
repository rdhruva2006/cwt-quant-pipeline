# CrowdWisdomTrading — Quant Data Science Intern Assessment

A Python pipeline that ingests macroeconomic event data and historical trading logs,
engineers time/macro-proximity features, trains an XGBoost model under a strict
**walk-forward validation** scheme to pick the best strategy permutation per
hour-of-day / day-of-week cell, and reports performance (Sharpe, Sortino, Max Drawdown)
versus a naive baseline.

## ⚠️ Important disclosure about data sources

This sandbox has **no network access to apify.com** and **no real CrowdWisdomTrading
trading logs**. To deliver a fully working, end-to-end, *runnable* pipeline rather than
an empty scaffold, the pipeline ships with:

1. A real **Apify scraper module** (`src/ingestion/apify_macro_scraper.py`) written
   against the `apify-client` SDK, structured exactly as you'd run it in production
   against a macro-calendar actor (e.g. `qL7bxs8dqjdcW6Y5m`-style calendar actors on
   the Apify Store). It requires `APIFY_API_TOKEN` and `APIFY_ACTOR_ID` env vars.
2. A **synthetic data generator** (`src/ingestion/synthetic_data.py`) that is used
   automatically as a fallback whenever no Apify token is set, so the pipeline can be
   graded/run immediately. It produces statistically realistic macro events (CPI, FOMC,
   NFP with actual/forecast surprise) and trading logs (multiple simulation
   permutations, with a true-but-noisy dependence on time-of-day and macro surprise, so
   the ML step has real signal to find).

Swap in real credentials and real trading logs and the rest of the pipeline (DB,
features, walk-forward model, matrix, equity curve, report) works unmodified — the
interfaces (`ingest_macro_events()`, `load_trading_logs()`) are the seams.

## Pipeline stages (`src/`)

| Stage | Module | Description |
|---|---|---|
| 1. Macro ingestion | `ingestion/apify_macro_scraper.py`, `ingestion/synthetic_data.py` | Scrape/generate 180 days of CPI/FOMC/NFP events with UTC timestamps, actual & forecast values |
| 1. Storage | `ingestion/db.py` | SQLite schema + load functions for `macro_events` and `trading_logs` |
| 2. Feature engineering | `features/build_features.py` | Dedup (500ms grouping), account filtering, weekday/hour, time-since-last-macro-event, forecast-vs-actual surprise z-score |
| 3. Modeling | `models/walk_forward.py` | XGBoost regressor predicting per-trade P&L, wrapped in a walk-forward (30d train / 7d test, slide 7d) harness with **zero look-ahead** |
| 4. Matrix output | `reporting/matrix_output.py` | Heatmap (hour × weekday) of the model-recommended permutation, plus predicted-vs-actual P&L table |
| 4. Equity curve | `reporting/equity_curve.py` | Cumulative equity: model-selected permutation vs. single-default baseline |
| Evaluation report | `reporting/evaluation_report.py` | Sharpe, Sortino, Max Drawdown, hit rate — Markdown report |

## How to run

```bash
pip install -r requirements.txt
python main.py
```

Outputs land in `outputs/`:
- `cwt.db` — SQLite database (macro_events, trading_logs, features, oos_predictions)
- `matrix_heatmap.png` — best permutation per hour/weekday
- `equity_curve.png` — model-selected vs baseline
- `evaluation_report.md` — Sharpe/Sortino/MaxDD + methodology notes
- `oos_predictions.csv` — full out-of-sample predicted-vs-actual table

## Design notes on the "Crucial Rule" (walk-forward validation)

- Train window: 30 calendar days. Test window: 7 calendar days. Step: 7 days (rolling,
  non-overlapping test folds).
- All features (macro surprise, time-since-event) are computed using **only
  information available as of the trade's timestamp** — no future macro releases leak
  into past feature rows.
- The model is refit from scratch each fold on the trailing 30-day window only; test
  folds are concatenated to build the full out-of-sample prediction table, so every
  point in `oos_predictions.csv` is a genuine out-of-sample prediction.
- See `docs/overfitting_notes.md` for how this design avoids the three classic
  overfitting failure modes (in-sample bias, look-ahead, and selection bias from
  choosing the "best" permutation after the fact), following the reading list in the
  assignment brief.

## Repo layout
```
cwt-quant-pipeline/
├── main.py                    # orchestrates the full pipeline
├── requirements.txt
├── README.md
├── docs/
│   └── overfitting_notes.md
├── src/
│   ├── ingestion/
│   │   ├── apify_macro_scraper.py
│   │   ├── synthetic_data.py
│   │   └── db.py
│   ├── features/
│   │   └── build_features.py
│   ├── models/
│   │   └── walk_forward.py
│   └── reporting/
│       ├── matrix_output.py
│       ├── equity_curve.py
│       └── evaluation_report.py
└── outputs/                   # generated artifacts (git-ignored except .gitkeep)
```

## Remaining items for a real submission (not producible in this environment)

- **Apify token + actor ID**: set `APIFY_API_TOKEN` / `APIFY_ACTOR_ID` and the scraper
  in `apify_macro_scraper.py` will pull real data instead of the synthetic fallback.
- **Real trading logs**: replace `synthetic_data.generate_trading_logs()` with your
  CSV/DB loader in `ingestion/db.py::load_trading_logs()`.
- **GitHub/GitLab repo link**: push this folder and share the URL.
- **Demo video**: screen-record `python main.py` executing end-to-end.
