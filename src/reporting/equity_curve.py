"""
Equity curve: cumulative ACTUAL P&L of a portfolio that, in each
out-of-sample hour/weekday cell, trades only the model-recommended
permutation, versus a naive baseline that always runs a single default
permutation (the one with the most total trades, as a stand-in for "the
strategy you'd run without any ML").

Both curves are built purely from realized (actual) trade P&L in the
out-of-sample set — never from in-sample or predicted P&L — so this is a
fair backtest-of-the-recommendation, not a restatement of the model's own
predictions.
"""
from __future__ import annotations

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.reporting.matrix_output import build_recommendation_matrix


def build_equity_curves(oos: pd.DataFrame) -> pd.DataFrame:
    rec_matrix = build_recommendation_matrix(oos)
    rec_lookup = {
        (row.day_of_week, row.hour_of_day): row.permutation_id for row in rec_matrix.itertuples()
    }

    df = oos.copy()
    df["recommended_perm"] = df.apply(
        lambda r: rec_lookup.get((r["day_of_week"], r["hour_of_day"])), axis=1
    )
    df["is_model_selected"] = df["permutation_id"] == df["recommended_perm"]

    baseline_perm = df["permutation_id"].value_counts().idxmax()
    df["is_baseline"] = df["permutation_id"] == baseline_perm

    model_trades = df[df["is_model_selected"]].sort_values("timestamp_utc")
    baseline_trades = df[df["is_baseline"]].sort_values("timestamp_utc")

    model_curve = model_trades[["timestamp_utc", "pnl"]].copy()
    model_curve["cum_pnl"] = model_curve["pnl"].cumsum()
    model_curve["series"] = "model_selected"

    baseline_curve = baseline_trades[["timestamp_utc", "pnl"]].copy()
    baseline_curve["cum_pnl"] = baseline_curve["pnl"].cumsum()
    baseline_curve["series"] = "baseline_default"

    combined = pd.concat([model_curve, baseline_curve], ignore_index=True)
    print(f"[reporting] baseline permutation = {baseline_perm}; "
          f"model-selected trades = {len(model_trades)}, baseline trades = {len(baseline_trades)}")
    return combined


def plot_equity_curve(combined: pd.DataFrame, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    for series, g in combined.groupby("series"):
        ax.plot(pd.to_datetime(g["timestamp_utc"]), g["cum_pnl"], label=series)
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative P&L")
    ax.set_title("Equity curve: model-selected permutation vs. baseline default")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[reporting] saved equity curve -> {out_path}")
