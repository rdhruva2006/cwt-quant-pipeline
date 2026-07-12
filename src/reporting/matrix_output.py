"""
Matrix output generator: for each (hour-of-day, day-of-week) cell, pick the
strategy permutation with the highest mean PREDICTED (out-of-sample) P&L,
and render a heatmap. Also returns the predicted-vs-actual comparison table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WEEKDAY_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def build_recommendation_matrix(oos: pd.DataFrame) -> pd.DataFrame:
    """Best (highest mean predicted P&L) permutation per hour x weekday cell."""
    grouped = (
        oos.groupby(["day_of_week", "hour_of_day", "permutation_id"])["predicted_pnl"]
        .mean()
        .reset_index()
    )
    idx = grouped.groupby(["day_of_week", "hour_of_day"])["predicted_pnl"].idxmax()
    best = grouped.loc[idx].reset_index(drop=True)
    return best


def build_pred_vs_actual_table(oos: pd.DataFrame) -> pd.DataFrame:
    """Predicted vs actual P&L aggregated per hour slot (across all permutations)."""
    table = (
        oos.groupby("hour_of_day")
        .agg(
            predicted_pnl_mean=("predicted_pnl", "mean"),
            actual_pnl_mean=("pnl", "mean"),
            n_trades=("pnl", "size"),
        )
        .reset_index()
        .sort_values("hour_of_day")
    )
    return table


def plot_matrix_heatmap(best_matrix: pd.DataFrame, out_path: str) -> None:
    perms = sorted(best_matrix["permutation_id"].unique())
    perm_to_int = {p: i for i, p in enumerate(perms)}

    grid_score = np.full((7, 24), np.nan)
    grid_perm = np.full((7, 24), -1)

    for _, row in best_matrix.iterrows():
        d, h = int(row["day_of_week"]), int(row["hour_of_day"])
        grid_score[d, h] = row["predicted_pnl"]
        grid_perm[d, h] = perm_to_int[row["permutation_id"]]

    fig, ax = plt.subplots(figsize=(14, 5))
    im = ax.imshow(grid_score, aspect="auto", cmap="RdYlGn")
    ax.set_xticks(range(24))
    ax.set_xticklabels(range(24))
    ax.set_yticks(range(7))
    ax.set_yticklabels(WEEKDAY_LABELS)
    ax.set_xlabel("Hour of day (UTC)")
    ax.set_ylabel("Day of week")
    ax.set_title("Recommended simulation permutation by hour/weekday\n(color = predicted mean P&L, label = permutation)")

    for d in range(7):
        for h in range(24):
            if grid_perm[d, h] >= 0:
                label = perms[grid_perm[d, h]].replace("perm_", "P")
                ax.text(h, d, label, ha="center", va="center", fontsize=7, color="black")

    fig.colorbar(im, ax=ax, label="Predicted mean P&L")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[reporting] saved matrix heatmap -> {out_path}")
