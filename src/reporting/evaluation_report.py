"""
Computes Sharpe Ratio, Sortino Ratio, and Max Drawdown for both the
model-selected and baseline P&L streams, and writes a Markdown evaluation
report.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _daily_returns(trades: pd.DataFrame) -> pd.Series:
    trades = trades.copy()
    trades["date"] = pd.to_datetime(trades["timestamp_utc"]).dt.date
    return trades.groupby("date")["pnl"].sum()


def sharpe_ratio(daily_pnl: pd.Series, periods_per_year: int = 252) -> float:
    if daily_pnl.std(ddof=0) == 0 or len(daily_pnl) < 2:
        return float("nan")
    return float(daily_pnl.mean() / daily_pnl.std(ddof=0) * np.sqrt(periods_per_year))


def sortino_ratio(daily_pnl: pd.Series, periods_per_year: int = 252) -> float:
    downside = daily_pnl[daily_pnl < 0]
    downside_std = downside.std(ddof=0)
    if downside_std == 0 or np.isnan(downside_std) or len(daily_pnl) < 2:
        return float("nan")
    return float(daily_pnl.mean() / downside_std * np.sqrt(periods_per_year))


def max_drawdown(cum_pnl: pd.Series) -> float:
    running_max = cum_pnl.cummax()
    drawdown = cum_pnl - running_max
    return float(drawdown.min())


def compute_metrics(combined_curve: pd.DataFrame) -> dict:
    metrics = {}
    for series, g in combined_curve.groupby("series"):
        g = g.sort_values("timestamp_utc")
        daily = _daily_returns(g)
        cum = g["cum_pnl"].reset_index(drop=True)
        metrics[series] = {
            "total_pnl": float(g["pnl"].sum()),
            "n_trades": int(len(g)),
            "win_rate": float((g["pnl"] > 0).mean()) if len(g) else float("nan"),
            "sharpe_ratio": sharpe_ratio(daily),
            "sortino_ratio": sortino_ratio(daily),
            "max_drawdown": max_drawdown(cum),
        }
    return metrics


def write_markdown_report(metrics: dict, oos_meta: dict, out_path: str) -> None:
    lines = []
    lines.append("# CrowdWisdomTrading — Model Evaluation Report\n")
    lines.append(f"Generated from `{oos_meta.get('n_folds')}` walk-forward folds "
                 f"({oos_meta.get('train_days')}d train / {oos_meta.get('test_days')}d test / "
                 f"{oos_meta.get('step_days')}d step), "
                 f"`{oos_meta.get('n_oos_predictions')}` total out-of-sample predictions.\n")

    lines.append("## Performance metrics\n")
    lines.append("| Metric | Model-selected | Baseline (default permutation) |")
    lines.append("|---|---|---|")
    ms = metrics.get("model_selected", {})
    bl = metrics.get("baseline_default", {})
    for key, label in [
        ("total_pnl", "Total P&L"),
        ("n_trades", "# Trades"),
        ("win_rate", "Win rate"),
        ("sharpe_ratio", "Sharpe Ratio (annualized)"),
        ("sortino_ratio", "Sortino Ratio (annualized)"),
        ("max_drawdown", "Max Drawdown"),
    ]:
        v_ms = ms.get(key, float("nan"))
        v_bl = bl.get(key, float("nan"))
        if key == "win_rate":
            v_ms, v_bl = f"{v_ms:.1%}", f"{v_bl:.1%}"
        elif isinstance(v_ms, float):
            v_ms, v_bl = f"{v_ms:.3f}", f"{v_bl:.3f}"
        lines.append(f"| {label} | {v_ms} | {v_bl} |")

    lines.append("\n## Methodology\n")
    lines.append("- **Walk-forward validation**: 30-day trailing train window, 7-day test "
                 "window, 7-day step; every prediction in the out-of-sample table is genuinely "
                 "unseen by the model that produced it (see `docs/overfitting_notes.md`).")
    lines.append("- **Model-selected portfolio**: for each (hour-of-day, weekday) cell, trades "
                 "only the permutation with the highest mean *predicted* out-of-sample P&L; "
                 "P&L reported here is the *realized* (actual) P&L of those trades.")
    lines.append("- **Baseline**: always running the single permutation with the most total "
                 "trades in the dataset (a proxy for \"running one fixed default simulation\").")
    lines.append("- Sharpe/Sortino computed on **daily aggregated P&L**, annualized with "
                 "√252. Max Drawdown is the largest peak-to-trough drop in cumulative P&L.")

    lines.append("\n## Data & scope disclosure\n")
    lines.append("This run used synthetic macro-calendar and trading-log data generated "
                 "in-sandbox (no live Apify credentials / real CWT logs were available in this "
                 "environment). See `README.md` for how to point the pipeline at real data.")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[reporting] saved evaluation report -> {out_path}")
