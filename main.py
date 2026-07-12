"""
End-to-end pipeline runner.

    python main.py

Executes: macro ingestion -> DB storage -> feature engineering ->
walk-forward model training -> matrix heatmap -> equity curve ->
evaluation report. Prints progress at each stage.
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

from src.ingestion import db
from src.features.build_features import build_feature_table
from src.models.walk_forward import walk_forward_predict
from src.reporting.matrix_output import (
    build_recommendation_matrix,
    build_pred_vs_actual_table,
    plot_matrix_heatmap,
)
from src.reporting.equity_curve import build_equity_curves, plot_equity_curve
from src.reporting.evaluation_report import compute_metrics, write_markdown_report

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
DB_PATH = os.path.join(OUTPUT_DIR, "cwt.db")
DAYS = 180


def main():
    t0 = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("STAGE 1: Macro event ingestion (Apify or synthetic fallback)")
    print("=" * 70)
    conn = db.get_connection(DB_PATH)
    macro_events = db.ingest_macro_events(conn, days=DAYS)

    print("\n" + "=" * 70)
    print("STAGE 1b: Trading log ingestion")
    print("=" * 70)
    raw_logs = db.load_trading_logs(conn, macro_events, days=DAYS)

    print("\n" + "=" * 70)
    print("STAGE 2: Feature engineering (dedup, filtering, time + macro features)")
    print("=" * 70)
    feature_df = build_feature_table(raw_logs, macro_events, dedup_window_ms=500)
    feature_df.to_sql("features", conn, if_exists="replace", index=False)
    conn.commit()

    print("\n" + "=" * 70)
    print("STAGE 3: Walk-forward model training & out-of-sample prediction")
    print("=" * 70)
    oos = walk_forward_predict(feature_df, train_days=30, test_days=7, step_days=7)
    oos_csv_path = os.path.join(OUTPUT_DIR, "oos_predictions.csv")
    oos.to_csv(oos_csv_path, index=False)
    oos.drop(columns=[c for c in ["train_start", "train_end", "test_end"] if c in oos.columns]) \
        .to_sql("oos_predictions", conn, if_exists="replace", index=False)
    conn.commit()

    print("\n" + "=" * 70)
    print("STAGE 4: Matrix output (recommendation heatmap)")
    print("=" * 70)
    rec_matrix = build_recommendation_matrix(oos)
    pred_vs_actual = build_pred_vs_actual_table(oos)
    pred_vs_actual.to_csv(os.path.join(OUTPUT_DIR, "pred_vs_actual_by_hour.csv"), index=False)
    plot_matrix_heatmap(rec_matrix, os.path.join(OUTPUT_DIR, "matrix_heatmap.png"))

    print("\n" + "=" * 70)
    print("STAGE 4b: Equity curve (model-selected vs baseline)")
    print("=" * 70)
    combined_curve = build_equity_curves(oos)
    plot_equity_curve(combined_curve, os.path.join(OUTPUT_DIR, "equity_curve.png"))

    print("\n" + "=" * 70)
    print("STAGE 5: Evaluation report (Sharpe / Sortino / Max Drawdown)")
    print("=" * 70)
    metrics = compute_metrics(combined_curve)
    oos_meta = {
        "n_folds": int(oos["fold"].nunique()),
        "train_days": 30,
        "test_days": 7,
        "step_days": 7,
        "n_oos_predictions": len(oos),
    }
    write_markdown_report(metrics, oos_meta, os.path.join(OUTPUT_DIR, "evaluation_report.md"))

    conn.close()
    print("\n" + "=" * 70)
    print(f"PIPELINE COMPLETE in {time.time() - t0:.1f}s. Artifacts in: {OUTPUT_DIR}")
    print("=" * 70)
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"  - {f}")


if __name__ == "__main__":
    main()
