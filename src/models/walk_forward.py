"""
Walk-forward validated model that predicts expected per-trade P&L for each
strategy permutation.

Train window = 30 days, test window = 7 days, step = 7 days. The model is
refit from scratch every fold on the trailing 30-day window ONLY, and every
prediction stored is a genuine out-of-sample prediction on data the model
never saw (see docs/overfitting_notes.md).
"""
from __future__ import annotations

import datetime as dt
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.features.build_features import FEATURE_COLUMNS


def _encode_permutation(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    dummies = pd.get_dummies(df["permutation_id"], prefix="perm")
    df = pd.concat([df, dummies], axis=1)
    return df, list(dummies.columns)


def walk_forward_predict(
    feature_df: pd.DataFrame,
    train_days: int = 30,
    test_days: int = 7,
    step_days: int = 7,
    min_train_rows: int = 50,
) -> pd.DataFrame:
    df = feature_df.copy().sort_values("timestamp_utc").reset_index(drop=True)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df, perm_cols = _encode_permutation(df)

    feature_cols = FEATURE_COLUMNS + perm_cols + [c for c in df.columns if c.startswith("last_event_") and c not in ("last_event_category",)]
    feature_cols = list(dict.fromkeys(feature_cols))  # de-dup preserving order

    start = df["timestamp_utc"].min().normalize()
    end = df["timestamp_utc"].max().normalize() + pd.Timedelta(days=1)

    fold_records = []
    fold_num = 0
    cursor = start
    while cursor + pd.Timedelta(days=train_days + test_days) <= end:
        train_start = cursor
        train_end = cursor + pd.Timedelta(days=train_days)
        test_end = train_end + pd.Timedelta(days=test_days)

        train_mask = (df["timestamp_utc"] >= train_start) & (df["timestamp_utc"] < train_end)
        test_mask = (df["timestamp_utc"] >= train_end) & (df["timestamp_utc"] < test_end)

        train_df = df[train_mask]
        test_df = df[test_mask]

        if len(train_df) >= min_train_rows and len(test_df) > 0:
            fold_num += 1
            model = XGBRegressor(
                n_estimators=150,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                objective="reg:squarederror",
                random_state=42,
                n_jobs=2,
            )
            X_train, y_train = train_df[feature_cols], train_df["pnl"]
            X_test = test_df[feature_cols]

            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            fold_out = test_df[[
                "trade_id", "timestamp_utc", "account_id", "permutation_id",
                "hour_of_day", "day_of_week", "pnl",
            ]].copy()
            fold_out["predicted_pnl"] = preds
            fold_out["fold"] = fold_num
            fold_out["train_start"] = train_start
            fold_out["train_end"] = train_end
            fold_out["test_end"] = test_end
            fold_records.append(fold_out)

        cursor += pd.Timedelta(days=step_days)

    if not fold_records:
        raise RuntimeError("No walk-forward folds produced — check date range / min_train_rows.")

    oos = pd.concat(fold_records, ignore_index=True)
    print(f"[model] walk-forward complete: {fold_num} folds, "
          f"{len(oos)} out-of-sample predictions "
          f"(train={train_days}d / test={test_days}d / step={step_days}d)")
    return oos
