"""
Feature engineering & data preparation.

- Deduplicates near-duplicate ticks (same account/permutation/price within a
  500ms window) which commonly arise from exchange/broker log double-sends.
- Account-level filtering hook (drop test/demo accounts).
- Time-based features: hour-of-day, day-of-week, is_month_end.
- Macro-proximity features computed strictly causally (only events with
  event_time_utc <= trade timestamp are used) to avoid look-ahead leakage:
    - hours_since_last_macro_event
    - last_event_category (one-hot)
    - last_event_surprise_z (forecast-vs-actual discrepancy, standardized)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def dedup_trades(logs: pd.DataFrame, window_ms: int = 500) -> pd.DataFrame:
    """Collapse trades from the same account+permutation+direction+price that
    land within `window_ms` of each other into a single trade (keep the first)."""
    df = logs.copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values(["account_id", "permutation_id", "timestamp_utc"]).reset_index(drop=True)

    keep_mask = np.ones(len(df), dtype=bool)
    grp_cols = ["account_id", "permutation_id", "direction", "price"]
    last_seen = {}
    for i, row in df.iterrows():
        key = tuple(row[c] for c in grp_cols)
        ts = row["timestamp_utc"]
        prev_ts = last_seen.get(key)
        if prev_ts is not None and (ts - prev_ts).total_seconds() * 1000 <= window_ms:
            keep_mask[i] = False
        else:
            last_seen[key] = ts
    deduped = df[keep_mask].reset_index(drop=True)
    print(f"[features] dedup: {len(df)} -> {len(deduped)} rows "
          f"({len(df) - len(deduped)} near-duplicate ticks removed)")
    return deduped


def filter_accounts(logs: pd.DataFrame, exclude_accounts: list[str] | None = None) -> pd.DataFrame:
    if not exclude_accounts:
        return logs
    return logs[~logs["account_id"].isin(exclude_accounts)].reset_index(drop=True)


def add_time_features(logs: pd.DataFrame) -> pd.DataFrame:
    df = logs.copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df["hour_of_day"] = df["timestamp_utc"].dt.hour
    df["day_of_week"] = df["timestamp_utc"].dt.dayofweek  # 0=Mon
    df["is_month_end"] = df["timestamp_utc"].dt.is_month_end.astype(int)
    return df


def add_macro_proximity_features(logs: pd.DataFrame, macro_events: pd.DataFrame) -> pd.DataFrame:
    """For each trade, find the most recent macro event with
    event_time_utc <= trade timestamp (strictly causal — no leakage) and
    attach hours-since-event, category, and standardized surprise."""
    df = logs.copy()
    events = macro_events.copy()
    events["event_time_utc"] = pd.to_datetime(events["event_time_utc"], utc=True)
    events = events.sort_values("event_time_utc").reset_index(drop=True)

    event_times = events["event_time_utc"].values.astype("datetime64[ns]")
    trade_times = df["timestamp_utc"].values.astype("datetime64[ns]")

    # searchsorted gives insertion index; idx-1 is the most recent prior event
    idx = np.searchsorted(event_times, trade_times, side="right") - 1

    hours_since = np.full(len(df), np.nan)
    category = np.array(["NONE"] * len(df), dtype=object)
    surprise_z = np.zeros(len(df))

    valid = idx >= 0
    hours_since[valid] = (trade_times[valid] - event_times[idx[valid]]).astype("timedelta64[s]").astype(float) / 3600.0
    category[valid] = events["category"].values[idx[valid]]
    surprise_z[valid] = events["surprise_z"].values[idx[valid]]

    df["hours_since_last_macro_event"] = hours_since
    df["hours_since_last_macro_event"] = df["hours_since_last_macro_event"].fillna(999.0)
    df["last_event_category"] = category
    df["last_event_surprise_z"] = surprise_z
    df["macro_proximity_score"] = np.exp(-df["hours_since_last_macro_event"] / 6.0) * df["last_event_surprise_z"]

    cat_dummies = pd.get_dummies(df["last_event_category"], prefix="last_event")
    df = pd.concat([df, cat_dummies], axis=1)
    return df


def build_feature_table(
    logs: pd.DataFrame,
    macro_events: pd.DataFrame,
    exclude_accounts: list[str] | None = None,
    dedup_window_ms: int = 500,
) -> pd.DataFrame:
    df = dedup_trades(logs, window_ms=dedup_window_ms)
    df = filter_accounts(df, exclude_accounts=exclude_accounts)
    df = add_time_features(df)
    df = add_macro_proximity_features(df, macro_events)
    return df


FEATURE_COLUMNS = [
    "hour_of_day",
    "day_of_week",
    "is_month_end",
    "quantity",
    "hours_since_last_macro_event",
    "last_event_surprise_z",
    "macro_proximity_score",
]
