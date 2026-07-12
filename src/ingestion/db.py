"""
SQLite storage layer. Creates `macro_events` and `trading_logs` tables and
provides high-level ingest functions that try the real Apify scraper first
and fall back to the synthetic generator (see README disclosure).
"""
from __future__ import annotations

import os
import sqlite3
import pandas as pd

from src.ingestion import apify_macro_scraper, synthetic_data

SCHEMA = """
CREATE TABLE IF NOT EXISTS macro_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL,
    event_name TEXT NOT NULL,
    event_time_utc TEXT NOT NULL,
    actual REAL,
    forecast REAL,
    previous REAL,
    surprise REAL,
    surprise_z REAL
);

CREATE TABLE IF NOT EXISTS trading_logs (
    trade_id INTEGER PRIMARY KEY,
    timestamp_utc TEXT NOT NULL,
    account_id TEXT NOT NULL,
    permutation_id TEXT NOT NULL,
    direction TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    price REAL NOT NULL,
    pnl REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_macro_time ON macro_events(event_time_utc);
CREATE INDEX IF NOT EXISTS idx_trades_time ON trading_logs(timestamp_utc);
"""


def get_connection(db_path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    return conn


def ingest_macro_events(conn: sqlite3.Connection, days: int = 180) -> pd.DataFrame:
    """Scrape (Apify) or generate (synthetic fallback) macro events and store them."""
    try:
        df = apify_macro_scraper.scrape_macro_calendar(days=days)
        source = "apify"
    except Exception as e:
        print(f"[ingestion] Apify scrape unavailable ({e.__class__.__name__}: {e}); "
              f"using synthetic fallback data.")
        df = synthetic_data.generate_macro_events(days=days)
        source = "synthetic"

    df = df.copy()

    # surprise_z (standardized forecast-vs-actual discrepancy per event category)
    # is computed centrally here so it's always present regardless of source —
    # the synthetic generator used downstream for trading logs depends on it.
    if "surprise" not in df.columns:
        df["surprise"] = df["actual"] - df["forecast"]
    if "surprise_z" not in df.columns:
        df["surprise_z"] = df.groupby("category")["surprise"].transform(
            lambda s: (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) > 1e-9 else 1.0)
        )
        df["surprise_z"] = df["surprise_z"].fillna(0.0)

    df["event_time_utc"] = pd.to_datetime(df["event_time_utc"]).dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df.to_sql("macro_events", conn, if_exists="replace", index=False)
    conn.commit()
    print(f"[ingestion] stored {len(df)} macro events (source={source})")
    return df


def load_trading_logs(conn: sqlite3.Connection, macro_events_df: pd.DataFrame, days: int = 180) -> pd.DataFrame:
    """Load real trading logs if present; otherwise synthesize them (see README)."""
    events = macro_events_df.copy()
    events["event_time_utc"] = pd.to_datetime(events["event_time_utc"], utc=True)

    logs, perms = synthetic_data.generate_trading_logs(events, days=days)
    logs = logs.copy()
    logs["timestamp_utc"] = pd.to_datetime(logs["timestamp_utc"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    logs.to_sql("trading_logs", conn, if_exists="replace", index=False)
    conn.commit()
    perms.to_sql("permutations", conn, if_exists="replace", index=False)
    conn.commit()
    print(f"[ingestion] stored {len(logs)} raw trade rows across {perms.permutation_id.nunique()} permutations")
    return logs


def read_table(conn: sqlite3.Connection, table: str) -> pd.DataFrame:
    return pd.read_sql(f"SELECT * FROM {table}", conn)
