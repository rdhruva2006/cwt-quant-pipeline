"""
Apify-based macroeconomic calendar scraper.

Scrapes CPI / FOMC / Non-Farm Payrolls (employment) releases for the trailing
180 days, using an Apify actor that crawls a macro calendar source (e.g.
Trading Economics / Investing.com style calendars available on the Apify
Store).

This module requires real credentials:
    APIFY_API_TOKEN   - your Apify personal API token
    APIFY_ACTOR_ID     - the actor id/slug to run (e.g. "your-org/macro-calendar")

If those are not set, `ingest_macro_events()` in `synthetic_data.py` is used
instead so the rest of the pipeline can still be exercised end-to-end.

Usage:
    from src.ingestion.apify_macro_scraper import scrape_macro_calendar
    events_df = scrape_macro_calendar(days=180)
"""
from __future__ import annotations

import os
import datetime as dt
from typing import Optional

import pandas as pd

APIFY_API_TOKEN = os.environ.get("APIFY_API_TOKEN")
# Default actor: "Economic Calendar Data (Investing.com)" by Pinto Studio.
# https://apify.com/pintostudio/economic-calendar-data-investing-com
APIFY_ACTOR_ID = os.environ.get("APIFY_ACTOR_ID", "pintostudio/economic-calendar-data-investing-com")

RELEVANT_EVENTS = {
    "CPI": ["CPI", "Consumer Price Index"],
    "FOMC": ["FOMC", "Fed Interest Rate Decision", "Federal Funds Rate"],
    "NFP": ["Non-Farm Payrolls", "Nonfarm Payrolls", "Employment Change"],
}


def _classify_event(title: str) -> Optional[str]:
    title_l = title.lower()
    for label, keywords in RELEVANT_EVENTS.items():
        if any(k.lower() in title_l for k in keywords):
            return label
    return None


def scrape_macro_calendar(days: int = 180) -> pd.DataFrame:
    """Run the Apify actor and return a normalized DataFrame of macro events.

    Columns: event_time_utc, event_name, category, actual, forecast, previous, surprise
    """
    if not APIFY_API_TOKEN:
        raise RuntimeError(
            "APIFY_API_TOKEN not set — no live Apify credentials available in this "
            "environment. Falling back to synthetic_data.generate_macro_events() "
            "is handled by the caller (see ingestion/db.py)."
        )

    from apify_client import ApifyClient  # imported lazily; only needed with real creds

    client = ApifyClient(APIFY_API_TOKEN)

    end_date = dt.datetime.utcnow().date()
    start_date = end_date - dt.timedelta(days=days)

    # Input schema confirmed directly from the actor's JSON input tab
    # (pintostudio/economic-calendar-data-investing-com). Note: country and
    # importances are plain strings here, not lists, and there is no
    # "categories" key. timeZone must be omitted/None — the actor's own
    # validation (ERR#0108) rejects explicit values like "UTC"; timestamps
    # come back UTC-normalized by default regardless.
    run_input = {
        "timeZone": None,
        "timeFilter": "time_only",
        "importances": "high",
        "country": "united states",
        "fromDate": start_date.isoformat(),
        "toDate": end_date.isoformat(),
    }

    run = client.actor(APIFY_ACTOR_ID).call(run_input=run_input)

    if run.get("status") != "SUCCEEDED":
        raise RuntimeError(
            f"Apify actor run did not succeed (status={run.get('status')}). "
            f"Check the run log at https://console.apify.com/actors/runs/{run.get('id')} "
            f"for details."
        )

    items = list(client.dataset(run["defaultDatasetId"]).iterate_items())

    rows = []
    for item in items:
        title = _first_present(item, ["event", "eventName", "title", "name"]) or ""
        category = _classify_event(title)
        if category is None:
            continue

        raw_date = _first_present(item, ["date", "datetime", "dateUtc", "releaseDate", "time"])
        event_time = pd.to_datetime(raw_date, utc=True, errors="coerce", dayfirst=True)
        if pd.isna(event_time):
            continue  # skip rows we can't timestamp

        rows.append(
            {
                "event_time_utc": event_time,
                "event_name": title,
                "category": category,
                "actual": _to_float(_first_present(item, ["actual", "actualValue"])),
                "forecast": _to_float(_first_present(item, ["forecast", "forecastValue"])),
                "previous": _to_float(_first_present(item, ["previous", "previousValue"])),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        sample = items[0] if items else None
        raise RuntimeError(
            f"Apify run succeeded with {len(items)} raw items, but 0 rows matched "
            f"the CPI/FOMC/NFP field mapping. Sample raw item for debugging: {sample}"
        )
    df["surprise"] = df["actual"] - df["forecast"]
    return df.sort_values("event_time_utc").reset_index(drop=True)


def _first_present(item: dict, keys: list[str]):
    """Return the value of the first key present (and non-None) in `item`."""
    for k in keys:
        if k in item and item[k] is not None:
            return item[k]
    return None


def _to_float(x):
    if x is None:
        return None
    try:
        return float(str(x).replace("%", "").replace(",", "").strip())
    except (ValueError, TypeError):
        return None


if __name__ == "__main__":
    df = scrape_macro_calendar()
    print(df.head())
