"""
Synthetic data generator used as an automatic fallback when no Apify
credentials / real trading logs are available (see README for disclosure).

Generates:
  - generate_macro_events(days=180): CPI (monthly), FOMC (~8/yr), NFP (monthly)
    events with UTC timestamps, actual/forecast/previous and a "surprise" column.
  - generate_trading_logs(macro_events, days=180, n_permutations=6):
    tick-level trade logs across several strategy "permutations" (parameter
    sets), with duplicate ticks injected (to exercise dedup) and a *real* but
    noisy dependency of P&L on hour-of-day, weekday, and macro surprise
    proximity, so the ML model has genuine signal to recover.
"""
from __future__ import annotations

import datetime as dt
import numpy as np
import pandas as pd

RNG_SEED = 42


def generate_macro_events(days: int = 180, end: dt.datetime | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED)
    end = end or dt.datetime.utcnow().replace(microsecond=0, tzinfo=dt.timezone.utc)
    start = end - dt.timedelta(days=days)

    rows = []

    # CPI: released 8:30am EST (13:30 UTC), ~monthly
    d = start
    while d <= end:
        release = dt.datetime(d.year, d.month, 13, 13, 30, tzinfo=dt.timezone.utc)
        if release >= start and release <= end:
            forecast = round(rng.normal(3.0, 0.3), 2)
            actual = round(forecast + rng.normal(0, 0.15), 2)
            rows.append(("CPI", "US CPI y/y", release, actual, forecast, round(forecast + rng.normal(0, 0.1), 2)))
        d += pd.DateOffset(months=1)

    # NFP: first Friday of month, 8:30am EST
    d = start.replace(day=1)
    while d <= end:
        first = pd.Timestamp(d.year, d.month, 1)
        first_friday = first + pd.offsets.Week(weekday=4)
        if first_friday.day > 7:
            first_friday -= pd.Timedelta(days=7)
        release = dt.datetime(first_friday.year, first_friday.month, first_friday.day, 13, 30, tzinfo=dt.timezone.utc)
        if start <= release <= end:
            forecast = round(rng.normal(180, 40), 0)
            actual = round(forecast + rng.normal(0, 60), 0)
            rows.append(("NFP", "US Non-Farm Payrolls", release, actual, forecast, round(forecast + rng.normal(0, 20), 0)))
        d += pd.DateOffset(months=1)

    # FOMC: every ~6 weeks, 2:00pm EST (19:00 UTC)
    d = start
    while d <= end:
        release = dt.datetime(d.year, d.month, d.day, 19, 0, tzinfo=dt.timezone.utc)
        forecast = round(rng.normal(5.25, 0.1), 2)
        actual = round(forecast + rng.choice([0, 0, 0, 0.25, -0.25], p=[0.6, 0.15, 0.1, 0.1, 0.05]), 2)
        rows.append(("FOMC", "FOMC Rate Decision", release, actual, forecast, round(forecast, 2)))
        d += dt.timedelta(weeks=6)

    df = pd.DataFrame(rows, columns=["category", "event_name", "event_time_utc", "actual", "forecast", "previous"])
    df = df[(df.event_time_utc >= start) & (df.event_time_utc <= end)].copy()
    df["surprise"] = df["actual"] - df["forecast"]
    # z-score the surprise within each category so magnitudes are comparable
    df["surprise_z"] = df.groupby("category")["surprise"].transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) > 1e-9 else 1.0)
    )
    return df.sort_values("event_time_utc").reset_index(drop=True)


def generate_trading_logs(
    macro_events: pd.DataFrame,
    days: int = 180,
    n_permutations: int = 6,
    trades_per_day: int = 40,
    end: dt.datetime | None = None,
) -> pd.DataFrame:
    """Simulate multi-permutation intraday trading logs with an engineered,
    recoverable relationship between P&L and (hour, weekday, macro proximity)."""
    rng = np.random.default_rng(RNG_SEED + 1)
    end = end or dt.datetime.utcnow().replace(microsecond=0, tzinfo=dt.timezone.utc)
    start = end - dt.timedelta(days=days)

    # Each permutation has a "personality": a preferred hour-of-day window and
    # sensitivity to macro surprises, plus a base edge/vol.
    perms = []
    for p in range(n_permutations):
        perms.append(
            {
                "permutation_id": f"perm_{p+1}",
                "preferred_hour": rng.integers(0, 24),
                "macro_sensitivity": rng.uniform(-1, 1),
                "base_edge": rng.normal(0, 0.8),
                "vol": rng.uniform(4, 9),
                "account_id": f"acct_{(p % 3) + 1}",
            }
        )
    perms_df = pd.DataFrame(perms)

    events_sorted = macro_events.sort_values("event_time_utc").reset_index(drop=True)
    event_times = events_sorted["event_time_utc"].values
    event_surprise_z = events_sorted["surprise_z"].values

    rows = []
    trade_id = 0
    n_days = (end - start).days
    for day_offset in range(n_days):
        day = start + dt.timedelta(days=day_offset)
        if day.weekday() >= 5:  # skip weekends
            continue
        for perm in perms:
            n_trades = rng.poisson(trades_per_day / n_permutations)
            for _ in range(n_trades):
                hour = int(np.clip(rng.normal(perm["preferred_hour"], 3), 0, 23))
                minute = int(rng.integers(0, 60))
                second = int(rng.integers(0, 60))
                ts = dt.datetime(day.year, day.month, day.day, hour, minute, second, tzinfo=dt.timezone.utc)

                # find nearest PRIOR macro event (no look-ahead in the generator either)
                ts_naive64 = np.datetime64(ts.replace(tzinfo=None))
                prior_mask = event_times <= ts_naive64
                if prior_mask.any():
                    idx = np.where(prior_mask)[0][-1]
                    event_ts = pd.Timestamp(event_times[idx]).to_pydatetime()
                    hrs_since_event = (ts.replace(tzinfo=None) - event_ts).total_seconds() / 3600
                    nearest_surprise_z = event_surprise_z[idx]
                else:
                    hrs_since_event = 999.0
                    nearest_surprise_z = 0.0

                proximity_effect = np.exp(-hrs_since_event / 6.0) * nearest_surprise_z * perm["macro_sensitivity"]
                weekday_effect = 0.3 if ts.weekday() in (1, 2, 3) else -0.1
                hour_effect = -0.05 * abs(hour - perm["preferred_hour"])

                mean_pnl = perm["base_edge"] + 2.0 * proximity_effect + weekday_effect + hour_effect
                pnl = rng.normal(mean_pnl, perm["vol"])
                direction = "long" if rng.random() > 0.5 else "short"
                qty = int(rng.choice([1, 1, 2, 3, 5]))
                price = round(rng.uniform(4000, 4800), 2)

                trade_id += 1
                rows.append(
                    {
                        "trade_id": trade_id,
                        "timestamp_utc": ts,
                        "account_id": perm["account_id"],
                        "permutation_id": perm["permutation_id"],
                        "direction": direction,
                        "quantity": qty,
                        "price": price,
                        "pnl": round(pnl, 2),
                    }
                )
                # occasionally inject a near-duplicate tick (< 500ms apart) to exercise dedup
                if rng.random() < 0.08:
                    trade_id += 1
                    dup_ts = ts + dt.timedelta(milliseconds=int(rng.integers(1, 400)))
                    rows.append(
                        {
                            "trade_id": trade_id,
                            "timestamp_utc": dup_ts,
                            "account_id": perm["account_id"],
                            "permutation_id": perm["permutation_id"],
                            "direction": direction,
                            "quantity": qty,
                            "price": price,
                            "pnl": round(pnl, 2),
                        }
                    )

    df = pd.DataFrame(rows).sort_values("timestamp_utc").reset_index(drop=True)
    return df, perms_df


if __name__ == "__main__":
    events = generate_macro_events()
    logs, perms = generate_trading_logs(events)
    print(events.head())
    print(logs.head())
    print(f"{len(logs)} raw trade rows, {len(perms)} permutations")
