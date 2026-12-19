"""Yahoo earnings calendar to the event-file contract."""
from __future__ import annotations

import pandas as pd

EVENT_COLUMNS = ["event_id", "ticker", "announcement_date", "session", "event_type", "source_url", "verified_at",
                 "confidence"]


def calendar_events(calendar: pd.DataFrame, tickers, id_prefix: str = "NEWCO", start: str = "2005-01-01",
                    end: str = "2025-12-31", require_reported: bool = False) -> pd.DataFrame:
    """Calendar earnings of `tickers`, one row per ticker-date, session `unknown` unless the calendar says.

    `data/earnings/events.csv` was built without `require_reported`, so it keeps scheduled rows
    that never got a reported EPS.
    """
    c = calendar[calendar["ticker"].isin(set(tickers))].copy()
    if require_reported:
        c = c[c["reported_eps"].notna()]
    c["announcement_date"] = pd.to_datetime(c["announcement_date"])
    c = c[(c["announcement_date"] >= pd.Timestamp(start)) & (c["announcement_date"] <= pd.Timestamp(end))]
    c = c.drop_duplicates(["ticker", "announcement_date"], keep="first")
    c = c.sort_values(["announcement_date", "ticker"]).reset_index(drop=True)
    dates = c["announcement_date"].dt.strftime("%Y-%m-%d")
    return pd.DataFrame({"event_id": id_prefix + "-" + c["ticker"] + "-" + dates,
                         "ticker": c["ticker"].to_numpy(),
                         "announcement_date": dates.to_numpy(),
                         "session": c["session"].fillna("unknown").to_numpy(),
                         "event_type": "earnings",
                         "source_url": c["source_url"].fillna("").to_numpy(),
                         "verified_at": "",
                         "confidence": "reported"})[EVENT_COLUMNS]
