"""Convert Kaggle stock price and market event downloads into the canonical tables.

Nothing is guessed silently. Rows that cannot be converted are returned with a
reason, and every repair is counted in the conversion summary. Events from these
files have no advance-notice evidence, so they are labelled ``reported`` and need
``allow_reported_events`` before the pipeline uses them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .schema import EVENT_COLUMNS, PRICE_COLUMNS, validate_events, validate_prices, validate_tickers

PRICE_ALIASES = {
    "date": ["Date", "date", "Datetime"],
    "ticker": ["Ticker", "ticker", "Symbol", "symbol"],
    "open": ["Open", "open"],
    "high": ["High", "high"],
    "low": ["Low", "low"],
    "close": ["Close", "close", "Close/Last"],
    "volume": ["Volume", "volume"],
    "industry": ["Industry_Tag", "Industry", "industry", "Sector", "sector"],
    "country": ["Country", "country"],
}
EVENT_ALIASES = {
    "ticker": ["Ticker", "ticker", "Symbol", "symbol", "Company_Ticker"],
    "date": ["Date", "date", "Event_Date", "event_date", "Announcement_Date", "announcement_date"],
    "event_type": ["Event_Type", "event_type", "Event", "event", "Type", "type", "Category", "category"],
    "session": ["Session", "session", "Time", "time", "Timing", "timing", "Hour"],
    "event_id": ["Event_ID", "event_id", "ID", "id"],
    "source_url": ["Source", "source", "URL", "url", "Source_URL", "source_url"],
}
SESSION_WORDS = {
    "before_open": ("bmo", "before market open", "before open", "pre-market", "premarket", "pre market",
                    "before_open"),
    "after_close": ("amc", "after market close", "after close", "post-market", "postmarket", "after hours",
                    "after_close"),
    "during_session": ("during market", "during session", "intraday", "during_session"),
}
OHLC_ROUNDING = 1e-6


def _pick(columns: pd.Index, aliases: list[str], override: str | None) -> str | None:
    if override:
        if override not in columns:
            raise ValueError(f"column {override!r} not found; available {list(columns)}")
        return override
    return next((c for c in aliases if c in columns), None)


def parse_mapping(text: str | None) -> dict[str, str]:
    """``"ticker=Symbol,date=Date"`` -> ``{"ticker": "Symbol", "date": "Date"}``."""
    if not text:
        return {}
    pairs = [part.split("=", 1) for part in text.split(",") if part.strip()]
    if any(len(p) != 2 for p in pairs):
        raise ValueError("column mapping must look like field=Column,field=Column")
    return {k.strip(): v.strip() for k, v in pairs}


def _local_date(values: pd.Series) -> pd.Series:
    """Exchange-local calendar date. Offsets such as -05:00 are dropped, not converted to UTC."""
    text = values.astype("string").str.strip().str[:10]
    return pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")


def _any_date(values: pd.Series) -> pd.Series:
    out = _local_date(values)
    for i in out.index[out.isna()]:
        try:
            ts = pd.Timestamp(str(values[i]))
        except (ValueError, TypeError):
            continue
        if not pd.isna(ts):
            out[i] = (ts.tz_localize(None) if ts.tzinfo else ts).normalize()
    return out


def convert_world_prices(path: Path, source: str, adjustment: str,
                         mapping: dict[str, str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Return canonical prices, ticker metadata, rejected rows and a summary.

    ``adjustment`` is the data owner's attestation (only ``split_adjusted`` passes
    validation); yfinance-derived Kaggle files are usually split and dividend adjusted.
    """
    mapping = mapping or {}
    raw = pd.read_csv(path, dtype=str)
    cols = {k: _pick(raw.columns, v, mapping.get(k)) for k, v in PRICE_ALIASES.items()}
    missing = [k for k in ("date", "ticker", "open", "high", "low", "close", "volume") if cols[k] is None]
    if missing:
        raise ValueError(f"price file missing {missing}; pass a column mapping. Columns: {list(raw.columns)}")
    p = pd.DataFrame({"source_row": np.arange(len(raw)) + 2,
                      "ticker": raw[cols["ticker"]].astype("string").str.strip().str.upper(),
                      "date": _local_date(raw[cols["date"]])})
    for k in ("open", "high", "low", "close", "volume"):
        p[k] = pd.to_numeric(raw[cols[k]].astype("string").str.replace(r"[$,]", "", regex=True), errors="coerce")
    p["industry"] = raw[cols["industry"]] if cols["industry"] else ""
    p["country"] = raw[cols["country"]] if cols["country"] else ""

    reasons = pd.Series("", index=p.index, dtype=object)
    reasons[p["ticker"].isna() | p["ticker"].eq("")] = "missing_ticker"
    reasons[(reasons == "") & p["date"].isna()] = "unparseable_date"
    reasons[(reasons == "") & p[["open", "high", "low", "close", "volume"]].isna().any(axis=1)] = "nonnumeric_ohlcv"
    reasons[(reasons == "") & ((p[["open", "high", "low", "close"]] <= 0).any(axis=1) | (p["volume"] < 0))] = \
        "nonpositive_price_or_negative_volume"
    body_hi = p[["open", "close"]].max(axis=1)
    body_lo = p[["open", "close"]].min(axis=1)
    # Adjusted prices are rescaled floats; a high a hair below the close is rounding, not a bad bar.
    near_hi = (p["high"] < body_hi) & (p["high"] >= body_hi * (1 - OHLC_ROUNDING))
    near_lo = (p["low"] > body_lo) & (p["low"] <= body_lo * (1 + OHLC_ROUNDING))
    ok = reasons == ""
    rounding_fixed = int((ok & (near_hi | near_lo)).sum())
    p.loc[ok & near_hi, "high"] = body_hi[ok & near_hi]
    p.loc[ok & near_lo, "low"] = body_lo[ok & near_lo]
    bad_range = (p["high"] < p[["open", "low", "close"]].max(axis=1)) | (p["low"] > p[["open", "high", "close"]].min(axis=1))
    reasons[(reasons == "") & bad_range] = "ohlc_range_inconsistent"

    ok = reasons == ""
    key = p[["ticker", "date"]].astype(str).agg("|".join, axis=1)
    values = p[["open", "high", "low", "close", "volume"]].round(10).astype(str).agg("|".join, axis=1)
    dup = ok & key.duplicated(keep=False)
    conflicting = dup & key.map(values[dup].groupby(key[dup]).nunique()).gt(1)
    reasons[conflicting] = "conflicting_duplicate_ticker_date"
    ok = reasons == ""
    exact_repeat = ok & key.duplicated(keep="first")
    reasons[exact_repeat] = "exact_duplicate_ticker_date"

    keep = reasons == ""
    rejected = raw.loc[~keep].copy()
    rejected.insert(0, "reason", reasons[~keep].to_numpy())
    rejected.insert(0, "source_row", p.loc[~keep, "source_row"].to_numpy())
    good = p.loc[keep].copy()
    good["date"] = good["date"].dt.strftime("%Y-%m-%d")
    good["adjustment"] = adjustment
    good["source"] = source
    prices = validate_prices(good[PRICE_COLUMNS])

    meta = (good.assign(industry=good["industry"].astype("string").str.strip(),
                        country=good["country"].astype("string").str.strip())
            .groupby("ticker")[["industry", "country"]]
            .agg(lambda s: s.dropna().mode().iloc[0] if not s.dropna().empty else "")
            .reset_index())
    tickers = validate_tickers(meta)
    summary = {"input_rows": len(raw), "price_rows": len(prices), "rejected_rows": len(rejected),
               "rejected_by_reason": rejected["reason"].value_counts().to_dict(),
               "ohlc_rounding_repaired": rounding_fixed, "tickers": len(tickers),
               "first_date": str(prices["date"].min().date()), "last_date": str(prices["date"].max().date()),
               "columns_used": {k: v for k, v in cols.items() if v}}
    return prices, tickers, rejected, summary


def _session(value: object) -> str:
    text = str(value).strip().lower() if value is not None and not pd.isna(value) else ""
    for session, words in SESSION_WORDS.items():
        if any(text == w or text.startswith(w) for w in words):
            return session
    return "unknown"


def _slug(value: object) -> str:
    text = str(value).strip().lower() if value is not None and not pd.isna(value) else ""
    out = "".join(ch if ch.isalnum() else "_" for ch in text).strip("_")
    while "__" in out:
        out = out.replace("__", "_")
    return out or "unspecified"


def convert_market_events(path: Path, all_tickers: list[str] | None = None,
                          mapping: dict[str, str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return canonical events, rejected rows and a summary.

    A file without a ticker column describes market-wide events; pass ``all_tickers``
    to attach each one to every ticker (event IDs get a ``|TICKER`` suffix).
    """
    mapping = mapping or {}
    raw = pd.read_csv(path, dtype=str)
    cols = {k: _pick(raw.columns, v, mapping.get(k)) for k, v in EVENT_ALIASES.items()}
    if cols["date"] is None:
        raise ValueError(f"event file has no date column; pass a column mapping. Columns: {list(raw.columns)}")
    market_wide = cols["ticker"] is None
    if market_wide and not all_tickers:
        raise ValueError("event file has no ticker column; it can only be applied to all tickers in the price file")
    e = pd.DataFrame({"source_row": np.arange(len(raw)) + 2, "date": _any_date(raw[cols["date"]])})
    e["event_type"] = raw[cols["event_type"]].map(_slug) if cols["event_type"] else "market_event"
    e["session"] = raw[cols["session"]].map(_session) if cols["session"] else "unknown"
    e["source_url"] = raw[cols["source_url"]].fillna("") if cols["source_url"] else ""
    e["source_url"] = e["source_url"].where(e["source_url"].astype(str).str.len() > 0, f"kaggle:{Path(path).name}")
    base_id = (raw[cols["event_id"]].astype("string").str.strip() if cols["event_id"]
               else pd.Series([f"KAGGLE-{r}" for r in e["source_row"]], index=raw.index))
    e["event_id"] = base_id
    reasons = pd.Series("", index=e.index, dtype=object)
    reasons[e["date"].isna()] = "unparseable_date"
    if market_wide:
        e["ticker"] = None
    else:
        e["ticker"] = raw[cols["ticker"]].astype("string").str.strip().str.upper()
        reasons[(reasons == "") & (e["ticker"].isna() | e["ticker"].eq(""))] = "missing_ticker"
        if all_tickers is not None:
            reasons[(reasons == "") & ~e["ticker"].isin(all_tickers)] = "ticker_not_in_price_file"
    reasons[(reasons == "") & e["event_id"].duplicated(keep="first")] = "duplicate_event_id"

    keep = reasons == ""
    rejected = raw.loc[~keep].copy()
    rejected.insert(0, "reason", reasons[~keep].to_numpy())
    rejected.insert(0, "source_row", e.loc[~keep, "source_row"].to_numpy())
    good = e.loc[keep].copy()
    if market_wide:
        good = good.drop(columns="ticker").merge(pd.DataFrame({"ticker": sorted(all_tickers)}), how="cross")
        good["event_id"] = good["event_id"] + "|" + good["ticker"]
    good["announcement_date"] = good["date"].dt.strftime("%Y-%m-%d")
    good["verified_at"] = ""
    good["confidence"] = "reported"
    events = validate_events(good[EVENT_COLUMNS])
    summary = {"input_rows": len(raw), "event_rows": len(events), "rejected_rows": len(rejected),
               "rejected_by_reason": rejected["reason"].value_counts().to_dict(),
               "market_wide_expanded_to_all_tickers": market_wide,
               "sessions": events["session"].value_counts().to_dict(),
               "event_types": events["event_type"].value_counts().to_dict(),
               "confidence": "reported (no advance-notice evidence in the source file)",
               "columns_used": {k: v for k, v in cols.items() if v}}
    return events, rejected, summary
