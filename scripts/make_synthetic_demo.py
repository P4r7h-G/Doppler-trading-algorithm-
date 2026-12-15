"""Generate clearly synthetic, reproducible examples for installation smoke tests.

Six companies in two industries. Event reactions are planted (returns scaled up
on the reaction session), so scores on this data say nothing about real markets.
Technology events are verified after-close earnings; energy events mimic a
Kaggle event file: reported, with unknown session timing.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

TICKERS = {"AAA": "technology", "BBB": "technology", "CCC": "technology",
           "DDD": "energy", "EEE": "energy", "FFF": "energy"}


def main() -> None:
    out = Path("examples/synthetic")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261030)
    dates = pd.bdate_range("2021-06-01", periods=760)
    price_rows, event_rows = [], []
    for k, (ticker, industry) in enumerate(TICKERS.items()):
        returns = rng.normal(0, 0.011 + 0.002 * k, len(dates))
        positions = np.arange(150 + 7 * k, len(dates) - 6, 63)
        for n, i in enumerate(positions):
            verified = industry == "technology"
            # Unknown timing: the reaction lands on the event day or the next session.
            reaction = i + 1 if verified else i + int(rng.integers(0, 2))
            returns[reaction] *= 3.0 if n % 3 else 4.0
            event_rows.append({"event_id": f"{ticker}-{n:02}", "ticker": ticker,
                               "announcement_date": dates[i].strftime("%Y-%m-%d"),
                               "session": "after_close" if verified else "unknown",
                               "event_type": "earnings" if n % 3 else "guidance",
                               "source_url": "https://example.org/SYNTHETIC_TEST_ONLY",
                               "verified_at": (dates[i] - pd.Timedelta(days=7)).strftime("%Y-%m-%d") if verified else "",
                               "confidence": "verified" if verified else "reported"})
        close = 100 * np.exp(np.cumsum(returns))
        open_ = close * np.exp(rng.normal(0, 0.003, len(dates)))
        price_rows.append(pd.DataFrame({
            "ticker": ticker, "date": dates.strftime("%Y-%m-%d"), "open": open_,
            "high": np.maximum(open_, close) * 1.006, "low": np.minimum(open_, close) * 0.994, "close": close,
            "volume": rng.integers(100000, 200000, len(dates)),
            "adjustment": "split_adjusted", "source": "SYNTHETIC_TEST_ONLY"}))
    prices = pd.concat(price_rows, ignore_index=True)
    events = pd.DataFrame(event_rows).sort_values(["announcement_date", "ticker"]).reset_index(drop=True)
    tickers = pd.DataFrame({"ticker": list(TICKERS), "industry": list(TICKERS.values()), "country": "synthetic"})
    prices.to_csv(out / "prices.csv", index=False)
    events.to_csv(out / "events.csv", index=False)
    tickers.to_csv(out / "tickers.csv", index=False)
    next_event = pd.DataFrame({"event_id": ["AAA-NEXT"], "ticker": ["AAA"],
                               "announcement_date": [dates[-1].strftime("%Y-%m-%d")],
                               "session": ["after_close"], "event_type": ["earnings"],
                               "source_url": ["https://example.org/SYNTHETIC_TEST_ONLY"],
                               "verified_at": [(dates[-1] - pd.Timedelta(days=7)).strftime("%Y-%m-%d")],
                               "confidence": ["verified"]})
    pd.concat([events, next_event], ignore_index=True).to_csv(out / "events_with_next.csv", index=False)
    config = json.loads(Path("config.example.json").read_text(encoding="utf-8"))
    config.update({"allow_reported_events": True, "min_interval_events": 20, "bootstrap_replicates": 200})
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("Synthetic examples written to", out)


if __name__ == "__main__":
    main()
