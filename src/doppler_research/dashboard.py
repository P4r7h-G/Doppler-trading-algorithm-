"""Optional local upload UI; files remain in the running container."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from doppler_research.chain import company_chains, format_chain
from doppler_research.pipeline import Config, build_event_panel, walk_forward
from doppler_research.scenarios import calibrated_price_intervals
from doppler_research.scoring import score_forecasts

st.set_page_config(page_title="Doppler vs GARCH research", layout="wide")
st.title("Doppler vs GARCH: stock event volatility")
st.caption("Upload your own split-adjusted prices and event calendar (canonical CSVs; use "
           "`doppler-research convert-kaggle` for Kaggle files). Nothing is uploaded to this project's authors.")
with st.expander("Where the Doppler calculation enters the model"):
    st.markdown("A 60-session older return spectrum is compared with a disjoint 20-session recent spectrum. "
                "Jensen–Shannon divergence measures the change in spectral shape; the log ratio of their "
                "frequency centroids records its direction. First and second daily differences measure "
                "velocity and acceleration. The **doppler_only** model sees these features alone; "
                "**doppler_state** adds volatility and volume state; **event_state_doppler** tests "
                "whether they add value beyond comparable-event history and ordinary state; "
                "**event_state_doppler_calibrated** also sees how earlier comparable events compared with GARCH. "
                "All windows end at the as-of close. Forecasts are of realized variance over the horizon, "
                "never of direction.")
prices_file = st.file_uploader("Canonical prices CSV", type="csv", key="prices")
events_file = st.file_uploader("Canonical events CSV", type="csv", key="events")
tickers_file = st.file_uploader("Optional tickers CSV (ticker, industry, country)", type="csv", key="tickers")
c1, c2, c3 = st.columns(3)
horizons = c1.multiselect("Horizons (trading sessions after the as-of close)", [1, 2, 3, 5, 10], default=[2, 5])
allow_reported = c2.checkbox("Use reported events (timing not verified in advance, e.g. Kaggle)", value=False)
drift = c3.number_input("Assumed log return per session for price ranges", value=0.0, format="%.5f")
if prices_file and events_file and horizons and st.button("Run walk-forward comparison"):
    try:
        config = Config(horizons_sessions=tuple(sorted(horizons)), allow_reported_events=allow_reported)
        tickers = pd.read_csv(tickers_file) if tickers_file else None
        panel, skipped = build_event_panel(pd.read_csv(prices_file), pd.read_csv(events_file), config, tickers)
        forecasts = walk_forward(panel, config)
        scored, scores, comparisons = score_forecasts(forecasts, config.bootstrap_replicates, config.seed,
                                                      config.bootstrap_cluster)
        intervals = calibrated_price_intervals(forecasts, float(drift), config.min_interval_events)
        chains = company_chains(panel, skipped, forecasts, intervals, config.range_model)
        m1, m2, m3 = st.columns(3)
        m1.metric("Common out-of-sample events", scored.event_id.nunique())
        m2.metric("Tickers tested", scored.ticker.nunique())
        m3.metric("Excluded rows", len(skipped))
        tabs = st.tabs(["Comparison", "Company chains", "Event forecasts", "Feature audit", "Exclusions & downloads"])
        with tabs[0]:
            st.caption("Lower QLIKE, MAE and RMSE are better. Within a horizon, all models use the same events.")
            pooled = scores[scores.panel == "pooled"]
            for h, part in pooled.groupby("horizon_sessions"):
                st.subheader(f"{h}-session horizon")
                st.bar_chart(part.set_index("model")["qlike"])
            st.dataframe(scores, use_container_width=True)
            st.subheader("Paired QLIKE differences")
            st.caption("Negative model A minus model B favors model A. Bootstrap intervals are exploratory.")
            st.dataframe(comparisons, use_container_width=True)
        with tabs[1]:
            ticker = st.selectbox("Company", sorted(chains.ticker.unique()))
            st.code(format_chain(chains, ticker), language=None)
            st.dataframe(chains[chains.ticker == ticker], use_container_width=True)
        with tabs[2]:
            st.dataframe(scored, use_container_width=True)
        with tabs[3]:
            st.caption("Each row contains the causal spectral/state values and fitted GARCH parameters at that event's as-of close.")
            st.dataframe(panel, use_container_width=True)
        with tabs[4]:
            st.dataframe(skipped, use_container_width=True)
            for name, frame in [("event_features.csv", panel), ("all_forecasts.csv", forecasts),
                                ("per_event_forecasts.csv", scored), ("common_sample_scores.csv", scores),
                                ("bootstrap_comparisons.csv", comparisons), ("price_scenarios.csv", intervals),
                                ("company_chains.csv", chains), ("skipped_events.csv", skipped)]:
                st.download_button(f"Download {name}", frame.to_csv(index=False), file_name=name, mime="text/csv")
    except (ValueError, KeyError) as exc:
        st.error(str(exc))
