import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

st.title("Order Book & Market Microstructure for AAPL on June 21, 2012")
st.markdown("A reconstruction of the NASDAQ limit order book from 400,391 raw message-level events, with order flow analytics and short-horizon signal backtesting.")

st.divider()

df = pd.read_csv("analytics_output.csv")

df['time'] = pd.to_datetime(df['timestamp'], unit='s').dt.strftime('%H:%M:%S')

df_plot = df.iloc[::100].reset_index(drop=True)
df_plot_ofi = df.iloc[::500].reset_index(drop=True)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Events", "400,391")
col2.metric("Mean Spread", "$0.15")
col3.metric("Rolling OFI Accuracy", "51.5%")
col4.metric("OFI Horizon", "10 events")

st.divider() 

st.subheader("Order Book Snapshot ~10:15am")
st.markdown("A snapshot of the top 5 bid and ask levels at row 50,000 (~10:15am). The midpoint price and OFI signal are derived directly from this structure at every event across the trading day.")

snap = pd.read_csv("orderbook_snapshot.csv")
st.dataframe(snap, use_container_width=True, hide_index=True)

st.markdown("At this moment: best ask \$584.91 (100 shares), best bid \$584.66 (208 shares) → midpoint \$584.79, OFI = +0.35 (bid-side pressure).")

st.divider()


st.subheader("Midpoint Price over Time")
st.markdown("""The midpoint price (the average of best bid and best ask) tracks AAPL's intraday price movement without the noise of individual trade prices. AAPL opened at roughly \$586, rallied to roughly \$588 around 11am, then sold off steadily to roughly \$578 by close, a decline of roughly \$8 across the trading day. This clean midpoint series is derived from the reconstructed order book state at every single event.""")
midpoint_chart = alt.Chart(df_plot).mark_line(color='#00BFFF').encode(
    x=alt.X('time:O', axis=alt.Axis(labelAngle=-45, tickCount=20), title='Time'),
    y=alt.Y('midpoint:Q', scale=alt.Scale(zero=False), title='Price (USD)')
).properties(height=300)
st.altair_chart(midpoint_chart, use_container_width=True)

st.divider()

st.subheader("Rolling OFI over Time (W=20)")
st.markdown("""Order Flow Imbalance (OFI) measures the relative volume pressure between the best bid and best ask, where """) 
st.latex(r"\text{OFI} = \frac{V_{bid} - V_{ask}}{V_{bid} + V_{ask}}")
st.markdown("""bounded between -1 and +1. Positive values indicate bid-side dominance (buying pressure), and negative values indicate ask-side dominance (selling pressure). The signal is smoothed over a 20-event rolling window to filter tick-level noise.
Backtesting this signal on 255,293 non-zero price moves shows a 51.5% directional accuracy at a 10-event horizon, decaying to ~50% by 100 events, consistent with OFI being a short-horizon microstructure signal. OFI exhibits a slight contrarian effect here, as heavy ask-side volume attracts aggressive buyers, temporarily pushing prices up despite negative OFI readings.""")




ofi_chart = alt.Chart(df_plot_ofi).mark_line(color='#00BFFF').encode(
    x=alt.X('time:O', axis=alt.Axis(labelAngle=-45, tickCount=20), title='Time'),
    y=alt.Y('rolling_ofi:Q', scale=alt.Scale(domain=[-1, 1]), title='OFI')
).properties(height=300)
st.altair_chart(ofi_chart, use_container_width=True)

st.divider()

st.subheader("Bid-Ask Spread over Time")
st.markdown("""The bid-ask spread peaked at \$0.82 at market open, reflecting elevated adverse selection risk as price discovery begins and market makers widened quotes to protect against informed traders. By mid-morning the spread compressed to a mean of \$0.15. The minimum observed spread of \$0.01 represents the exchange's minimum tick size.""")
spread_chart = alt.Chart(df_plot).mark_line(color='#00BFFF').encode(
    x=alt.X('time:O', axis=alt.Axis(labelAngle=-45, tickCount=20), title='Time'),
    y=alt.Y('spread:Q', scale=alt.Scale(zero=True), title='Spread (USD)')
).properties(height=300)
st.altair_chart(spread_chart, use_container_width=True)

st.divider()

st.subheader("Methodology & Limitations")
st.markdown("""**Reconstruction engine:** Built from scratch in Python using a two-dictionary design, with one keyed by order ID for O(1) lookup, and one keyed by price level maintaining FIFO time priority. Processes all five LOBSTER event types, namely submission, partial cancel, full deletion, visible execution, and hidden execution.

**Data:** LOBSTER NASDAQ sample — AAPL June 21, 2012, level-10 order book depth, 9:30am–4:00pm ET.

**Analytics:** OFI and spread derived from LOBSTER's ground-truth orderbook file. The reconstruction engine diverges from ground truth after the opening because the sample begins mid-session without pre-open order IDs, a known limitation of reconstructing from a mid-day event stream.

**Backtest:** Directional accuracy measured on non-zero midpoint price changes only, excluding the ~89% of events where the midpoint does not move. Signal tested at N=10, 50, and 100 event horizons.""")

