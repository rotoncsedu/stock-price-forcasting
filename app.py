import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from prophet import Prophet

# ----------------------------------------------------------------------------
# Page configuration
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Stock Price Forecasting",
    page_icon="📈",
    layout="wide",
)

STOCKS = {
    "AAPL": "Apple (AAPL)",
    "GOOGL": "Google (GOOGL)",
    "MSFT": "Microsoft (MSFT)",
    "TSLA": "Tesla (TSLA)",
    "AMZN": "Amazon (AMZN)",
    "META": "Meta (META)",
    "NFLX": "Netflix (NFLX)",
    "NVDA": "NVIDIA (NVDA)",
}

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem;}
    div[data-testid="stMetric"] {
        background-color: rgba(151, 166, 195, 0.10);
        border: 1px solid rgba(151, 166, 195, 0.25);
        border-radius: 10px;
        padding: 14px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("📈 Stock Price Forecasting")
st.caption("Forecast future stock prices from historical data using Facebook's Prophet model.")
st.divider()

# ----------------------------------------------------------------------------
# Sidebar controls
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    st.subheader("Stock")
    ticker = st.selectbox(
        "Select a stock",
        options=list(STOCKS.keys()),
        format_func=lambda x: STOCKS[x],
    )

    st.subheader("Date range")
    start_date = st.date_input("Start date", pd.to_datetime("2020-01-01"))
    end_date = st.date_input("End date", pd.to_datetime("today"))
    if start_date >= end_date:
        st.error("End date must be after start date.")
        st.stop()

    st.subheader("Forecast")
    forecast_period = st.slider(
        "Days to forecast",
        min_value=1,
        max_value=365,
        value=90,
        help="Number of days into the future to forecast.",
    )

    run = st.button("Run forecast", type="primary", use_container_width=True)


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(ticker: str, start, end) -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=end, progress=False)
    if df.empty:
        return df
    # yfinance can return MultiIndex columns (e.g. when passed a list-like ticker) -
    # flatten them so downstream code can rely on plain column names.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


@st.cache_data(show_spinner=False)
def forecast_prices(df: pd.DataFrame, periods: int) -> pd.DataFrame:
    prophet_df = df.reset_index()[["Date", "Close"]].rename(columns={"Date": "ds", "Close": "y"})
    model = Prophet(daily_seasonality=True)
    model.fit(prophet_df)
    future = model.make_future_dataframe(periods=periods)
    return model.predict(future)


with st.spinner(f"Fetching {ticker} price history..."):
    data = load_data(ticker, start_date, end_date)

if data.empty:
    st.error("No data found for the selected date range. Please adjust your selection.")
    st.stop()

# ----------------------------------------------------------------------------
# Tabs: history / forecast / summary
# ----------------------------------------------------------------------------
tab_history, tab_forecast, tab_summary = st.tabs(["📊 Historical Data", "🔮 Forecast", "📌 Summary"])

with tab_history:
    st.subheader(f"Historical close price — {STOCKS[ticker]}")

    fig_hist = go.Figure()
    fig_hist.add_trace(
        go.Scatter(x=data.index, y=data["Close"], mode="lines", name="Close", line=dict(color="#1f77b4"))
    )
    fig_hist.update_layout(
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        margin=dict(l=0, r=0, t=10, b=0),
        height=420,
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    with st.expander("View raw data"):
        st.dataframe(data, use_container_width=True)

with tab_forecast:
    st.subheader(f"{forecast_period}-day forecast — {STOCKS[ticker]}")

    with st.spinner("Training forecasting model..."):
        forecast = forecast_prices(data, forecast_period)

    fig_fc = go.Figure()
    fig_fc.add_trace(
        go.Scatter(
            x=forecast["ds"], y=forecast["yhat_upper"],
            mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip",
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=forecast["ds"], y=forecast["yhat_lower"],
            mode="lines", line=dict(width=0), fill="tonexty",
            fillcolor="rgba(255,127,14,0.2)", name="Confidence interval",
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=forecast["ds"], y=forecast["yhat"],
            mode="lines", name="Forecast", line=dict(color="#ff7f0e"),
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=data.index, y=data["Close"],
            mode="lines", name="Historical", line=dict(color="#1f77b4"),
        )
    )
    fig_fc.update_layout(
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        margin=dict(l=0, r=0, t=10, b=0),
        height=460,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    with st.expander("View forecast data"):
        forecast_display = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].rename(
            columns={"ds": "Date", "yhat": "Predicted", "yhat_lower": "Lower Bound", "yhat_upper": "Upper Bound"}
        )
        st.dataframe(forecast_display, use_container_width=True)
        st.download_button(
            "Download forecast (CSV)",
            data=forecast_display.to_csv(index=False).encode("utf-8"),
            file_name=f"{ticker}_forecast.csv",
            mime="text/csv",
        )

with tab_summary:
    st.subheader(f"Key metrics — {STOCKS[ticker]}")

    last_close = float(data["Close"].iloc[-1])
    predicted_price = float(forecast["yhat"].iloc[-1])
    change_pct = (predicted_price - last_close) / last_close * 100

    col1, col2, col3 = st.columns(3)
    col1.metric("Last Close", f"${last_close:,.2f}")
    col2.metric(
        f"Predicted Price ({forecast_period}d)",
        f"${predicted_price:,.2f}",
        f"{change_pct:+.2f}%",
    )
    col3.metric(
        "Forecast Range",
        f"${forecast['yhat_lower'].iloc[-1]:,.2f} – ${forecast['yhat_upper'].iloc[-1]:,.2f}",
    )

    st.caption(
        "Forecasts are generated by Prophet, a statistical time-series model, and should not be "
        "treated as financial advice."
    )