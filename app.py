"""
MIS · Market Intelligence System
---------------------------------
Streamlit Dashboard — Interactive stock analysis with ML predictions.

Usage:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ── Page Config ──────────────────────────────
st.set_page_config(
    page_title="MIS · Market Intelligence System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .stMetric { background: #1c1f2e; border-radius: 8px; padding: 10px; }
    .metric-card {
        background: linear-gradient(135deg, #1c1f2e, #252a3a);
        border: 1px solid #2d3250;
        border-radius: 10px;
        padding: 16px 20px;
        text-align: center;
    }
    h1 { color: #00d4ff; }
    .stSelectbox label, .stSlider label { color: #aab2c8 !important; }
    section[data-testid="stSidebar"] { background-color: #12151f; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    symbol     = st.text_input("Stock Symbol", value="AAPL").upper().strip()
    start_date = st.date_input("Start Date",   value=pd.Timestamp("2020-01-01"))
    end_date   = st.date_input("End Date",     value=pd.Timestamp("2024-01-01"))

    st.markdown("---")
    st.markdown("### 🤖 Models")
    run_lr  = st.checkbox("Linear Regression", value=True)
    run_rf  = st.checkbox("Random Forest",     value=True)
    n_trees = st.slider("RF — Number of Trees", 50, 500, 100, step=50)

    st.markdown("---")
    st.markdown("### 💰 Backtest")
    initial_capital = st.number_input("Initial Capital ($)", value=10000, step=1000)

    run_btn = st.button("🚀 Run Analysis", use_container_width=True, type="primary")

# ── Header ───────────────────────────────────
st.markdown("# 📈 Market Intelligence System")
st.markdown("*ML-powered stock analysis · Linear Regression & Random Forest · Backtesting*")
st.markdown("---")

if not run_btn:
    st.info("👈 Configure your parameters in the sidebar and click **Run Analysis** to begin.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        ### 🔍 Data Pipeline
        - Yahoo Finance via `yfinance`
        - MinMax normalisation
        - MA-10, EMA-10, Lag-1 features
        - RSI-14, MACD indicators
        """)
    with col2:
        st.markdown("""
        ### 🤖 ML Models
        - Linear Regression (baseline)
        - Random Forest (ensemble)
        - RMSE, MAE, R² evaluation
        - Prediction vs Actual charts
        """)
    with col3:
        st.markdown("""
        ### 📊 Backtesting
        - Long/Short signal strategy
        - Equity curve visualisation
        - Sharpe Ratio & Win Rate
        - Max Drawdown analysis
        """)
    st.stop()

# ── Run Pipeline ─────────────────────────────
from src.data_loader         import load_stock_data
from src.preprocessing       import preprocess_data
from src.features            import create_features
from src.split_data          import split_data
from src.model               import train_baseline_model
from src.random_forest_model import train_random_forest
from src.evaluation          import evaluate_model
from src.backtesting         import backtest_strategy
from sklearn.metrics         import mean_absolute_error, r2_score

with st.spinner(f"Loading data for **{symbol}**…"):
    try:
        raw_data = load_stock_data(symbol, str(start_date), str(end_date))
    except Exception as e:
        st.error(f"❌ Data load failed: {e}")
        st.stop()

with st.spinner("Preprocessing & feature engineering…"):
    data, scaler = preprocess_data(raw_data)
    data         = create_features(data)
    X_train, X_test, y_train, y_test = split_data(data)

# ── Raw Price Chart ───────────────────────────
st.subheader(f"📊 {symbol} — Price Overview")

# Un-scaled for display
raw_display = raw_data.copy()
if isinstance(raw_display.columns, pd.MultiIndex):
    raw_display.columns = [c[0] for c in raw_display.columns]

tab_price, tab_indicators = st.tabs(["Price & Volume", "Technical Indicators"])

with tab_price:
    fig_price = make_subplots(rows=2, cols=1, shared_xaxes=True,
                               row_heights=[0.75, 0.25], vertical_spacing=0.03)
    fig_price.add_trace(go.Candlestick(
        x=raw_display.index,
        open=raw_display["Open"], high=raw_display["High"],
        low=raw_display["Low"],   close=raw_display["Close"],
        name="OHLC",
        increasing_line_color="#00d4ff", decreasing_line_color="#f0504f"
    ), row=1, col=1)
    if "Volume" in raw_display.columns:
        fig_price.add_trace(go.Bar(
            x=raw_display.index, y=raw_display["Volume"],
            name="Volume", marker_color="#3a4060", opacity=0.7
        ), row=2, col=1)
    fig_price.update_layout(
        template="plotly_dark", height=500,
        xaxis_rangeslider_visible=False,
        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig_price, use_container_width=True)

with tab_indicators:
    fig_ind = make_subplots(rows=3, cols=1, shared_xaxes=True,
                             row_heights=[0.5, 0.25, 0.25], vertical_spacing=0.05,
                             subplot_titles=("Price + MAs", "RSI-14", "MACD"))
    fig_ind.add_trace(go.Scatter(x=data.index, y=data["Close"],
                                  name="Close (scaled)", line=dict(color="#00d4ff", width=1.2)), row=1, col=1)
    fig_ind.add_trace(go.Scatter(x=data.index, y=data["MA_10"],
                                  name="MA-10", line=dict(color="#f0c040", width=1, dash="dot")), row=1, col=1)
    fig_ind.add_trace(go.Scatter(x=data.index, y=data["MA_20"],
                                  name="MA-20", line=dict(color="#b06aff", width=1, dash="dot")), row=1, col=1)
    # RSI
    fig_ind.add_trace(go.Scatter(x=data.index, y=data["RSI_14"],
                                  name="RSI-14", line=dict(color="#ff9f40", width=1.2)), row=2, col=1)
    fig_ind.add_hline(y=70, line_dash="dash", line_color="red",   opacity=0.5, row=2, col=1)
    fig_ind.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.5, row=2, col=1)
    # MACD
    fig_ind.add_trace(go.Scatter(x=data.index, y=data["MACD"],
                                  name="MACD", line=dict(color="#00d4ff", width=1.2)), row=3, col=1)
    fig_ind.add_trace(go.Scatter(x=data.index, y=data["MACD_Signal"],
                                  name="Signal", line=dict(color="#f0c040", width=1)), row=3, col=1)
    fig_ind.update_layout(
        template="plotly_dark", height=600,
        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
        margin=dict(l=0, r=0, t=30, b=0), showlegend=True,
    )
    st.plotly_chart(fig_ind, use_container_width=True)

# ── ML Models ────────────────────────────────
st.markdown("---")
st.subheader("🤖 Model Predictions")

results = {}

if run_lr:
    with st.spinner("Training Linear Regression…"):
        lr_model             = train_baseline_model(X_train, y_train)
        lr_preds, lr_rmse    = evaluate_model(lr_model, X_test, y_test)
        lr_mae   = mean_absolute_error(y_test, lr_preds)
        lr_r2    = r2_score(y_test, lr_preds)
        results["Linear Regression"] = dict(preds=lr_preds, rmse=lr_rmse, mae=lr_mae, r2=lr_r2)

if run_rf:
    with st.spinner(f"Training Random Forest ({n_trees} trees)…"):
        rf_model             = train_random_forest(X_train, y_train, n_estimators=n_trees)
        rf_preds, rf_rmse    = evaluate_model(rf_model, X_test, y_test)
        rf_mae   = mean_absolute_error(y_test, rf_preds)
        rf_r2    = r2_score(y_test, rf_preds)
        results["Random Forest"] = dict(preds=rf_preds, rmse=rf_rmse, mae=rf_mae, r2=rf_r2)

if not results:
    st.warning("Please enable at least one model in the sidebar.")
    st.stop()

# Metrics row
cols = st.columns(len(results) * 3)
ci = 0
colors = {"Linear Regression": "#f0c040", "Random Forest": "#00d4ff"}
for name, r in results.items():
    cols[ci].metric(f"{name} — RMSE", f"{r['rmse']:.5f}")
    cols[ci+1].metric(f"{name} — MAE",  f"{r['mae']:.5f}")
    cols[ci+2].metric(f"{name} — R²",   f"{r['r2']:.4f}")
    ci += 3

# Prediction charts
for name, r in results.items():
    fig_pred = go.Figure()
    fig_pred.add_trace(go.Scatter(
        y=y_test.values, name="Actual",
        line=dict(color="#00d4ff", width=1.5)
    ))
    fig_pred.add_trace(go.Scatter(
        y=r["preds"].ravel(), name="Predicted",
        line=dict(color=colors.get(name, "#f0c040"), width=1.5, dash="dash")
    ))
    fig_pred.update_layout(
        title=f"{name} — Predicted vs Actual",
        xaxis_title="Days", yaxis_title="Price (Scaled)",
        template="plotly_dark", height=350,
        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
        margin=dict(l=0, r=0, t=40, b=0),
    )
    st.plotly_chart(fig_pred, use_container_width=True)

# ── Backtesting ───────────────────────────────
st.markdown("---")
st.subheader("📊 Backtesting — Strategy Performance")

bt_results = {}
for name, r in results.items():
    bt = backtest_strategy(r["preds"], y_test, initial_capital=initial_capital)
    bt_results[name] = bt

# Summary metrics
st.markdown("#### Performance Summary")
bt_cols = st.columns(len(bt_results) * 4)
ci = 0
for name, bt in bt_results.items():
    bt_cols[ci].metric(f"{name}\nFinal Value",  f"${bt['final_value']:,.0f}")
    bt_cols[ci+1].metric("Total Return",        f"{bt['total_return']*100:.2f}%",
                          delta=f"{bt['total_return']*100:.2f}%")
    bt_cols[ci+2].metric("Sharpe Ratio",        f"{bt['sharpe_ratio']:.3f}")
    bt_cols[ci+3].metric("Win Rate",            f"{bt['win_rate']*100:.1f}%")
    ci += 4

# Equity curves
fig_eq = go.Figure()
for name, bt in bt_results.items():
    fig_eq.add_trace(go.Scatter(
        y=bt["equity_curve"], name=name,
        line=dict(color=colors.get(name, "#aaa"), width=2),
        fill="tozeroy", fillcolor=colors.get(name, "#aaa").replace("#", "rgba(") + ",0.05)"
            if False else None,
    ))
fig_eq.add_hline(y=initial_capital, line_dash="dash",
                  line_color="white", opacity=0.4, annotation_text="Initial Capital")
fig_eq.update_layout(
    title="Equity Curve Comparison",
    xaxis_title="Days", yaxis_title="Portfolio Value ($)",
    template="plotly_dark", height=400,
    paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
    margin=dict(l=0, r=0, t=40, b=0),
)
st.plotly_chart(fig_eq, use_container_width=True)

# Drawdown chart
if bt_results:
    fig_dd = go.Figure()
    for name, bt in bt_results.items():
        curve   = bt["equity_curve"]
        peak    = np.maximum.accumulate(curve)
        dd_pct  = (curve - peak) / (peak + 1e-9) * 100
        fig_dd.add_trace(go.Scatter(
            y=dd_pct, name=f"{name} Drawdown",
            line=dict(color=colors.get(name, "#aaa"), width=1.5),
            fill="tozeroy",
        ))
    fig_dd.update_layout(
        title="Drawdown (%)",
        xaxis_title="Days", yaxis_title="Drawdown (%)",
        template="plotly_dark", height=300,
        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
        margin=dict(l=0, r=0, t=40, b=0),
    )
    st.plotly_chart(fig_dd, use_container_width=True)

# ── Model Comparison Table ────────────────────
st.markdown("---")
st.subheader("📋 Full Comparison Table")

rows = []
for name, r in results.items():
    bt = bt_results[name]
    rows.append({
        "Model":          name,
        "RMSE":           f"{r['rmse']:.5f}",
        "MAE":            f"{r['mae']:.5f}",
        "R²":             f"{r['r2']:.4f}",
        "Final Portfolio":f"${bt['final_value']:,.2f}",
        "Total Return":   f"{bt['total_return']*100:.2f}%",
        "Sharpe Ratio":   f"{bt['sharpe_ratio']:.3f}",
        "Win Rate":       f"{bt['win_rate']*100:.1f}%",
        "Max Drawdown":   f"{bt['max_drawdown']:.4f}",
    })

st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)

st.markdown("---")
st.caption("MIS · Market Intelligence System · Built with Streamlit, scikit-learn & yfinance")
