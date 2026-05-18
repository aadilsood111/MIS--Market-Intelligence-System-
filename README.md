# 📈 MIS — Market Intelligence System

An ML-powered stock analysis tool using Linear Regression and Random Forest models with backtesting and a full Streamlit dashboard.

---

## 🗂️ Project Structure

```
MIS/
├── app.py                  ← Streamlit dashboard (main UI)
├── main.py                 ← CLI: baseline Linear Regression pipeline
├── main_extended.py        ← CLI: LR + Random Forest + Backtest
├── requirements.txt
└── src/
    ├── __init__.py
    ├── data_loader.py       ← yfinance download
    ├── preprocessing.py     ← MinMax scaling
    ├── features.py          ← MA, EMA, Lag, RSI, MACD
    ├── split_data.py        ← 80/20 time-based split
    ├── model.py             ← Linear Regression
    ├── random_forest_model.py ← Random Forest
    ├── evaluation.py        ← RMSE, MAE, R²
    ├── visualization.py     ← Matplotlib PNG export
    └── backtesting.py       ← Long/short strategy + metrics
```

---

## ⚡ Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit Dashboard (recommended)

```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

### 3. Run CLI pipelines (optional)

```bash
# Baseline Linear Regression only
python main.py

# LR + Random Forest + Backtest with printed summary
python main_extended.py
```

---

## 🖥️ Dashboard Features

| Section | Details |
|---|---|
| **Price Overview** | Candlestick chart + Volume bar |
| **Technical Indicators** | Price + MAs, RSI-14, MACD |
| **Model Predictions** | Predicted vs Actual — LR & RF |
| **Metrics** | RMSE, MAE, R² per model |
| **Backtesting** | Equity curve, Sharpe, Win Rate, Drawdown |
| **Comparison Table** | Side-by-side full performance summary |

---

## ⚙️ Configuration

All parameters are set via the **Streamlit sidebar**:

- Stock symbol (e.g. `AAPL`, `TSLA`, `MSFT`, `GOOGL`)
- Date range
- Enable/disable models
- Random Forest tree count (50–500)
- Initial backtest capital

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `yfinance` | Download stock data |
| `scikit-learn` | ML models + metrics |
| `pandas` / `numpy` | Data manipulation |
| `plotly` | Interactive charts |
| `streamlit` | Dashboard UI |
| `matplotlib` | CLI PNG export |
