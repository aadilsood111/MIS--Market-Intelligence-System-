import yfinance as yf


def load_stock_data(symbol="AAPL", start="2020-01-01", end="2024-01-01"):
    """Download historical OHLCV data from Yahoo Finance."""
    data = yf.download(symbol, start=start, end=end, progress=False)
    if data is None or len(data) == 0:
        raise ValueError(f"No data returned for symbol '{symbol}'. Check the ticker and date range.")
    # Flatten multi-level columns if present (yfinance >=0.2.x)
    if isinstance(data.columns, __import__("pandas").MultiIndex):
        data.columns = [col[0] for col in data.columns]
    print(f"[data_loader] Loaded {len(data)} rows for {symbol}")
    return data
