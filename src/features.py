def create_features(data):
    """Add MA_10, EMA_10, Lag_1, RSI_14, MACD, and Volume_Change features."""
    import numpy as np
    data = data.copy()

    # Core features (used by models)
    data["MA_10"]  = data["Close"].rolling(window=10).mean()
    data["EMA_10"] = data["Close"].ewm(span=10).mean()
    data["Lag_1"]  = data["Close"].shift(1)

    # Extra indicator features (for dashboard display)
    data["MA_20"]  = data["Close"].rolling(window=20).mean()
    data["MA_50"]  = data["Close"].rolling(window=50).mean()

    # RSI 14
    delta = data["Close"].diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss.replace(0, 1e-9)
    data["RSI_14"] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = data["Close"].ewm(span=12).mean()
    ema26 = data["Close"].ewm(span=26).mean()
    data["MACD"]        = ema12 - ema26
    data["MACD_Signal"] = data["MACD"].ewm(span=9).mean()

    # Volume change %
    if "Volume" in data.columns:
        data["Volume_Change"] = data["Volume"].pct_change() * 100

    data = data.dropna()
    print("[features] Engineering complete. Columns:", list(data.columns))
    return data
