def split_data(data, train_ratio=0.8):
    """Time-based 80/20 train-test split."""
    X = data[["MA_10", "EMA_10", "Lag_1"]]
    y = data["Close"]
    idx = int(len(data) * train_ratio)
    X_train, X_test = X.iloc[:idx], X.iloc[idx:]
    y_train, y_test = y.iloc[:idx], y.iloc[idx:]
    print(f"[split_data] Train: {len(X_train)}, Test: {len(X_test)}")
    return X_train, X_test, y_train, y_test
