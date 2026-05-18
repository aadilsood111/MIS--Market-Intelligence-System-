from sklearn.preprocessing import MinMaxScaler


def preprocess_data(data):
    """Drop NaNs and MinMax-scale the Close column."""
    data = data.copy()
    data = data.dropna()
    scaler = MinMaxScaler()
    data["Close"] = scaler.fit_transform(data[["Close"]])
    print("[preprocessing] Data normalised. Shape:", data.shape)
    return data, scaler
