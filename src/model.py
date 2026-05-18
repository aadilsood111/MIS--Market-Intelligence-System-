from sklearn.linear_model import LinearRegression


def train_baseline_model(X_train, y_train):
    """Train an Ordinary Least Squares Linear Regression model."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("[model] Linear Regression trained.")
    return model
