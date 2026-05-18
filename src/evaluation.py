import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate_model(model, X_test, y_test):
    """Return predictions array and RMSE score."""
    predictions = model.predict(X_test).reshape(-1, 1)
    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    mae  = float(mean_absolute_error(y_test, predictions))
    r2   = float(r2_score(y_test, predictions))
    print(f"[evaluation] RMSE: {rmse:.5f} | MAE: {mae:.5f} | R²: {r2:.4f}")
    return predictions, rmse
