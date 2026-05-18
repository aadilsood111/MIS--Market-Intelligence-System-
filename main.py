"""
MIS · Market Intelligence System
---------------------------------
Simple CLI pipeline — runs end-to-end and saves a prediction plot.

Usage:
    python main.py
"""

import matplotlib.pyplot as plt

from src.data_loader   import load_stock_data
from src.preprocessing import preprocess_data
from src.features      import create_features
from src.split_data    import split_data
from src.model         import train_baseline_model
from src.evaluation    import evaluate_model

# ── Config ──────────────────────────────────
SYMBOL = "AAPL"
START  = "2020-01-01"
END    = "2024-01-01"

# ── Pipeline ────────────────────────────────
print("\n=== MIS · Baseline Pipeline ===\n")

data                             = load_stock_data(SYMBOL, START, END)
data, scaler                     = preprocess_data(data)
data                             = create_features(data)
X_train, X_test, y_train, y_test = split_data(data)
model                            = train_baseline_model(X_train, y_train)
predictions, rmse                = evaluate_model(model, X_test, y_test)

print(f"\nBaseline RMSE: {rmse:.5f}")

# ── Plot ─────────────────────────────────────
plt.figure(figsize=(12, 5))
plt.plot(y_test.values,  label="Actual",    color="#00d4ff", linewidth=1.4)
plt.plot(predictions,    label="Predicted", color="#f0c040", linewidth=1.4, linestyle="--")
plt.title(f"{SYMBOL} — Baseline Prediction")
plt.xlabel("Days"); plt.ylabel("Price (Scaled)")
plt.legend(); plt.tight_layout()
plt.savefig("baseline_prediction.png", dpi=120)
print("Plot saved → baseline_prediction.png")
