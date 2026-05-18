"""
MIS · Market Intelligence System
---------------------------------
Extended CLI pipeline — Linear Regression + Random Forest + Backtest.

Usage:
    python main_extended.py
"""

from src.data_loader         import load_stock_data
from src.preprocessing       import preprocess_data
from src.features            import create_features
from src.split_data          import split_data
from src.model               import train_baseline_model
from src.random_forest_model import train_random_forest
from src.evaluation          import evaluate_model
from src.visualization       import plot_predictions
from src.backtesting         import backtest_strategy

SYMBOL = "AAPL"
START  = "2020-01-01"
END    = "2024-01-01"

print("\n=== MIS · Extended Pipeline ===\n")

# Step 1–4: Load, preprocess, feature-engineer, split
data                             = load_stock_data(SYMBOL, START, END)
data, _                          = preprocess_data(data)
data                             = create_features(data)
X_train, X_test, y_train, y_test = split_data(data)

# Step 5a: Baseline model
print("\n--- Linear Regression ---")
baseline_model        = train_baseline_model(X_train, y_train)
b_predictions, b_rmse = evaluate_model(baseline_model, X_test, y_test)
plot_predictions(y_test, b_predictions, "Linear Regression")

# Step 5b: Random Forest
print("\n--- Random Forest ---")
rf_model              = train_random_forest(X_train, y_train)
r_predictions, r_rmse = evaluate_model(rf_model, X_test, y_test)
plot_predictions(y_test, r_predictions, "Random Forest")

# Step 6: Backtest both
print("\n--- Backtesting ---")
bt_base = backtest_strategy(b_predictions, y_test)
bt_rf   = backtest_strategy(r_predictions, y_test)

# Summary
print("\n=== SUMMARY ===")
print(f"Linear Regression RMSE : {b_rmse:.5f}")
print(f"Random Forest RMSE     : {r_rmse:.5f}")
print(f"LR  Final Portfolio    : ${bt_base['final_value']:,.2f}")
print(f"RF  Final Portfolio    : ${bt_rf['final_value']:,.2f}")
print(f"LR  Sharpe Ratio       : {bt_base['sharpe_ratio']:.4f}")
print(f"RF  Sharpe Ratio       : {bt_rf['sharpe_ratio']:.4f}")
print(f"LR  Win Rate           : {bt_base['win_rate']*100:.1f}%")
print(f"RF  Win Rate           : {bt_rf['win_rate']*100:.1f}%")
