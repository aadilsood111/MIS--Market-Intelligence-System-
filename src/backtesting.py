import numpy as np


def backtest_strategy(predictions, y_test, initial_capital=10_000):
    """
    Simulate a simple long/short strategy:
    - Go long  (+1) when predicted price > previous actual (expect rise)
    - Go short (-1) otherwise

    Returns a dict with performance metrics and equity curve.
    """
    pred_arr   = predictions.ravel()
    actual_arr = y_test.values.ravel() if hasattr(y_test, "values") else y_test.ravel()

    # Position: long if predicted > current actual, else short
    positions       = np.where(pred_arr > actual_arr, 1, -1)
    price_changes   = np.diff(actual_arr)
    strategy_returns = positions[:-1] * price_changes

    cumulative    = np.cumsum(strategy_returns)
    equity_curve  = initial_capital + cumulative * initial_capital

    final_value   = float(equity_curve[-1]) if len(equity_curve) > 0 else initial_capital
    total_return  = (final_value - initial_capital) / initial_capital

    daily_std     = float(np.std(strategy_returns)) or 1e-9
    sharpe_ratio  = float((np.mean(strategy_returns) / daily_std) * np.sqrt(252))

    running_max   = np.maximum.accumulate(cumulative)
    drawdowns     = running_max - cumulative
    max_drawdown  = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

    # Win rate
    wins      = np.sum(strategy_returns > 0)
    win_rate  = float(wins / len(strategy_returns)) if len(strategy_returns) > 0 else 0.0

    print(f"[backtest] Final: ${final_value:,.2f} | Return: {total_return*100:.2f}% | "
          f"Sharpe: {sharpe_ratio:.3f} | Win Rate: {win_rate*100:.1f}%")

    return {
        "final_value":   final_value,
        "total_return":  total_return,
        "sharpe_ratio":  sharpe_ratio,
        "max_drawdown":  max_drawdown,
        "win_rate":      win_rate,
        "equity_curve":  equity_curve,
    }
