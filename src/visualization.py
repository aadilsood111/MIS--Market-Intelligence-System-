import matplotlib.pyplot as plt
import os


def plot_predictions(y_test, predictions, model_name="Model", save_dir="."):
    """Save a prediction vs actual line chart as a PNG."""
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(12, 5))
    plt.plot(y_test.values, label="Actual",    color="#00d4ff", linewidth=1.4)
    plt.plot(predictions,   label="Predicted", color="#f0c040", linewidth=1.4, linestyle="--")
    plt.title(f"{model_name} — Predicted vs Actual")
    plt.xlabel("Days")
    plt.ylabel("Price (Scaled)")
    plt.legend()
    plt.tight_layout()
    filename = os.path.join(save_dir, f"{model_name.lower().replace(' ', '_')}_prediction.png")
    plt.savefig(filename, dpi=120)
    plt.close()
    print(f"[visualization] Saved: {filename}")
