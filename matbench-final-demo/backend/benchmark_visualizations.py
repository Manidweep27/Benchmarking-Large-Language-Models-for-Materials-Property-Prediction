
import os
import matplotlib
matplotlib.use("Agg")


import matplotlib.pyplot as plt
import numpy as np


def create_regression_plots(y_true, y_pred, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Actual vs Predicted
    plt.figure(figsize=(7, 5))
    plt.scatter(y_true, y_pred, alpha=0.6)

    minimum = min(y_true.min(), y_pred.min())
    maximum = max(y_true.max(), y_pred.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title("Actual vs Predicted")
    plt.tight_layout()

    actual_path = os.path.join(
        output_dir, "actual_vs_predicted.png"
    )
    plt.savefig(actual_path, dpi=150)
    plt.close()

    # Residual distribution
    residuals = y_true - y_pred

    plt.figure(figsize=(7, 5))
    plt.hist(residuals, bins=30)
    plt.xlabel("Prediction Error")
    plt.ylabel("Frequency")
    plt.title("Residual Error Distribution")
    plt.tight_layout()

    residual_path = os.path.join(
        output_dir, "residual_distribution.png"
    )
    plt.savefig(residual_path, dpi=150)
    plt.close()

    return {
        "actual_vs_predicted": actual_path,
        "residual_distribution": residual_path
    }
