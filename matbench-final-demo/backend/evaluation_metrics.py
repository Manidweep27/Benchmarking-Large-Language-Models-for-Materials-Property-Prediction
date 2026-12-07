
import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    return {
        "MAE": round(float(mae), 5),
        "RMSE": round(float(rmse), 5),
        "R2": round(float(r2), 5)
    }


def classification_metrics(y_true, y_pred, y_prob=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    results = {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "Precision": round(float(
            precision_score(y_true, y_pred, zero_division=0)
        ), 5),
        "Recall": round(float(
            recall_score(y_true, y_pred, zero_division=0)
        ), 5),
        "F1": round(float(
            f1_score(y_true, y_pred, zero_division=0)
        ), 5),
        "Confusion_Matrix": confusion_matrix(
            y_true, y_pred
        ).tolist()
    }

    if y_prob is not None and len(np.unique(y_true)) == 2:
        results["ROC_AUC"] = round(
            float(roc_auc_score(y_true, y_prob)), 5
        )

    return results
