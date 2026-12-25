import numpy as np

def conformal_quantile(y_true, y_pred, coverage=0.90):
    residuals = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    if len(residuals) == 0:
        raise ValueError("Calibration residuals are empty.")
    # Finite-sample split-conformal quantile.
    n = len(residuals)
    rank = min(int(np.ceil((n + 1) * coverage)), n)
    return float(np.partition(residuals, rank - 1)[rank - 1])

def prediction_interval(predictions, radius):
    p = np.asarray(predictions)
    return p - radius, p + radius
