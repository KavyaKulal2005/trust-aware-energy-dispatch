import numpy as np

def mean_shift_score(reference, current, eps=1e-9):
    """Absolute standardized mean difference; a simple monitoring signal."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if len(ref) < 2 or len(cur) < 2:
        raise ValueError("Need at least two finite observations in each window.")
    scale = np.std(ref, ddof=1)
    return float(abs(np.mean(cur) - np.mean(ref)) / max(scale, eps))

def detect_mean_shift(reference, current, threshold=0.5):
    score = mean_shift_score(reference, current)
    return {"score": score, "drift_detected": score >= threshold}
