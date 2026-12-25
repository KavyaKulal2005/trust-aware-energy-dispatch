def forecast_trust(coverage_error, drift_score, max_coverage_error=0.15,
                   drift_threshold=1.0):
    """
    Transparent heuristic trust score in [0, 1].
    Lower calibration error and lower drift yield higher trust.
    This is a project baseline, not a statistically validated probability.
    """
    calibration_component = max(0.0, 1.0 - abs(coverage_error) / max_coverage_error)
    drift_component = max(0.0, 1.0 - drift_score / drift_threshold)
    return round(0.5 * calibration_component + 0.5 * drift_component, 4)
