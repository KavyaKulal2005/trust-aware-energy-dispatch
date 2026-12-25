
import json
import pandas as pd

import historical_backtesting as backtest


# ---------------------------------------------------------
# VERSION 2 CONFIGURATION
# ---------------------------------------------------------

CUTOFF = pd.Timestamp("2025-04-01 00:00:00")

MODEL_FILE = "solar_weather_model_candidate_v2.joblib"

backtest.TARGETS = {
    "solar": {
        "target": "Solar",
        "model_file": MODEL_FILE,
        "weather": True,
    }
}

# Keep all Version 2 outputs separate.
backtest.PREDICTION_FILE = (
    backtest.OUTPUT_DIR
    / "solar_candidate_v2_recursive_predictions.csv"
)

backtest.METRICS_FILE = (
    backtest.OUTPUT_DIR
    / "solar_candidate_v2_recursive_metrics.csv"
)

backtest.REPORT_FILE = (
    backtest.REPORT_DIR
    / "solar_candidate_v2_recursive_report.json"
)


# ---------------------------------------------------------
# ENFORCE APRIL 1 OR LATER FORECAST ORIGINS
# ---------------------------------------------------------

original_get_origins = backtest.get_origins


def get_origins_after_cutoff(df, target):
    origins, original_test_start, split_index = (
        original_get_origins(df, target)
    )

    filtered_origins = [
        origin for origin in origins
        if origin >= CUTOFF
    ]

    if not filtered_origins:
        raise ValueError(
            "No valid forecast origins on or after April 1, 2025."
        )

    print("\nLEAKAGE-FREE RECURSIVE TEST WINDOW")
    print("Required earliest origin:", CUTOFF)
    print("First selected origin:", min(filtered_origins))
    print("Last selected origin:", max(filtered_origins))
    print("Selected origins:", len(filtered_origins))

    return filtered_origins, CUTOFF, split_index


backtest.get_origins = get_origins_after_cutoff


# ---------------------------------------------------------
# RUN
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=" * 65)
    print("SOLAR CANDIDATE V2 — RECURSIVE BACKTEST")
    print("=" * 65)

    print("Model:", MODEL_FILE)
    print("Training end: 2025-02-28 23:00:00")
    print("Calibration: March 2025")
    print("Earliest forecast origin:", CUTOFF)
    print("Horizons:", backtest.HORIZONS)

    backtest.main()

    # Add explicit evaluation provenance.
    with open(
        backtest.REPORT_FILE,
        "r",
        encoding="utf-8"
    ) as file:
        report = json.load(file)

    report["candidate_model_file"] = MODEL_FILE
    report["model_training_end"] = "2025-02-28 23:00:00"
    report["calibration_period"] = (
        "2025-03-01 00:00:00 to 2025-03-31 23:00:00"
    )
    report["minimum_forecast_origin"] = str(CUTOFF)
    report["evaluation_type"] = (
        "Recursive multi-horizon rolling-origin backtest. "
        "All forecast origins are on or after April 1, 2025. "
        "Predictions are recursively appended to forecast history."
    )

    with open(
        backtest.REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=2)

    print("\nVERSION 2 RECURSIVE BACKTEST COMPLETED")
    print("Predictions:", backtest.PREDICTION_FILE)
    print("Metrics:", backtest.METRICS_FILE)
    print("Report:", backtest.REPORT_FILE)

    print("\nOriginal models and reports were not modified.")
