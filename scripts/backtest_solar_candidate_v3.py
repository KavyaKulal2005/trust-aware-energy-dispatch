
import json
import numpy as np
import pandas as pd

import historical_backtesting as backtest


# =========================================================
# VERSION 3 CONFIGURATION
# =========================================================

CUTOFF = pd.Timestamp("2025-04-01 00:00:00")

MODEL_FILE = "solar_weather_model_candidate_v3.joblib"

CLEAN_DATA_FILE = (
    backtest.ROOT
    / "data"
    / "processed"
    / "solar_training_data_cleaned.csv"
)

# Use the cleaned dataset throughout the backtest.
backtest.DATA_FILE = CLEAN_DATA_FILE

# Evaluate the cleaned target, never the original Solar column.
backtest.TARGETS = {
    "solar": {
        "target": "Solar_clean",
        "model_file": MODEL_FILE,
        "weather": True,
    }
}

# Separate V3 output files.
backtest.PREDICTION_FILE = (
    backtest.OUTPUT_DIR
    / "solar_candidate_v3_recursive_predictions.csv"
)

backtest.METRICS_FILE = (
    backtest.OUTPUT_DIR
    / "solar_candidate_v3_recursive_metrics.csv"
)

backtest.REPORT_FILE = (
    backtest.REPORT_DIR
    / "solar_candidate_v3_recursive_report.json"
)


# =========================================================
# CLEANED DATA VALIDATION
# =========================================================

original_load_data = backtest.load_data


def load_cleaned_data():

    df = original_load_data()

    required = [
        "Solar_clean",
        "solar_training_eligible",
        "solar_quality_flag",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Cleaned dataset missing columns: {missing}"
        )

    df["Solar_clean"] = pd.to_numeric(
        df["Solar_clean"],
        errors="coerce",
    )

    eligible = (
        df["solar_training_eligible"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    # Never use excluded solar readings as actual observations.
    df.loc[
        ~eligible,
        "Solar_clean",
    ] = np.nan

    # Negative cleaned values are invalid.
    df.loc[
        df["Solar_clean"] < 0,
        "Solar_clean",
    ] = np.nan

    print("\nCLEANED SOLAR DATA VALIDATION")
    print("-" * 60)

    print("Total records:", len(df))

    print(
        "Eligible solar observations:",
        int(df["Solar_clean"].notna().sum()),
    )

    print(
        "Excluded or missing solar observations:",
        int(df["Solar_clean"].isna().sum()),
    )

    print("\nQuality flags:")
    print(
        df["solar_quality_flag"]
        .value_counts()
        .to_string()
    )

    if df["Solar_clean"].notna().sum() == 0:
        raise ValueError(
            "No eligible cleaned solar observations available."
        )

    return df


backtest.load_data = load_cleaned_data


# =========================================================
# FORECAST ORIGIN CONTROL
# =========================================================

original_get_origins = backtest.get_origins


def get_origins_after_cutoff(df, target):

    origins, original_test_start, split_index = (
        original_get_origins(df, target)
    )

    filtered_origins = [
        origin
        for origin in origins
        if origin >= CUTOFF
    ]

    if not filtered_origins:
        raise ValueError(
            "No valid cleaned-data forecast origins "
            "on or after April 1, 2025."
        )

    print("\nLEAKAGE-FREE V3 RECURSIVE TEST WINDOW")
    print("-" * 60)

    print("Required earliest origin:", CUTOFF)

    print("Original chronological test start:",
          original_test_start)

    print("First selected origin:",
          min(filtered_origins))

    print("Last selected origin:",
          max(filtered_origins))

    print("Selected origins:",
          len(filtered_origins))

    return (
        filtered_origins,
        CUTOFF,
        split_index,
    )


backtest.get_origins = get_origins_after_cutoff


# =========================================================
# RUN V3 RECURSIVE BACKTEST
# =========================================================

if __name__ == "__main__":

    print("=" * 70)
    print("SOLAR CANDIDATE V3 — CLEANED RECURSIVE BACKTEST")
    print("=" * 70)

    print("\nDataset:")
    print(CLEAN_DATA_FILE)

    print("\nModel:")
    print(MODEL_FILE)

    print("\nModel training end:")
    print("2025-02-28 23:00:00")

    print("\nCalibration:")
    print("2025-03-01 to 2025-03-31")

    print("\nEarliest forecast origin:")
    print(CUTOFF)

    print("\nForecast horizons:")
    print(backtest.HORIZONS)

    print("\nForecast history:")
    print("Solar_clean actual observations before origin.")
    print("Recursive model predictions after origin.")

    print("\nPersistence baseline:")
    print("Last eligible observation at forecast origin.")

    # Run the existing recursive backtesting engine.
    backtest.main()

    # -----------------------------------------------------
    # Add explicit provenance to the report.
    # -----------------------------------------------------

    with open(
        backtest.REPORT_FILE,
        "r",
        encoding="utf-8",
    ) as file:

        report = json.load(file)

    report["candidate_model_file"] = MODEL_FILE

    report["model_version"] = "solar_candidate_v3"

    report["model_training_end"] = (
        "2025-02-28 23:00:00"
    )

    report["calibration_period"] = (
        "2025-03-01 00:00:00 to "
        "2025-03-31 23:00:00"
    )

    report["minimum_forecast_origin"] = str(
        CUTOFF
    )

    report["evaluation_target"] = "Solar_clean"

    report["evaluation_dataset"] = str(
        CLEAN_DATA_FILE
    )

    report["evaluation_type"] = (
        "Recursive multi-horizon rolling-origin backtest. "
        "All forecast origins are on or after April 1, 2025. "
        "Cleaned eligible solar observations are used for "
        "historical actuals. Model predictions are recursively "
        "appended to forecast history."
    )

    report["cleaning_policy"] = {
        "excluded_observations_used_as_actuals": False,
        "negative_solar_used": False,
        "reference_only_sources_used": False,
        "missing_solar_filled": False,
        "interpolation_performed": False,
    }

    report["important_limitations"] = [
        "This is a research backtest, not operational certification.",
        "One-step training metrics do not establish recursive performance.",
        "ERA5 historical weather is oracle weather, not archived operational forecast weather.",
        "Forecast origins require 168 contiguous eligible historical solar observations.",
        "Forecasts stop at timestamp gaps or continuity-segment boundaries.",
        "Missing or excluded future actual values are not scored.",
        "No live SCADA/EMS connection or automatic dispatch is enabled.",
    ]

    with open(
        backtest.REPORT_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            default=str,
        )

    # -----------------------------------------------------
    # Display saved outputs.
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("SOLAR CANDIDATE V3 RECURSIVE BACKTEST COMPLETED")
    print("=" * 70)

    print("\nPredictions:")
    print(backtest.PREDICTION_FILE)

    print("\nMetrics:")
    print(backtest.METRICS_FILE)

    print("\nReport:")
    print(backtest.REPORT_FILE)

    print("\nV2 files and existing production models were not modified.")
