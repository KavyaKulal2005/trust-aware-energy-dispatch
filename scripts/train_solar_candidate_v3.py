
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

# Use the separately cleaned dataset.
DATA_FILE = (
    ROOT
    / "data"
    / "processed"
    / "solar_training_data_cleaned.csv"
)

MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

# Version 3 has separate output files.
CANDIDATE_MODEL_FILE = (
    MODEL_DIR / "solar_weather_model_candidate_v3.joblib"
)

PREDICTION_FILE = (
    OUTPUT_DIR / "solar_candidate_v3_test_predictions.csv"
)

REPORT_FILE = (
    REPORT_DIR / "solar_candidate_v3_training_report.json"
)

# IMPORTANT: use the cleaned target, not original Solar.
TARGET = "Solar_clean"

VALID_SOURCE_FREQUENCIES = [
    "10s",
    "300s",
    "3600s",
]

REGIONS = [
    "Rajasthan",
    "Gujarat",
    "Tamil_Nadu",
    "Karnataka",
    "Maharashtra",
    "Andhra_Pradesh",
]

WEATHER_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "cloud_cover",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_speed_100m",
    "shortwave_radiation",
]

LAGS = [1, 2, 3, 24, 168]

# Chronological split.
TRAIN_END = pd.Timestamp("2025-02-28 23:00:00")

CAL_START = pd.Timestamp("2025-03-01 00:00:00")
CAL_END = pd.Timestamp("2025-03-31 23:00:00")

TEST_START = pd.Timestamp("2025-04-01 00:00:00")
TEST_END = pd.Timestamp("2025-06-24 23:00:00")

# Recent training window and recency weighting.
TRAINING_WINDOW_MONTHS = 18
RECENCY_HALF_LIFE_DAYS = 180

RANDOM_STATE = 42


# ============================================================
# 2. LOAD AND VALIDATE CLEANED DATA
# ============================================================

def load_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(
        DATA_FILE,
        low_memory=False,
    )

    required = [
        "Time",
        "Solar",
        "Solar_clean",
        "solar_training_eligible",
        "solar_quality_flag",
        "source_file",
        "source_sampling_frequency",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["Time"] = pd.to_datetime(
        df["Time"],
        errors="coerce",
    )

    df["Solar"] = pd.to_numeric(
        df["Solar"],
        errors="coerce",
    )

    df["Solar_clean"] = pd.to_numeric(
        df["Solar_clean"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["Time"]
    ).copy()

    # Keep only verified primary source-frequency categories.
    df = df[
        df["source_sampling_frequency"].isin(
            VALID_SOURCE_FREQUENCIES
        )
    ].copy()

    # Interpret the CSV eligibility field safely.
    eligible = (
        df["solar_training_eligible"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    # Ensure ineligible rows can never become training targets.
    df.loc[
        ~eligible,
        "Solar_clean",
    ] = np.nan

    # Reject negative cleaned targets.
    df.loc[
        df["Solar_clean"] < 0,
        "Solar_clean",
    ] = np.nan

    df = df.sort_values(
        "Time"
    ).reset_index(drop=True)

    if df["Time"].duplicated().any():
        raise ValueError(
            "Duplicate timestamps found in cleaned dataset."
        )

    if len(df) == 0:
        raise ValueError(
            "No primary-source records remain."
        )

    print("\nDATASET VALIDATION")
    print("-" * 60)

    print("Primary-source rows:", f"{len(df):,}")

    print("Original solar observations:",
          f"{df['Solar'].notna().sum():,}")

    print("Eligible cleaned solar observations:",
          f"{df['Solar_clean'].notna().sum():,}")

    print("Excluded solar observations:",
          f"{df['Solar_clean'].isna().sum():,}")

    print("Start:", df["Time"].min())
    print("End:", df["Time"].max())

    print("\nSource frequencies:")
    print(
        df["source_sampling_frequency"]
        .value_counts()
        .to_string()
    )

    print("\nSolar quality flags:")
    print(
        df["solar_quality_flag"]
        .value_counts()
        .to_string()
    )

    return df


# ============================================================
# 3. WEATHER FEATURES
# ============================================================

def add_weather_features(df):

    df = df.copy()

    features = []

    for variable in WEATHER_VARIABLES:

        columns = [
            f"{region}__{variable}"
            for region in REGIONS
        ]

        missing = [
            column
            for column in columns
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing weather columns for {variable}: "
                f"{missing}"
            )

        values = df[columns].apply(
            pd.to_numeric,
            errors="coerce",
        )

        statistics = {
            "mean": values.mean(axis=1),
            "std": values.std(axis=1, ddof=1),
            "min": values.min(axis=1),
            "max": values.max(axis=1),
        }

        for statistic, result in statistics.items():

            name = f"weather_{variable}_{statistic}"

            df[name] = result

            features.append(name)

    return df, features


# ============================================================
# 4. CALENDAR FEATURES
# ============================================================

def add_calendar_features(df):

    df = df.copy()

    hour = df["Time"].dt.hour
    day = df["Time"].dt.dayofyear
    month = df["Time"].dt.month
    weekday = df["Time"].dt.dayofweek

    df["hour_sin"] = np.sin(
        2 * np.pi * hour / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * hour / 24
    )

    df["day_sin"] = np.sin(
        2 * np.pi * day / 365.25
    )

    df["day_cos"] = np.cos(
        2 * np.pi * day / 365.25
    )

    df["month_sin"] = np.sin(
        2 * np.pi * month / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * month / 12
    )

    df["weekday_sin"] = np.sin(
        2 * np.pi * weekday / 7
    )

    df["weekday_cos"] = np.cos(
        2 * np.pi * weekday / 7
    )

    return df


# ============================================================
# 5. GENERATION LAG FEATURES
# ============================================================

def add_lag_features(df):

    df = df.copy()

    # Start a new segment whenever there is a gap in hourly data.
    df["_segment"] = (
        df["Time"]
        .diff()
        .ne(pd.Timedelta(hours=1))
        .cumsum()
    )

    grouped = df.groupby(
        "_segment",
        sort=False,
    )[TARGET]

    # Historical solar lags.
    for lag in LAGS:

        df[f"lag_{lag}"] = grouped.shift(lag)

    # Three-hour historical average.
    df["rolling_mean_3"] = (
        df.groupby(
            "_segment",
            sort=False,
        )[TARGET]
        .transform(
            lambda series: (
                series
                .shift(1)
                .rolling(
                    3,
                    min_periods=3,
                )
                .mean()
            )
        )
    )

    # Twenty-four-hour historical average.
    df["rolling_mean_24"] = (
        df.groupby(
            "_segment",
            sort=False,
        )[TARGET]
        .transform(
            lambda series: (
                series
                .shift(1)
                .rolling(
                    24,
                    min_periods=24,
                )
                .mean()
            )
        )
    )

    return df


# ============================================================
# 6. METRICS
# ============================================================

def calculate_metrics(data, prediction):

    actual = data[TARGET].to_numpy(
        dtype=float
    )

    persistence = data["lag_1"].to_numpy(
        dtype=float
    )

    prediction = np.maximum(
        np.asarray(prediction, dtype=float),
        0.0,
    )

    error = prediction - actual

    model_mae = mean_absolute_error(
        actual,
        prediction,
    )

    persistence_mae = mean_absolute_error(
        actual,
        persistence,
    )

    return {
        "samples": int(len(actual)),

        "MAE_MW": float(model_mae),

        "RMSE_MW": float(
            np.sqrt(
                mean_squared_error(
                    actual,
                    prediction,
                )
            )
        ),

        "Bias_MW": float(
            np.mean(error)
        ),

        "R2": (
            float(
                r2_score(
                    actual,
                    prediction,
                )
            )
            if np.unique(actual).size > 1
            else None
        ),

        "Persistence_MAE_MW": float(
            persistence_mae
        ),

        "Improvement_over_persistence_percent": float(
            (
                1 - model_mae / max(
                    persistence_mae,
                    1e-9,
                )
            ) * 100
        ),
    }


# ============================================================
# 7. CALIBRATION
# ============================================================

def calculate_q90(errors):

    errors = np.asarray(
        errors,
        dtype=float,
    )

    errors = errors[
        np.isfinite(errors)
    ]

    if len(errors) == 0:
        raise ValueError(
            "No valid calibration residuals."
        )

    level = min(
        1.0,
        np.ceil(
            (len(errors) + 1) * 0.90
        ) / len(errors),
    )

    return float(
        np.quantile(
            errors,
            level,
        )
    )


# ============================================================
# 8. MAIN TRAINING PIPELINE
# ============================================================

def main():

    for folder in [
        MODEL_DIR,
        OUTPUT_DIR,
        REPORT_DIR,
    ]:
        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

    print("\n" + "=" * 65)
    print("SOLAR CANDIDATE V3 TRAINING")
    print("=" * 65)

    # --------------------------------------------------------
    # Load cleaned dataset.
    # --------------------------------------------------------

    df = load_data()

    # --------------------------------------------------------
    # Create features.
    # --------------------------------------------------------

    df, weather_features = add_weather_features(df)

    df = add_calendar_features(df)

    df = add_lag_features(df)

    time_features = [
        "hour_sin",
        "hour_cos",
        "day_sin",
        "day_cos",
        "month_sin",
        "month_cos",
        "weekday_sin",
        "weekday_cos",
    ]

    lag_features = (
        [f"lag_{lag}" for lag in LAGS]
        + [
            "rolling_mean_3",
            "rolling_mean_24",
        ]
    )

    feature_columns = (
        weather_features
        + time_features
        + lag_features
    )

    if len(weather_features) != 32:
        raise ValueError(
            f"Expected 32 weather features, got "
            f"{len(weather_features)}"
        )

    if len(feature_columns) != 47:
        raise ValueError(
            f"Expected 47 total features, got "
            f"{len(feature_columns)}"
        )

    df[feature_columns] = df[
        feature_columns
    ].apply(
        pd.to_numeric,
        errors="coerce",
    )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # Excluded solar observations remain NaN.
    # Lag windows containing excluded historical readings
    # are also removed when required lag features are missing.

    df = df.dropna(
        subset=[
            TARGET,
            *feature_columns,
        ]
    ).copy()

    df = df.sort_values(
        "Time"
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "No usable rows remain after feature preparation."
        )

    # --------------------------------------------------------
    # Chronological split.
    # --------------------------------------------------------

    train_start = (
        TRAIN_END
        - pd.DateOffset(
            months=TRAINING_WINDOW_MONTHS
        )
    )

    train = df[
        (df["Time"] >= train_start)
        & (df["Time"] <= TRAIN_END)
    ].copy()

    calibration = df[
        (df["Time"] >= CAL_START)
        & (df["Time"] <= CAL_END)
    ].copy()

    test = df[
        (df["Time"] >= TEST_START)
        & (df["Time"] <= TEST_END)
    ].copy()

    if min(
        len(train),
        len(calibration),
        len(test),
    ) == 0:
        raise ValueError(
            "A chronological data split is empty. "
            "Check dates and cleaned observations."
        )

    print("\nCHRONOLOGICAL DATA SPLIT")
    print("-" * 65)

    print(
        "Training:",
        train["Time"].min(),
        "to",
        train["Time"].max(),
        "| rows:",
        len(train),
    )

    print(
        "Calibration:",
        calibration["Time"].min(),
        "to",
        calibration["Time"].max(),
        "| rows:",
        len(calibration),
    )

    print(
        "Testing:",
        test["Time"].min(),
        "to",
        test["Time"].max(),
        "| rows:",
        len(test),
    )

    # --------------------------------------------------------
    # Recency weighting.
    # --------------------------------------------------------

    age_days = (
        TRAIN_END - train["Time"]
    ).dt.total_seconds() / 86400.0

    sample_weights = np.power(
        0.5,
        np.maximum(
            age_days,
            0,
        ) / RECENCY_HALF_LIFE_DAYS,
    )

    # --------------------------------------------------------
    # Train model.
    # --------------------------------------------------------

    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.045,
        max_leaf_nodes=20,
        l2_regularization=1.5,
        min_samples_leaf=30,
        random_state=RANDOM_STATE,
    )

    print("\nTraining Solar Candidate V3...")

    model.fit(
        train[feature_columns],
        train[TARGET].astype(float),
        sample_weight=sample_weights,
    )

    # --------------------------------------------------------
    # Calibration.
    # --------------------------------------------------------

    calibration_prediction = np.maximum(
        model.predict(
            calibration[feature_columns]
        ),
        0.0,
    )

    calibration_errors = np.abs(
        calibration[TARGET].to_numpy(dtype=float)
        - calibration_prediction
    )

    q90 = calculate_q90(
        calibration_errors
    )

    # --------------------------------------------------------
    # Independent one-step test.
    # --------------------------------------------------------

    test_prediction = np.maximum(
        model.predict(
            test[feature_columns]
        ),
        0.0,
    )

    actual = test[TARGET].to_numpy(
        dtype=float
    )

    persistence = test["lag_1"].to_numpy(
        dtype=float
    )

    lower = np.maximum(
        test_prediction - q90,
        0.0,
    )

    upper = test_prediction + q90

    interval_coverage = float(
        np.mean(
            (actual >= lower)
            & (actual <= upper)
        )
    )

    # --------------------------------------------------------
    # Overall, daytime and nighttime metrics.
    # --------------------------------------------------------

    results = {}

    results["overall"] = calculate_metrics(
        test,
        test_prediction,
    )

    hours = test["Time"].dt.hour

    daytime_mask = (
        (hours >= 6)
        & (hours < 18)
    )

    nighttime_mask = ~daytime_mask

    results["daytime_06_18"] = calculate_metrics(
        test.loc[daytime_mask],
        test_prediction[
            daytime_mask.to_numpy()
        ],
    )

    results["nighttime"] = calculate_metrics(
        test.loc[nighttime_mask],
        test_prediction[
            nighttime_mask.to_numpy()
        ],
    )

    results["overall"]["calibration_q90_MW"] = q90

    results["overall"]["test_interval_coverage"] = (
        interval_coverage
    )

    # --------------------------------------------------------
    # Save independent test predictions.
    # --------------------------------------------------------

    predictions = pd.DataFrame({

        "Time": test["Time"].to_numpy(),

        "actual_mw": actual,

        "predicted_mw": test_prediction,

        "persistence_mw": persistence,

        "lower_90_mw": lower,

        "upper_90_mw": upper,

        "absolute_error_mw": np.abs(
            actual - test_prediction
        ),

        "persistence_absolute_error_mw": np.abs(
            actual - persistence
        ),
    })

    predictions.to_csv(
        PREDICTION_FILE,
        index=False,
    )

    # --------------------------------------------------------
    # Save candidate model package.
    # --------------------------------------------------------

    package = {

        "model": model,

        "feature_columns": feature_columns,

        "weather_variables": WEATHER_VARIABLES,

        "target_column": TARGET,

        "interval_error_q90": q90,

        "interval_error": q90,

        "calibration_uncertainty": q90,

        "model_name": "solar",

        "model_version": "candidate_v3",

        "weather_model": "ERA5 historical reanalysis",

        "forecast_design": (
            "Cleaned solar target, recent training window, "
            "recency-weighted HistGradientBoostingRegressor"
        ),

        "training_start": str(
            train["Time"].min()
        ),

        "training_end": str(
            train["Time"].max()
        ),

        "calibration_start": str(
            calibration["Time"].min()
        ),

        "calibration_end": str(
            calibration["Time"].max()
        ),

        "test_start": str(
            test["Time"].min()
        ),

        "test_end": str(
            test["Time"].max()
        ),
    }

    joblib.dump(
        package,
        CANDIDATE_MODEL_FILE,
    )

    # --------------------------------------------------------
    # Save report.
    # --------------------------------------------------------

    report = {

        "status": "CANDIDATE_V3_TRAINING_COMPLETED",

        "candidate_model": str(
            CANDIDATE_MODEL_FILE
        ),

        "dataset": str(
            DATA_FILE
        ),

        "target_column": TARGET,

        "training_window_months": (
            TRAINING_WINDOW_MONTHS
        ),

        "recency_half_life_days": (
            RECENCY_HALF_LIFE_DAYS
        ),

        "feature_count": len(
            feature_columns
        ),

        "feature_columns": feature_columns,

        "training_rows": int(
            len(train)
        ),

        "calibration_rows": int(
            len(calibration)
        ),

        "test_rows": int(
            len(test)
        ),

        "training_start": str(
            train["Time"].min()
        ),

        "training_end": str(
            train["Time"].max()
        ),

        "calibration_start": str(
            calibration["Time"].min()
        ),

        "calibration_end": str(
            calibration["Time"].max()
        ),

        "test_start": str(
            test["Time"].min()
        ),

        "test_end": str(
            test["Time"].max()
        ),

        "metrics": results,

        "prediction_file": str(
            PREDICTION_FILE
        ),

        "data_quality": {
            "cleaned_target": TARGET,
            "original_target_preserved": True,
            "excluded_targets_used_for_training": False,
            "missing_values_filled_with_zero": False,
            "interpolation_performed": False,
        },

        "limitations": [
            "Candidate model only; existing models are unchanged.",
            "One-step independent test metrics are not recursive forecast metrics.",
            "Test period ends June 24, 2025.",
            "ERA5 historical weather is not archived operational forecast weather.",
            "Regional weather features are not plant-capacity-weighted.",
            "No live SCADA/EMS connection is enabled.",
            "No automatic dispatch or generator control is enabled.",
        ],
    }

    REPORT_FILE.write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Display results.
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("SOLAR CANDIDATE V3 RESULTS")
    print("=" * 65)

    print(
        json.dumps(
            results,
            indent=2,
        )
    )

    print("\nMODEL SAVED:")
    print(CANDIDATE_MODEL_FILE)

    print("\nTEST PREDICTIONS SAVED:")
    print(PREDICTION_FILE)

    print("\nREPORT SAVED:")
    print(REPORT_FILE)

    print("\nExisting models were NOT overwritten.")

    print("\nSolar Candidate V3 training completed.")


if __name__ == "__main__":
    main()
