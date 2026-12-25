from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "energy_dataset_hourly_rebuilt_with_weather.csv"
)

MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"


CANDIDATE_MODEL_FILE = MODEL_DIR / "solar_weather_model_candidate_v2.joblib"
PREDICTION_FILE = OUTPUT_DIR / "solar_candidate_v2_test_predictions.csv"
REPORT_FILE = REPORT_DIR / "solar_candidate_v2_training_report.json"

TARGET = "Solar"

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

# Train on recent observations through March.

# Train only on observations through February 2025.
TRAIN_END = pd.Timestamp("2025-02-28 23:00:00")

# March 2025 is reserved for calibration.
CAL_START = pd.Timestamp("2025-03-01 00:00:00")
CAL_END = pd.Timestamp("2025-03-31 23:00:00")

# Independent test period: April through June 24, 2025.
TEST_START = pd.Timestamp("2025-04-01 00:00:00")
TEST_END = pd.Timestamp("2025-06-24 23:00:00")

# Focus training on the more recent generation regime.
TRAINING_WINDOW_MONTHS = 18
RECENCY_HALF_LIFE_DAYS = 180


RANDOM_STATE = 42


# ============================================================
# DATA LOADING
# ============================================================

def load_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    df = pd.read_csv(DATA_FILE, low_memory=False)

    required = [
        "Time",
        TARGET,
        "source_file",
        "source_sampling_frequency",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")

    df = df.dropna(subset=["Time"]).copy()

    # Exclude reference-only observations.
    df = df[
        df["source_sampling_frequency"].isin(
            ["10s", "300s", "3600s"]
        )
    ].copy()

    df = df.sort_values("Time").reset_index(drop=True)

    if df["Time"].duplicated().any():
        raise ValueError("Duplicate timestamps found.")

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    # Negative solar generation is physically invalid.
    df.loc[df[TARGET] < 0, TARGET] = np.nan

    print("\nDATASET")
    print("Rows:", len(df))
    print("Start:", df["Time"].min())
    print("End:", df["Time"].max())

    print("\nSampling frequencies:")
    print(df["source_sampling_frequency"].value_counts())

    return df


# ============================================================
# WEATHER FEATURES
# ============================================================

def add_weather_features(df):

    df = df.copy()

    features = []

    for variable in WEATHER_VARIABLES:

        columns = [
            f"{region}__{variable}"
            for region in REGIONS
            if f"{region}__{variable}" in df.columns
        ]

        if not columns:
            raise ValueError(
                f"No regional weather columns found for {variable}"
            )

        values = df[columns].apply(
            pd.to_numeric,
            errors="coerce"
        )

        for statistic in ["mean", "std", "min", "max"]:

            name = f"weather_{variable}_{statistic}"

            if statistic == "mean":
                df[name] = values.mean(axis=1)

            elif statistic == "std":
                df[name] = values.std(axis=1, ddof=1)

            elif statistic == "min":
                df[name] = values.min(axis=1)

            elif statistic == "max":
                df[name] = values.max(axis=1)

            features.append(name)

    return df, features


# ============================================================
# CALENDAR FEATURES
# ============================================================

def add_calendar_features(df):

    df = df.copy()

    hour = df["Time"].dt.hour
    day = df["Time"].dt.dayofyear
    month = df["Time"].dt.month
    weekday = df["Time"].dt.dayofweek

    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    df["day_sin"] = np.sin(2 * np.pi * day / 365.25)
    df["day_cos"] = np.cos(2 * np.pi * day / 365.25)

    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)

    df["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    df["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)

    return df


# ============================================================
# GENERATION LAG FEATURES
# ============================================================

def add_lag_features(df):

    df = df.copy()

    df["_segment"] = (
        df["Time"].diff().ne(pd.Timedelta(hours=1)).cumsum()
    )

    grouped = df.groupby("_segment", sort=False)[TARGET]

    for lag in LAGS:
        df[f"lag_{lag}"] = grouped.shift(lag)

    df["rolling_mean_3"] = (
        df.groupby("_segment", sort=False)[TARGET]
        .transform(
            lambda s: s.shift(1).rolling(
                3, min_periods=3
            ).mean()
        )
    )

    df["rolling_mean_24"] = (
        df.groupby("_segment", sort=False)[TARGET]
        .transform(
            lambda s: s.shift(1).rolling(
                24, min_periods=24
            ).mean()
        )
    )

    return df


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(data, prediction):

    actual = data[TARGET].to_numpy(dtype=float)

    persistence = data["lag_1"].to_numpy(dtype=float)

    prediction = np.maximum(
        np.asarray(prediction, dtype=float),
        0.0
    )

    error = prediction - actual

    return {
        "samples": int(len(actual)),

        "MAE_MW": float(
            mean_absolute_error(actual, prediction)
        ),

        "RMSE_MW": float(
            np.sqrt(mean_squared_error(actual, prediction))
        ),

        "Bias_MW": float(np.mean(error)),

        "R2": (
            float(r2_score(actual, prediction))
            if np.unique(actual).size > 1
            else None
        ),

        "Persistence_MAE_MW": float(
            mean_absolute_error(actual, persistence)
        ),

        "Improvement_over_persistence_percent": float(
            (
                1 -
                mean_absolute_error(actual, prediction)
                / max(
                    mean_absolute_error(actual, persistence),
                    1e-9
                )
            ) * 100
        ),
    }


# ============================================================
# CALIBRATION
# ============================================================

def calculate_q90(errors):

    errors = np.asarray(errors, dtype=float)

    errors = errors[np.isfinite(errors)]

    if len(errors) == 0:
        raise ValueError("No valid calibration residuals.")

    level = min(
        1.0,
        np.ceil((len(errors) + 1) * 0.90) / len(errors)
    )

    return float(np.quantile(errors, level))


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def main():

    for folder in [MODEL_DIR, OUTPUT_DIR, REPORT_DIR]:
        folder.mkdir(parents=True, exist_ok=True)

    df = load_data()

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
        + ["rolling_mean_3", "rolling_mean_24"]
    )

    feature_columns = (
        weather_features
        + time_features
        + lag_features
    )

    if len(feature_columns) != 47:
        raise ValueError(
            f"Expected 47 features, got {len(feature_columns)}"
        )

    df[feature_columns] = df[feature_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    df = df.replace([np.inf, -np.inf], np.nan)

    df = df.dropna(
        subset=[TARGET] + feature_columns
    ).copy()

    df = df.sort_values("Time").reset_index(drop=True)

    # --------------------------------------------------------
    # Define independent chronological periods.
    # --------------------------------------------------------

    train_start = (
        TRAIN_END
        - pd.DateOffset(months=TRAINING_WINDOW_MONTHS)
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

    if min(len(train), len(calibration), len(test)) == 0:
        raise ValueError(
            "One or more training periods are empty. "
            "Check dataset timestamps."
        )

    print("\nCHRONOLOGICAL DATA SPLIT")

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
    # Recency weights.
    # --------------------------------------------------------

    age_days = (
        TRAIN_END - train["Time"]
    ).dt.total_seconds() / 86400.0

    sample_weights = np.power(
        0.5,
        np.maximum(age_days, 0) / RECENCY_HALF_LIFE_DAYS
    )

    # --------------------------------------------------------
    # Train candidate model.
    # --------------------------------------------------------

    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.045,
        max_leaf_nodes=20,
        l2_regularization=1.5,
        min_samples_leaf=30,
        random_state=RANDOM_STATE,
    )

    print("\nTraining candidate solar model...")

    model.fit(
        train[feature_columns],
        train[TARGET].astype(float),
        sample_weight=sample_weights,
    )

    # --------------------------------------------------------
    # Calibration.
    # --------------------------------------------------------

    calibration_prediction = np.maximum(
        model.predict(calibration[feature_columns]),
        0.0
    )

    calibration_errors = np.abs(
        calibration[TARGET].to_numpy(dtype=float)
        - calibration_prediction
    )

    q90 = calculate_q90(calibration_errors)

    # --------------------------------------------------------
    # Independent test.
    # --------------------------------------------------------

    test_prediction = np.maximum(
        model.predict(test[feature_columns]),
        0.0
    )

    lower = np.maximum(test_prediction - q90, 0.0)

    upper = test_prediction + q90

    actual = test[TARGET].to_numpy(dtype=float)

    interval_coverage = float(
        np.mean((actual >= lower) & (actual <= upper))
    )

    # --------------------------------------------------------
    # Overall, daytime and nighttime evaluation.
    # --------------------------------------------------------

    results = {}

    results["overall"] = calculate_metrics(
        test,
        test_prediction
    )

    hours = test["Time"].dt.hour

    daytime_mask = (hours >= 6) & (hours < 18)

    nighttime_mask = ~daytime_mask

    results["daytime_06_18"] = calculate_metrics(
        test.loc[daytime_mask],
        test_prediction[daytime_mask.to_numpy()]
    )

    results["nighttime"] = calculate_metrics(
        test.loc[nighttime_mask],
        test_prediction[nighttime_mask.to_numpy()]
    )

    results["overall"]["calibration_q90_MW"] = q90

    results["overall"]["test_interval_coverage"] = (
        interval_coverage
    )

    # --------------------------------------------------------
    # Save test predictions.
    # --------------------------------------------------------

    predictions = pd.DataFrame({

        "Time": test["Time"].to_numpy(),

        "actual_mw": actual,

        "predicted_mw": test_prediction,

        "persistence_mw": test["lag_1"].to_numpy(dtype=float),

        "lower_90_mw": lower,

        "upper_90_mw": upper,

        "absolute_error_mw": np.abs(
            actual - test_prediction
        ),

        "persistence_absolute_error_mw": np.abs(
            actual - test["lag_1"].to_numpy(dtype=float)
        ),
    })

    predictions.to_csv(
        PREDICTION_FILE,
        index=False
    )

    # --------------------------------------------------------
    # Save candidate package.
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

        "weather_model": "ERA5 historical reanalysis",

        "forecast_design": (
            "Recent-window, recency-weighted solar model"
        ),

        "training_start": str(train["Time"].min()),

        "training_end": str(train["Time"].max()),

        "calibration_start": str(calibration["Time"].min()),

        "calibration_end": str(calibration["Time"].max()),

        "test_start": str(test["Time"].min()),

        "test_end": str(test["Time"].max()),
    }

    joblib.dump(
        package,
        CANDIDATE_MODEL_FILE
    )

    # --------------------------------------------------------
    # Save report.
    # --------------------------------------------------------

    report = {

        "status": "CANDIDATE_TRAINING_COMPLETED",

        "candidate_model": str(CANDIDATE_MODEL_FILE),

        "dataset": str(DATA_FILE),

        "training_window_months": TRAINING_WINDOW_MONTHS,

        "recency_half_life_days": RECENCY_HALF_LIFE_DAYS,

        "feature_count": len(feature_columns),

        "feature_columns": feature_columns,

        "training_rows": int(len(train)),

        "calibration_rows": int(len(calibration)),

        "test_rows": int(len(test)),

        "training_start": str(train["Time"].min()),

        "training_end": str(train["Time"].max()),

        "calibration_start": str(calibration["Time"].min()),

        "calibration_end": str(calibration["Time"].max()),

        "test_start": str(test["Time"].min()),

        "test_end": str(test["Time"].max()),

        "metrics": results,

        "prediction_file": str(PREDICTION_FILE),

        "limitations": [

            "Candidate model only; not automatically deployed.",

            "Test period is May 1 through June 24, 2025.",

            "ERA5 historical weather is not archived operational forecast weather.",

            "Regional weather features are not plant-capacity-weighted.",

            "This evaluation does not establish performance after June 24, 2025.",

            "No live SCADA/EMS connection or automatic dispatch is enabled.",
        ],
    }

    REPORT_FILE.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # Display results.
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("SOLAR CANDIDATE MODEL RESULTS")
    print("=" * 65)

    print(json.dumps(results, indent=2))

    print("\nCandidate saved:")
    print(CANDIDATE_MODEL_FILE)

    print("\nTest predictions:")
    print(PREDICTION_FILE)

    print("\nReport:")
    print(REPORT_FILE)

    print("\nExisting solar, wind and demand models were not overwritten.")


if __name__ == "__main__":
    main()