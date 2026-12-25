from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "processed" / "energy_dataset_hourly_rebuilt_with_weather.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
OUTPUT_DIR = ROOT / "data" / "processed"

RANDOM_STATE = 42
TRAIN_RATIO = 0.70
CALIBRATION_RATIO = 0.15
TARGET_COVERAGE = 0.90
LAGS = [1, 2, 3, 24, 168]

TARGETS = {
    "demand": "NLDC_DEMAND|P",
    "wind": "ALL_INDIA_WIND|P",
    "solar": "Solar",
}

FEATURE_COLUMNS = (
    [f"lag_{lag}" for lag in LAGS]
    + [
        "rolling_mean_3", "rolling_mean_24",
        "hour_sin", "hour_cos", "day_sin", "day_cos",
        "month_sin", "month_cos",
    ]
)

def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Training dataset not found: {DATA_FILE}")
    df = pd.read_csv(DATA_FILE, low_memory=False)
    required = ["Time", "source_file", "source_sampling_frequency"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required provenance columns: {missing}")

    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df.dropna(subset=["Time"]).copy()

    # Only source records; exclude the explicitly reference-only tail.
    df = df[df["source_sampling_frequency"].isin(["10s", "300s", "3600s"])].copy()
    df = df.sort_values("Time").reset_index(drop=True)

    if df["Time"].duplicated().any():
        raise ValueError("Duplicate timestamps found in primary training data.")

    if df.empty:
        raise ValueError("No primary source records remain after filtering.")

    print(f"Dataset: {DATA_FILE}")
    print(f"Primary source records: {len(df):,}")
    print("Sampling frequencies:")
    print(df["source_sampling_frequency"].value_counts().to_string())
    print(f"Time range: {df['Time'].min()} to {df['Time'].max()}")
    print("Excluded reference-only records: 864 expected")
    return df

def add_time_and_lag_features(df, target):
    data = df.copy()
    data[target] = pd.to_numeric(data[target], errors="coerce")

    # Negative solar readings are invalid physical generation values.
    if target == "Solar":
        data.loc[data[target] < 0, target] = np.nan

    # Segments are defined by actual timestamp continuity, not workbook names.
    # Monthly file boundaries do not by themselves break an hourly time series.
    data["_segment"] = (
        data["Time"].diff().ne(pd.Timedelta(hours=1)).cumsum()
    )

    grouped = data.groupby("_segment", sort=False)[target]
    for lag in LAGS:
        data[f"lag_{lag}"] = grouped.shift(lag)

    data["rolling_mean_3"] = data.groupby("_segment", sort=False)[target].transform(
        lambda s: s.shift(1).rolling(3, min_periods=3).mean()
    )
    data["rolling_mean_24"] = data.groupby("_segment", sort=False)[target].transform(
        lambda s: s.shift(1).rolling(24, min_periods=12).mean()
    )

    hour = data["Time"].dt.hour
    weekday = data["Time"].dt.dayofweek
    month = data["Time"].dt.month
    data["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    data["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    data["day_sin"] = np.sin(2 * np.pi * weekday / 7)
    data["day_cos"] = np.cos(2 * np.pi * weekday / 7)
    data["month_sin"] = np.sin(2 * np.pi * month / 12)
    data["month_cos"] = np.cos(2 * np.pi * month / 12)
    return data

def finite_sample_quantile(errors, coverage=TARGET_COVERAGE):
    errors = np.asarray(errors, dtype=float)
    errors = errors[np.isfinite(errors)]
    if len(errors) == 0:
        raise ValueError("No finite calibration residuals.")
    level = min(1.0, np.ceil((len(errors) + 1) * coverage) / len(errors))
    return float(np.quantile(errors, level))

def train_one(df, name, target):
    if target not in df.columns:
        raise ValueError(f"Required target column not found: {target}")

    data = add_time_and_lag_features(df, target)
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=[target] + FEATURE_COLUMNS).copy()
    data = data.sort_values("Time").reset_index(drop=True)

    if len(data) < 500:
        raise ValueError(f"Only {len(data)} usable rows for {name}; need at least 500.")

    n = len(data)
    train_end = int(n * TRAIN_RATIO)
    cal_end = int(n * (TRAIN_RATIO + CALIBRATION_RATIO))
    train, cal, test = data.iloc[:train_end], data.iloc[train_end:cal_end], data.iloc[cal_end:]
    if min(len(train), len(cal), len(test)) == 0:
        raise ValueError(f"Chronological split produced an empty partition for {name}.")

    model = HistGradientBoostingRegressor(
        max_iter=180, max_leaf_nodes=18, learning_rate=0.07,
        l2_regularization=1.0, random_state=RANDOM_STATE
    )
    model.fit(train[FEATURE_COLUMNS], train[target].astype(float))

    cal_pred = model.predict(cal[FEATURE_COLUMNS])
    q90 = finite_sample_quantile(np.abs(cal[target].to_numpy(float) - cal_pred))
    pred = model.predict(test[FEATURE_COLUMNS])
    actual = test[target].to_numpy(float)
    lower, upper = pred - q90, pred + q90
    persistence = test["lag_1"].to_numpy(float)

    metrics = {
        "MAE_MW": float(mean_absolute_error(actual, pred)),
        "RMSE_MW": float(np.sqrt(mean_squared_error(actual, pred))),
        "R2": float(r2_score(actual, pred)) if np.unique(actual).size > 1 else None,
        "persistence_MAE_MW": float(mean_absolute_error(actual, persistence)),
        "interval_q90_MW": q90,
        "test_interval_coverage": float(np.mean((actual >= lower) & (actual <= upper))),
        "usable_rows": int(n),
        "training_rows": int(len(train)),
        "calibration_rows": int(len(cal)),
        "test_rows": int(len(test)),
        "test_start": str(test["Time"].min()),
        "test_end": str(test["Time"].max()),
    }

    package = {
        "model": model,
        "target_column": target,
        "feature_columns": list(FEATURE_COLUMNS),
        "calibration_uncertainty": q90,
        "target_name": name,
    }
    model_path = MODEL_DIR / f"{name}_model.joblib"
    joblib.dump(package, model_path)

    output = pd.DataFrame({
        "Time": test["Time"].to_numpy(),
        "target": name,
        "actual_mw": actual,
        "predicted_mw": pred,
        "lower_90_mw": lower,
        "upper_90_mw": upper,
        "persistence_mw": persistence,
        "source_file": test["source_file"].to_numpy(),
        "source_sampling_frequency": test["source_sampling_frequency"].to_numpy(),
    })
    output.to_csv(OUTPUT_DIR / f"{name}_forecast_test.csv", index=False)

    print(f"\n{name.upper()} | target={target} | features={len(FEATURE_COLUMNS)}")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print(f"Saved: {model_path}")
    return metrics

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    results = {}
    for name, target in TARGETS.items():
        results[name] = train_one(df, name, target)

    report = {
        "status": "COMPLETED",
        "dataset": str(DATA_FILE),
        "primary_sampling_frequencies": ["10s", "300s", "3600s"],
        "excluded_sampling_frequency": "1h_reference",
        "excluded_reference_records": 864,
        "segment_rule": "Break only when timestamps are not exactly one hour apart; source-file boundaries alone do not break segments.",
        "split": "Chronological 70/15/15",
        "feature_count": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "results": results,
        "limitations": [
            "Historical model evaluation is not operational certification.",
            "Demand target is NLDC_DEMAND|P; verify its geographic scope before grid-specific use.",
            "The dataset includes national-level fields and must not be represented as Karnataka-only SCADA without source verification.",
            "No live SCADA/EMS connection or automatic dispatch is enabled.",
        ],
    }
    path = REPORT_DIR / "forecasting_trust_report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nTraining complete. Report: {path}")

if __name__ == "__main__":
    main()
