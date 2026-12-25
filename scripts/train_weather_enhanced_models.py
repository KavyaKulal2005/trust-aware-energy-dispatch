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
OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

REGIONS = ["Rajasthan", "Gujarat", "Tamil_Nadu", "Karnataka", "Maharashtra", "Andhra_Pradesh"]
WEATHER_VARIABLES = [
    "temperature_2m", "relative_humidity_2m", "cloud_cover", "precipitation",
    "surface_pressure", "wind_speed_10m", "wind_speed_100m", "shortwave_radiation",
]
TARGETS = {"wind": "ALL_INDIA_WIND|P", "solar": "Solar"}
LAGS = [1, 2, 3, 24, 168]
TRAIN_RATIO = 0.70
CALIBRATION_RATIO = 0.15
RANDOM_STATE = 42

def load_dataset():
    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)
    df = pd.read_csv(DATA_FILE, low_memory=False)
    required = ["Time", "source_file", "source_sampling_frequency"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df.dropna(subset=["Time"]).copy()
    df = df[df["source_sampling_frequency"].isin(["10s", "300s", "3600s"])].copy()
    df = df.sort_values("Time").reset_index(drop=True)
    if df["Time"].duplicated().any():
        raise ValueError("Duplicate timestamps detected.")
    if df.empty:
        raise ValueError("No primary source data available.")
    print(f"Primary dataset rows: {len(df):,}")
    print(df["source_sampling_frequency"].value_counts().to_string())
    return df

def build_weather_features(df):
    available = []
    for variable in WEATHER_VARIABLES:
        cols = [f"{region}__{variable}" for region in REGIONS if f"{region}__{variable}" in df.columns]
        if not cols:
            raise ValueError(f"No regional weather columns found for {variable}.")
        values = df[cols].apply(pd.to_numeric, errors="coerce")
        df[f"weather_{variable}_mean"] = values.mean(axis=1)
        df[f"weather_{variable}_std"] = values.std(axis=1)
        df[f"weather_{variable}_min"] = values.min(axis=1)
        df[f"weather_{variable}_max"] = values.max(axis=1)
        available.append(variable)
    return df, available

def add_time_features(df):
    hour = df["Time"].dt.hour
    day = df["Time"].dt.dayofyear
    month = df["Time"].dt.month
    weekday = df["Time"].dt.dayofweek
    df["hour_sin"] = np.sin(2*np.pi*hour/24)
    df["hour_cos"] = np.cos(2*np.pi*hour/24)
    df["day_sin"] = np.sin(2*np.pi*day/365.25)
    df["day_cos"] = np.cos(2*np.pi*day/365.25)
    df["month_sin"] = np.sin(2*np.pi*month/12)
    df["month_cos"] = np.cos(2*np.pi*month/12)
    df["weekday_sin"] = np.sin(2*np.pi*weekday/7)
    df["weekday_cos"] = np.cos(2*np.pi*weekday/7)
    return df

def add_lags(df, target):
    df[target] = pd.to_numeric(df[target], errors="coerce")
    if target == "Solar":
        df.loc[df[target] < 0, target] = np.nan
    df["_segment"] = df["Time"].diff().ne(pd.Timedelta(hours=1)).cumsum()
    grouped = df.groupby("_segment", sort=False)[target]
    for lag in LAGS:
        df[f"lag_{lag}"] = grouped.shift(lag)
    df["rolling_mean_3"] = df.groupby("_segment", sort=False)[target].transform(
        lambda s: s.shift(1).rolling(3, min_periods=3).mean()
    )
    df["rolling_mean_24"] = df.groupby("_segment", sort=False)[target].transform(
        lambda s: s.shift(1).rolling(24, min_periods=24).mean()
    )
    return df

def finite_sample_q90(residuals):
    values = np.asarray(residuals, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("No finite calibration residuals.")
    level = min(1.0, np.ceil((len(values)+1)*0.90)/len(values))
    return float(np.quantile(values, level))

def train_one(df, name, target, available_weather):
    if target not in df.columns:
        raise ValueError(f"Target not found: {target}")
    data = add_lags(df.copy(), target)
    weather_features = [
        f"weather_{v}_{stat}"
        for v in available_weather
        for stat in ["mean", "std", "min", "max"]
    ]
    time_features = [
        "hour_sin", "hour_cos", "day_sin", "day_cos",
        "month_sin", "month_cos", "weekday_sin", "weekday_cos",
    ]
    lag_features = [f"lag_{x}" for x in LAGS] + ["rolling_mean_3", "rolling_mean_24"]
    features = weather_features + time_features + lag_features
    data[features] = data[features].apply(pd.to_numeric, errors="coerce")
    data[target] = pd.to_numeric(data[target], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=[target] + lag_features).sort_values("Time").reset_index(drop=True)
    if len(data) < 500:
        raise ValueError(f"Insufficient usable records for {name}: {len(data)}")

    n = len(data)
    train_end = int(n*TRAIN_RATIO)
    cal_end = int(n*(TRAIN_RATIO+CALIBRATION_RATIO))
    train, cal, test = data.iloc[:train_end], data.iloc[train_end:cal_end], data.iloc[cal_end:]
    if min(len(train), len(cal), len(test)) == 0:
        raise ValueError(f"Empty chronological split for {name}")

    model = HistGradientBoostingRegressor(
        max_iter=250, learning_rate=0.06, max_leaf_nodes=20,
        l2_regularization=1.0, random_state=RANDOM_STATE
    )
    model.fit(train[features], train[target].astype(float))
    cal_pred = model.predict(cal[features])
    q90 = finite_sample_q90(np.abs(cal[target].to_numpy(float)-cal_pred))
    pred = np.maximum(model.predict(test[features]), 0.0)
    actual = test[target].to_numpy(float)
    lower = np.maximum(pred-q90, 0.0)
    upper = pred+q90
    persistence = test["lag_1"].to_numpy(float)

    metrics = {
        "MAE_MW": float(mean_absolute_error(actual, pred)),
        "RMSE_MW": float(np.sqrt(mean_squared_error(actual, pred))),
        "R2": float(r2_score(actual, pred)) if np.unique(actual).size > 1 else None,
        "persistence_MAE_MW": float(mean_absolute_error(actual, persistence)),
        "calibration_interval_error_q90_MW": q90,
        "test_interval_coverage": float(np.mean((actual >= lower)&(actual <= upper))),
        "test_rows": int(len(test)),
        "test_start": str(test["Time"].min()),
        "test_end": str(test["Time"].max()),
    }

    package = {
        "model": model,
        "feature_columns": features,
        "weather_variables": available_weather,
        "target_column": target,
        "interval_error_q90": q90,
        "interval_error": q90,
        "model_name": name,
        "weather_model": "ERA5 historical reanalysis",
        "forecast_design": "Target-hour weather features plus past generation lags",
    }
    model_path = MODEL_DIR / f"{name}_weather_model.joblib"
    joblib.dump(package, model_path)

    output = pd.DataFrame({
        "Time": test["Time"].to_numpy(),
        "actual": actual, "predicted": pred,
        "lower_90": lower, "upper_90": upper,
        "persistence": persistence,
    })
    prediction_path = OUTPUT_DIR / f"{name}_weather_forecast_test.csv"
    output.to_csv(prediction_path, index=False)

    print(f"\n{name.upper()} | features={len(features)} (expected 47)")
    print(json.dumps(metrics, indent=2))
    print(f"Saved model: {model_path}")
    return {
        "model": name, "target": target, "feature_count": len(features),
        "feature_columns": features, "metrics": metrics,
        "model_file": str(model_path), "prediction_file": str(prediction_path),
    }

def main():
    for folder in [MODEL_DIR, OUTPUT_DIR, REPORT_DIR]:
        folder.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    df, available = build_weather_features(df)
    df = add_time_features(df)
    results = {name: train_one(df, name, target, available) for name, target in TARGETS.items()}
    report = {
        "status": "COMPLETED",
        "dataset": str(DATA_FILE),
        "primary_sampling_frequencies": ["10s", "300s", "3600s"],
        "excluded_sampling_frequency": "1h_reference",
        "weather_source": "Historical ERA5 reanalysis",
        "regions": REGIONS,
        "weather_variables": available,
        "feature_design": "32 regional weather summary features + 8 calendar features + 7 generation lag/rolling features",
        "chronological_split": "70/15/15",
        "results": results,
        "limitations": [
            "ERA5 historical reanalysis is not an archived operational weather forecast.",
            "Target-hour ERA5 inputs create an oracle-weather benchmark and may overstate operational performance.",
            "Regional locations are proxies, not plant-capacity-weighted weather observations.",
            "Spatial standard deviation is not ensemble forecast uncertainty.",
            "No live SCADA/EMS access or automatic dispatch is enabled.",
        ],
    }
    path = REPORT_DIR / "weather_enhanced_forecasting_report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWeather model training complete. Report: {path}")

if __name__ == "__main__":
    main()
