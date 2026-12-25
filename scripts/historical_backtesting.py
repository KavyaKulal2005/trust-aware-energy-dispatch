from pathlib import Path
import json
import logging
import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "processed" / "energy_dataset_hourly_rebuilt_with_weather.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

PREDICTION_FILE = OUTPUT_DIR / "historical_backtest_predictions.csv"
METRICS_FILE = OUTPUT_DIR / "historical_backtest_metrics.csv"
REPORT_FILE = REPORT_DIR / "historical_backtest_report.json"

REGIONS = ["Rajasthan", "Gujarat", "Tamil_Nadu", "Karnataka", "Maharashtra", "Andhra_Pradesh"]
WEATHER_VARIABLES = [
    "temperature_2m", "relative_humidity_2m", "cloud_cover", "precipitation",
    "surface_pressure", "wind_speed_10m", "wind_speed_100m", "shortwave_radiation",
]
TARGETS = {
    "demand": {"target": "NLDC_DEMAND|P", "model_file": "demand_model.joblib", "weather": False},
    "wind": {"target": "ALL_INDIA_WIND|P", "model_file": "wind_weather_model.joblib", "weather": True},
    "solar": {"target": "Solar", "model_file": "solar_weather_model.joblib", "weather": True},
}
HORIZONS = [1, 24, 168]
ORIGIN_INTERVAL_HOURS = 24
LAGS = [1, 2, 3, 24, 168]

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("HISTORICAL_BACKTEST")

def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)
    df = pd.read_csv(DATA_FILE, low_memory=False)
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df.dropna(subset=["Time"]).copy()
    df = df[df["source_sampling_frequency"].isin(["10s", "300s", "3600s"])].copy()
    df = df.sort_values("Time").reset_index(drop=True)
    if df["Time"].duplicated().any():
        raise ValueError("Duplicate timestamps in primary source dataset.")
    for config in TARGETS.values():
        target = config["target"]
        if target in df.columns:
            df[target] = pd.to_numeric(df[target], errors="coerce")
    if "Solar" in df.columns:
        df.loc[df["Solar"] < 0, "Solar"] = np.nan
    df["_segment"] = df["Time"].diff().ne(pd.Timedelta(hours=1)).cumsum()
    return df

def add_weather_aggregates(df):
    for variable in WEATHER_VARIABLES:
        cols = [f"{region}__{variable}" for region in REGIONS if f"{region}__{variable}" in df.columns]
        if not cols:
            raise ValueError(f"Missing regional weather inputs for {variable}")
        values = df[cols].apply(pd.to_numeric, errors="coerce")
        for stat, result in [
            ("mean", values.mean(axis=1)), ("std", values.std(axis=1)),
            ("min", values.min(axis=1)), ("max", values.max(axis=1)),
        ]:
            df[f"weather_{variable}_{stat}"] = result
    return df

def calendar_features(ts):
    hour, day, month, weekday = ts.hour, ts.dayofyear, ts.month, ts.dayofweek
    return {
        "hour_sin": np.sin(2*np.pi*hour/24), "hour_cos": np.cos(2*np.pi*hour/24),
        "day_sin": np.sin(2*np.pi*day/365.25), "day_cos": np.cos(2*np.pi*day/365.25),
        "month_sin": np.sin(2*np.pi*month/12), "month_cos": np.cos(2*np.pi*month/12),
        "weekday_sin": np.sin(2*np.pi*weekday/7), "weekday_cos": np.cos(2*np.pi*weekday/7),
    }

def rolling_mean(history, window, min_periods=None):
    if min_periods is None:
        min_periods = window
    vals = np.asarray(history[-window:], dtype=float)
    finite = vals[np.isfinite(vals)]
    if len(finite) < min_periods:
        return np.nan
    return float(np.mean(finite))

def build_features(ts, row, history, feature_columns, uses_weather):
    values = calendar_features(ts)
    for lag in LAGS:
        values[f"lag_{lag}"] = history[-lag] if len(history) >= lag else np.nan
    values["rolling_mean_3"] = rolling_mean(history, 3, 3)
    values["rolling_mean_24"] = rolling_mean(history, 24, 12 if not uses_weather else 24)
    if uses_weather:
        for variable in WEATHER_VARIABLES:
            for stat in ["mean", "std", "min", "max"]:
                key = f"weather_{variable}_{stat}"
                values[key] = row.get(key, np.nan)
    return pd.DataFrame([[values.get(c, np.nan) for c in feature_columns]], columns=feature_columns)

def load_model(name, filename):
    path = MODEL_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"{name} model not found: {path}")
    package = joblib.load(path)
    if not isinstance(package, dict) or package.get("model") is None:
        raise ValueError(f"Invalid model package: {path}")
    model = package["model"]
    features = package.get("feature_columns")
    if not isinstance(features, (list, tuple)) or not features:
        raise ValueError(f"Missing feature_columns in {path}")
    q90 = package.get("interval_error_q90", package.get("calibration_uncertainty"))
    if isinstance(q90, dict):
        q90 = q90.get("q90", q90.get("90", q90.get("interval_error_q90")))
    q90 = float(q90) if q90 is not None and np.isfinite(float(q90)) else None
    return model, list(features), q90

def get_origins(df, target):
    valid = df[target].notna()
    target_rows = df.loc[valid]
    if len(target_rows) < 500:
        raise ValueError(f"Insufficient valid target rows for {target}")
    split_index = int(len(target_rows) * 0.85)
    test_start = target_rows["Time"].iloc[split_index]
    # Use real elapsed-time intervals, not every 24th row (which is wrong across gaps).
    candidates = df.loc[df["Time"] >= test_start, "Time"].tolist()
    origins = []
    last_selected = None
    for ts in candidates:
        if last_selected is not None and ts - last_selected < pd.Timedelta(hours=ORIGIN_INTERVAL_HOURS):
            continue
        row_idx = df.index[df["Time"] == ts][0]
        seg = int(df.at[row_idx, "_segment"])
        history = df.loc[(df["_segment"] == seg) & (df["Time"] <= ts), target]
        if len(history) < 168 or not np.isfinite(history.tail(168).to_numpy(dtype=float)).all():
            continue
        origins.append(ts)
        last_selected = ts
    return origins, test_start, split_index

def forecast_from_origin(df, lookup, model, features, target, origin, q90, uses_weather):
    origin_row = lookup.get(origin)
    if origin_row is None:
        return []
    seg = int(origin_row["_segment"])
    prior = df.loc[(df["_segment"] == seg) & (df["Time"] <= origin), target]
    history = prior.astype(float).tolist()
    if len(history) < 168 or not np.isfinite(np.asarray(history[-168:], dtype=float)).all():
        return []

    output = []
    for step in range(1, max(HORIZONS)+1):
        ts = origin + pd.Timedelta(hours=step)
        row = lookup.get(ts)
        # Stop at the first missing timestamp or segment break.
        if row is None or int(row["_segment"]) != seg:
            break
        X = build_features(ts, row, history, features, uses_weather)
        pred = float(model.predict(X)[0])
        if not np.isfinite(pred):
            break
        pred = max(0.0, pred)
        actual_value = pd.to_numeric(pd.Series([row[target]]), errors="coerce").iloc[0]
        actual = float(actual_value) if pd.notna(actual_value) else np.nan
        if step in HORIZONS:
            lower = max(0.0, pred-q90) if q90 is not None else np.nan
            upper = pred+q90 if q90 is not None else np.nan
            persistence = float(origin_row[target]) if pd.notna(origin_row[target]) else np.nan
            output.append({
                "model": target, "issue_time": origin, "target_time": ts,
                "horizon_hours": step, "actual_mw": actual,
                "predicted_mw": pred, "persistence_mw": persistence,
                "lower_90_mw": lower, "upper_90_mw": upper,
                "weather_evaluation": "ERA5_ORACLE_WEATHER" if uses_weather else "NO_WEATHER_FEATURES",
            })
        history.append(pred)
    return output

def metrics_for(group):
    valid = group.dropna(subset=["actual_mw", "predicted_mw"]).copy()
    if valid.empty:
        return None
    actual = valid["actual_mw"].to_numpy(float)
    pred = valid["predicted_mw"].to_numpy(float)
    errors = pred-actual
    pvalid = valid.dropna(subset=["persistence_mw"])
    iv = valid.dropna(subset=["lower_90_mw", "upper_90_mw"])
    return {
        "samples": int(len(valid)),
        "MAE_MW": float(np.mean(np.abs(errors))),
        "RMSE_MW": float(np.sqrt(np.mean(errors**2))),
        "Bias_MW": float(np.mean(errors)),
        "R2": float(1-np.sum(errors**2)/np.sum((actual-actual.mean())**2)) if np.sum((actual-actual.mean())**2)>0 else None,
        "Persistence_MAE_MW": float(np.mean(np.abs(pvalid["persistence_mw"]-pvalid["actual_mw"]))) if len(pvalid) else None,
        "Interval_coverage": float(np.mean((iv["actual_mw"]>=iv["lower_90_mw"])&(iv["actual_mw"]<=iv["upper_90_mw"]))) if len(iv) else None,
        "Mean_interval_width_MW": float(np.mean(iv["upper_90_mw"]-iv["lower_90_mw"])) if len(iv) else None,
    }

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = add_weather_aggregates(load_data())
    lookup = {row["Time"]: row for _, row in df.iterrows()}
    all_predictions, all_metrics, model_reports = [], [], {}

    for name, config in TARGETS.items():
        target = config["target"]
        logger.info("Backtesting %s", name)
        model, features, q90 = load_model(name, config["model_file"])
        origins, test_start, split_index = get_origins(df, target)
        records = []
        for i, origin in enumerate(origins, 1):
            records.extend(forecast_from_origin(
                df, lookup, model, features, target, origin, q90, config["weather"]
            ))
            if i % 25 == 0:
                logger.info("%s: %s/%s origins", name, i, len(origins))
        pred_df = pd.DataFrame(records)
        if pred_df.empty:
            logger.warning("No valid forecasts produced for %s", name)
            continue
        pred_df["model_name"] = name
        all_predictions.append(pred_df)
        model_reports[name] = {
            "target": target, "feature_count": len(features),
            "test_start": str(test_start), "test_origins": len(origins),
            "calibration_error_q90_MW": q90,
            "evaluation_weather": "ERA5_ORACLE_WEATHER" if config["weather"] else "NO_WEATHER_FEATURES",
        }
        for horizon in HORIZONS:
            g = pred_df[pred_df["horizon_hours"] == horizon]
            m = metrics_for(g)
            if m is None:
                continue
            m.update({"model": name, "target": target, "horizon_hours": horizon})
            all_metrics.append(m)
            # Solar day/night diagnostics make nighttime-heavy results visible.
            if name == "solar":
                hours = pd.to_datetime(g["target_time"]).dt.hour
                for period, mask in [
                    ("daytime_06_18", (hours >= 6) & (hours < 18)),
                    ("nighttime", (hours < 6) | (hours >= 18)),
                ]:
                    pm = metrics_for(g.loc[mask])
                    if pm:
                        pm.update({"model": name, "target": target, "horizon_hours": horizon, "period": period})
                        all_metrics.append(pm)

    if not all_predictions:
        raise RuntimeError("No backtest predictions were generated. Check trained models and data continuity.")
    predictions = pd.concat(all_predictions, ignore_index=True)
    metrics = pd.DataFrame(all_metrics)
    predictions.to_csv(PREDICTION_FILE, index=False)
    metrics.to_csv(METRICS_FILE, index=False)

    report = {
        "agent": "Historical Recursive Backtesting Agent",
        "status": "COMPLETED",
        "dataset": str(DATA_FILE),
        "primary_sampling_frequencies": ["10s", "300s", "3600s"],
        "excluded_sampling_frequency": "1h_reference",
        "test_split": "Last 15 percent of valid target observations; forecast origins at least 24 elapsed hours apart.",
        "history_requirement": "At least 168 contiguous hourly observations before each issue time.",
        "gap_policy": "A forecast stops at the first missing timestamp or continuity-segment boundary.",
        "weather_method": "ERA5 historical target-hour observations for wind and solar; oracle-weather benchmark, not operational forecast weather.",
        "forecast_horizons_hours": HORIZONS,
        "calibration_note": "A single-step calibration error is shown for reference only; it is not independently calibrated for each horizon.",
        "operational_data_ready": False,
        "automatic_dispatch_enabled": False,
        "models": model_reports,
        "prediction_file": str(PREDICTION_FILE),
        "metrics_file": str(METRICS_FILE),
        "limitations": [
            "This is a historical research backtest, not operational certification.",
            "ERA5 target-hour observations are not archived operational weather forecasts.",
            "Regional weather locations are representative proxies, not plant-capacity-weighted measurements.",
            "Recursive errors can accumulate over longer horizons.",
            "No live SCADA/EMS connection or automatic dispatch is performed.",
            "Verify the geographic scope and measurement definitions of NLDC and ALL_INDIA source fields before grid-specific use.",
        ],
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print("\nBACKTEST METRICS")
    print(metrics.to_string(index=False))
    print(f"\nPredictions: {PREDICTION_FILE}")
    print(f"Metrics: {METRICS_FILE}")
    print(f"Report: {REPORT_FILE}")

if __name__ == "__main__":
    main()
