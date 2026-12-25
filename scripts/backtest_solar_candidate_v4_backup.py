
from pathlib import Path
import json
import logging

import numpy as np
import pandas as pd

import historical_backtesting as backtest


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "solar_training_data_cleaned.csv"
MODEL_FILE = ROOT / "models" / "solar_weather_model_candidate_v3.joblib"

OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

PREDICTION_FILE = OUTPUT_DIR / "solar_candidate_v4_recursive_predictions.csv"
METRICS_FILE = OUTPUT_DIR / "solar_candidate_v4_recursive_metrics.csv"
REPORT_FILE = REPORT_DIR / "solar_candidate_v4_recursive_report.json"

CUTOFF = pd.Timestamp("2025-04-01 00:00:00")
HORIZONS = [1, 24, 168]
ORIGIN_INTERVAL_HOURS = 24

TARGET = "Solar_clean"
MODEL_NAME = "solar"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("solar_v4_backtest")


# ============================================================
# DATA LOADING AND CLEANING
# ============================================================

def load_clean_data():
    original_data_file = backtest.DATA_FILE
    backtest.DATA_FILE = DATA_FILE

    try:
        df = backtest.load_data()
    finally:
        backtest.DATA_FILE = original_data_file

    required = [
        "Solar_clean",
        "solar_training_eligible",
        "solar_quality_flag",
        "Time",
        "_segment",
    ]

    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required cleaned-data columns: {missing}")

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    eligible = (
        df["solar_training_eligible"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    df.loc[~eligible, TARGET] = np.nan
    df.loc[df[TARGET] < 0, TARGET] = np.nan

    df = df.sort_values("Time").reset_index(drop=True)

    if df["Time"].duplicated().any():
        raise ValueError("Duplicate timestamps found in cleaned dataset.")

    return df


# ============================================================
# HORIZON-SPECIFIC ORIGIN SELECTION
# ============================================================

def get_horizon_origins(df, horizon):
    """
    Select origins independently for each forecast horizon.

    All origins require:
      - 168 consecutive hourly timestamps in the same segment.
      - Last 24 solar observations valid, for rolling features.
      - Valid origin observation, for persistence.

    The 168-hour lag is checked only at the historical positions
    that will actually be used during this recursive forecast.

    For horizon 1:
      Check one historical value at lag 168.

    For horizon 24:
      Check 24 historical values consumed by the lag-168 feature.

    For horizon 168:
      Check all 168 historical values.
    """

    candidates = df.loc[df["Time"] >= CUTOFF, "Time"].tolist()

    origins = []
    last_selected = None

    for ts in candidates:

        if last_selected is not None:
            elapsed = ts - last_selected
            if elapsed < pd.Timedelta(hours=ORIGIN_INTERVAL_HOURS):
                continue

        current_rows = df.index[df["Time"] == ts]
        if len(current_rows) != 1:
            continue

        row_idx = current_rows[0]
        segment = int(df.at[row_idx, "_segment"])

        history_df = df.loc[
            (df["_segment"] == segment) &
            (df["Time"] <= ts)
        ]

        if len(history_df) < 168:
            continue

        history_df = history_df.tail(168)

        # Ensure exactly 168 consecutive hourly timestamps.
        times = pd.to_datetime(history_df["Time"])
        differences = times.diff().dropna()

        if not (differences == pd.Timedelta(hours=1)).all():
            continue

        values = pd.to_numeric(
            history_df[TARGET],
            errors="coerce"
        ).to_numpy(dtype=float)

        # The rolling 24-hour feature must be valid.
        if not np.isfinite(values[-24:]).all():
            continue

        # The persistence baseline needs a valid origin value.
        if not np.isfinite(values[-1]):
            continue

        # Check historical values used by the recursive lag-168 feature.
        required_lag_values = values[:horizon]

        if not np.isfinite(required_lag_values).all():
            continue

        # Require the full future timestamp sequence.
        future_times = [
            ts + pd.Timedelta(hours=step)
            for step in range(1, horizon + 1)
        ]

        lookup_rows = df.set_index("Time", drop=False)

        future_is_complete = True

        for future_ts in future_times:
            if future_ts not in lookup_rows.index:
                future_is_complete = False
                break

            future_row = lookup_rows.loc[future_ts]

            if isinstance(future_row, pd.DataFrame):
                future_is_complete = False
                break

            if int(future_row["_segment"]) != segment:
                future_is_complete = False
                break

        if not future_is_complete:
            continue

        origins.append(ts)
        last_selected = ts

    return origins


# ============================================================
# RECURSIVE FORECAST FOR ONE HORIZON
# ============================================================

def forecast_one_horizon(
    df,
    lookup,
    model,
    features,
    origin,
    horizon,
    q90,
    uses_weather=True,
):
    origin_row = lookup.get(origin)

    if origin_row is None:
        return []

    segment = int(origin_row["_segment"])

    prior = df.loc[
        (df["_segment"] == segment) &
        (df["Time"] <= origin),
        TARGET,
    ]

    history = pd.to_numeric(
        prior,
        errors="coerce"
    ).astype(float).tolist()

    if len(history) < 168:
        return []

    output = []

    for step in range(1, horizon + 1):

        target_time = origin + pd.Timedelta(hours=step)
        row = lookup.get(target_time)

        if row is None or int(row["_segment"]) != segment:
            break

        X = backtest.build_features(
            target_time,
            row,
            history,
            features,
            uses_weather,
        )

        prediction = float(model.predict(X)[0])

        if not np.isfinite(prediction):
            break

        prediction = max(0.0, prediction)

        if step == horizon:

            actual_value = pd.to_numeric(
                pd.Series([row[TARGET]]),
                errors="coerce",
            ).iloc[0]

            actual = (
                float(actual_value)
                if pd.notna(actual_value)
                else np.nan
            )

            persistence = float(origin_row[TARGET])

            lower = (
                max(0.0, prediction - q90)
                if q90 is not None
                else np.nan
            )

            upper = (
                prediction + q90
                if q90 is not None
                else np.nan
            )

            output.append({
                "model": TARGET,
                "issue_time": origin,
                "target_time": target_time,
                "horizon_hours": horizon,
                "actual_mw": actual,
                "predicted_mw": prediction,
                "persistence_mw": persistence,
                "lower_90_mw": lower,
                "upper_90_mw": upper,
                "weather_evaluation": "ERA5_ORACLE_WEATHER",
                "model_name": MODEL_NAME,
            })

        # Feed the prediction into subsequent forecast history.
        history.append(prediction)

    return output


# ============================================================
# MAIN BACKTEST
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("SOLAR CANDIDATE V4 — HORIZON-SPECIFIC RECURSIVE BACKTEST")
    print("=" * 72)

    df = backtest.add_weather_aggregates(load_clean_data())

    lookup = {
        row["Time"]: row
        for _, row in df.iterrows()
    }

    logger.info("Loading V3 candidate model.")
    model, features, q90 = backtest.load_model(
        MODEL_NAME,
        MODEL_FILE,
    )

    all_predictions = []
    all_metrics = []
    horizon_reports = {}

    for horizon in HORIZONS:

        print("\n" + "-" * 72)
        print(f"FORECAST HORIZON: {horizon} HOURS")
        print("-" * 72)

        origins = get_horizon_origins(df, horizon)

        print(f"Selected forecast origins: {len(origins)}")

        if not origins:
            logger.warning(
                "No eligible forecast origins for %s-hour horizon.",
                horizon,
            )
            horizon_reports[str(horizon)] = {
                "selected_origins": 0,
                "status": "NO_ELIGIBLE_ORIGINS",
            }
            continue

        print(f"First origin: {origins[0]}")
        print(f"Last origin:  {origins[-1]}")

        records = []

        for index, origin in enumerate(origins, 1):

            records.extend(
                forecast_one_horizon(
                    df=df,
                    lookup=lookup,
                    model=model,
                    features=features,
                    origin=origin,
                    horizon=horizon,
                    q90=q90,
                    uses_weather=True,
                )
            )

            if index % 25 == 0:
                logger.info(
                    "%s-hour horizon: %s/%s origins",
                    horizon,
                    index,
                    len(origins),
                )

        pred_df = pd.DataFrame(records)

        if pred_df.empty:
            horizon_reports[str(horizon)] = {
                "selected_origins": len(origins),
                "completed_forecasts": 0,
                "status": "NO_FORECASTS_COMPLETED",
            }
            continue

        all_predictions.append(pred_df)

        valid_actuals = pred_df["actual_mw"].notna()

        horizon_reports[str(horizon)] = {
            "selected_origins": len(origins),
            "completed_forecasts": len(pred_df),
            "scored_forecasts": int(valid_actuals.sum()),
            "missing_actuals": int((~valid_actuals).sum()),
            "first_origin": str(origins[0]),
            "last_origin": str(origins[-1]),
            "status": "COMPLETED",
        }

        # Overall metrics.
        overall = backtest.metrics_for(pred_df)

        if overall is not None:
            overall.update({
                "model": MODEL_NAME,
                "target": TARGET,
                "horizon_hours": horizon,
                "period": "overall",
                "selected_origins": len(origins),
            })
            all_metrics.append(overall)

        # Daytime/nighttime metrics.
        target_hours = pd.to_datetime(
            pred_df["target_time"]
        ).dt.hour

        periods = [
            (
                "daytime_06_18",
                (target_hours >= 6) & (target_hours < 18),
            ),
            (
                "nighttime",
                (target_hours < 6) | (target_hours >= 18),
            ),
        ]

        for period_name, mask in periods:

            period_metrics = backtest.metrics_for(
                pred_df.loc[mask]
            )

            if period_metrics is not None:
                period_metrics.update({
                    "model": MODEL_NAME,
                    "target": TARGET,
                    "horizon_hours": horizon,
                    "period": period_name,
                    "selected_origins": int(mask.sum()),
                })
                all_metrics.append(period_metrics)

    if not all_predictions:
        raise RuntimeError(
            "No forecasts were generated. Check data continuity and model."
        )

    predictions = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    metrics = pd.DataFrame(all_metrics)

    predictions.to_csv(PREDICTION_FILE, index=False)
    metrics.to_csv(METRICS_FILE, index=False)

    report = {
        "agent": "Solar Candidate V4 Horizon-Specific Recursive Backtest",
        "status": "COMPLETED",
        "model": str(MODEL_FILE),
        "dataset": str(DATA_FILE),
        "target": TARGET,
        "training_end": "2025-02-28 23:00:00",
        "calibration_period": "2025-03-01 to 2025-03-31",
        "independent_test_cutoff": str(CUTOFF),
        "forecast_horizons_hours": HORIZONS,
        "origin_interval_hours": ORIGIN_INTERVAL_HOURS,
        "history_policy": (
            "168 consecutive hourly timestamps required. "
            "Last 24 solar values must be valid. "
            "The historical lag-168 values consumed during the selected "
            "recursive horizon must also be valid."
        ),
        "origin_selection_by_horizon": horizon_reports,
        "weather_evaluation": (
            "ERA5 historical target-hour observations; "
            "oracle-weather benchmark, not operational forecast weather."
        ),
        "calibration_q90_MW": q90,
        "calibration_note": (
            "Single-step calibration only. Not independently calibrated "
            "for each forecast horizon."
        ),
        "operational_data_ready": False,
        "automatic_dispatch_enabled": False,
        "prediction_file": str(PREDICTION_FILE),
        "metrics_file": str(METRICS_FILE),
        "limitations": [
            "Historical research backtest, not operational certification.",
            "Weather observations are not archived weather forecasts.",
            "Regional weather features are representative proxies.",
            "Recursive forecast errors may accumulate.",
            "Forecast origins differ by horizon; compare each horizon "
            "against its own persistence baseline.",
            "Forecast origins are spaced at least 24 hours apart.",
            "Missing actual target values are excluded from scoring.",
            "No live SCADA/EMS connection or automatic dispatch.",
        ],
    }

    REPORT_FILE.write_text(
        json.dumps(report, indent=2, default=str),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("V4 BACKTEST METRICS")
    print("=" * 72)
    print(metrics.to_string(index=False))

    print("\nHORIZON ORIGIN SUMMARY")
    print(json.dumps(horizon_reports, indent=2))

    print(f"\nPredictions: {PREDICTION_FILE}")
    print(f"Metrics:     {METRICS_FILE}")
    print(f"Report:      {REPORT_FILE}")

    print("\nSOLAR CANDIDATE V4 BACKTEST COMPLETED")


if __name__ == "__main__":
    main()
