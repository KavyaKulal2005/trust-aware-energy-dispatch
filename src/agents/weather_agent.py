from pathlib import Path
import json
import logging
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

# =========================================================
# PROJECT CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

WEATHER_FILE = DATA_DIR / "weather_forecast_regions.csv"
WEATHER_SUMMARY_FILE = DATA_DIR / "weather_forecast_summary.csv"
REPORT_FILE = REPORT_DIR / "weather_agent_report.json"

TIMEZONE = "Asia/Kolkata"

# Open-Meteo forecast_hours starts at the current hour.
# 169 records provide the current hour plus the following
# 168 hourly timestamps needed by a 7-day forecast.
FORECAST_HOURS = 170

STANDARD_API = "https://api.open-meteo.com/v1/forecast"
ENSEMBLE_API = "https://ensemble-api.open-meteo.com/v1/ensemble"
ENSEMBLE_MODEL = "ecmwf_ifs025_ensemble"

REQUEST_TIMEOUT = 60
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2

REGIONS = {
    "Rajasthan": {"latitude": 26.9124, "longitude": 75.7873},
    "Gujarat": {"latitude": 22.2587, "longitude": 71.1924},
    "Tamil Nadu": {"latitude": 11.1271, "longitude": 78.6569},
    "Karnataka": {"latitude": 15.3173, "longitude": 75.7139},
    "Maharashtra": {"latitude": 19.7515, "longitude": 75.7139},
    "Andhra Pradesh": {"latitude": 15.9129, "longitude": 79.7400},
}

# Keep the weather variable names expected by the existing
# forecasting pipeline and saved model packages.
HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "cloud_cover",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_speed_100m",
    "wind_direction_10m",
    "shortwave_radiation",
]

ENSEMBLE_VARIABLES = [
    "temperature_2m",
    "cloud_cover",
    "wind_speed_10m",
    "wind_speed_100m",
    "shortwave_radiation",
]

MODEL_REQUIRED_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "cloud_cover",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_speed_100m",
    "shortwave_radiation",
]

DATA_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | WEATHER AGENT | %(levelname)s | %(message)s",
)
logger = logging.getLogger("WeatherAgent")

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "TrustAwareEnergyDispatch/1.0",
    "Accept": "application/json",
})


# =========================================================
# GENERAL HELPERS
# =========================================================

def india_now():
    return pd.Timestamp.now(tz=TIMEZONE)


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            default=str,
            allow_nan=False,
        )

    os.replace(temporary_path, path)


def atomic_to_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary_path, index=False)
    os.replace(temporary_path, path)


# =========================================================
# API REQUEST WITH RETRIES
# =========================================================

def request_json(url, params, description):
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info(
                "Requesting %s (attempt %s/%s).",
                description,
                attempt,
                MAX_RETRIES,
            )

            response = SESSION.get(
                url,
                params=params,
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()

            payload = response.json()

            if not isinstance(payload, dict):
                raise ValueError("API response is not a JSON object.")

            if payload.get("error"):
                raise RuntimeError(
                    str(payload.get("reason", payload["error"]))
                )

            return payload

        except (
            requests.RequestException,
            ValueError,
            RuntimeError,
        ) as error:
            last_error = error
            logger.warning("%s request failed: %s", description, error)

            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)

    raise RuntimeError(
        f"{description} failed after {MAX_RETRIES} attempts: {last_error}"
    )


# =========================================================
# COMMON HOURLY RESPONSE VALIDATION
# =========================================================

def hourly_payload_to_frame(payload, region, coordinates, required_variables):
    hourly = payload.get("hourly")

    if not isinstance(hourly, dict):
        raise ValueError(f"{region}: API did not return an hourly object.")

    if "time" not in hourly:
        raise ValueError(f"{region}: hourly response has no time field.")

    frame = pd.DataFrame(hourly)

    missing = [
        variable for variable in required_variables
        if variable not in frame.columns
    ]
    if missing:
        raise ValueError(
            f"{region}: API response is missing variables: {missing}"
        )

    frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
    frame = frame.dropna(subset=["time"]).copy()

    if frame.empty:
        raise ValueError(f"{region}: API returned no valid timestamps.")

    if frame["time"].duplicated().any():
        raise ValueError(f"{region}: API returned duplicate hourly timestamps.")

    frame = frame.sort_values("time").reset_index(drop=True)

    # Require a continuous hourly sequence. This catches partial or
    # malformed API responses before they reach the forecasting models.
    expected = pd.date_range(
        start=frame["time"].iloc[0],
        periods=len(frame),
        freq="h",
    )
    if not pd.DatetimeIndex(frame["time"]).equals(expected):
        raise ValueError(f"{region}: API timestamps are not continuous hourly data.")

    for variable in required_variables:
        frame[variable] = pd.to_numeric(frame[variable], errors="coerce")

    frame["region"] = region
    frame["latitude"] = float(coordinates["latitude"])
    frame["longitude"] = float(coordinates["longitude"])
    frame["timezone"] = TIMEZONE
    frame["api_retrieved_at_utc"] = utc_now_iso()

    return frame


# =========================================================
# STANDARD FORECAST API
# =========================================================

def fetch_standard_weather(region, coordinates):
    logger.info("Fetching standard forecast for %s.", region)

    params = {
        "latitude": coordinates["latitude"],
        "longitude": coordinates["longitude"],
        "hourly": ",".join(HOURLY_VARIABLES),
        "forecast_hours": FORECAST_HOURS,
        "timezone": TIMEZONE,
        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",
    }

    payload = request_json(
        STANDARD_API,
        params,
        f"{region} standard forecast",
    )

    frame = hourly_payload_to_frame(
        payload,
        region,
        coordinates,
        HOURLY_VARIABLES,
    )

    if len(frame) != FORECAST_HOURS:
        raise ValueError(
            f"{region}: expected {FORECAST_HOURS} hourly records, "
            f"received {len(frame)}."
        )

    frame["source"] = "Open-Meteo Forecast API"
    frame["standard_status"] = "SUCCESS"

    units = payload.get("hourly_units", {})
    frame["temperature_unit"] = units.get("temperature_2m", "unknown")
    frame["wind_speed_unit"] = units.get("wind_speed_10m", "unknown")
    frame["precipitation_unit"] = units.get("precipitation", "unknown")
    frame["pressure_unit"] = units.get("surface_pressure", "unknown")
    frame["radiation_unit"] = units.get("shortwave_radiation", "unknown")

    return frame, payload


# =========================================================
# OPTIONAL ENSEMBLE FORECAST API
# =========================================================

def fetch_ensemble_weather(region, coordinates):
    logger.info("Fetching optional ensemble forecast for %s.", region)

    params = {
        "latitude": coordinates["latitude"],
        "longitude": coordinates["longitude"],
        "hourly": ",".join(ENSEMBLE_VARIABLES),
        "models": ENSEMBLE_MODEL,
        "forecast_hours": FORECAST_HOURS,
        "timezone": TIMEZONE,
        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
    }

    try:
        payload = request_json(
            ENSEMBLE_API,
            params,
            f"{region} ensemble forecast",
        )

        hourly = payload.get("hourly")
        if not isinstance(hourly, dict) or "time" not in hourly:
            raise ValueError("Ensemble API did not return valid hourly data.")

        frame = pd.DataFrame(hourly)
        frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
        frame = frame.dropna(subset=["time"]).copy()

        if frame.empty:
            raise ValueError("Ensemble API returned no valid timestamps.")

        frame["region"] = region
        frame["ensemble_model"] = ENSEMBLE_MODEL
        frame["api_retrieved_at_utc"] = utc_now_iso()

        return frame

    except Exception as error:
        # Ensemble data is supplementary. Standard forecast data remains
        # the required input for the existing forecasting pipeline.
        logger.warning(
            "%s ensemble forecast unavailable; standard forecast remains usable: %s",
            region,
            error,
        )
        return pd.DataFrame()


# =========================================================
# ENSEMBLE SUMMARY
# =========================================================

def calculate_ensemble_summary(ensemble_frame):
    if ensemble_frame.empty:
        return pd.DataFrame()

    excluded = {
        "time",
        "region",
        "ensemble_model",
        "api_retrieved_at_utc",
    }

    numeric_columns = [
        column for column in ensemble_frame.columns
        if column not in excluded
        and pd.api.types.is_numeric_dtype(ensemble_frame[column])
    ]

    rows = []

    for (timestamp, region), group in ensemble_frame.groupby(["time", "region"]):
        row = {"time": timestamp, "region": region}

        for variable in ENSEMBLE_VARIABLES:
            matching = [
                column for column in numeric_columns
                if column == variable or column.startswith(variable + "_")
            ]
            if not matching:
                continue

            values = group[matching].to_numpy(dtype=float).reshape(-1)
            values = values[np.isfinite(values)]

            if not len(values):
                continue

            row[f"ensemble_{variable}_mean"] = float(np.mean(values))
            row[f"ensemble_{variable}_std"] = float(np.std(values))
            row[f"ensemble_{variable}_min"] = float(np.min(values))
            row[f"ensemble_{variable}_max"] = float(np.max(values))
            row[f"ensemble_{variable}_members"] = int(len(values))
            row[f"ensemble_{variable}_p10"] = float(np.percentile(values, 10))
            row[f"ensemble_{variable}_p50"] = float(np.percentile(values, 50))
            row[f"ensemble_{variable}_p90"] = float(np.percentile(values, 90))

        rows.append(row)

    return pd.DataFrame(rows)


# =========================================================
# REGIONAL WEATHER COLLECTION
# =========================================================

def collect_weather():
    standard_frames = []
    ensemble_frames = []
    region_status = {}
    api_metadata = {}

    for region, coordinates in REGIONS.items():
        logger.info("=" * 60)
        logger.info("Processing region: %s", region)
        logger.info("=" * 60)

        # Standard forecast is mandatory for every configured region.
        # Do not silently create a national average from a partial region set.
        standard, payload = fetch_standard_weather(region, coordinates)
        standard_frames.append(standard)

        api_metadata[region] = {
            "latitude": coordinates["latitude"],
            "longitude": coordinates["longitude"],
            "timezone": payload.get("timezone"),
            "utc_offset_seconds": payload.get("utc_offset_seconds"),
            "generationtime_ms": payload.get("generationtime_ms"),
            "hourly_units": payload.get("hourly_units", {}),
            "first_forecast_time": str(standard["time"].min()),
            "last_forecast_time": str(standard["time"].max()),
        }

        ensemble = fetch_ensemble_weather(region, coordinates)
        if not ensemble.empty:
            ensemble_frames.append(ensemble)

        region_status[region] = {
            "standard_status": "SUCCESS",
            "standard_records": int(len(standard)),
            "ensemble_status": "SUCCESS" if not ensemble.empty else "UNAVAILABLE",
            "ensemble_records": int(len(ensemble)),
        }

        logger.info(
            "%s: %s standard hourly records; %s ensemble records.",
            region,
            len(standard),
            len(ensemble),
        )

    weather = pd.concat(standard_frames, ignore_index=True)
    ensemble = (
        pd.concat(ensemble_frames, ignore_index=True)
        if ensemble_frames else pd.DataFrame()
    )

    return weather, ensemble, region_status, api_metadata


# =========================================================
# NATIONAL HOURLY WEATHER SUMMARY
# =========================================================

def build_weather_summary(weather):
    logger.info("Creating national hourly weather summary.")

    weather = weather.copy()
    weather["time"] = pd.to_datetime(weather["time"], errors="coerce")
    weather = weather.dropna(subset=["time"])

    summary = pd.DataFrame(
        index=pd.Index(
            sorted(weather["time"].unique()),
            name="timestamp",
        )
    )

    for column in MODEL_REQUIRED_VARIABLES:
        weather[column] = pd.to_numeric(weather[column], errors="coerce")
        grouped = weather.groupby("time")[column]

        stats = grouped.agg(["mean", "std", "min", "max"])
        stats["std"] = stats["std"].fillna(0.0)

        summary[f"weather_{column}_mean"] = stats["mean"]
        summary[f"weather_{column}_std"] = stats["std"]
        summary[f"weather_{column}_min"] = stats["min"]
        summary[f"weather_{column}_max"] = stats["max"]

    return summary.reset_index()


# =========================================================
# NATIONAL ENSEMBLE SUMMARY
# =========================================================

def merge_ensemble_summary(summary, ensemble_summary):
    if ensemble_summary.empty:
        logger.warning(
            "No ensemble summary available. Continuing with standard forecast data."
        )
        return summary

    numeric_columns = [
        column for column in ensemble_summary.columns
        if column not in ["time", "region"]
        and pd.api.types.is_numeric_dtype(ensemble_summary[column])
    ]

    national_ensemble = (
        ensemble_summary.groupby("time")[numeric_columns]
        .mean()
        .reset_index()
    )

    return summary.merge(
        national_ensemble,
        left_on="timestamp",
        right_on="time",
        how="left",
        validate="one_to_one",
    ).drop(columns=["time"], errors="ignore")


# =========================================================
# DATA VALIDATION
# =========================================================

def validate_weather(weather, summary):
    errors = []

    expected_regions = set(REGIONS)
    received_regions = set(weather["region"].dropna().unique())

    if received_regions != expected_regions:
        errors.append(
            f"Region coverage mismatch. Expected {sorted(expected_regions)}, "
            f"received {sorted(received_regions)}."
        )

    for region, group in weather.groupby("region"):
        if len(group) != FORECAST_HOURS:
            errors.append(
                f"{region}: expected {FORECAST_HOURS} records, found {len(group)}."
            )

        for variable in MODEL_REQUIRED_VARIABLES:
            if variable not in group.columns or group[variable].isna().any():
                errors.append(
                    f"{region}: {variable} contains missing or invalid values."
                )

    if summary.empty:
        errors.append("National weather summary is empty.")
    else:
        for variable in MODEL_REQUIRED_VARIABLES:
            column = f"weather_{variable}_mean"
            if column not in summary.columns or summary[column].isna().any():
                errors.append(
                    f"National summary has missing values for {column}."
                )

    pressure = pd.to_numeric(
        weather["surface_pressure"],
        errors="coerce",
    ).dropna()

    if not pressure.empty and (
        (pressure < 800).any() or (pressure > 1100).any()
    ):
        errors.append(
            "Surface pressure contains values outside the expected hPa range."
        )

    if errors:
        raise ValueError("Weather validation failed: " + "; ".join(errors))

    logger.info("Weather validation successful.")


# =========================================================
# REPORT
# =========================================================

def build_report(weather, ensemble, summary, region_status, api_metadata):
    first_time = pd.Timestamp(weather["time"].min())
    last_time = pd.Timestamp(weather["time"].max())

    return {
        "run_time": india_now().isoformat(),
        "api_retrieved_at_utc": utc_now_iso(),
        "agent": "WeatherForecastAgent",
        "status": "SUCCESS",
        "weather_provider": "Open-Meteo",
        "standard_endpoint": STANDARD_API,
        "ensemble_endpoint": ENSEMBLE_API,
        "forecast_horizon": {
            "requested_hourly_records_per_region": FORECAST_HOURS,
            "purpose": "Current hour plus coverage for the next 168 hourly forecast steps",
            "first_timestamp": str(first_time),
            "last_timestamp": str(last_time),
            "timezone": TIMEZONE,
        },
        "ensemble_model": ENSEMBLE_MODEL,
        "regional_weather_records": int(len(weather)),
        "ensemble_records": int(len(ensemble)),
        "national_hourly_records": int(len(summary)),
        "regions": region_status,
        "api_metadata": api_metadata,
        "required_model_weather_variables": MODEL_REQUIRED_VARIABLES,
        "units_requested": {
            "temperature": "celsius",
            "wind_speed": "ms",
            "precipitation": "mm",
            "surface_pressure": "hPa",
            "shortwave_radiation": "W/m2",
        },
        "outputs": {
            "regional_weather": str(WEATHER_FILE),
            "national_weather_summary": str(WEATHER_SUMMARY_FILE),
            "report": str(REPORT_FILE),
        },
        "data_assessment": {
            "all_six_regions_available": len(region_status) == len(REGIONS),
            "surface_pressure_available": bool(
                weather["surface_pressure"].notna().all()
            ),
            "regional_proxy_data": True,
            "plant_level_weather": False,
            "capacity_weighted_weather": False,
            "standard_forecast_required": True,
            "ensemble_forecast_optional": True,
        },
        "warnings": [
            "Weather data are regional representative proxies, not plant-level observations.",
            "National weather features are unweighted regional statistics, not generation-capacity-weighted features.",
            "Open-Meteo forecast data are model outputs and may change between API runs.",
            "Verify wind-speed and all other feature units against the original model-training pipeline.",
            "Weather forecast uncertainty is not the same as total grid forecast uncertainty.",
            "A successful weather API request does not establish an authorized live SCADA/EMS connection.",
            "Weather forecasts alone do not authorize operational dispatch or automatic generator control.",
        ],
    }


# =========================================================
# MAIN
# =========================================================

def main():
    logger.info("=" * 65)
    logger.info("TRUST-AWARE ENERGY DISPATCH")
    logger.info("WEATHER FORECAST AGENT")
    logger.info("=" * 65)
    logger.info("Hourly records requested per region: %s", FORECAST_HOURS)
    logger.info("Regions: %s", len(REGIONS))
    logger.info("Timezone: %s", TIMEZONE)

    try:
        weather, ensemble, region_status, api_metadata = collect_weather()

        # Validate the required standard forecast before writing final outputs.
        summary = build_weather_summary(weather)
        validate_weather(weather, summary)

        ensemble_summary = calculate_ensemble_summary(ensemble)
        summary = merge_ensemble_summary(summary, ensemble_summary)

        weather = weather.sort_values(
            ["time", "region"]
        ).reset_index(drop=True)
        summary = summary.sort_values("timestamp").reset_index(drop=True)

        # Save only after all mandatory data validation succeeds.
        atomic_to_csv(weather, WEATHER_FILE)
        atomic_to_csv(summary, WEATHER_SUMMARY_FILE)

        report = build_report(
            weather,
            ensemble,
            summary,
            region_status,
            api_metadata,
        )
        write_json(REPORT_FILE, report)

        logger.info("=" * 65)
        logger.info("WEATHER FORECAST COMPLETED")
        logger.info("=" * 65)
        logger.info("Regional records: %s", len(weather))
        logger.info("Ensemble records: %s", len(ensemble))
        logger.info("National hourly records: %s", len(summary))

        print("\nWEATHER AGENT REPORT")
        print("=" * 65)
        print("Regions processed:", weather["region"].nunique())
        print("Regional records:", len(weather))
        print("Ensemble records:", len(ensemble))
        print("National hourly records:", len(summary))
        print("Forecast starts:", weather["time"].min())
        print("Forecast ends:", weather["time"].max())
        print("Surface pressure available:", weather["surface_pressure"].notna().all())
        print("Regional weather CSV:", WEATHER_FILE)
        print("National summary CSV:", WEATHER_SUMMARY_FILE)
        print("Report:", REPORT_FILE)
        print("\nWeather API data only. This does not establish live grid-data readiness.")

        return {
            "status": "SUCCESS",
            "regional_records": int(len(weather)),
            "ensemble_records": int(len(ensemble)),
            "summary_records": int(len(summary)),
            "regions_processed": int(weather["region"].nunique()),
            "forecast_start": str(weather["time"].min()),
            "forecast_end": str(weather["time"].max()),
            "surface_pressure_available": bool(
                weather["surface_pressure"].notna().all()
            ),
            "weather_file": str(WEATHER_FILE),
            "report_file": str(REPORT_FILE),
        }

    except Exception as error:
        logger.exception("Weather agent failed: %s", error)

        write_json(
            REPORT_FILE,
            {
                "run_time": india_now().isoformat(),
                "agent": "WeatherForecastAgent",
                "status": "FAILED",
                "error": str(error),
                "forecast_generated": False,
                "warnings": [
                    "No new validated regional weather output was written.",
                    "A weather API failure does not change grid-data freshness or operational readiness.",
                ],
            },
        )
        raise


if __name__ == "__main__":
    main()
