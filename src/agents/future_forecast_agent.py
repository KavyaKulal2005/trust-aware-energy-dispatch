
from pathlib import Path
import sys
import json
import logging
import traceback

import joblib
import numpy as np
import pandas as pd

# =========================================================
# PROJECT CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

SCADA_FILE = DATA_DIR / "validated_grid_data.csv"
WEATHER_FILE = DATA_DIR / "weather_forecast_regions.csv"

DEMAND_MODEL_FILE = MODEL_DIR / "demand_model.joblib"
WIND_MODEL_FILE = MODEL_DIR / "wind_weather_model.joblib"
SOLAR_MODEL_FILE = MODEL_DIR / "solar_weather_model.joblib"

FORECAST_FILE = DATA_DIR / "future_energy_forecast.csv"
REPORT_FILE = REPORT_DIR / "future_forecast_report.json"

TIMEZONE = "Asia/Kolkata"

FORECAST_HOURS = 168
MINIMUM_HISTORY_HOURS = 168
MAX_HISTORY_AGE_HOURS = 48

MAX_SOLAR_INTERPOLATION_GAP = 3

TARGET_COLUMNS = {
    "demand": "NLDC_DEMAND|P",
    "wind": "ALL_INDIA_WIND|P",
    "solar": "Solar",
}

REPORT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# LOGGING
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | FUTURE FORECAST AGENT | "
        "%(levelname)s | %(message)s"
    ),
)

logger = logging.getLogger("FutureForecastAgent")


# =========================================================
# GENERAL HELPERS
# =========================================================

def india_now():
    return pd.Timestamp.now(tz=TIMEZONE)


def safe_float(value, default=None):
    try:
        result = float(value)

        if not np.isfinite(result):
            return default

        return result

    except (TypeError, ValueError):
        return default


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            default=str,
            allow_nan=False,
        )


def write_failure_report(error, history_information=None):
    """Save a useful failure report without creating a forecast."""

    report = {
        "run_time": india_now().isoformat(),
        "agent": "FutureForecastAgent",
        "status": "FAILED",
        "error": str(error),
        "forecast_generated": False,
        "operational_data_ready": False,
        "forecast_is_advisory": True,
        "automatic_dispatch_authorized": False,
        "historical_data": None,
        "output_files": {
            "forecast": str(FORECAST_FILE),
            "report": str(REPORT_FILE),
        },
        "warnings": [
            "No new forecast was generated.",
            "This agent does not have an authorized live SCADA/EMS connection.",
            "Forecast output must not be used for automatic generator control.",
        ],
    }

    if history_information is not None:
        report["historical_data"] = {
            "source": str(SCADA_FILE),
            "latest_measurement": str(
                history_information.get("latest_timestamp")
            ),
            "age_hours": history_information.get("age_hours"),
            "freshness": history_information.get("freshness"),
            "records": history_information.get("records"),
        }

    write_json(REPORT_FILE, report)


# =========================================================
# MODEL PACKAGE LOADING
# =========================================================

def load_model_package(path, model_name):
    """
    Load a dictionary-based model package.

    Expected structure:
        {
            "model": trained sklearn estimator,
            "feature_columns": [...],
            ...
        }
    """

    if not path.exists():
        raise FileNotFoundError(
            f"{model_name} model not found: {path}"
        )

    logger.info("Loading %s model package.", model_name)

    package = joblib.load(path)

    if not isinstance(package, dict):
        raise TypeError(
            f"{model_name} model package must be a dictionary."
        )

    if "model" not in package:
        raise KeyError(
            f"{model_name} package does not contain 'model'."
        )

    if "feature_columns" not in package:
        raise KeyError(
            f"{model_name} package does not contain "
            "'feature_columns'."
        )

    estimator = package["model"]

    if not callable(getattr(estimator, "predict", None)):
        raise TypeError(
            f"{model_name} estimator does not provide predict()."
        )

    feature_columns = package["feature_columns"]

    if not isinstance(feature_columns, (list, tuple)):
        raise TypeError(
            f"{model_name} feature_columns must be a list or tuple."
        )

    if not feature_columns:
        raise ValueError(
            f"{model_name} has no feature columns."
        )

    expected_count = getattr(
        estimator,
        "n_features_in_",
        None,
    )

    if (
        expected_count is not None
        and int(expected_count) != len(feature_columns)
    ):
        raise ValueError(
            f"{model_name} feature mismatch: package contains "
            f"{len(feature_columns)} columns, but estimator "
            f"expects {expected_count}."
        )

    logger.info(
        "%s model loaded: %s features.",
        model_name,
        len(feature_columns),
    )

    return {
        "estimator": estimator,
        "feature_columns": list(feature_columns),
        "package": package,
    }


# =========================================================
# SOLAR GAP HANDLING
# =========================================================

def interpolate_short_solar_gaps(df):
    """
    Interpolate only internal solar gaps of at most three
    consecutive hourly records.

    Long gaps and gaps at the beginning/end remain missing.
    """

    solar_column = TARGET_COLUMNS["solar"]

    missing_before = int(df[solar_column].isna().sum())

    missing_mask = df[solar_column].isna()

    gap_groups = (
        missing_mask.ne(
            missing_mask.shift(fill_value=False)
        ).cumsum()
    )

    interpolated_count = 0

    for _, positions in df.groupby(gap_groups):

        gap_index = positions.index

        if not missing_mask.loc[gap_index].all():
            continue

        if len(gap_index) > MAX_SOLAR_INTERPOLATION_GAP:
            continue

        first_position = df.index.get_loc(gap_index[0])
        last_position = df.index.get_loc(gap_index[-1])

        if first_position == 0:
            continue

        if last_position == len(df) - 1:
            continue

        left = df[solar_column].iloc[first_position - 1]
        right = df[solar_column].iloc[last_position + 1]

        if pd.isna(left) or pd.isna(right):
            continue

        interpolated = df[solar_column].interpolate(
            method="time"
        )

        df.loc[gap_index, solar_column] = (
            interpolated.loc[gap_index]
        )

        interpolated_count += len(gap_index)

    missing_after = int(df[solar_column].isna().sum())

    return (
        df,
        missing_before,
        missing_before - missing_after,
    )


# =========================================================
# VALIDATED GRID DATA
# =========================================================


def load_scada_history():
    """
    Load validated grid measurements and construct an hourly
    history without treating missing observations as zero.

    Only internal solar gaps of at most three consecutive hours
    may be interpolated. Missing demand and wind remain missing.
    """

    logger.info("Loading validated grid measurements.")

    if not SCADA_FILE.exists():
        raise FileNotFoundError(
            f"Validated grid data not found: {SCADA_FILE}"
        )

    df = pd.read_csv(SCADA_FILE, low_memory=False)

    required = [
        "timestamp",
        "demand_mw",
        "wind_mw",
        "solar_mw",
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing required grid columns: "
            + ", ".join(missing)
        )

    df = df[required].copy()

    # Parse source timestamps as UTC, then convert to India time.
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
        utc=True,
    )

    df = df.dropna(subset=["timestamp"])

    df["timestamp"] = (
        df["timestamp"]
        .dt.tz_convert(TIMEZONE)
        .dt.tz_localize(None)
    )

    df = df.rename(
        columns={
            "demand_mw": TARGET_COLUMNS["demand"],
            "wind_mw": TARGET_COLUMNS["wind"],
            "solar_mw": TARGET_COLUMNS["solar"],
        }
    )

    # Convert measurements to numeric values.
    for column in TARGET_COLUMNS.values():
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        # Negative generation and demand readings are invalid.
        df.loc[df[column] < 0, column] = np.nan

    df = (
        df.sort_values("timestamp")
        .drop_duplicates(
            subset=["timestamp"],
            keep="last",
        )
        .set_index("timestamp")
    )

    if df.empty:
        raise ValueError(
            "No valid historical grid records."
        )

    # Preserve which timestamps actually existed in the source.
    observed_index = df.index.copy()

    # Build a continuous hourly index for lag-feature calculations.
    hourly_index = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq="h",
    )

    df = df.reindex(hourly_index)
    df.index.name = "timestamp"

    # Track actual source observations separately from inserted hours.
    df["source_observation"] = (
        df.index.isin(observed_index)
    )

    # Count missing measurements before any permitted interpolation.
    solar_missing = int(
        df[TARGET_COLUMNS["solar"]].isna().sum()
    )

    # Interpolate only short, internal solar gaps.
    df, _, solar_imputed = interpolate_short_solar_gaps(df)

    # Do not interpolate demand or wind.
    # Do not remove missing timestamps.

    latest_timestamp = df.index.max()

    now = india_now().tz_localize(None)

    age_hours = (
        now - latest_timestamp
    ).total_seconds() / 3600

    if age_hours < 0:
        freshness = "INVALID_FUTURE_TIMESTAMP"
    elif age_hours <= MAX_HISTORY_AGE_HOURS:
        freshness = "FRESH"
    else:
        freshness = "STALE"

    logger.info(
        "Hourly timeline records: %s",
        len(df),
    )

    logger.info(
        "Actual source observations: %s",
        int(df["source_observation"].sum()),
    )

    logger.info(
        "Inserted missing timestamps: %s",
        int((~df["source_observation"]).sum()),
    )

    logger.info(
        "Solar missing before interpolation: %s",
        solar_missing,
    )

    logger.info(
        "Solar values interpolated: %s",
        solar_imputed,
    )

    logger.info(
        "Demand missing after preparation: %s",
        int(df[TARGET_COLUMNS["demand"]].isna().sum()),
    )

    logger.info(
        "Wind missing after preparation: %s",
        int(df[TARGET_COLUMNS["wind"]].isna().sum()),
    )

    logger.info(
        "Solar missing after preparation: %s",
        int(df[TARGET_COLUMNS["solar"]].isna().sum()),
    )

    logger.info(
        "Latest historical measurement: %s",
        latest_timestamp,
    )

    logger.info(
        "Historical data age: %.2f hours",
        age_hours,
    )

    logger.info(
        "Data freshness: %s",
        freshness,
    )

    if freshness != "FRESH":
        logger.warning(
            "Historical measurements are not fresh."
        )

    return {
        "history": df,
        "freshness": freshness,
        "age_hours": round(age_hours, 2),
        "latest_timestamp": latest_timestamp,
        "records": len(df),
        "solar_missing_before_interpolation": solar_missing,
        "solar_imputed_records": solar_imputed,
        "actual_source_observations": int(
            df["source_observation"].sum()
        ),
        "inserted_missing_timestamps": int(
            (~df["source_observation"]).sum()
        ),
    }



# =========================================================
# WEATHER DATA LOADING
# =========================================================

WEATHER_VARIABLES = {
    "temperature_2m": [
        "temperature_2m",
        "temperature",
        "temperature_2m_mean",
    ],
    "relative_humidity_2m": [
        "relative_humidity_2m",
        "humidity",
        "relative_humidity",
    ],
    "cloud_cover": [
        "cloud_cover",
        "cloud_cover_percentage",
    ],
    "precipitation": [
        "precipitation",
        "rain",
    ],
    "surface_pressure": [
        "surface_pressure",
        "pressure_msl",
    ],
    "wind_speed_10m": [
        "wind_speed_10m",
        "wind_speed_10m_mean",
    ],
    "wind_speed_100m": [
        "wind_speed_100m",
        "wind_speed_100m_mean",
    ],
    "shortwave_radiation": [
        "shortwave_radiation",
        "shortwave_radiation_sum",
    ],
}


def find_weather_column(weather, candidates):

    for column in candidates:
        if column in weather.columns:
            return column

    return None


def load_weather_data():
    """
    Aggregate regional weather observations into national
    hourly mean, standard deviation, minimum and maximum.
    """

    logger.info("Loading regional weather forecasts.")

    if not WEATHER_FILE.exists():
        raise FileNotFoundError(
            f"Weather file not found: {WEATHER_FILE}"
        )

    weather = pd.read_csv(WEATHER_FILE)

    if "time" not in weather.columns:
        raise ValueError(
            "Weather file must contain a 'time' column."
        )

    weather["time"] = pd.to_datetime(
        weather["time"],
        errors="coerce",
    )

    weather = weather.dropna(subset=["time"])

    if weather.empty:
        raise ValueError(
            "No valid weather timestamps found."
        )

    result = pd.DataFrame(
        index=pd.Index(
            sorted(weather["time"].unique()),
            name="timestamp",
        )
    )

    for variable, candidates in WEATHER_VARIABLES.items():

        source_column = find_weather_column(
            weather,
            candidates,
        )

        if source_column is None:
            raise ValueError(
                f"Weather variable '{variable}' is missing. "
                f"Expected one of: {candidates}"
            )

        weather[source_column] = pd.to_numeric(
            weather[source_column],
            errors="coerce",
        )

        grouped = weather.groupby("time")[source_column]

        result[f"weather_{variable}_mean"] = grouped.mean()
        result[f"weather_{variable}_std"] = grouped.std(ddof=1)
        result[f"weather_{variable}_min"] = grouped.min()
        result[f"weather_{variable}_max"] = grouped.max()

    result = result.sort_index()

    result = result.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    if result.isna().any().any():

        missing = result.columns[
            result.isna().any()
        ].tolist()

        raise ValueError(
            "Weather aggregation contains missing values "
            f"in these features: {missing}"
        )

    logger.info(
        "Weather hourly records: %s",
        len(result),
    )

    logger.info(
        "Weather forecast begins: %s",
        result.index.min(),
    )

    logger.info(
        "Weather forecast ends: %s",
        result.index.max(),
    )

    return result


# =========================================================
# CALENDAR FEATURES
# =========================================================

def calendar_features(timestamp):

    timestamp = pd.Timestamp(timestamp)

    hour_angle = 2 * np.pi * timestamp.hour / 24

    day_angle = (
        2 * np.pi * timestamp.dayofyear / 365.25
    )

    month_angle = (
        2 * np.pi * timestamp.month / 12
    )

    weekday_angle = (
        2 * np.pi * timestamp.dayofweek / 7
    )

    return {
        "hour_sin": np.sin(hour_angle),
        "hour_cos": np.cos(hour_angle),
        "day_sin": np.sin(day_angle),
        "day_cos": np.cos(day_angle),
        "month_sin": np.sin(month_angle),
        "month_cos": np.cos(month_angle),
        "weekday_sin": np.sin(weekday_angle),
        "weekday_cos": np.cos(weekday_angle),
    }


# =========================================================
# TARGET LAG FEATURES
# =========================================================

def build_lag_features(series, timestamp):
    """
    Build the lag and rolling features used by the models.

    Missing values cause a validation error.
    """

    timestamp = pd.Timestamp(timestamp)

    series = series.sort_index()

    required_lags = {
        "lag_1": 1,
        "lag_2": 2,
        "lag_3": 3,
        "lag_24": 24,
        "lag_168": 168,
    }

    features = {}

    for feature_name, lag_hours in required_lags.items():

        required_time = (
            timestamp - pd.Timedelta(hours=lag_hours)
        )

        if required_time not in series.index:
            raise ValueError(
                f"Cannot calculate {feature_name}: "
                f"missing historical timestamp {required_time}."
            )

        value = series.loc[required_time]

        if pd.isna(value):
            raise ValueError(
                f"Cannot calculate {feature_name}: "
                f"measurement missing at {required_time}."
            )

        features[feature_name] = float(value)

    for window in [3, 24]:

        start_time = (
            timestamp - pd.Timedelta(hours=window)
        )

        window_values = series.loc[
            (series.index >= start_time)
            & (series.index < timestamp)
        ]

        if len(window_values) != window:
            raise ValueError(
                f"Cannot calculate rolling_mean_{window}: "
                f"expected {window} hourly observations, "
                f"found {len(window_values)}."
            )

        if window_values.isna().any():
            raise ValueError(
                f"Missing measurements in rolling_mean_{window}."
            )

        features[f"rolling_mean_{window}"] = float(
            window_values.mean()
        )

    return features


# =========================================================
# EXACT MODEL INPUT CONSTRUCTION
# =========================================================

def build_model_input(model_information, feature_dictionary):

    feature_columns = model_information["feature_columns"]

    missing_features = [
        name for name in feature_columns
        if name not in feature_dictionary
    ]

    if missing_features:
        raise ValueError(
            "Required model features were not constructed: "
            + ", ".join(missing_features)
        )

    values = []

    for name in feature_columns:

        value = safe_float(
            feature_dictionary[name],
            default=None,
        )

        if value is None:
            raise ValueError(
                f"Invalid model feature '{name}'."
            )

        values.append(value)

    return pd.DataFrame(
        [values],
        columns=feature_columns,
    )


def predict_model(model_information, features):

    model_input = build_model_input(
        model_information,
        features,
    )

    estimator = model_information["estimator"]

    prediction = estimator.predict(model_input)

    prediction = safe_float(
        np.asarray(prediction).reshape(-1)[0],
        default=None,
    )

    if prediction is None:
        raise ValueError(
            "Model returned an invalid prediction."
        )

    return max(0.0, prediction)


# =========================================================
# UNCERTAINTY
# =========================================================

def get_model_uncertainty(model_information, prediction):

    package = model_information["package"]

    value = package.get(
        "calibration_uncertainty",
        package.get("interval_error_q90"),
    )

    if isinstance(value, dict):

        candidates = [
            value.get("q90"),
            value.get("interval_error_q90"),
            value.get("uncertainty"),
            value.get("value"),
        ]

        value = next(
            (
                candidate for candidate in candidates
                if safe_float(candidate) is not None
            ),
            None,
        )

    uncertainty = safe_float(value)

    if uncertainty is None:
        raise ValueError(
            "Model package does not contain a usable "
            "calibration uncertainty value."
        )

    uncertainty = abs(uncertainty)

    return (
        max(0.0, prediction - uncertainty),
        prediction + uncertainty,
    )


# =========================================================
# WEATHER FEATURES FOR MODEL
# =========================================================

def build_weather_model_features(weather_row, timestamp):

    features = {
        column: safe_float(weather_row[column], None)
        for column in weather_row.index
    }

    features.update(
        calendar_features(timestamp)
    )

    return features


# =========================================================
# FORECAST GENERATION
# =========================================================

def generate_forecast(
    history,
    weather,
    demand_model,
    wind_model,
    solar_model,
):
    """
    Generate a 168-hour recursive forecast.

    Forecasting requires:
    - Fresh historical grid measurements.
    - Continuous hourly weather coverage.
    - Valid historical lags.
    - All required model features.
    """

    logger.info(
        "Preparing %s hourly forecast records.",
        FORECAST_HOURS,
    )

    latest_history_time = history.index.max()

    forecast_start = (
        latest_history_time + pd.Timedelta(hours=1)
    )

    forecast_times = pd.date_range(
        start=forecast_start,
        periods=FORECAST_HOURS,
        freq="h",
    )

    weather = weather.sort_index()

    weather = weather[
        ~weather.index.duplicated(keep="last")
    ]

    missing_weather = forecast_times.difference(
        weather.index
    )

    if len(missing_weather) > 0:
        raise ValueError(
            "Weather forecast does not cover the required "
            "forecast period. "
            f"First required time: {forecast_times[0]}. "
            f"Latest historical time: {latest_history_time}. "
            f"First missing weather time: {missing_weather[0]}."
        )

    weather = weather.loc[forecast_times]

    if weather.isna().any().any():
        raise ValueError(
            "Weather features contain missing values."
        )

    recursive_history = history.copy()

    results = []

    for step, timestamp in enumerate(
        forecast_times,
        start=1,
    ):

        logger.info(
            "Forecasting %s/%s: %s",
            step,
            FORECAST_HOURS,
            timestamp,
        )

        weather_row = weather.loc[timestamp]

        calendar = calendar_features(timestamp)

        # Demand forecast
        demand_features = build_lag_features(
            recursive_history[TARGET_COLUMNS["demand"]],
            timestamp,
        )

        demand_features.update(calendar)

        demand = predict_model(
            demand_model,
            demand_features,
        )

        # Wind forecast
        wind_features = build_lag_features(
            recursive_history[TARGET_COLUMNS["wind"]],
            timestamp,
        )

        wind_features.update(
            build_weather_model_features(
                weather_row,
                timestamp,
            )
        )

        wind = predict_model(
            wind_model,
            wind_features,
        )

        # Solar forecast
        solar_features = build_lag_features(
            recursive_history[TARGET_COLUMNS["solar"]],
            timestamp,
        )

        solar_features.update(
            build_weather_model_features(
                weather_row,
                timestamp,
            )
        )

        solar = predict_model(
            solar_model,
            solar_features,
        )

        # Uncertainty intervals
        demand_lower, demand_upper = (
            get_model_uncertainty(
                demand_model,
                demand,
            )
        )

        wind_lower, wind_upper = (
            get_model_uncertainty(
                wind_model,
                wind,
            )
        )

        solar_lower, solar_upper = (
            get_model_uncertainty(
                solar_model,
                solar,
            )
        )

        renewable = wind + solar

        renewable_share = (
            renewable / demand * 100
            if demand > 0
            else 0.0
        )

        result = {
            "timestamp": timestamp,

            "demand_forecast_mw": demand,
            "demand_lower_mw": demand_lower,
            "demand_upper_mw": demand_upper,

            "wind_forecast_mw": wind,
            "wind_lower_mw": wind_lower,
            "wind_upper_mw": wind_upper,

            "solar_forecast_mw": solar,
            "solar_lower_mw": solar_lower,
            "solar_upper_mw": solar_upper,

            "total_renewable_forecast_mw": renewable,
            "renewable_share_percent": renewable_share,

            "weather_temperature_2m_mean": weather_row[
                "weather_temperature_2m_mean"
            ],

            "weather_cloud_cover_mean": weather_row[
                "weather_cloud_cover_mean"
            ],

            "weather_wind_speed_100m_mean": weather_row[
                "weather_wind_speed_100m_mean"
            ],

            "weather_shortwave_radiation_mean": weather_row[
                "weather_shortwave_radiation_mean"
            ],
        }

        results.append(result)

        # Recursive predictions become future lag inputs.
        new_row = pd.DataFrame(
            {
                TARGET_COLUMNS["demand"]: [demand],
                TARGET_COLUMNS["wind"]: [wind],
                TARGET_COLUMNS["solar"]: [solar],
            },
            index=[timestamp],
        )

        recursive_history = pd.concat(
            [recursive_history, new_row]
        )

    return pd.DataFrame(results)


# =========================================================
# FORECAST REPORT
# =========================================================

def build_report(
    forecast,
    history_information,
    weather,
):

    if forecast.empty:
        raise ValueError(
            "Cannot create a report from an empty forecast."
        )

    return {
        "run_time": india_now().isoformat(),

        "agent": "FutureForecastAgent",

        "status": "SUCCESS",

        "forecast_generated": True,

        "forecast_type": "168_HOUR_RECURSIVE_FORECAST",

        "forecast_records": int(len(forecast)),

        "forecast_start": str(
            forecast["timestamp"].min()
        ),

        "forecast_end": str(
            forecast["timestamp"].max()
        ),

        "historical_data": {
            "source": str(SCADA_FILE),

            "records": int(
                history_information["records"]
            ),

            "latest_measurement": str(
                history_information["latest_timestamp"]
            ),

            "age_hours": history_information["age_hours"],

            "freshness": history_information["freshness"],

            "solar_missing_before_interpolation": int(
                history_information[
                    "solar_missing_before_interpolation"
                ]
            ),

            "solar_imputed_records": int(
                history_information["solar_imputed_records"]
            ),
        },

        "weather_data": {
            "source": str(WEATHER_FILE),
            "hourly_records": int(len(weather)),
            "first_timestamp": str(weather.index.min()),
            "last_timestamp": str(weather.index.max()),
        },

        "forecast_summary": {
            "average_demand_mw": float(
                forecast["demand_forecast_mw"].mean()
            ),

            "peak_demand_mw": float(
                forecast["demand_forecast_mw"].max()
            ),

            "average_wind_mw": float(
                forecast["wind_forecast_mw"].mean()
            ),

            "average_solar_mw": float(
                forecast["solar_forecast_mw"].mean()
            ),

            "average_renewable_share_percent": float(
                forecast["renewable_share_percent"].mean()
            ),
        },

        "model_files": {
            "demand": str(DEMAND_MODEL_FILE),
            "wind": str(WIND_MODEL_FILE),
            "solar": str(SOLAR_MODEL_FILE),
        },

        "operational_assessment": {
            "historical_data_fresh": True,

            "operational_data_ready": False,

            "forecast_is_advisory": True,

            "automatic_dispatch_authorized": False,
        },

        "warnings": [
            "Freshness validation passed, but this does not prove an authorized live SCADA connection.",
            "Regional weather measurements are national proxies.",
            "Solar interpolation is limited to short internal gaps.",
            "Forecasts use recursive model predictions.",
            "Model uncertainty intervals use saved training calibration values.",
            "Model performance and input units must be independently validated.",
            "Forecasts are not approved for automatic grid dispatch.",
        ],
    }


# =========================================================
# MAIN EXECUTION
# =========================================================

def main():

    logger.info("=" * 65)
    logger.info("FUTURE FORECAST AGENT")
    logger.info("=" * 65)

    history_information = None

    try:

        # 1. Load grid history.
        history_information = load_scada_history()

        history = history_information["history"]

        # 2. CRITICAL FRESHNESS GATE.
        # Stop before loading models or generating forecasts.

        if history_information["freshness"] != "FRESH":

            raise RuntimeError(
                "FORECAST BLOCKED: Grid measurements are not fresh. "
                f"Latest measurement: "
                f"{history_information['latest_timestamp']}. "
                f"Data age: "
                f"{history_information['age_hours']} hours. "
                f"Maximum permitted age: "
                f"{MAX_HISTORY_AGE_HOURS} hours. "
                "Connect an authorized current grid-data source "
                "before generating an operational forecast."
            )

        # 3. Check minimum history.
        for target_name, column in TARGET_COLUMNS.items():

            valid = history[column].dropna()

            if len(valid) < MINIMUM_HISTORY_HOURS:

                raise ValueError(
                    f"Insufficient {target_name} history: "
                    f"{len(valid)} valid records. "
                    f"At least {MINIMUM_HISTORY_HOURS} required."
                )

        # 4. Load weather.
        weather = load_weather_data()

        # 5. Load model packages.
        demand_model = load_model_package(
            DEMAND_MODEL_FILE,
            "Demand",
        )

        wind_model = load_model_package(
            WIND_MODEL_FILE,
            "Wind",
        )

        solar_model = load_model_package(
            SOLAR_MODEL_FILE,
            "Solar",
        )

        # 6. Generate forecast.
        forecast = generate_forecast(
            history=history,
            weather=weather,
            demand_model=demand_model,
            wind_model=wind_model,
            solar_model=solar_model,
        )

        # 7. Save forecast only after successful generation.
        forecast.to_csv(
            FORECAST_FILE,
            index=False,
        )

        # 8. Create report.
        report = build_report(
            forecast=forecast,
            history_information=history_information,
            weather=weather,
        )

        write_json(
            REPORT_FILE,
            report,
        )

        logger.info("=" * 65)
        logger.info("FORECAST GENERATION COMPLETED")
        logger.info("=" * 65)

        logger.info(
            "Forecast records: %s",
            len(forecast),
        )

        logger.info(
            "Forecast file: %s",
            FORECAST_FILE,
        )

        logger.info(
            "Report file: %s",
            REPORT_FILE,
        )

        print("\nFUTURE FORECAST REPORT")
        print("=" * 65)

        print(
            "Historical data status:",
            history_information["freshness"],
        )

        print(
            "Forecast records:",
            len(forecast),
        )

        print(
            "Average demand MW:",
            round(
                forecast["demand_forecast_mw"].mean(),
                2,
            ),
        )

        print(
            "Average wind MW:",
            round(
                forecast["wind_forecast_mw"].mean(),
                2,
            ),
        )

        print(
            "Average solar MW:",
            round(
                forecast["solar_forecast_mw"].mean(),
                2,
            ),
        )

        print(
            "Forecast CSV:",
            FORECAST_FILE,
        )

        print(
            "Forecast report:",
            REPORT_FILE,
        )

        print(
            "\nAdvisory forecast only. "
            "Not authorized for live grid dispatch."
        )

        return {
            "status": "SUCCESS",
            "forecast_file": str(FORECAST_FILE),
            "report_file": str(REPORT_FILE),
            "forecast_records": len(forecast),
            "historical_data_status": (
                history_information["freshness"]
            ),
            "operational_data_ready": False,
        }

    except Exception as error:

        logger.exception(
            "Future forecast agent failed: %s",
            error,
        )

        write_failure_report(
            error=error,
            history_information=history_information,
        )

        raise


if __name__ == "__main__":
    main()
