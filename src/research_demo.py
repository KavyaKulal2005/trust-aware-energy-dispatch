
from pathlib import Path

import numpy as np
import pandas as pd

from .dispatch_optimizer import optimize_dispatch

# =========================================================
# PROJECT CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

WEATHER_FILE = DATA_DIR / "weather_forecast_regions.csv"

FORECAST_OUTPUT = DATA_DIR / "research_scenario_forecast.csv"
DISPATCH_OUTPUT = DATA_DIR / "research_scenario_dispatch.csv"


# =========================================================
# REGIONAL INSTALLED WIND CAPACITY
# Government of India / MNRE figures discussed previously.
# Reference date: 30 June 2026.
# Values are in MW.
# =========================================================

REGIONAL_WIND_CAPACITY_MW = {
    "Andhra Pradesh": 4461,
    "Gujarat": 16086,
    "Karnataka": 8896,
    "Maharashtra": 6318,
    "Rajasthan": 5516,
    "Tamil Nadu": 12273,
}

TOTAL_REGIONAL_WIND_CAPACITY_MW = sum(
    REGIONAL_WIND_CAPACITY_MW.values()
)

REGIONAL_WIND_CAPACITY_WEIGHTS = {
    region: capacity / TOTAL_REGIONAL_WIND_CAPACITY_MW
    for region, capacity in REGIONAL_WIND_CAPACITY_MW.items()
}

EXPECTED_REGIONS = set(REGIONAL_WIND_CAPACITY_MW)


# =========================================================
# VALIDATION HELPER
# =========================================================

def _number(value, name):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a valid number.")

    if not np.isfinite(value) or value < 0:
        raise ValueError(
            f"{name} must be finite and non-negative."
        )

    return value


# =========================================================
# MAIN RESEARCH SCENARIO
# =========================================================

def build_research_scenario(
    demand_baseline_mw,
    wind_baseline_mw,
    solar_baseline_mw,
    conventional_capacities,
    reserve_requirement_mw=0,
    demand_peak_multiplier=1.10,
    demand_uncertainty=0.05,
    wind_uncertainty=0.15,
    solar_uncertainty=0.20,
    solar_reference_radiation=800,
    wind_cut_in_speed=3,
    wind_rated_speed=12,
    wind_cut_out_speed=25,
):
    """
    Build an illustrative 168-hour weather-driven research scenario.

    Wind generation uses regional weather observations and
    installed-capacity-weighted regional wind power factors.

    This is a simplified research proxy, not a plant-level,
    capacity-calibrated, or operational generation forecast.
    """

    # -----------------------------------------------------
    # 1. Validate user inputs
    # -----------------------------------------------------

    demand_baseline_mw = _number(
        demand_baseline_mw,
        "Demand baseline",
    )

    wind_baseline_mw = _number(
        wind_baseline_mw,
        "Wind baseline",
    )

    solar_baseline_mw = _number(
        solar_baseline_mw,
        "Solar baseline",
    )

    reserve_requirement_mw = _number(
        reserve_requirement_mw,
        "Reserve requirement",
    )

    demand_peak_multiplier = _number(
        demand_peak_multiplier,
        "Demand peak multiplier",
    )

    demand_uncertainty = _number(
        demand_uncertainty,
        "Demand uncertainty",
    )

    wind_uncertainty = _number(
        wind_uncertainty,
        "Wind uncertainty",
    )

    solar_uncertainty = _number(
        solar_uncertainty,
        "Solar uncertainty",
    )

    if any(
        value > 1
        for value in [
            demand_uncertainty,
            wind_uncertainty,
            solar_uncertainty,
        ]
    ):
        raise ValueError(
            "Uncertainty values must not exceed 1 (100%)."
        )

    # -----------------------------------------------------
    # 2. Validate regional capacity configuration
    # -----------------------------------------------------

    if not np.isclose(
        sum(REGIONAL_WIND_CAPACITY_WEIGHTS.values()),
        1.0,
        atol=1e-10,
    ):
        raise ValueError(
            "Regional wind-capacity weights must sum to 1."
        )

    # -----------------------------------------------------
    # 3. Load weather forecast
    # -----------------------------------------------------

    if not WEATHER_FILE.exists():
        raise FileNotFoundError(
            f"Weather forecast file not found: {WEATHER_FILE}"
        )

    weather = pd.read_csv(WEATHER_FILE)

    required = {
        "time",
        "region",
        "wind_speed_100m",
        "shortwave_radiation",
    }

    missing = required - set(weather.columns)

    if missing:
        raise ValueError(
            "Weather file is missing columns: "
            f"{sorted(missing)}"
        )

    weather["time"] = pd.to_datetime(
        weather["time"],
        errors="coerce",
    )

    if weather["time"].isna().any():
        raise ValueError(
            "Weather data contains invalid timestamps."
        )

    weather["region"] = (
        weather["region"]
        .astype(str)
        .str.strip()
    )

    # -----------------------------------------------------
    # 4. Validate regional coverage
    # -----------------------------------------------------

    actual_regions = set(weather["region"].unique())

    missing_regions = EXPECTED_REGIONS - actual_regions
    unexpected_regions = actual_regions - EXPECTED_REGIONS

    if missing_regions or unexpected_regions:
        raise ValueError(
            "Weather regions do not match the installed-capacity "
            "configuration. "
            f"Missing regions: {sorted(missing_regions)}. "
            f"Unexpected regions: {sorted(unexpected_regions)}."
        )

    if weather.duplicated(["time", "region"]).any():
        raise ValueError(
            "Duplicate weather records found for a region "
            "and timestamp."
        )

    # Every timestamp must contain all six regions.
    region_counts = weather.groupby("time")["region"].nunique()

    incomplete_timestamps = region_counts[
        region_counts != len(EXPECTED_REGIONS)
    ]

    if not incomplete_timestamps.empty:
        raise ValueError(
            "Some timestamps do not contain all six weather regions. "
            f"First affected timestamps: "
            f"{list(incomplete_timestamps.index[:5])}"
        )

    # -----------------------------------------------------
    # 5. Validate weather measurements
    # -----------------------------------------------------

    for column in [
        "wind_speed_100m",
        "shortwave_radiation",
    ]:
        weather[column] = pd.to_numeric(
            weather[column],
            errors="coerce",
        )

        if (
            weather[column].isna().any()
            or not np.isfinite(weather[column]).all()
        ):
            raise ValueError(
                f"Weather column '{column}' contains "
                "missing or invalid values."
            )

        weather[column] = weather[column].clip(lower=0)

    # -----------------------------------------------------
    # 6. Validate wind turbine power-curve parameters
    # -----------------------------------------------------

    cut_in = _number(
        wind_cut_in_speed,
        "Wind cut-in speed",
    )

    rated = _number(
        wind_rated_speed,
        "Wind rated speed",
    )

    cut_out = _number(
        wind_cut_out_speed,
        "Wind cut-out speed",
    )

    if not cut_in < rated < cut_out:
        raise ValueError(
            "Wind speeds must satisfy "
            "cut-in < rated < cut-out."
        )

    # -----------------------------------------------------
    # 7. Calculate regional wind power factors
    # -----------------------------------------------------

    speed = weather["wind_speed_100m"]

    weather["regional_wind_factor"] = np.where(
        speed < cut_in,
        0.0,
        np.where(
            speed < rated,
            (
                (speed ** 3 - cut_in ** 3)
                / (rated ** 3 - cut_in ** 3)
            ),
            np.where(
                speed < cut_out,
                1.0,
                0.0,
            ),
        ),
    )

    weather["regional_wind_factor"] = np.clip(
        weather["regional_wind_factor"],
        0,
        1,
    )

    # -----------------------------------------------------
    # 8. Apply installed-capacity weights
    # -----------------------------------------------------

    weather["capacity_weight"] = weather["region"].map(
        REGIONAL_WIND_CAPACITY_WEIGHTS
    )

    if weather["capacity_weight"].isna().any():
        raise ValueError(
            "Missing regional installed-capacity weights."
        )

    weather["weighted_wind_factor"] = (
        weather["regional_wind_factor"]
        * weather["capacity_weight"]
    )

    # -----------------------------------------------------
    # 9. Aggregate regional contributions by timestamp
    # -----------------------------------------------------

    hourly = (
        weather.groupby("time", as_index=False)
        .agg(
            wind_speed_100m=(
                "wind_speed_100m",
                "mean",
            ),
            weighted_wind_factor=(
                "weighted_wind_factor",
                "sum",
            ),
            shortwave_radiation=(
                "shortwave_radiation",
                "mean",
            ),
            regions_available=(
                "region",
                "nunique",
            ),
        )
        .sort_values("time")
        .reset_index(drop=True)
    )

    # -----------------------------------------------------
    # 10. Select 168 strictly future hours
    # -----------------------------------------------------

    now = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).tz_localize(None)

    first_future_hour = (
        now.floor("h") + pd.Timedelta(hours=1)
    )

    hourly = hourly[
        hourly["time"] >= first_future_hour
    ].head(168).copy()

    if len(hourly) != 168:
        raise ValueError(
            f"Expected 168 future weather hours, found {len(hourly)}. "
            "Refresh the weather forecast and try again."
        )
    time_differences = hourly["time"].diff().dropna()

    if not (time_differences == pd.Timedelta(hours=1)).all():
        raise ValueError(
         "Weather forecast must contain 168 consecutive hourly records."
    )

    if (
        hourly["regions_available"] != len(EXPECTED_REGIONS)
    ).any():
        raise ValueError(
            "At least one forecast hour does not contain "
            "all six regions."
        )

    # -----------------------------------------------------
    # 11. Calculate capacity-weighted wind forecast
    # -----------------------------------------------------

    hourly["wind_forecast_mw"] = (
        wind_baseline_mw
        * hourly["weighted_wind_factor"].clip(0, 1)
    )

    # -----------------------------------------------------
    # 12. Calculate illustrative solar forecast
    # -----------------------------------------------------

    reference_radiation = max(
        _number(
            solar_reference_radiation,
            "Solar reference radiation",
        ),
        1.0,
    )

    solar_factor = (
        hourly["shortwave_radiation"]
        / reference_radiation
    ).clip(0, 1)

    hourly["solar_forecast_mw"] = (
        solar_baseline_mw * solar_factor
    )

    # -----------------------------------------------------
    # 13. Calculate illustrative demand profile
    # -----------------------------------------------------

    evening_peak = hourly["time"].dt.hour.between(17, 21)

    hourly["demand_forecast_mw"] = demand_baseline_mw

    hourly.loc[
        evening_peak,
        "demand_forecast_mw",
    ] *= demand_peak_multiplier

    # -----------------------------------------------------
    # 14. Calculate assumed uncertainty bands
    # -----------------------------------------------------

    hourly["demand_lower_90_mw"] = (
        hourly["demand_forecast_mw"]
        * (1 - demand_uncertainty)
    )

    hourly["demand_upper_90_mw"] = (
        hourly["demand_forecast_mw"]
        * (1 + demand_uncertainty)
    )

    hourly["wind_lower_90_mw"] = (
        hourly["wind_forecast_mw"]
        * (1 - wind_uncertainty)
    )

    hourly["wind_upper_90_mw"] = (
        hourly["wind_forecast_mw"]
        * (1 + wind_uncertainty)
    )

    hourly["solar_lower_90_mw"] = (
        hourly["solar_forecast_mw"]
        * (1 - solar_uncertainty)
    )

    hourly["solar_upper_90_mw"] = (
        hourly["solar_forecast_mw"]
        * (1 + solar_uncertainty)
    )

    # -----------------------------------------------------
    # 15. Calculate renewable generation metrics
    # -----------------------------------------------------

    hourly["total_renewable_forecast_mw"] = (
        hourly["wind_forecast_mw"]
        + hourly["solar_forecast_mw"]
    )

    hourly["renewable_share_percent"] = np.where(
        hourly["demand_forecast_mw"] > 0,
        (
            100
            * hourly["total_renewable_forecast_mw"]
            / hourly["demand_forecast_mw"]
        ),
        0,
    )

    # -----------------------------------------------------
    # 16. Save research forecast separately
    # -----------------------------------------------------

    hourly.to_csv(
        FORECAST_OUTPUT,
        index=False,
    )

    # -----------------------------------------------------
    # 17. Validate conventional capacities
    # -----------------------------------------------------

    if not isinstance(conventional_capacities, dict):
        raise ValueError(
            "Conventional capacities must be a dictionary."
        )

    capacities = {
        source: _number(
            conventional_capacities.get(source, 0),
            f"{source} capacity",
        )
        for source in [
            "thermal",
            "hydro",
            "gas",
            "nuclear",
        ]
    }

    # -----------------------------------------------------
    # 18. Run expected and conservative dispatch
    # -----------------------------------------------------

    dispatch_rows = []

    for _, row in hourly.iterrows():

        scenarios = {
            "expected": {
                "demand": row["demand_forecast_mw"],
                "wind": row["wind_forecast_mw"],
                "solar": row["solar_forecast_mw"],
            },
            "conservative": {
                "demand": row["demand_upper_90_mw"],
                "wind": row["wind_lower_90_mw"],
                "solar": row["solar_lower_90_mw"],
            },
        }

        for scenario_name, values in scenarios.items():

            available = {
                **capacities,
                "wind": float(values["wind"]),
                "solar": float(values["solar"]),
            }

            result = optimize_dispatch(
                demand_mw=float(values["demand"]),
                available_capacity_mw=available,
                reserve_requirement_mw=reserve_requirement_mw,
            )

            dispatch_rows.append({
                "Time": row["time"],
                "scenario": scenario_name,
                "demand_mw": result["demand_mw"],
                "thermal_mw": result["dispatch_mw"]["thermal"],
                "hydro_mw": result["dispatch_mw"]["hydro"],
                "gas_mw": result["dispatch_mw"]["gas"],
                "nuclear_mw": result["dispatch_mw"]["nuclear"],
                "wind_mw": result["dispatch_mw"]["wind"],
                "solar_mw": result["dispatch_mw"]["solar"],
                "total_generation_mw": (
                    result["total_generation_mw"]
                ),
                "unmet_demand_mw": (
                    result["unmet_demand_mw"]
                ),
                "reserve_shortfall_mw": (
                    result["reserve_shortfall_mw"]
                ),
                "renewable_generation_mw": (
                    result["renewable_generation_mw"]
                ),
                "renewable_share_percent": (
                    result["renewable_share_percent"]
                ),
                "generation_cost_inr_per_hour": (
                    result["generation_cost_inr_per_hour"]
                ),
                "demand_met": result["demand_met"],
            })

    # -----------------------------------------------------
    # 19. Save dispatch results
    # -----------------------------------------------------

    dispatch = pd.DataFrame(dispatch_rows)

    dispatch.to_csv(
        DISPATCH_OUTPUT,
        index=False,
    )

    # -----------------------------------------------------
    # 20. Return research results and assumptions
    # -----------------------------------------------------

    return {
        "forecast": hourly,
        "dispatch": dispatch,
        "forecast_file": str(FORECAST_OUTPUT),
        "dispatch_file": str(DISPATCH_OUTPUT),
        "hours": len(hourly),
        "regions_per_hour_min": int(
            hourly["regions_available"].min()
        ),
        "regions_per_hour_max": int(
            hourly["regions_available"].max()
        ),
        "regional_wind_capacity_mw": (
            TOTAL_REGIONAL_WIND_CAPACITY_MW
        ),
        "regional_wind_capacity_weights": (
            REGIONAL_WIND_CAPACITY_WEIGHTS.copy()
        ),
        "wind_capacity_weight_sum": sum(
            REGIONAL_WIND_CAPACITY_WEIGHTS.values()
        ),
        "assumptions": [
            "Research scenario only; not an operational forecast.",
            "Regional installed wind capacity uses six-state MNRE figures.",
            "Regional capacity weights are used to aggregate regional wind power factors.",
            "The wind baseline is a user assumption, not measured available capacity.",
            "Wind speed is measured at 100 metres and may differ from turbine hub height.",
            "Wind-speed response uses a simplified turbine power curve.",
            "Solar generation is a simplified radiation-based proxy.",
            "Demand baseline and evening peak multiplier are user assumptions.",
            "Uncertainty bands are assumed scenario ranges, not calibrated 90% intervals.",
            "Regional weather observations are not plant-level measurements.",
            "Dispatch is a simplified single-period economic optimization.",
            "No network, ramping, unit commitment, or inertia constraints are enforced.",
        ],
    }
