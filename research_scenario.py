
from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd

from src.dispatch_optimizer import optimize_dispatch


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent

WEATHER_FILE = (
    ROOT / "data" / "processed"
    / "weather_forecast_regions.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

FORECAST_OUTPUT = (
    OUTPUT_DIR / "research_scenario_forecast.csv"
)

EXPECTED_OUTPUT = (
    OUTPUT_DIR / "research_expected_dispatch_schedule.csv"
)

CONSERVATIVE_OUTPUT = (
    OUTPUT_DIR / "research_conservative_dispatch_schedule.csv"
)

COMBINED_OUTPUT = (
    OUTPUT_DIR / "research_dispatch_schedule.csv"
)

REPORT_OUTPUT = (
    REPORT_DIR / "research_scenario_report.json"
)


# =========================================================
# VALIDATION
# =========================================================

def validate_number(value, name):

    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric.")

    if not np.isfinite(value) or value < 0:
        raise ValueError(
            f"{name} must be finite and non-negative."
        )

    return value


def validate_inputs(
    demand_mw,
    capacities,
    reserve_requirement_mw,
    uncertainty_percent,
):

    demand = validate_number(
        demand_mw, "Demand"
    )

    reserve = validate_number(
        reserve_requirement_mw,
        "Reserve requirement",
    )

    uncertainty = validate_number(
        uncertainty_percent,
        "Uncertainty percentage",
    )

    if uncertainty >= 100:
        raise ValueError(
            "Uncertainty percentage must be below 100."
        )

    required_sources = {
        "thermal", "hydro", "gas",
        "nuclear", "wind", "solar",
    }

    if set(capacities) != required_sources:
        raise ValueError(
            "Capacity inputs must contain exactly: "
            + ", ".join(sorted(required_sources))
        )

    validated = {
        source: validate_number(
            capacities[source],
            f"{source} capacity",
        )
        for source in required_sources
    }

    return demand, validated, reserve, uncertainty


# =========================================================
# 1. LOAD AND VALIDATE FUTURE WEATHER
# =========================================================

def load_weather():

    if not WEATHER_FILE.exists():
        raise FileNotFoundError(
            f"Weather forecast file not found: {WEATHER_FILE}"
        )

    df = pd.read_csv(WEATHER_FILE)

    required = {
        "time",
        "region",
        "shortwave_radiation",
        "wind_speed_100m",
        "source",
        "timezone",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing weather columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("Weather dataset is empty.")

    # Verify the data source.
    sources = df["source"].dropna().astype(str).unique()

    if len(sources) != 1:
        raise ValueError(
            "Expected one consistent weather source."
        )

    if sources[0] != "Open-Meteo Forecast API":
        raise ValueError(
            f"Unexpected weather source: {sources[0]}"
        )

    # Verify API processing status.
    if "standard_status" in df.columns:

        statuses = (
            df["standard_status"]
            .dropna()
            .astype(str)
            .str.upper()
            .unique()
        )

        if len(statuses) != 1 or statuses[0] != "SUCCESS":
            raise ValueError(
                f"Weather API status is not SUCCESS: {statuses}"
            )

    # Validate timezone.
    timezones = (
        df["timezone"].dropna().astype(str).unique()
    )

    if len(timezones) != 1:
        raise ValueError(
            "Expected exactly one weather timezone."
        )

    source_timezone = timezones[0]

    # Parse local timestamps.
    timestamps = pd.to_datetime(
        df["time"],
        errors="coerce",
    )

    if timestamps.isna().any():
        raise ValueError(
            "Weather dataset contains invalid timestamps."
        )

    if timestamps.dt.tz is None:
        timestamps = timestamps.dt.tz_localize(
            source_timezone,
            ambiguous="NaT",
            nonexistent="NaT",
        )
    else:
        timestamps = timestamps.dt.tz_convert(
            source_timezone
        )

    if timestamps.isna().any():
        raise ValueError(
            "Weather dataset contains invalid localized timestamps."
        )

    df["time"] = timestamps

    # Check duplicate time-region combinations.
    if df.duplicated(["time", "region"]).any():
        raise ValueError(
            "Duplicate timestamp-region records found."
        )

    # Numeric validation.
    for column in (
        "shortwave_radiation",
        "wind_speed_100m",
    ):

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        if df[column].isna().any():
            raise ValueError(
                f"Missing or invalid values in {column}."
            )

        if not np.isfinite(df[column]).all():
            raise ValueError(
                f"Non-finite values in {column}."
            )

        if (df[column] < 0).any():
            raise ValueError(
                f"Negative measurements in {column}."
            )

    regions = sorted(
        df["region"].dropna().astype(str).unique()
    )

    if len(regions) < 2:
        raise ValueError(
            "At least two weather regions are required."
        )

    # Equal-weight regional aggregation.
    # This is a regional proxy, NOT capacity-weighted weather.
    hourly = (
        df.groupby("time", as_index=False)
        .agg(
            mean_solar_radiation=(
                "shortwave_radiation", "mean"
            ),
            mean_wind_speed_100m=(
                "wind_speed_100m", "mean"
            ),
            regions_used=("region", "nunique"),
        )
        .sort_values("time")
        .reset_index(drop=True)
    )

    if (hourly["regions_used"] != len(regions)).any():
        raise ValueError(
            "Not all regions have measurements at every timestamp."
        )

    if len(hourly) < 2:
        raise ValueError(
            "Insufficient hourly forecast timestamps."
        )

    differences = hourly["time"].diff().dropna()

    if not (differences == pd.Timedelta(hours=1)).all():
        raise ValueError(
            "Weather timestamps are not continuous hourly intervals."
        )

    return hourly, regions, source_timezone


# =========================================================
# 2. CALCULATE ILLUSTRATIVE WEATHER AVAILABILITY
# =========================================================

def calculate_weather_factors(
    hourly,
    base_solar_capacity_mw,
    base_wind_capacity_mw,
    solar_reference_wm2=1000.0,
    wind_reference_ms=12.0,
):

    solar_reference = validate_number(
        solar_reference_wm2,
        "Solar reference radiation",
    )

    wind_reference = validate_number(
        wind_reference_ms,
        "Wind reference speed",
    )

    if solar_reference <= 0 or wind_reference <= 0:
        raise ValueError(
            "Weather reference values must be greater than zero."
        )

    result = hourly.copy()

    # Illustrative solar sensitivity proxy.
    result["solar_weather_factor"] = np.clip(
        result["mean_solar_radiation"]
        / solar_reference,
        0.0,
        1.2,
    )

    # Illustrative cubic wind sensitivity proxy.
    result["wind_weather_factor"] = np.clip(
        (
            result["mean_wind_speed_100m"]
            / wind_reference
        ) ** 3,
        0.0,
        1.2,
    )

    result["expected_solar_available_mw"] = (
        base_solar_capacity_mw
        * result["solar_weather_factor"]
    )

    result["expected_wind_available_mw"] = (
        base_wind_capacity_mw
        * result["wind_weather_factor"]
    )

    return result


# =========================================================
# 3. RUN ONE DISPATCH SCENARIO
# =========================================================

def run_one_dispatch(
    demand_mw,
    capacities,
    reserve_requirement_mw,
    timestamp,
    scenario,
):

    result = optimize_dispatch(
        demand_mw=demand_mw,
        available_capacity_mw=capacities,
        reserve_requirement_mw=reserve_requirement_mw,
    )

    dispatch = result["dispatch_mw"]

    record = {
        "timestamp": timestamp,
        "scenario": scenario,
        "demand_mw": result["demand_mw"],
        "total_generation_mw": result["total_generation_mw"],
        "unmet_demand_mw": result["unmet_demand_mw"],
        "demand_met": result["demand_met"],
        "total_effective_capacity_mw": (
            result["total_effective_capacity_mw"]
        ),
        "reserve_requirement_mw": (
            result["reserve_requirement_mw"]
        ),
        "reserve_available_mw": (
            result["reserve_available_mw"]
        ),
        "reserve_shortfall_mw": (
            result["reserve_shortfall_mw"]
        ),
        "generation_cost_inr_per_hour": (
            result["generation_cost_inr_per_hour"]
        ),
        "renewable_generation_mw": (
            result["renewable_generation_mw"]
        ),
        "renewable_share_percent": (
            result["renewable_share_percent"]
        ),
    }

    for source, value in dispatch.items():
        record[f"dispatch_{source}_mw"] = value

    for source, value in capacities.items():
        record[f"available_{source}_mw"] = value

    record["warnings"] = " | ".join(
        result.get("warnings", [])
    )

    return record


# =========================================================
# 4. RUN COMPLETE RESEARCH SCENARIO
# =========================================================

def run_research_scenario(
    demand_mw,
    capacities,
    reserve_requirement_mw=10000,
    uncertainty_percent=10,
    solar_reference_wm2=1000,
    wind_reference_ms=12,
):

    (
        demand,
        capacities,
        reserve,
        uncertainty,
    ) = validate_inputs(
        demand_mw,
        capacities,
        reserve_requirement_mw,
        uncertainty_percent,
    )

    hourly, regions, source_timezone = load_weather()

    weather = calculate_weather_factors(
        hourly,
        base_solar_capacity_mw=capacities["solar"],
        base_wind_capacity_mw=capacities["wind"],
        solar_reference_wm2=solar_reference_wm2,
        wind_reference_ms=wind_reference_ms,
    )

    expected_records = []
    conservative_records = []

    # User-defined conservative sensitivity.
    # This is NOT a calibrated prediction interval.
    conservative_factor = 1.0 - uncertainty / 100.0

    for _, row in weather.iterrows():

        timestamp = row["time"].isoformat()

        expected_capacities = dict(capacities)

        expected_capacities["solar"] = float(
            row["expected_solar_available_mw"]
        )

        expected_capacities["wind"] = float(
            row["expected_wind_available_mw"]
        )

        conservative_capacities = dict(
            expected_capacities
        )

        conservative_capacities["solar"] *= (
            conservative_factor
        )

        conservative_capacities["wind"] *= (
            conservative_factor
        )

        expected_records.append(
            run_one_dispatch(
                demand,
                expected_capacities,
                reserve,
                timestamp,
                "EXPECTED",
            )
        )

        conservative_records.append(
            run_one_dispatch(
                demand,
                conservative_capacities,
                reserve,
                timestamp,
                "CONSERVATIVE",
            )
        )

    expected_df = pd.DataFrame(expected_records)

    conservative_df = pd.DataFrame(
        conservative_records
    )

    combined_df = pd.concat(
        [expected_df, conservative_df],
        ignore_index=True,
    )

    # Forecast table: weather and available renewable capacities.
    weather["demand_assumption_mw"] = demand

    weather["conservative_solar_available_mw"] = (
        weather["expected_solar_available_mw"]
        * conservative_factor
    )

    weather["conservative_wind_available_mw"] = (
        weather["expected_wind_available_mw"]
        * conservative_factor
    )

    weather["uncertainty_sensitivity_percent"] = uncertainty

    weather["timestamp"] = weather["time"].map(
        lambda value: value.isoformat()
    )

    # =====================================================
    # 5. SAVE SEPARATE RESEARCH OUTPUTS
    # =====================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    weather.to_csv(
        FORECAST_OUTPUT,
        index=False,
    )

    expected_df.to_csv(
        EXPECTED_OUTPUT,
        index=False,
    )

    conservative_df.to_csv(
        CONSERVATIVE_OUTPUT,
        index=False,
    )

    combined_df.to_csv(
        COMBINED_OUTPUT,
        index=False,
    )

    # =====================================================
    # 6. RESEARCH SUMMARY
    # =====================================================

    def summarize(frame):

        return {
            "hours": int(len(frame)),
            "demand_met_hours": int(
                frame["demand_met"].sum()
            ),
            "demand_unmet_hours": int(
                (~frame["demand_met"]).sum()
            ),
            "total_unmet_energy_mwh": float(
                frame["unmet_demand_mw"].sum()
            ),
            "average_generation_mw": float(
                frame["total_generation_mw"].mean()
            ),
            "average_renewable_share_percent": float(
                frame["renewable_share_percent"].mean()
            ),
            "average_generation_cost_inr_per_hour": float(
                frame[
                    "generation_cost_inr_per_hour"
                ].mean()
            ),
            "reserve_shortfall_hours": int(
                (frame["reserve_shortfall_mw"] > 0.01).sum()
            ),
        }

    report = {
        "status": "RESEARCH_SCENARIO_COMPLETED",
        "run_time_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "data_source": "Open-Meteo Forecast API",
        "weather_file": str(WEATHER_FILE),

        "source_timezone": source_timezone,
        "regions": regions,
        "number_of_regions": len(regions),
        "forecast_hours": int(len(weather)),

        "forecast_start": weather["timestamp"].iloc[0],
        "forecast_end": weather["timestamp"].iloc[-1],

        "input_assumptions": {
            "demand_mw": demand,
            "installed_capacities_mw": capacities,
            "reserve_requirement_mw": reserve,
            "user_defined_conservative_sensitivity_percent": uncertainty,
            "solar_reference_radiation_wm2": solar_reference_wm2,
            "wind_reference_speed_ms": wind_reference_ms,
        },

        "methodology": {
            "regional_aggregation": (
                "Equal-weight arithmetic mean across available regions. "
                "Not capacity-weighted plant weather."
            ),
            "solar_proxy": (
                "Installed solar capacity multiplied by "
                "clipped mean shortwave radiation / reference radiation."
            ),
            "wind_proxy": (
                "Installed wind capacity multiplied by "
                "clipped (mean 100m wind speed / reference speed)^3."
            ),
            "conservative_scenario": (
                "Expected renewable availability reduced by "
                "the user-defined sensitivity percentage."
            ),
            "dispatch_optimizer": (
                "Existing two-stage demand-priority economic dispatch."
            ),
        },

        "limitations": [
            "Illustrative weather-to-generation sensitivity proxies only.",
            "Not calibrated plant-level generation forecasts.",
            "No capacity-weighted regional weather aggregation.",
            "Conservative sensitivity is not a calibrated prediction interval.",
            "No transmission network, ramping, unit commitment, "
            "or inertia constraints.",
            "Not approved for real-world grid operation.",
            "Historical operational data freshness gate is not bypassed.",
        ],

        "expected_scenario": summarize(expected_df),

        "conservative_scenario": summarize(
            conservative_df
        ),

        "outputs": {
            "research_scenario_forecast": str(
                FORECAST_OUTPUT
            ),
            "expected_dispatch": str(
                EXPECTED_OUTPUT
            ),
            "conservative_dispatch": str(
                CONSERVATIVE_OUTPUT
            ),
            "combined_dispatch": str(
                COMBINED_OUTPUT
            ),
            "report": str(REPORT_OUTPUT),
        },

        "operational_files_modified": False,
    }

    with open(
        REPORT_OUTPUT,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            default=str,
        )

    print("\n" + "=" * 65)
    print("RESEARCH SCENARIO COMPLETED")
    print("=" * 65)

    print("Forecast hours:", len(weather))
    print("Regions:", len(regions))

    print("\nEXPECTED SCENARIO")
    print(json.dumps(
        report["expected_scenario"],
        indent=4,
    ))

    print("\nCONSERVATIVE SCENARIO")
    print(json.dumps(
        report["conservative_scenario"],
        indent=4,
    ))

    print("\nRESEARCH OUTPUTS")
    for name, path in report["outputs"].items():
        print(f"{name}: {path}")

    print("\nOperational files modified: NO")

    return report


# =========================================================
# 7. INTERACTIVE EXECUTION
# =========================================================

def ask_number(label, default=None):

    if default is None:
        raw = input(f"{label}: ").strip()
    else:
        raw = input(
            f"{label} [{default}]: "
        ).strip()

        if not raw:
            raw = str(default)

    return validate_number(raw, label)


def main():

    print("\nTRUST-AWARE ENERGY DISPATCH")
    print("RESEARCH SCENARIO DEMONSTRATION")
    print("=" * 50)

    print("\nEnter research scenario assumptions.")

    demand = ask_number(
        "Demand (MW)"
    )

    capacities = {}

    for source in (
        "thermal",
        "hydro",
        "gas",
        "nuclear",
        "wind",
        "solar",
    ):

        capacities[source] = ask_number(
            f"{source.capitalize()} installed capacity (MW)"
        )

    reserve = ask_number(
        "Reserve requirement (MW)",
        10000,
    )

    uncertainty = ask_number(
        "Conservative sensitivity (%)",
        10,
    )

    report = run_research_scenario(
        demand_mw=demand,
        capacities=capacities,
        reserve_requirement_mw=reserve,
        uncertainty_percent=uncertainty,
    )

    print("\nFinal status:", report["status"])


if __name__ == "__main__":
    main()
