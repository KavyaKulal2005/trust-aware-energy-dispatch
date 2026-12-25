
from pathlib import Path
import sys
import json

import pandas as pd
import numpy as np

# =========================================================
# PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

FORECAST_FILE = DATA_DIR / "future_energy_forecast.csv"

EXPECTED_FILE = DATA_DIR / "expected_dispatch_schedule.csv"
CONSERVATIVE_FILE = DATA_DIR / "conservative_dispatch_schedule.csv"
COMBINED_FILE = DATA_DIR / "future_dispatch_schedule.csv"

REPORT_FILE = REPORT_DIR / "future_dispatch_report.json"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Make src/ importable
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dispatch_optimizer import optimize_dispatch


# =========================================================
# USER CONFIGURATION
# =========================================================

def get_capacity_inputs():
    print("\n" + "=" * 65)
    print("DISPATCH CAPACITY CONFIGURATION")
    print("=" * 65)

    print(
        "\nEnter available generation capacities in MW.\n"
        "Use capacities for the same system boundary as your demand.\n"
        "The defaults are illustrative, not verified all-India capacities."
    )

    def ask(label, default):
        value = input(f"{label} [{default}]: ").strip()
        return float(value) if value else float(default)

    capacities = {
        "thermal": ask("Thermal available capacity", 25000),
        "hydro": ask("Hydro available capacity", 8000),
        "gas": ask("Gas available capacity", 5000),
        "nuclear": ask("Nuclear available capacity", 3000),
    }

    wind_capacity = ask("Wind installed available capacity", 10000)
    solar_capacity = ask("Solar installed available capacity", 15000)
    reserve = ask("Reserve requirement", 5000)

    if any(v < 0 for v in capacities.values()):
        raise ValueError("Generation capacities cannot be negative.")

    if wind_capacity < 0 or solar_capacity < 0 or reserve < 0:
        raise ValueError("Wind, solar and reserve values cannot be negative.")

    return capacities, wind_capacity, solar_capacity, reserve


# =========================================================
# FORECAST VALIDATION
# =========================================================

def load_forecasts():
    if not FORECAST_FILE.exists():
        raise FileNotFoundError(
            f"Forecast file not found: {FORECAST_FILE}\n"
            "Run future_forecast_agent.py first."
        )

    df = pd.read_csv(FORECAST_FILE)

    required = [
        "Time",
        "demand_forecast_mw",
        "wind_forecast_mw",
        "solar_forecast_mw",
        "demand_upper_90_mw",
        "wind_lower_90_mw",
        "solar_lower_90_mw",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            "Missing required forecast columns: " + ", ".join(missing)
        )

    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")

    numeric_columns = [c for c in required if c != "Time"]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required).sort_values("Time").reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid forecast records found.")

    if (df[numeric_columns] < 0).any().any():
        raise ValueError("Forecast values contain negative generation or demand.")

    return df


# =========================================================
# SINGLE-HOUR DISPATCH
# =========================================================

def run_one_dispatch(
    timestamp,
    scenario,
    demand,
    wind_available,
    solar_available,
    conventional_capacity,
    reserve,
):
    available_capacity = {
        **conventional_capacity,
        "wind": max(0.0, float(wind_available)),
        "solar": max(0.0, float(solar_available)),
    }

    # Renewable availability is already adjusted using the
    # selected forecast scenario. Do not apply historical trust
    # scores a second time.
    result = optimize_dispatch(
        demand_mw=float(demand),
        available_capacity_mw=available_capacity,
        trust_scores={
            "wind": 100.0,
            "solar": 100.0,
        },
        reserve_requirement_mw=float(reserve),
    )

    dispatch = result.get("dispatch_mw", {})

    row = {
        "Time": timestamp,
        "scenario": scenario,
        "demand_mw": float(demand),
        "wind_available_mw": float(wind_available),
        "solar_available_mw": float(solar_available),
        "thermal_dispatch_mw": float(dispatch.get("thermal", 0)),
        "hydro_dispatch_mw": float(dispatch.get("hydro", 0)),
        "gas_dispatch_mw": float(dispatch.get("gas", 0)),
        "nuclear_dispatch_mw": float(dispatch.get("nuclear", 0)),
        "wind_dispatch_mw": float(dispatch.get("wind", 0)),
        "solar_dispatch_mw": float(dispatch.get("solar", 0)),
        "total_generation_mw": float(result.get("total_generation_mw", 0)),
        "unmet_demand_mw": float(result.get("unmet_demand_mw", 0)),
        "reserve_requirement_mw": float(
            result.get("reserve_requirement_mw", reserve)
        ),
        "reserve_available_mw": float(result.get("reserve_available_mw", 0)),
        "reserve_shortfall_mw": float(result.get("reserve_shortfall_mw", 0)),
        "renewable_generation_mw": float(
            result.get("renewable_generation_mw", 0)
        ),
        "renewable_share_percent": float(
            result.get("renewable_share_percent", 0)
        ),
        "generation_cost_inr_per_hour": float(
            result.get("generation_cost_inr_per_hour", 0)
        ),
        "optimization_status": result.get("status", "unknown"),
        "warnings": " | ".join(result.get("warnings", [])),
    }

    return row


# =========================================================
# RUN BOTH SCENARIOS
# =========================================================

def run_scenarios(df, capacities, wind_capacity, solar_capacity, reserve):
    expected_rows = []
    conservative_rows = []

    total = len(df)

    print("\nRunning expected and conservative dispatch scenarios...")

    for i, record in df.iterrows():

        # Expected scenario: central forecasts
        expected_wind = min(
            float(record["wind_forecast_mw"]),
            wind_capacity,
        )
        expected_solar = min(
            float(record["solar_forecast_mw"]),
            solar_capacity,
        )

        expected_rows.append(
            run_one_dispatch(
                timestamp=record["Time"],
                scenario="EXPECTED",
                demand=record["demand_forecast_mw"],
                wind_available=expected_wind,
                solar_available=expected_solar,
                conventional_capacity=capacities,
                reserve=reserve,
            )
        )

        # Conservative scenario: upper demand, lower renewables
        conservative_wind = min(
            float(record["wind_lower_90_mw"]),
            wind_capacity,
        )
        conservative_solar = min(
            float(record["solar_lower_90_mw"]),
            solar_capacity,
        )

        conservative_rows.append(
            run_one_dispatch(
                timestamp=record["Time"],
                scenario="CONSERVATIVE",
                demand=record["demand_upper_90_mw"],
                wind_available=conservative_wind,
                solar_available=conservative_solar,
                conventional_capacity=capacities,
                reserve=reserve,
            )
        )

        if (i + 1) % 24 == 0 or i + 1 == total:
            print(f"Processed {i + 1}/{total} forecast hours")

    expected = pd.DataFrame(expected_rows)
    conservative = pd.DataFrame(conservative_rows)

    return expected, conservative


# =========================================================
# SUMMARY
# =========================================================

def summarize_schedule(schedule):
    return {
        "forecast_hours": int(len(schedule)),
        "average_demand_mw": round(float(schedule["demand_mw"].mean()), 2),
        "average_renewable_share_percent": round(
            float(schedule["renewable_share_percent"].mean()), 2
        ),
        "total_generation_cost_inr": round(
            float(schedule["generation_cost_inr_per_hour"].sum()), 2
        ),
        "total_unmet_demand_mwh": round(
            float(schedule["unmet_demand_mw"].sum()), 2
        ),
        "total_reserve_shortfall_mw_hours": round(
            float(schedule["reserve_shortfall_mw"].sum()), 2
        ),
        "hours_with_unmet_demand": int(
            (schedule["unmet_demand_mw"] > 0.01).sum()
        ),
        "hours_with_reserve_shortfall": int(
            (schedule["reserve_shortfall_mw"] > 0.01).sum()
        ),
        "optimization_status_counts": {
            str(k): int(v)
            for k, v in schedule["optimization_status"].value_counts().items()
        },
    }


# =========================================================
# MAIN
# =========================================================

def main():
    print("\n" + "=" * 65)
    print("TRUST-AWARE MULTI-SCENARIO HOURLY DISPATCH")
    print("=" * 65)

    df = load_forecasts()

    print(f"\nForecast records loaded: {len(df)}")
    print(f"Start: {df['Time'].min()}")
    print(f"End:   {df['Time'].max()}")

    capacities, wind_capacity, solar_capacity, reserve = (
        get_capacity_inputs()
    )

    expected, conservative = run_scenarios(
        df,
        capacities,
        wind_capacity,
        solar_capacity,
        reserve,
    )

    combined = pd.concat(
        [expected, conservative],
        ignore_index=True,
    )

    # Save all schedules
    expected.to_csv(EXPECTED_FILE, index=False)
    conservative.to_csv(CONSERVATIVE_FILE, index=False)
    combined.to_csv(COMBINED_FILE, index=False)

    expected_summary = summarize_schedule(expected)
    conservative_summary = summarize_schedule(conservative)

    report = {
        "project": "Trust-Aware Energy Dispatch",
        "forecast_records": int(len(df)),
        "forecast_start": str(df["Time"].min()),
        "forecast_end": str(df["Time"].max()),
        "forecast_type": "EXPERIMENTAL_SCENARIO_STALE_SCADA",
        "capacity_assumptions_mw": {
            **capacities,
            "wind": wind_capacity,
            "solar": solar_capacity,
        },
        "reserve_requirement_mw": reserve,
        "expected_scenario": expected_summary,
        "conservative_scenario": conservative_summary,
        "interpretation": [
            "Expected scenario uses central demand, wind and solar forecasts.",
            "Conservative scenario uses upper demand and lower renewable forecasts.",
            "Prediction intervals are estimates, not guaranteed coverage.",
            "Capacity assumptions must be verified for the same system boundary as demand.",
            "The forecasts are experimental because the historical SCADA data is stale.",
            "The optimizer is a simplified hourly model without network constraints, ramping or unit commitment.",
        ],
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\n" + "=" * 65)
    print("DISPATCH SCENARIOS COMPLETED")
    print("=" * 65)

    print("\nEXPECTED SCENARIO")
    print(json.dumps(expected_summary, indent=2))

    print("\nCONSERVATIVE SCENARIO")
    print(json.dumps(conservative_summary, indent=2))

    print("\nSaved files:")
    print(EXPECTED_FILE)
    print(CONSERVATIVE_FILE)
    print(COMBINED_FILE)
    print(REPORT_FILE)


if __name__ == "__main__":
    main()
