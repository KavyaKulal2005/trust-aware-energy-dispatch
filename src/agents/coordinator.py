
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd

# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

sys.path.insert(0, str(ROOT))

from src.dispatch_optimizer import optimize_dispatch


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

HOURLY_DATA = DATA_DIR / "energy_dataset_hourly.csv"

MODELS = {
    "demand": MODEL_DIR / "demand_model.joblib",
    "wind": MODEL_DIR / "wind_model.joblib",
    "solar": MODEL_DIR / "solar_model.joblib",
}

MAX_HISTORY_AGE_HOURS = 2

# Illustrative installed capacities.
# Replace with documented plant/system capacity data.
CAPACITIES_MW = {
    "thermal": 100000,
    "hydro": 50000,
    "gas": 25000,
    "nuclear": 10000,
    "wind": 50000,
    "solar": 80000,
}

RESERVE_REQUIREMENT_MW = 5000


# ---------------------------------------------------------
# DATA VALIDATION AGENT
# ---------------------------------------------------------

def check_data_freshness():
    if not HOURLY_DATA.exists():
        raise FileNotFoundError(HOURLY_DATA)

    df = pd.read_csv(
        HOURLY_DATA,
        usecols=["Time"],
    )

    df["Time"] = pd.to_datetime(
        df["Time"],
        errors="coerce",
    )

    latest = df["Time"].max()

    now = pd.Timestamp.now()

    age_hours = (
        now - latest
    ).total_seconds() / 3600

    return {
        "latest_scada_time": str(latest),
        "current_time": str(now),
        "age_hours": round(age_hours, 2),
        "is_fresh": bool(
            age_hours >= 0
            and age_hours <= MAX_HISTORY_AGE_HOURS
        ),
    }


# ---------------------------------------------------------
# MODEL VALIDATION AGENT
# ---------------------------------------------------------

def validate_models():
    results = {}

    for name, path in MODELS.items():
        if not path.exists():
            results[name] = {
                "available": False,
                "reason": "Model file not found",
            }
            continue

        bundle = joblib.load(path)

        results[name] = {
            "available": True,
            "target_column": bundle.get("target_column"),
            "feature_count": len(
                bundle.get("feature_columns", [])
            ),
            "calibration_uncertainty": bundle.get(
                "calibration_uncertainty"
            ),
        }

    return results


# ---------------------------------------------------------
# TRUST AGENT
# ---------------------------------------------------------

def calculate_runtime_trust(
    wind_uncertainty_mw,
    solar_uncertainty_mw,
    wind_forecast_mw,
    solar_forecast_mw,
):
    """
    Conservative illustrative trust indicator.

    This is NOT a calibrated probability.
    """

    def score(error, prediction):
        denominator = max(abs(prediction), 1.0)

        relative_error = error / denominator

        return float(
            np.clip(
                100 * np.exp(-relative_error),
                0,
                100,
            )
        )

    return {
        "wind": score(
            wind_uncertainty_mw,
            wind_forecast_mw,
        ),
        "solar": score(
            solar_uncertainty_mw,
            solar_forecast_mw,
        ),
    }


# ---------------------------------------------------------
# DISPATCH AGENT
# ---------------------------------------------------------

def run_manual_dispatch(
    demand_mw,
    wind_mw,
    solar_mw,
    wind_trust,
    solar_trust,
):
    capacities = CAPACITIES_MW.copy()

    capacities["wind"] = min(
        capacities["wind"],
        max(0, wind_mw),
    )

    capacities["solar"] = min(
        capacities["solar"],
        max(0, solar_mw),
    )

    trust = {
        "wind": wind_trust,
        "solar": solar_trust,
    }

    return optimize_dispatch(
        demand_mw=demand_mw,
        available_capacity_mw=capacities,
        trust_scores=trust,
        reserve_requirement_mw=RESERVE_REQUIREMENT_MW,
    )


# ---------------------------------------------------------
# COORDINATOR
# ---------------------------------------------------------

def run_coordinator():
    print("=" * 65)
    print("TRUST-AWARE ENERGY DISPATCH")
    print("MULTI-AGENT COORDINATOR")
    print("=" * 65)

    print("\n1. Checking SCADA freshness...")

    freshness = check_data_freshness()

    print(json.dumps(freshness, indent=4))

    print("\n2. Validating forecasting models...")

    model_status = validate_models()

    print(json.dumps(model_status, indent=4))

    if not all(
        item["available"]
        for item in model_status.values()
    ):
        raise RuntimeError(
            "One or more required forecasting models are missing."
        )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "project": "Trust-Aware Energy Dispatch",
        "freshness": freshness,
        "models": model_status,
        "automatic_forecasting_enabled": False,
        "dispatch_enabled": False,
        "message": "",
    }

    if not freshness["is_fresh"]:
        report["message"] = (
            "Automatic forecasting is blocked because the latest "
            "SCADA observations are stale. Use manual demonstration "
            "dispatch or update the historical SCADA dataset."
        )

        print("\nAUTOMATIC DISPATCH BLOCKED")
        print(report["message"])

    else:
        report["message"] = (
            "SCADA history is fresh. Forecast feature validation "
            "is still required before automatic dispatch is enabled."
        )

        print("\nSCADA DATA IS FRESH")
        print(report["message"])

    report_file = (
        REPORT_DIR / "multiagent_coordinator_report.json"
    )

    with open(
        report_file,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    print("\nCoordinator report saved:")
    print(report_file)


if __name__ == "__main__":
    run_coordinator()
