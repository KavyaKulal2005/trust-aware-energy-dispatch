from pathlib import Path
import json
import sys
import io
from contextlib import redirect_stdout
from datetime import datetime, timezone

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

WEATHER_FILE = DATA_DIR / "weather_forecast_regions.csv"
FORECAST_FILE = DATA_DIR / "future_energy_forecast.csv"
TRUST_FILE = DATA_DIR / "hourly_trust_scores.csv"

EXPECTED_FILE = DATA_DIR / "expected_dispatch_schedule.csv"
CONSERVATIVE_FILE = DATA_DIR / "conservative_dispatch_schedule.csv"
COMBINED_FILE = DATA_DIR / "future_dispatch_schedule.csv"

SCADA_FILE = DATA_DIR / "energy_dataset_hourly.csv"
REPORT_FILE = REPORT_DIR / "multiagent_system_report.json"
COORDINATOR_REPORT_FILE = (
    REPORT_DIR / "multiagent_coordinator_report.json"
)

for folder in (DATA_DIR, MODEL_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)


# =========================================================
# GENERAL HELPERS
# =========================================================

def number(value, default=0.0):
    try:
        result = float(value)
        return result if np.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, default=str)


def save_blocked_report(report, reason):
    """Persist both reports whenever the safety gate blocks execution."""
    report["final_status"] = "BLOCKED"
    report["execution_blocked"] = True
    report["blocking_reason"] = str(reason)
    report["important_warning"] = (
        "No operational forecast or dispatch schedule was generated. "
        "Historical, simulated, stale, or unauthorized measurements must "
        "not be represented as live grid data. This application is a "
        "research decision-support system and does not control grid assets."
    )

    report["output_files"] = {
        "system_report": str(REPORT_FILE),
        "coordinator_report": str(COORDINATOR_REPORT_FILE),
        "grid_data": str(DATA_DIR / "validated_grid_data.csv"),
        "grid_data_report": str(
            REPORT_DIR / "grid_data_integration_report.json"
        ),
    }

    save_json(REPORT_FILE, report)
    save_json(COORDINATOR_REPORT_FILE, report)

    print("\nExecution status: BLOCKED")
    print("Details:", reason)
    print("System report saved:", REPORT_FILE)
    print("Coordinator report saved:", COORDINATOR_REPORT_FILE)

    return report


# =========================================================
# 1. GRID DATA INTEGRATION AND FRESHNESS AGENT
# =========================================================

class DataFreshnessAgent:
    """
    Uses GridDataAgent to validate the configured source.

    Operational readiness requires ALL of:
      - fresh measurements;
      - no missing or invalid required measurements;
      - GridDataAgent status VALIDATED;
      - GridDataAgent operational_data_ready explicitly True.

    The final condition prevents a fresh historical CSV from being
    misclassified as an authorized live source.
    """

    def __init__(self, stale_after_hours=48):
        self.stale_after_hours = float(stale_after_hours)

    def run(self):
        print("\nGRID DATA INTEGRATION AND FRESHNESS AGENT")

        from src.agents.grid_data_agent import GridDataAgent

        try:
            grid_agent = GridDataAgent(
                csv_path=SCADA_FILE,
                max_data_age_minutes=self.stale_after_hours * 60,
            )
            # Keep the console readable: GridDataAgent writes its detailed
            # diagnostics to its JSON report. The coordinator prints a summary.
            with redirect_stdout(io.StringIO()):
                grid_result = grid_agent.run()
            grid_report = grid_result["report"]

            age_minutes = number(
                grid_report.get("measurement_age_minutes"),
                float("inf"),
            )
            age_hours = age_minutes / 60.0

            fresh = (
                np.isfinite(age_hours)
                and 0 <= age_hours <= self.stale_after_hours
            )

            missing = grid_report.get("missing_measurements", {}) or {}
            invalid = grid_report.get("invalid_measurements", {}) or {}

            data_complete = not missing and not invalid

            authorized_source_ready = (
                grid_report.get("operational_data_ready") is True
            )

            operational_ready = (
                fresh
                and data_complete
                and grid_report.get("status") == "VALIDATED"
                and authorized_source_ready
            )

            if not fresh:
                status = "STALE"
                warning = (
                    "Grid measurements exceed the permitted age. "
                    "Operational forecasting is blocked."
                )
            elif not data_complete:
                status = "INCOMPLETE"
                warning = (
                    "Grid measurements contain missing or invalid values. "
                    "Operational readiness is not established."
                )
            elif not authorized_source_ready:
                status = "UNAUTHORIZED_OR_NONLIVE_SOURCE"
                warning = (
                    "The data may be recent, but the source has not been "
                    "identified by GridDataAgent as an authorized live API. "
                    "A historical CSV or public display is not sufficient."
                )
            elif grid_report.get("status") != "VALIDATED":
                status = "NOT_VALIDATED"
                warning = "GridDataAgent did not validate the source."
            else:
                status = "OPERATIONAL_DATA_READY"
                warning = None

            result = {
                "status": status,
                "grid_data_integration_status": grid_result.get("status"),
                "latest_timestamp": grid_report.get("latest_measurement"),
                "age_hours": round(age_hours, 2) if np.isfinite(age_hours) else None,
                "stale_threshold_hours": self.stale_after_hours,
                "records_received": grid_report.get("records_received", 0),
                "records_validated": grid_report.get("records_validated", 0),
                "records_rejected": grid_report.get("records_rejected", 0),
                "missing_measurements": missing,
                "invalid_measurements": invalid,
                "fresh": bool(fresh),
                "data_complete": bool(data_complete),
                "authorized_live_source": bool(authorized_source_ready),
                "live_forecasting_allowed": bool(operational_ready),
                "operational_data_ready": bool(operational_ready),
                "warning": warning,
                "data_source": grid_report.get("source"),
                "source_type": grid_report.get("source_type"),
                "validated_data_file": grid_result.get("output_file"),
                "integration_report_file": str(
                    REPORT_DIR / "grid_data_integration_report.json"
                ),
            }

            print("Grid data check:", result["status"])
            print("Operational data ready:", result["operational_data_ready"])

            return result

        except Exception as error:
            print("GRID DATA INTEGRATION FAILED:", error)
            return {
                "status": "FAILED",
                "grid_data_integration_status": "FAILED",
                "fresh": False,
                "data_complete": False,
                "authorized_live_source": False,
                "live_forecasting_allowed": False,
                "operational_data_ready": False,
                "warning": str(error),
            }


# =========================================================
# 2. WEATHER AGENT
# =========================================================

class WeatherAgent:
    def __init__(self, refresh=True):
        self.refresh = refresh

    def run(self):
        print("\nWEATHER AGENT")

        if self.refresh:
            from src.agents import weather_agent

            if not hasattr(weather_agent, "main"):
                raise AttributeError(
                    "src/agents/weather_agent.py must expose main()."
                )
            weather_agent.main()

        if not WEATHER_FILE.exists():
            raise FileNotFoundError(f"Weather file not found: {WEATHER_FILE}")

        weather = pd.read_csv(WEATHER_FILE)
        required = {"time", "region"}
        missing = required - set(weather.columns)
        if missing:
            raise ValueError(f"Weather file is missing columns: {sorted(missing)}")
        if weather.empty:
            raise ValueError("Weather forecast file is empty.")

        weather["time"] = pd.to_datetime(weather["time"], errors="coerce")
        weather = weather.dropna(subset=["time"])

        if weather.empty:
            raise ValueError("Weather file contains no valid timestamps.")

        result = {
            "status": "SUCCESS",
            "refresh_requested": self.refresh,
            "records": int(len(weather)),
            "regions": int(weather["region"].nunique()),
            "first_timestamp": str(weather["time"].min()),
            "last_timestamp": str(weather["time"].max()),
            "output_file": str(WEATHER_FILE),
        }
        print("Weather records:", result["records"])
        print("Weather regions:", result["regions"])
        return result


# =========================================================
# 3. FORECAST MODEL VALIDATION AGENT
# =========================================================

class ForecastModelAgent:
    MODEL_FILES = {
        "demand": "demand_model.joblib",
        "wind": "wind_weather_model.joblib",
        "solar": "solar_weather_model.joblib",
    }

    # Historical holdout diagnostics, not live performance guarantees.
    VALIDATION = {
        "demand": {
            "validation_mae": 3555.0,
            "validation_rmse": 5399.0,
            "validation_r2": 0.937,
            "persistence_mae": None,
        },
        "wind": {
            "validation_mae": 919.7,
            "validation_rmse": 1512.6,
            "validation_r2": 0.9104,
            "persistence_mae": 704.6,
        },
        "solar": {
            "validation_mae": 533.9,
            "validation_rmse": 997.7,
            "validation_r2": 0.9953,
            "persistence_mae": 3159.0,
        },
    }

    def run(self):
        print("\nFORECAST MODEL VALIDATION AGENT")
        report = {"status": "SUCCESS", "models": {}}
        loaded = 0

        for name, filename in self.MODEL_FILES.items():
            path = MODEL_DIR / filename
            if not path.exists():
                report["models"][name] = {
                    "status": "MISSING",
                    "file": str(path),
                }
                report["status"] = "DEGRADED"
                continue

            try:
                bundle = joblib.load(path)
                if not isinstance(bundle, dict) or "model" not in bundle:
                    raise ValueError(
                        "Expected a model package dictionary containing 'model'."
                    )

                feature_columns = bundle.get("feature_columns")
                if not isinstance(feature_columns, list) or not feature_columns:
                    raise ValueError("Model package has no valid feature_columns.")

                details = {
                    "status": "LOADED",
                    "file": filename,
                    "feature_count": len(feature_columns),
                    "estimator_type": type(bundle["model"]).__name__,
                }
                details.update(self.VALIDATION[name])
                report["models"][name] = details
                loaded += 1

            except Exception as error:
                report["models"][name] = {
                    "status": "ERROR",
                    "error": str(error),
                }
                report["status"] = "DEGRADED"

        if loaded != len(self.MODEL_FILES):
            raise RuntimeError(
                "All three forecasting model packages must load successfully "
                "before the forecast workflow can continue."
            )

        print("All forecasting model packages loaded and inspected.")
        return report


# =========================================================
# 4. FUTURE FORECAST AGENT
# =========================================================

class FutureForecastAgent:
    def run(self):
        print("\nFUTURE FORECAST AGENT")
        from src.agents import future_forecast_agent

        if not hasattr(future_forecast_agent, "main"):
            raise AttributeError(
                "src/agents/future_forecast_agent.py must expose main()."
            )

        future_forecast_agent.main()

        if not FORECAST_FILE.exists():
            raise FileNotFoundError(
                f"Forecast agent did not create {FORECAST_FILE}"
            )

        forecast = pd.read_csv(FORECAST_FILE)
        required = {"Time"}
        missing = required - set(forecast.columns)
        if missing:
            raise ValueError(f"Forecast file is missing: {sorted(missing)}")

        forecast["Time"] = pd.to_datetime(forecast["Time"], errors="coerce")
        forecast = (
            forecast.dropna(subset=["Time"])
            .sort_values("Time")
            .reset_index(drop=True)
        )

        if len(forecast) != 168:
            raise ValueError(f"Expected 168 forecast hours, got {len(forecast)}.")
        if forecast["Time"].duplicated().any():
            raise ValueError("Duplicate forecast timestamps detected.")
        if not forecast["Time"].diff().dropna().eq(
            pd.Timedelta(hours=1)
        ).all():
            raise ValueError("Forecast timestamps are not continuous hourly records.")

        result = {
            "status": "SUCCESS",
            "forecast_hours": int(len(forecast)),
            "start_time": str(forecast["Time"].min()),
            "end_time": str(forecast["Time"].max()),
            "continuous_hourly_timestamps": True,
            "output_file": str(FORECAST_FILE),
        }
        print("Forecast hours:", result["forecast_hours"])
        return result, forecast


# =========================================================
# 5. UNCERTAINTY AGENT
# =========================================================

class UncertaintyAgent:
    VARIABLES = {
        "demand": (
            "demand_forecast_mw",
            "demand_lower_90_mw",
            "demand_upper_90_mw",
        ),
        "wind": (
            "wind_forecast_mw",
            "wind_lower_90_mw",
            "wind_upper_90_mw",
        ),
        "solar": (
            "solar_forecast_mw",
            "solar_lower_90_mw",
            "solar_upper_90_mw",
        ),
    }

    def run(self, forecast):
        print("\nUNCERTAINTY AGENT")
        result = {
            "status": "SUCCESS",
            "forecast_hours": int(len(forecast)),
            "variables": {},
            "interpretation": (
                "Intervals are experimental estimates, not calibrated "
                "probability guarantees."
            ),
        }

        for name, columns in self.VARIABLES.items():
            missing = [column for column in columns if column not in forecast]
            if missing:
                result["variables"][name] = {
                    "status": "MISSING_COLUMNS",
                    "missing": missing,
                }
                result["status"] = "DEGRADED"
                continue

            center, lower, upper = [
                pd.to_numeric(forecast[column], errors="coerce")
                for column in columns
            ]
            if center.isna().any() or lower.isna().any() or upper.isna().any():
                result["variables"][name] = {
                    "status": "INVALID_VALUES",
                    "invalid_value_count": int(
                        center.isna().sum() + lower.isna().sum() + upper.isna().sum()
                    ),
                }
                result["status"] = "DEGRADED"
                continue

            widths = (upper - lower).clip(lower=0)
            result["variables"][name] = {
                "status": "SUCCESS",
                "average_forecast_mw": number(center.mean()),
                "average_lower_mw": number(lower.mean()),
                "average_upper_mw": number(upper.mean()),
                "average_interval_width_mw": number(widths.mean()),
            }

        if result["status"] != "SUCCESS":
            raise ValueError(
                "Uncertainty validation failed; forecast interval columns "
                "must be present and numeric."
            )
        return result


# =========================================================
# 6. TRUST AGENT
# =========================================================

class TrustAgent:
    @staticmethod
    def interval_score(center, lower, upper):
        width = max(upper - lower, 0.0)
        return float(np.clip(100.0 / (1.0 + width / max(abs(center), 1.0)), 0, 100))

    @staticmethod
    def validation_score(mae, persistence_mae=None):
        if mae is None or not np.isfinite(mae):
            return 0.0
        if persistence_mae is not None and persistence_mae > 0:
            return float(np.clip(100.0 * persistence_mae / max(mae, persistence_mae), 0, 100))
        return float(np.clip(100.0 / (1.0 + mae / 5000.0), 0, 100))

    def run(self, forecast, freshness, model_validation):
        print("\nTRUST AGENT")
        models = model_validation.get("models", {})

        wind_validation = models["wind"]
        solar_validation = models["solar"]

        wind_validation_score = self.validation_score(
            wind_validation.get("validation_mae"),
            wind_validation.get("persistence_mae"),
        )
        solar_validation_score = self.validation_score(
            solar_validation.get("validation_mae"),
            solar_validation.get("persistence_mae"),
        )

        # The freshness component is only positive when the authorized
        # operational data gate has passed.
        freshness_score = (
            100.0 if freshness.get("operational_data_ready") is True else 0.0
        )

        records = []
        for _, row in forecast.iterrows():
            wc = number(row["wind_forecast_mw"])
            wl = number(row["wind_lower_90_mw"])
            wu = number(row["wind_upper_90_mw"])
            sc = number(row["solar_forecast_mw"])
            sl = number(row["solar_lower_90_mw"])
            su = number(row["solar_upper_90_mw"])

            wind_interval = self.interval_score(wc, wl, wu)
            solar_interval = self.interval_score(sc, sl, su)

            wind_std = number(row.get("wind_speed_100m_ensemble_std"), 0.0)
            solar_std = number(row.get("shortwave_radiation_ensemble_std"), 0.0)
            wind_ensemble = float(np.clip(100.0 / (1.0 + wind_std / 10.0), 0, 100))
            solar_ensemble = float(np.clip(100.0 / (1.0 + solar_std / 200.0), 0, 100))

            wind_trust = (
                0.35 * wind_validation_score
                + 0.25 * wind_ensemble
                + 0.25 * wind_interval
                + 0.15 * freshness_score
            )
            solar_trust = (
                0.35 * solar_validation_score
                + 0.25 * solar_ensemble
                + 0.25 * solar_interval
                + 0.15 * freshness_score
            )

            records.append({
                "Time": row["Time"],
                "wind_trust_score": float(np.clip(wind_trust, 0, 100)),
                "solar_trust_score": float(np.clip(solar_trust, 0, 100)),
                "wind_validation_score": wind_validation_score,
                "solar_validation_score": solar_validation_score,
                "wind_ensemble_score": wind_ensemble,
                "solar_ensemble_score": solar_ensemble,
                "wind_interval_score": wind_interval,
                "solar_interval_score": solar_interval,
                "freshness_score": freshness_score,
            })

        trust_df = pd.DataFrame(records)
        if len(trust_df) != len(forecast):
            raise ValueError("Trust output length does not match forecast length.")

        trust_df.to_csv(TRUST_FILE, index=False)
        summary = {
            "status": "SUCCESS",
            "records": int(len(trust_df)),
            "average_wind_trust": number(trust_df["wind_trust_score"].mean()),
            "average_solar_trust": number(trust_df["solar_trust_score"].mean()),
            "freshness_status": freshness.get("status"),
            "method": (
                "Heuristic score: 35% historical validation, 25% ensemble "
                "spread, 25% forecast interval width, 15% authorized data freshness."
            ),
            "warning": (
                "These are heuristic decision-support scores, not calibrated "
                "probabilities or certified operational confidence values."
            ),
            "output_file": str(TRUST_FILE),
        }
        print("Average wind trust:", round(summary["average_wind_trust"], 2))
        print("Average solar trust:", round(summary["average_solar_trust"], 2))
        return trust_df, summary


# =========================================================
# 7. CAPACITY AGENT
# =========================================================

class CapacityAgent:
    SOURCES = ["thermal", "hydro", "gas", "nuclear", "wind", "solar"]

    def run(self, capacities=None, reserve=None):
        print("\nCAPACITY AGENT")

        if capacities is None:
            capacities = {}
            for source in self.SOURCES:
                capacities[source] = float(
                    input(f"Enter {source} available capacity (MW): ")
                )

        clean = {}
        for source in self.SOURCES:
            value = number(capacities.get(source), -1)
            if value < 0:
                raise ValueError(f"Invalid capacity for {source}: {value}")
            clean[source] = value

        if reserve is None:
            reserve = float(input("Enter required reserve (MW): "))

        reserve = number(reserve, -1)
        if reserve < 0:
            raise ValueError("Reserve requirement cannot be negative.")

        result = {
            "status": "SUCCESS",
            "capacities": clean,
            "total_entered_capacity_mw": float(sum(clean.values())),
            "reserve_requirement_mw": reserve,
            "source": "User-provided assumptions; not verified plant telemetry.",
        }
        print("Total entered capacity:", result["total_entered_capacity_mw"], "MW")
        return result


# =========================================================
# 8. DISPATCH AGENT
# =========================================================

class DispatchAgent:
    def __init__(self):
        from src.dispatch_optimizer import optimize_dispatch
        self.optimize_dispatch = optimize_dispatch

    def run_one(self, demand, capacities, reserve, trust_scores):
        return self.optimize_dispatch(
            demand_mw=float(demand),
            available_capacity_mw=capacities,
            trust_scores=trust_scores,
            reserve_requirement_mw=float(reserve),
        )

    @staticmethod
    def to_record(timestamp, scenario, demand, capacities, trust_scores, result):
        record = {
            "Time": timestamp,
            "scenario": scenario,
            "demand_mw": demand,
        }
        for source in CapacityAgent.SOURCES:
            record[f"{source}_available_mw"] = number(capacities.get(source))
            record[f"{source}_dispatch_mw"] = number(
                result.get("dispatch_mw", {}).get(source)
            )

        record.update({
            "wind_trust_score": number(trust_scores.get("wind", 100)),
            "solar_trust_score": number(trust_scores.get("solar", 100)),
            "total_generation_mw": number(result.get("total_generation_mw")),
            "unmet_demand_mw": number(result.get("unmet_demand_mw")),
            "reserve_available_mw": number(result.get("reserve_available_mw")),
            "reserve_shortfall_mw": number(result.get("reserve_shortfall_mw")),
            "renewable_generation_mw": number(result.get("renewable_generation_mw")),
            "renewable_share_percent": number(result.get("renewable_share_percent")),
            "generation_cost_inr_per_hour": number(
                result.get("generation_cost_inr_per_hour")
            ),
            "optimization_status": result.get("status"),
        })
        return record

    def run_all(self, forecast, trust_df, capacities, reserve):
        print("\nDISPATCH AGENT")
        forecast = forecast.reset_index(drop=True).copy()
        trust_df = trust_df.reset_index(drop=True).copy()

        if len(forecast) != len(trust_df):
            raise ValueError("Forecast and trust data lengths do not match.")

        forecast_times = pd.to_datetime(forecast["Time"]).reset_index(drop=True)
        trust_times = pd.to_datetime(trust_df["Time"]).reset_index(drop=True)
        if not forecast_times.equals(trust_times):
            raise ValueError("Forecast and trust timestamps do not match.")

        expected_records = []
        conservative_records = []

        for index, row in forecast.iterrows():
            trust_row = trust_df.iloc[index]
            trust = {
                "wind": number(trust_row["wind_trust_score"]),
                "solar": number(trust_row["solar_trust_score"]),
            }

            expected_capacities = dict(capacities)
            expected_capacities["wind"] = min(
                capacities["wind"], max(number(row["wind_forecast_mw"]), 0)
            )
            expected_capacities["solar"] = min(
                capacities["solar"], max(number(row["solar_forecast_mw"]), 0)
            )
            expected_demand = max(number(row["demand_forecast_mw"]), 0)

            expected_result = self.run_one(
                expected_demand, expected_capacities, reserve, trust
            )
            expected_records.append(self.to_record(
                row["Time"], "EXPECTED", expected_demand,
                expected_capacities, trust, expected_result
            ))

            conservative_capacities = dict(capacities)
            conservative_capacities["wind"] = min(
                capacities["wind"], max(number(row["wind_lower_90_mw"]), 0)
            )
            conservative_capacities["solar"] = min(
                capacities["solar"], max(number(row["solar_lower_90_mw"]), 0)
            )
            conservative_demand = max(number(row["demand_upper_90_mw"]), 0)

            conservative_result = self.run_one(
                conservative_demand, conservative_capacities, reserve, trust
            )
            conservative_records.append(self.to_record(
                row["Time"], "CONSERVATIVE", conservative_demand,
                conservative_capacities, trust, conservative_result
            ))

        expected_df = pd.DataFrame(expected_records)
        conservative_df = pd.DataFrame(conservative_records)
        combined_df = pd.concat(
            [expected_df, conservative_df], ignore_index=True
        )

        expected_df.to_csv(EXPECTED_FILE, index=False)
        conservative_df.to_csv(CONSERVATIVE_FILE, index=False)
        combined_df.to_csv(COMBINED_FILE, index=False)

        def scenario_summary(frame):
            return {
                "status": "SUCCESS",
                "hours": int(len(frame)),
                "average_demand_mw": number(frame["demand_mw"].mean()),
                "average_generation_mw": number(frame["total_generation_mw"].mean()),
                "average_unmet_demand_mw": number(frame["unmet_demand_mw"].mean()),
                "maximum_unmet_demand_mw": number(frame["unmet_demand_mw"].max()),
                "hours_with_unmet_demand": int(
                    (frame["unmet_demand_mw"] > 0.01).sum()
                ),
                "average_reserve_shortfall_mw": number(
                    frame["reserve_shortfall_mw"].mean()
                ),
                "hours_with_reserve_shortfall": int(
                    (frame["reserve_shortfall_mw"] > 0.01).sum()
                ),
                "average_renewable_share_percent": number(
                    frame["renewable_share_percent"].mean()
                ),
                "average_generation_cost_inr_per_hour": number(
                    frame["generation_cost_inr_per_hour"].mean()
                ),
            }

        result = {
            "status": "SUCCESS",
            "expected": scenario_summary(expected_df),
            "conservative": scenario_summary(conservative_df),
            "schedule_records": int(len(combined_df)),
            "output_files": {
                "expected": str(EXPECTED_FILE),
                "conservative": str(CONSERVATIVE_FILE),
                "combined": str(COMBINED_FILE),
            },
            "warning": (
                "Dispatch schedules are research simulations based on "
                "user-entered capacity assumptions. They are not control "
                "instructions and must not be sent to generating units."
            ),
        }
        print("Expected dispatch hours:", len(expected_df))
        print("Conservative dispatch hours:", len(conservative_df))
        return result


# =========================================================
# MAIN MULTI-AGENT COORDINATOR
# =========================================================

class MultiAgentCoordinator:
    def __init__(self, refresh_weather=True, stale_after_hours=48):
        self.refresh_weather = refresh_weather
        self.stale_after_hours = stale_after_hours

    def run(self, capacities=None, reserve=None):
        print("\n" + "=" * 65)
        print("TRUST-AWARE ENERGY DISPATCH")
        print("MULTI-AGENT COORDINATOR")
        print("=" * 65)

        report = {
            "run_time_utc": datetime.now(timezone.utc).isoformat(),
            "system": "Trust-Aware Energy Dispatch",
            "system_mode": "READ_ONLY_RESEARCH_AND_DECISION_SUPPORT",
            "agents": {},
        }

        # SAFETY GATE FIRST: do not refresh weather, forecast, prompt for
        # capacities, or generate dispatch schedules until data readiness
        # has been established by the grid data integration agent.
        freshness = DataFreshnessAgent(
            stale_after_hours=self.stale_after_hours
        ).run()
        report["agents"]["data_freshness"] = freshness

        if freshness.get("operational_data_ready") is not True:
            reason = freshness.get("warning") or (
                "Operational data readiness was not established."
            )
            return save_blocked_report(report, reason)

        # Only reached when GridDataAgent explicitly reports an authorized,
        # fresh, complete and validated live source.
        try:
            report["agents"]["weather"] = WeatherAgent(
                refresh=self.refresh_weather
            ).run()

            model_validation = ForecastModelAgent().run()
            report["agents"]["models"] = model_validation

            forecast_result, forecast = FutureForecastAgent().run()
            report["agents"]["future_forecast"] = forecast_result

            report["agents"]["uncertainty"] = UncertaintyAgent().run(forecast)

            trust_df, trust_summary = TrustAgent().run(
                forecast=forecast,
                freshness=freshness,
                model_validation=model_validation,
            )
            report["agents"]["trust"] = trust_summary

            capacity_result = CapacityAgent().run(
                capacities=capacities,
                reserve=reserve,
            )
            capacities = capacity_result["capacities"]
            reserve = capacity_result["reserve_requirement_mw"]
            report["generation_capacity_inputs"] = capacity_result
            report["agents"]["capacity"] = capacity_result

            dispatch_result = DispatchAgent().run_all(
                forecast=forecast,
                trust_df=trust_df,
                capacities=capacities,
                reserve=reserve,
            )
            report["agents"]["dispatch"] = dispatch_result

            report["forecast_validation"] = {
                "required_hours": 168,
                "actual_hours": int(len(forecast)),
                "continuous_hourly_timestamps": True,
                "grid_data_status": freshness.get("status"),
            }
            report["final_status"] = "AUTHORIZED_DATA_FORECAST_AND_RESEARCH_DISPATCH_COMPLETED"
            report["execution_blocked"] = False
            report["important_warning"] = (
                "This remains a read-only research decision-support system. "
                "Dispatch schedules are simulations, not control instructions. "
                "Operational use requires independent engineering validation, "
                "security review, grid-code compliance, approved interfaces, "
                "and explicit operator authorization."
            )
            report["output_files"] = {
                "weather": str(WEATHER_FILE),
                "forecast": str(FORECAST_FILE),
                "trust_scores": str(TRUST_FILE),
                "expected_dispatch": str(EXPECTED_FILE),
                "conservative_dispatch": str(CONSERVATIVE_FILE),
                "combined_dispatch": str(COMBINED_FILE),
                "system_report": str(REPORT_FILE),
            }
            save_json(REPORT_FILE, report)

            print("\n" + "=" * 65)
            print("MULTI-AGENT EXECUTION COMPLETED")
            print("=" * 65)
            print("Final status:", report["final_status"])
            print("Forecast hours:", len(forecast))
            print("Average wind trust:", round(trust_summary["average_wind_trust"], 2))
            print("Average solar trust:", round(trust_summary["average_solar_trust"], 2))
            print("Report:", REPORT_FILE)
            return report

        except Exception as error:
            report["agents"]["execution_error"] = {
                "status": "FAILED",
                "error": str(error),
            }
            return save_blocked_report(
                report,
                f"An agent failed validation or execution: {error}",
            )


# =========================================================
# DIRECT EXECUTION
# =========================================================

if __name__ == "__main__":
    coordinator = MultiAgentCoordinator(
        refresh_weather=True,
        stale_after_hours=48,
    )
    coordinator.run()
