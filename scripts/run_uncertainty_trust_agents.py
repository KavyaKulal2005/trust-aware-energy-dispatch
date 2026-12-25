
from pathlib import Path
import json

import numpy as np
import pandas as pd


# =========================================================
# 1. PATHS AND CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "wind": {
        "file": DATA_DIR / "wind_weather_forecast_test.csv",
        "target": "ALL_INDIA_WIND|P",
        "nominal_coverage": 0.90,
    },
    "solar": {
        "file": DATA_DIR / "solar_weather_forecast_test.csv",
        "target": "ALL_IND_SOLAR|P",
        "nominal_coverage": 0.90,
    },
}

OUTPUT_FILES = {
    "wind": DATA_DIR / "wind_uncertainty_trust.csv",
    "solar": DATA_DIR / "solar_uncertainty_trust.csv",
}


# =========================================================
# 2. UNCERTAINTY AGENT
# =========================================================

class UncertaintyAgent:

    def calculate(self, name, config):

        print("\n" + "=" * 60)
        print(f"UNCERTAINTY AGENT: {name.upper()}")
        print("=" * 60)

        file_path = config["file"]

        if not file_path.exists():
            raise FileNotFoundError(
                f"Prediction file not found: {file_path}"
            )

        df = pd.read_csv(file_path)

        required = [
            "Time",
            "actual",
            "predicted",
            "lower_90",
            "upper_90",
        ]

        missing = [
            column for column in required
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{name}: Missing columns: {missing}"
            )

        for column in [
            "actual",
            "predicted",
            "lower_90",
            "upper_90",
        ]:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

        df = df.dropna(
            subset=required
        ).copy()

        if df.empty:
            raise ValueError(
                f"No valid predictions for {name}."
            )

        # Absolute prediction error.
        df["absolute_error"] = (
            df["actual"] - df["predicted"]
        ).abs()

        # Signed prediction error.
        df["signed_error"] = (
            df["actual"] - df["predicted"]
        )

        # Whether actual generation is inside the interval.
        df["interval_covered"] = (
            (df["actual"] >= df["lower_90"])
            & (df["actual"] <= df["upper_90"])
        )

        # Width of the prediction interval.
        df["interval_width"] = (
            df["upper_90"] - df["lower_90"]
        )

        # -------------------------------------------------
        # Aggregate uncertainty metrics
        # -------------------------------------------------

        empirical_coverage = float(
            df["interval_covered"].mean()
        )

        empirical_error_q90 = float(
            df["absolute_error"].quantile(0.90)
        )

        mean_interval_width = float(
            df["interval_width"].mean()
        )

        mean_absolute_error = float(
            df["absolute_error"].mean()
        )

        rmse = float(
            np.sqrt(
                np.mean(
                    df["signed_error"] ** 2
                )
            )
        )

        mean_actual = float(
            df["actual"].abs().mean()
        )

        relative_mae = (
            mean_absolute_error / mean_actual
            if mean_actual > 0
            else None
        )

        # -------------------------------------------------
        # Diagnostic uncertainty score
        # -------------------------------------------------

        nominal = config["nominal_coverage"]

        coverage_ratio = (
            empirical_coverage / nominal
            if nominal > 0
            else 0
        )

        coverage_ratio = float(
            np.clip(coverage_ratio, 0, 1)
        )

        uncertainty_report = {

            "model": name,

            "test_records": int(len(df)),

            "mean_absolute_error": mean_absolute_error,

            "rmse": rmse,

            "mean_absolute_generation": mean_actual,

            "relative_mae": relative_mae,

            "nominal_interval_coverage": nominal,

            "empirical_interval_coverage": empirical_coverage,

            "empirical_test_error_q90": empirical_error_q90,

            "calibrated_interval_mean_width": mean_interval_width,

            "coverage_ratio": coverage_ratio,

            "uncertainty_status": (
                "UNDER_COVERAGE"
                if empirical_coverage < nominal
                else "AT_OR_ABOVE_NOMINAL"
            ),

        }

        # Save row-level diagnostics.
        output_file = OUTPUT_FILES[name]

        df.to_csv(
            output_file,
            index=False,
        )

        print(
            f"Test records: {len(df):,}"
        )

        print(
            f"Mean absolute error: {mean_absolute_error:.3f}"
        )

        print(
            f"Empirical 90% interval coverage: "
            f"{empirical_coverage:.3f}"
        )

        print(
            f"Empirical test error Q90: "
            f"{empirical_error_q90:.3f}"
        )

        print(
            f"Mean interval width: "
            f"{mean_interval_width:.3f}"
        )

        print(
            f"Status: {uncertainty_report['uncertainty_status']}"
        )

        print(
            f"Saved: {output_file}"
        )

        return uncertainty_report


# =========================================================
# 3. TRUST AGENT
# =========================================================

class TrustAgent:

    def calculate(self, uncertainty_report):

        print("\n" + "=" * 60)
        print("TRUST AGENT")
        print("=" * 60)

        name = uncertainty_report["model"]

        nominal = uncertainty_report[
            "nominal_interval_coverage"
        ]

        observed = uncertainty_report[
            "empirical_interval_coverage"
        ]

        coverage_component = (
            min(observed / nominal, 1.0)
            if nominal > 0
            else 0
        )

        relative_mae = uncertainty_report[
            "relative_mae"
        ]

        if relative_mae is None:
            accuracy_component = 0
        else:
            accuracy_component = (
                1.0 / (1.0 + relative_mae)
            )

        # Both components contribute equally.
        trust_score = 100 * (
            0.5 * coverage_component
            + 0.5 * accuracy_component
        )

        trust_score = float(
            np.clip(trust_score, 0, 100)
        )

        # Trust is provisional and diagnostic.
        if observed < nominal:
            status = "LOWER_THAN_TARGET_COVERAGE"
        elif trust_score >= 80:
            status = "HIGH_PROVISIONAL_TRUST"
        elif trust_score >= 60:
            status = "MODERATE_PROVISIONAL_TRUST"
        else:
            status = "LOW_PROVISIONAL_TRUST"

        result = {

            "model": name,

            "trust_score": round(
                trust_score,
                2,
            ),

            "coverage_component": round(
                coverage_component * 100,
                2,
            ),

            "accuracy_component": round(
                accuracy_component * 100,
                2,
            ),

            "status": status,

            "trust_method": (
                "Equal-weight heuristic combining "
                "test interval coverage and normalized MAE."
            ),

            "is_calibrated_probability": False,

        }

        print(
            f"Coverage component: "
            f"{result['coverage_component']:.2f}"
        )

        print(
            f"Accuracy component: "
            f"{result['accuracy_component']:.2f}"
        )

        print(
            f"Trust score: "
            f"{result['trust_score']:.2f}/100"
        )

        print(
            f"Status: {status}"
        )

        return result


# =========================================================
# 4. COORDINATOR
# =========================================================

class AgentCoordinator:

    def __init__(self):

        self.uncertainty_agent = UncertaintyAgent()
        self.trust_agent = TrustAgent()

    def run(self):

        print("\n")
        print("=" * 65)
        print("UNCERTAINTY AND TRUST MULTI-AGENT SYSTEM")
        print("=" * 65)

        all_results = {}

        for name, config in MODELS.items():

            uncertainty = (
                self.uncertainty_agent.calculate(
                    name,
                    config,
                )
            )

            trust = (
                self.trust_agent.calculate(
                    uncertainty
                )
            )

            all_results[name] = {

                "uncertainty": uncertainty,

                "trust": trust,

            }

        return all_results


# =========================================================
# 5. MAIN
# =========================================================

def main():

    coordinator = AgentCoordinator()

    results = coordinator.run()

    report = {

        "system": "Trust-Aware Energy Dispatch",

        "stage": "Uncertainty and Trust Assessment",

        "results": results,

        "limitations": [

            "Trust scores are heuristic indicators, not probabilities.",

            "Test data is used for evaluation, not for model training.",

            "Test coverage is empirical and may change on future data.",

            "The existing prediction intervals may under-cover actual errors.",

            "The weather-enhanced models use historical ERA5 reanalysis.",

            "This system is a research prototype, not a certified grid control system.",

        ],

    }

    report_file = (
        REPORT_DIR
        / "uncertainty_trust_report.json"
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

    print("\n")
    print("=" * 65)
    print("UNCERTAINTY AND TRUST AGENTS COMPLETED")
    print("=" * 65)

    for name, result in results.items():

        print(f"\n{name.upper()}")

        print(
            f"Trust score: "
            f"{result['trust']['trust_score']}/100"
        )

        print(
            f"Status: "
            f"{result['trust']['status']}"
        )

    print("\nReport saved:")
    print(report_file)


if __name__ == "__main__":
    main()
