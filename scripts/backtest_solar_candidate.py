
import json

import historical_backtesting as backtest


# Use the candidate model instead of the existing solar model.
backtest.TARGETS = {
    "solar": {
        "target": "Solar",
        "model_file": "solar_weather_model_candidate.joblib",
        "weather": True,
    }
}

# Separate output files: existing reports remain untouched.
backtest.PREDICTION_FILE = (
    backtest.OUTPUT_DIR
    / "solar_candidate_recursive_backtest_predictions.csv"
)

backtest.METRICS_FILE = (
    backtest.OUTPUT_DIR
    / "solar_candidate_recursive_backtest_metrics.csv"
)

backtest.REPORT_FILE = (
    backtest.REPORT_DIR
    / "solar_candidate_recursive_backtest_report.json"
)


if __name__ == "__main__":
    print("=" * 65)
    print("SOLAR CANDIDATE — RECURSIVE HISTORICAL BACKTEST")
    print("=" * 65)
    print("Candidate model:", backtest.MODEL_DIR / "solar_weather_model_candidate.joblib")
    print("Forecast horizons:", backtest.HORIZONS)

    backtest.main()

    # Add explicit candidate-model provenance to the report.
    with open(backtest.REPORT_FILE, "r", encoding="utf-8") as file:
        report = json.load(file)

    report["candidate_model_file"] = "solar_weather_model_candidate.joblib"
    report["evaluation_type"] = (
        "Recursive multi-horizon backtest using predicted values "
        "as subsequent forecast history."
    )

    with open(backtest.REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("\nCandidate recursive backtest completed.")
    print("Existing models and original backtest reports were not modified.")
