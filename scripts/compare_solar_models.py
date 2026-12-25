
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

BASELINE_FILE = DATA_DIR / "solar_forecast_test.csv"
WEATHER_FILE = DATA_DIR / "solar_weather_forecast_test.csv"


def load_forecast(path, model_name):
    if not path.exists():
        raise FileNotFoundError(f"Missing forecast file: {path}")

    df = pd.read_csv(path)

    if model_name == "Original":
        required = ["Time", "actual_mw", "predicted_mw"]
        missing = [c for c in required if c not in df.columns]

        if missing:
            raise ValueError(f"{path.name} missing columns: {missing}")

        result = pd.DataFrame({
            "Time": df["Time"],
            "actual_original": df["actual_mw"],
            "predicted_original": df["predicted_mw"],
            "persistence_original": df.get("persistence_mw"),
        })

    else:
        required = ["Time", "actual", "predicted"]
        missing = [c for c in required if c not in df.columns]

        if missing:
            raise ValueError(f"{path.name} missing columns: {missing}")

        result = pd.DataFrame({
            "Time": df["Time"],
            "actual_weather": df["actual"],
            "predicted_weather": df["predicted"],
        })

    result["Time"] = pd.to_datetime(result["Time"], errors="coerce")
    result = result.dropna(subset=["Time"])
    result = result.drop_duplicates(subset=["Time"])

    return result


def calculate_metrics(actual, predicted):
    return {
        "MAE_MW": mean_absolute_error(actual, predicted),
        "RMSE_MW": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


def main():
    print("=" * 65)
    print("SOLAR MODEL COMPARISON")
    print("=" * 65)

    original = load_forecast(BASELINE_FILE, "Original")
    weather = load_forecast(WEATHER_FILE, "Weather")

    # Compare only timestamps present in both test datasets.
    merged = pd.merge(
        original,
        weather,
        on="Time",
        how="inner",
    ).sort_values("Time")

    if merged.empty:
        raise ValueError(
            "No common test timestamps found. "
            "The models cannot be compared fairly."
        )

    merged = merged.dropna(
        subset=[
            "actual_original",
            "predicted_original",
            "actual_weather",
            "predicted_weather",
        ]
    )

    if merged.empty:
        raise ValueError("No valid common prediction records.")

    actual_difference = (
        merged["actual_original"] - merged["actual_weather"]
    ).abs()

    print(f"\nOriginal test records: {len(original):,}")
    print(f"Weather test records:  {len(weather):,}")
    print(f"Common test records:   {len(merged):,}")

    print(f"\nCommon period:")
    print("Start:", merged["Time"].min())
    print("End:  ", merged["Time"].max())

    print(
        "\nMaximum difference between actual solar values:",
        f"{actual_difference.max():.8f} MW"
    )

    if actual_difference.max() > 1.0:
        print(
            "WARNING: Actual values differ by more than 1 MW. "
            "Check target alignment before interpreting results."
        )

    actual = merged["actual_original"]

    original_metrics = calculate_metrics(
        actual,
        merged["predicted_original"],
    )

    weather_metrics = calculate_metrics(
        actual,
        merged["predicted_weather"],
    )

    results = pd.DataFrame(
        [original_metrics, weather_metrics],
        index=["Original Solar Model", "Weather-Enhanced Solar Model"],
    )

    print("\nMODEL PERFORMANCE")
    print(results.round(3).to_string())

    print("\nIMPROVEMENT")

    mae_improvement = (
        original_metrics["MAE_MW"] - weather_metrics["MAE_MW"]
    ) / max(original_metrics["MAE_MW"], 1e-9) * 100

    rmse_improvement = (
        original_metrics["RMSE_MW"] - weather_metrics["RMSE_MW"]
    ) / max(original_metrics["RMSE_MW"], 1e-9) * 100

    print(f"MAE improvement:  {mae_improvement:.2f}%")
    print(f"RMSE improvement: {rmse_improvement:.2f}%")

    if "persistence_original" in merged.columns:
        persistence = merged["persistence_original"]

        if persistence.notna().all():
            persistence_mae = mean_absolute_error(
                actual,
                persistence,
            )
            print(f"Persistence MAE:  {persistence_mae:.3f} MW")

    print("\nMODEL DECISION")

    if (
        weather_metrics["MAE_MW"] < original_metrics["MAE_MW"]
        and weather_metrics["RMSE_MW"] < original_metrics["RMSE_MW"]
    ):
        print("Weather-enhanced solar model performs better.")
    elif (
        original_metrics["MAE_MW"] < weather_metrics["MAE_MW"]
        and original_metrics["RMSE_MW"] < weather_metrics["RMSE_MW"]
    ):
        print("Original solar model performs better.")
    else:
        print(
            "Mixed results. Review MAE, RMSE, R2 and interval "
            "coverage before selecting a model."
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    merged.to_csv(
        DATA_DIR / "solar_model_comparison.csv",
        index=False,
    )

    results.to_csv(
        REPORT_DIR / "solar_model_comparison.csv"
    )

    print("\nSaved:")
    print(DATA_DIR / "solar_model_comparison.csv")
    print(REPORT_DIR / "solar_model_comparison.csv")


if __name__ == "__main__":
    main()
