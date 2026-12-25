from pathlib import Path
import json

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

GRID_FILE = DATA_DIR / "energy_dataset_hourly_rebuilt.csv"
WEATHER_FILE = DATA_DIR / "historical_weather_wide.csv"

OUTPUT_FILE = (
    DATA_DIR / "energy_dataset_hourly_rebuilt_with_weather.csv"
)

REPORT_FILE = (
    REPORT_DIR / "weather_enriched_dataset_report.json"
)


# ============================================================
# MAIN PROCESS
# ============================================================

def main():

    print("=" * 65)
    print("BUILDING CORRECTED WEATHER-ENRICHED DATASET")
    print("=" * 65)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. CHECK INPUT FILES
    # --------------------------------------------------------

    for path in [GRID_FILE, WEATHER_FILE]:

        if not path.exists():
            raise FileNotFoundError(
                f"Required input file not found: {path}"
            )

    # --------------------------------------------------------
    # 2. LOAD GRID DATA
    # --------------------------------------------------------

    print("\nLoading corrected hourly grid dataset...")

    grid = pd.read_csv(GRID_FILE)

    if "Time" not in grid.columns:
        raise ValueError(
            "Grid dataset does not contain a Time column."
        )

    grid["Time"] = pd.to_datetime(
        grid["Time"],
        errors="coerce"
    )

    if grid["Time"].isna().any():
        raise ValueError(
            "Grid dataset contains invalid timestamps."
        )

    if grid["Time"].duplicated().any():
        raise ValueError(
            "Grid dataset contains duplicate timestamps."
        )

    grid = grid.sort_values("Time").reset_index(drop=True)

    print("Grid records:", len(grid))
    print("Grid start:", grid["Time"].min())
    print("Grid end:", grid["Time"].max())

    # --------------------------------------------------------
    # 3. LOAD HISTORICAL WEATHER
    # --------------------------------------------------------

    print("\nLoading historical weather dataset...")

    weather = pd.read_csv(WEATHER_FILE)

    if "Time" not in weather.columns:
        raise ValueError(
            "Weather dataset does not contain a Time column."
        )

    weather["Time"] = pd.to_datetime(
        weather["Time"],
        errors="coerce"
    )

    if weather["Time"].isna().any():
        raise ValueError(
            "Weather dataset contains invalid timestamps."
        )

    if weather["Time"].duplicated().any():
        raise ValueError(
            "Weather dataset contains duplicate timestamps."
        )

    weather = weather.sort_values("Time").reset_index(drop=True)

    weather_columns = [
        col for col in weather.columns
        if col != "Time"
    ]

    if not weather_columns:
        raise ValueError(
            "No weather feature columns were found."
        )

    print("Weather records:", len(weather))
    print("Weather features:", len(weather_columns))
    print("Weather start:", weather["Time"].min())
    print("Weather end:", weather["Time"].max())

    # --------------------------------------------------------
    # 4. CHECK COLUMN CONFLICTS
    # --------------------------------------------------------

    overlapping = (
        set(grid.columns)
        & set(weather_columns)
    )

    if overlapping:
        raise ValueError(
            "Grid and weather datasets contain overlapping "
            f"feature names: {sorted(overlapping)}"
        )

    # --------------------------------------------------------
    # 5. EXACT TIMESTAMP JOIN
    # --------------------------------------------------------

    print("\nJoining grid and weather data...")

    merged = grid.merge(
        weather,
        on="Time",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    matched_records = int(
        (merged["_merge"] == "both").sum()
    )

    unmatched_records = int(
        (merged["_merge"] == "left_only").sum()
    )

    merged.drop(columns=["_merge"], inplace=True)

    merged = merged.sort_values(
        "Time"
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # 6. VALIDATE OUTPUT
    # --------------------------------------------------------

    print("\nValidating merged dataset...")

    if len(merged) != len(grid):
        raise ValueError(
            "Grid record count changed during weather join."
        )

    if merged["Time"].duplicated().any():
        raise ValueError(
            "Duplicate timestamps detected after joining."
        )

    missing_weather_by_column = (
        merged[weather_columns]
        .isna()
        .sum()
        .to_dict()
    )

    total_missing_weather_values = int(
        merged[weather_columns].isna().sum().sum()
    )

    # --------------------------------------------------------
    # 7. SAVE NEW DATASET
    # --------------------------------------------------------

    merged.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------------
    # 8. CREATE REPORT
    # --------------------------------------------------------

    report = {
        "dataset": "Corrected Hourly Grid Dataset with Historical Weather",
        "grid_source": str(GRID_FILE),
        "weather_source": str(WEATHER_FILE),
        "output_file": str(OUTPUT_FILE),
        "grid_records": int(len(grid)),
        "weather_records": int(len(weather)),
        "output_records": int(len(merged)),
        "weather_feature_count": int(len(weather_columns)),
        "matched_grid_records": matched_records,
        "unmatched_grid_records": unmatched_records,
        "weather_match_percentage": round(
            matched_records / len(grid) * 100, 4
        ),
        "missing_weather_values": total_missing_weather_values,
        "missing_weather_by_column": missing_weather_by_column,
        "duplicate_grid_timestamps": 0,
        "duplicate_weather_timestamps": 0,
        "start_time": str(merged["Time"].min()),
        "end_time": str(merged["Time"].max()),
        "grid_measurements_interpolated": False,
        "missing_grid_hours_filled": False,
        "solar_anomalies_preserved": (
            "solar_anomaly_flag" in merged.columns
        ),
        "status": "COMPLETED",
        "limitations": [
            "Missing grid hours were not generated or interpolated.",
            "Weather values were joined only on exact timestamps.",
            "Historical ERA5 weather is not an operational weather forecast.",
            "The dataset is for research and historical validation."
        ]
    }

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # 9. PRINT SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("WEATHER-ENRICHED DATASET COMPLETED")
    print("=" * 65)

    print("Grid records:", len(grid))
    print("Weather records:", len(weather))
    print("Output records:", len(merged))
    print("Weather features:", len(weather_columns))

    print("Matched records:", matched_records)
    print("Unmatched records:", unmatched_records)

    print(
        "Weather match percentage:",
        report["weather_match_percentage"],
        "%"
    )

    print(
        "Missing weather values:",
        total_missing_weather_values
    )

    print("\nOutput dataset:")
    print(OUTPUT_FILE)

    print("\nReport:")
    print(REPORT_FILE)

    print("\nGrid measurements interpolated: NO")
    print("Missing grid hours filled: NO")

    print("\nCompleted successfully.")


if __name__ == "__main__":
    main()