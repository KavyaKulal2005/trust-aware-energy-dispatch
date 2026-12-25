
from pathlib import Path
import json
import time

import pandas as pd
import requests


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCADA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "energy_dataset_hourly.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. WEATHER CONFIGURATION
# =========================================================

API_URL = "https://archive-api.open-meteo.com/v1/archive"

TIMEZONE = "Asia/Kolkata"
WEATHER_MODEL = "era5"

REGIONS = {
    "Rajasthan": (26.91, 70.91),
    "Gujarat": (22.30, 70.80),
    "Tamil_Nadu": (8.76, 78.13),
    "Karnataka": (14.52, 75.72),
    "Maharashtra": (19.75, 75.71),
    "Andhra_Pradesh": (15.91, 80.47),
}

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "cloud_cover",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_speed_100m",
    "wind_direction_10m",
    "wind_direction_100m",
    "shortwave_radiation",
]

MAX_RETRIES = 5

# Delay between different region requests.
REGION_DELAY_SECONDS = 20

# Timeout for each API request.
REQUEST_TIMEOUT = 180


# =========================================================
# 3. FETCH WEATHER FOR ONE REGION
# =========================================================

def fetch_region_weather(
    session,
    region,
    latitude,
    longitude,
    start_date,
    end_date,
):
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": TIMEZONE,
        "wind_speed_unit": "ms",
        "temperature_unit": "celsius",
        "precipitation_unit": "mm",
        "models": WEATHER_MODEL,
    }

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):

        print(
            f"  API request attempt "
            f"{attempt}/{MAX_RETRIES}"
        )

        try:

            response = session.get(
                API_URL,
                params=params,
                timeout=REQUEST_TIMEOUT,
            )

            # Handle API rate limiting.
            if response.status_code == 429:

                retry_after = response.headers.get(
                    "Retry-After"
                )

                if retry_after and retry_after.isdigit():
                    wait_seconds = int(retry_after)
                else:
                    wait_seconds = min(
                        30 * (2 ** (attempt - 1)),
                        300,
                    )

                if attempt < MAX_RETRIES:
                    print(
                        f"  API rate limit reached. "
                        f"Waiting {wait_seconds} seconds."
                    )
                    time.sleep(wait_seconds)
                    continue

                response.raise_for_status()

            response.raise_for_status()

            payload = response.json()

            if "hourly" not in payload:
                raise ValueError(
                    "API response does not contain hourly data."
                )

            if "time" not in payload["hourly"]:
                raise ValueError(
                    "API response does not contain timestamps."
                )

            weather = pd.DataFrame(payload["hourly"])

            if weather.empty:
                raise ValueError(
                    "API returned an empty weather dataset."
                )

            # -------------------------------------------------
            # IMPORTANT TIMESTAMP FIX
            # -------------------------------------------------
            # API timestamps are already returned in the
            # requested Asia/Kolkata local timezone.
            # Do NOT interpret them as UTC or convert again.

            weather["Time"] = pd.to_datetime(
                weather["time"],
                errors="coerce",
            )

            weather = weather.drop(
                columns=["time"]
            )

            weather.insert(
                0,
                "region",
                region,
            )

            weather["latitude_requested"] = latitude
            weather["longitude_requested"] = longitude
            weather["weather_model"] = WEATHER_MODEL

            weather = weather.dropna(
                subset=["Time"]
            )

            weather = weather.sort_values(
                "Time"
            )

            # Check for duplicate timestamps.
            duplicate_count = int(
                weather["Time"].duplicated().sum()
            )

            if duplicate_count > 0:
                raise ValueError(
                    f"{region} has {duplicate_count} "
                    "duplicate weather timestamps."
                )

            return weather

        except Exception as exc:

            last_error = exc

            print(
                f"  Request failed: {exc}"
            )

            if attempt < MAX_RETRIES:

                wait_seconds = min(
                    15 * (2 ** (attempt - 1)),
                    180,
                )

                print(
                    f"  Retrying in {wait_seconds} seconds..."
                )

                time.sleep(wait_seconds)

    raise RuntimeError(
        f"Could not retrieve weather for {region}: "
        f"{last_error}"
    )


# =========================================================
# 4. BUILD REGIONAL WEATHER DATASET
# =========================================================

def build_weather_dataset(
    scada_start,
    scada_end,
):

    start_date = scada_start.strftime("%Y-%m-%d")
    end_date = scada_end.strftime("%Y-%m-%d")

    all_weather = []
    region_results = []

    with requests.Session() as session:

        session.headers.update({
            "User-Agent": "TrustAwareEnergyDispatch/1.0"
        })

        for index, (region, coordinates) in enumerate(
            REGIONS.items()
        ):

            latitude, longitude = coordinates

            print("\n" + "-" * 60)
            print(f"Fetching historical weather: {region}")
            print(
                f"Coordinates: {latitude}, {longitude}"
            )

            # Wait between region requests, but not before
            # the first request.
            if index > 0:
                print(
                    f"Waiting {REGION_DELAY_SECONDS} seconds "
                    "before next region..."
                )
                time.sleep(REGION_DELAY_SECONDS)

            try:

                weather = fetch_region_weather(
                    session=session,
                    region=region,
                    latitude=latitude,
                    longitude=longitude,
                    start_date=start_date,
                    end_date=end_date,
                )

                all_weather.append(weather)

                print(
                    f"  Retrieved rows: {len(weather):,}"
                )

                print(
                    f"  Actual date range: "
                    f"{weather['Time'].min()} "
                    f"to {weather['Time'].max()}"
                )

                region_results.append({
                    "region": region,
                    "status": "success",
                    "records": int(len(weather)),
                    "duplicate_timestamps": int(
                        weather["Time"].duplicated().sum()
                    ),
                })

            except Exception as exc:

                print(
                    f"  ERROR: {exc}"
                )

                region_results.append({
                    "region": region,
                    "status": "failed",
                    "records": 0,
                    "error": str(exc),
                })

    if not all_weather:

        raise RuntimeError(
            "No regional weather data was retrieved."
        )

    weather_long = pd.concat(
        all_weather,
        ignore_index=True,
    )

    weather_long = weather_long.sort_values(
        ["region", "Time"]
    )

    return weather_long, region_results


# =========================================================
# 5. CONVERT REGIONAL WEATHER TO WIDE FORMAT
# =========================================================

def convert_weather_to_wide(weather_long):

    excluded_columns = [
        "Time",
        "region",
        "latitude_requested",
        "longitude_requested",
        "weather_model",
    ]

    feature_columns = [
        column
        for column in weather_long.columns
        if column not in excluded_columns
    ]

    regional_frames = []

    for region in REGIONS:

        region_data = weather_long.loc[
            weather_long["region"] == region,
            ["Time"] + feature_columns,
        ].copy()

        if region_data.empty:
            print(
                f"WARNING: No weather data for {region}"
            )
            continue

        region_data = region_data.rename(
            columns={
                column: f"{region}__{column}"
                for column in feature_columns
            }
        )

        regional_frames.append(region_data)

    if not regional_frames:

        raise RuntimeError(
            "Could not create regional weather features."
        )

    weather_wide = regional_frames[0]

    for region_data in regional_frames[1:]:

        weather_wide = weather_wide.merge(
            region_data,
            on="Time",
            how="outer",
            validate="one_to_one",
        )

    weather_wide = weather_wide.sort_values(
        "Time"
    )

    if weather_wide["Time"].duplicated().any():

        raise ValueError(
            "Duplicate timestamps found in wide weather dataset."
        )

    return weather_wide, feature_columns


# =========================================================
# 6. MERGE WEATHER WITH SCADA
# =========================================================

def merge_weather_with_scada(
    scada,
    weather_wide,
):

    print("\nMerging weather with SCADA...")

    merged = scada.merge(
        weather_wide,
        on="Time",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    matched_rows = int(
        (merged["_merge"] == "both").sum()
    )

    unmatched_rows = int(
        (merged["_merge"] == "left_only").sum()
    )

    merged = merged.drop(
        columns=["_merge"]
    )

    print(
        f"Matched SCADA rows: {matched_rows:,}"
    )

    print(
        f"Unmatched SCADA rows: {unmatched_rows:,}"
    )

    return merged, matched_rows, unmatched_rows


# =========================================================
# 7. GENERATE COVERAGE REPORT
# =========================================================

def generate_coverage_report(
    weather_long,
    merged,
):

    coverage = {}

    for region in REGIONS:

        region_data = weather_long.loc[
            weather_long["region"] == region
        ]

        region_features = [
            column
            for column in merged.columns
            if column.startswith(f"{region}__")
        ]

        if region_features:

            valid_rows = int(
                merged[region_features]
                .notna()
                .any(axis=1)
                .sum()
            )

        else:

            valid_rows = 0

        coverage[region] = {
            "weather_rows": int(len(region_data)),
            "scada_rows_with_any_weather": valid_rows,
        }

    missing_weather_by_feature = {
        column: int(merged[column].isna().sum())
        for column in merged.columns
        if "__" in column
    }

    return coverage, missing_weather_by_feature


# =========================================================
# 8. MAIN EXECUTION
# =========================================================

def main():

    print("=" * 65)
    print("HISTORICAL WEATHER INTEGRATION AGENT")
    print("=" * 65)

    # -----------------------------------------------------
    # Load SCADA data
    # -----------------------------------------------------

    if not SCADA_FILE.exists():

        raise FileNotFoundError(
            f"SCADA dataset not found: {SCADA_FILE}"
        )

    scada = pd.read_csv(
        SCADA_FILE
    )

    if "Time" not in scada.columns:

        raise ValueError(
            "SCADA dataset does not contain Time column."
        )

    scada["Time"] = pd.to_datetime(
        scada["Time"],
        errors="coerce",
    )

    scada = scada.dropna(
        subset=["Time"]
    ).copy()

    scada = scada.sort_values(
        "Time"
    )

    if scada["Time"].duplicated().any():

        raise ValueError(
            "SCADA contains duplicate timestamps. "
            "Resolve them before weather integration."
        )

    scada_start = scada["Time"].min()
    scada_end = scada["Time"].max()

    print(
        f"\nSCADA rows: {len(scada):,}"
    )

    print(
        f"Start date: {scada_start}"
    )

    print(
        f"End date: {scada_end}"
    )

    print(
        f"Weather model: {WEATHER_MODEL}"
    )

    print(
        f"Regions: {len(REGIONS)}"
    )

    # -----------------------------------------------------
    # Fetch weather
    # -----------------------------------------------------

    weather_long, region_results = (
        build_weather_dataset(
            scada_start,
            scada_end,
        )
    )

    # -----------------------------------------------------
    # Save long regional dataset
    # -----------------------------------------------------

    weather_long_file = (
        OUTPUT_DIR
        / "historical_weather_regions.csv"
    )

    weather_long.to_csv(
        weather_long_file,
        index=False,
    )

    print(
        f"\nSaved regional weather: {weather_long_file}"
    )

    # -----------------------------------------------------
    # Convert to wide format
    # -----------------------------------------------------

    weather_wide, feature_columns = (
        convert_weather_to_wide(
            weather_long
        )
    )

    weather_wide_file = (
        OUTPUT_DIR
        / "historical_weather_wide.csv"
    )

    weather_wide.to_csv(
        weather_wide_file,
        index=False,
    )

    # -----------------------------------------------------
    # Verify timestamp alignment before merge
    # -----------------------------------------------------

    scada_times = set(scada["Time"])
    weather_times = set(weather_wide["Time"])

    common_timestamps = scada_times.intersection(
        weather_times
    )

    print("\nTimestamp validation:")
    print(
        f"SCADA unique timestamps: {len(scada_times):,}"
    )
    print(
        f"Weather unique timestamps: {len(weather_times):,}"
    )
    print(
        f"Common timestamps: {len(common_timestamps):,}"
    )

    if len(common_timestamps) == 0:

        raise RuntimeError(
            "No common timestamps found. "
            "Merged dataset was not created. "
            "Check the timestamp timezone and format."
        )

    # -----------------------------------------------------
    # Merge SCADA and weather
    # -----------------------------------------------------

    merged, matched_rows, unmatched_rows = (
        merge_weather_with_scada(
            scada,
            weather_wide,
        )
    )

    # -----------------------------------------------------
    # Save merged dataset
    # -----------------------------------------------------

    merged_file = (
        OUTPUT_DIR
        / "energy_dataset_hourly_with_weather.csv"
    )

    merged.to_csv(
        merged_file,
        index=False,
    )

    # -----------------------------------------------------
    # Coverage report
    # -----------------------------------------------------

    coverage, missing_weather_by_feature = (
        generate_coverage_report(
            weather_long,
            merged,
        )
    )

    # -----------------------------------------------------
    # Save report
    # -----------------------------------------------------

    successful_regions = sum(
        result["status"] == "success"
        for result in region_results
    )

    failed_regions = sum(
        result["status"] == "failed"
        for result in region_results
    )

    report = {

        "agent": "Historical Weather Integration Agent",

        "weather_source": (
            "Open-Meteo Historical Weather API"
        ),

        "weather_model": WEATHER_MODEL,

        "timezone": TIMEZONE,

        "start_date": str(
            scada_start
        ),

        "end_date": str(
            scada_end
        ),

        "scada_rows": int(
            len(scada)
        ),

        "regional_weather_rows": int(
            len(weather_long)
        ),

        "weather_wide_rows": int(
            len(weather_wide)
        ),

        "merged_rows": int(
            len(merged)
        ),

        "merged_columns": int(
            len(merged.columns)
        ),

        "common_timestamps": int(
            len(common_timestamps)
        ),

        "matched_scada_rows": matched_rows,

        "unmatched_scada_rows": unmatched_rows,

        "successful_regions": successful_regions,

        "failed_regions": failed_regions,

        "regional_coverage": coverage,

        "region_fetch_results": region_results,

        "weather_features": feature_columns,

        "missing_weather_values_by_feature": (
            missing_weather_by_feature
        ),

        "outputs": {

            "regional_weather": str(
                weather_long_file
            ),

            "wide_weather": str(
                weather_wide_file
            ),

            "merged_dataset": str(
                merged_file
            ),

        },

        "limitations": [

            "Six regional coordinates are representative weather proxies.",

            "They are not actual plant-level weather observations.",

            "No regional capacity weighting has been applied.",

            "Missing weather values have not been interpolated.",

            "ERA5 is historical reanalysis data, not an original operational forecast.",

        ],

    }

    report_file = (
        REPORT_DIR
        / "historical_weather_report.json"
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

    # -----------------------------------------------------
    # FINAL SUMMARY
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("HISTORICAL WEATHER INTEGRATION SUMMARY")
    print("=" * 65)

    print(
        f"Successful regions: "
        f"{successful_regions}/{len(REGIONS)}"
    )

    print(
        f"Failed regions: {failed_regions}"
    )

    print(
        f"Regional weather rows: {len(weather_long):,}"
    )

    print(
        f"SCADA rows: {len(scada):,}"
    )

    print(
        f"Common timestamps: {len(common_timestamps):,}"
    )

    print(
        f"Matched SCADA rows: {matched_rows:,}"
    )

    print(
        f"Unmatched SCADA rows: {unmatched_rows:,}"
    )

    print(
        f"Merged dataset rows: {len(merged):,}"
    )

    print(
        f"Merged dataset columns: {len(merged.columns)}"
    )

    print("\nRegional coverage:")

    for region, values in coverage.items():

        print(
            f"  {region}: "
            f"{values['weather_rows']:,} weather rows, "
            f"{values['scada_rows_with_any_weather']:,} "
            "SCADA rows with weather"
        )

    print("\nSaved files:")

    print(
        f"  {weather_long_file}"
    )

    print(
        f"  {weather_wide_file}"
    )

    print(
        f"  {merged_file}"
    )

    print(
        f"  {report_file}"
    )

    print("\nHistorical Weather Integration Agent finished.")


if __name__ == "__main__":
    main()
