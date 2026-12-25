
from pathlib import Path
import json

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "energy_dataset_hourly_rebuilt_with_weather.csv"
)

OUTPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "solar_training_data_cleaned.csv"
)

REPORT_FILE = (
    ROOT
    / "reports"
    / "solar_data_quality_report.json"
)


# ============================================================
# 2. QUALITY CONFIGURATION
# ============================================================

VALID_SOURCE_FREQUENCIES = [
    "10s",
    "300s",
    "3600s",
]

NIGHT_HOURS = [
    0, 1, 2, 3, 4, 5,
    20, 21, 22, 23,
]

NIGHT_SOLAR_THRESHOLD_MW = 1000.0

INCIDENT_START = pd.Timestamp("2024-04-24 18:00:00")
INCIDENT_END = pd.Timestamp("2024-04-25 05:00:00")


# ============================================================
# 3. LOAD DATA
# ============================================================

print("=" * 65)
print("SOLAR TRAINING DATA QUALITY PIPELINE")
print("=" * 65)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input dataset not found: {INPUT_FILE}"
    )

df = pd.read_csv(
    INPUT_FILE,
    low_memory=False,
)

if "Time" not in df.columns or "Solar" not in df.columns:
    raise ValueError(
        "Required columns Time and Solar are missing."
    )

df["Time"] = pd.to_datetime(
    df["Time"],
    errors="coerce",
)

df["Solar"] = pd.to_numeric(
    df["Solar"],
    errors="coerce",
)

print(f"Input records: {len(df):,}")


# ============================================================
# 4. INITIALIZE QUALITY FLAGS
# ============================================================

df["solar_quality_flag"] = "ACCEPTED"

df["solar_training_eligible"] = True

# Preserve original measurements.
df["Solar_original"] = df["Solar"]


# ============================================================
# 5. PRIORITY 1: REFERENCE-ONLY SOURCES
# ============================================================

# These records must never enter model training.
# Assign this classification first so other anomaly
# checks cannot overwrite it.

reference_mask = pd.Series(
    False,
    index=df.index,
)

if "source_sampling_frequency" in df.columns:

    reference_mask = ~df[
        "source_sampling_frequency"
    ].isin(VALID_SOURCE_FREQUENCIES)

    df.loc[
        reference_mask,
        "solar_quality_flag",
    ] = "REFERENCE_ONLY_SOURCE"

    df.loc[
        reference_mask,
        "solar_training_eligible",
    ] = False


# ============================================================
# 6. PRIORITY 2: INVALID TIMESTAMPS
# ============================================================

invalid_time = df["Time"].isna()

mask = (
    invalid_time
    & ~reference_mask
)

df.loc[
    mask,
    "solar_quality_flag",
] = "INVALID_TIMESTAMP"

df.loc[
    mask,
    "solar_training_eligible",
] = False


# ============================================================
# 7. PRIORITY 3: MISSING SOLAR
# ============================================================

missing_solar = df["Solar"].isna()

mask = (
    missing_solar
    & ~reference_mask
)

df.loc[
    mask,
    "solar_quality_flag",
] = "MISSING_SOLAR"

df.loc[
    mask,
    "solar_training_eligible",
] = False


# ============================================================
# 8. PRIORITY 4: NEGATIVE SOLAR
# ============================================================

negative_solar = (
    df["Solar"].notna()
    & (df["Solar"] < 0)
)

mask = (
    negative_solar
    & ~reference_mask
)

df.loc[
    mask,
    "solar_quality_flag",
] = "NEGATIVE_SOLAR"

df.loc[
    mask,
    "solar_training_eligible",
] = False


# ============================================================
# 9. PRIORITY 5: SUSPICIOUS NIGHTTIME SOLAR
# ============================================================

night_mask = (
    df["Time"].dt.hour.isin(NIGHT_HOURS)
    & df["Solar"].notna()
    & (df["Solar"] > NIGHT_SOLAR_THRESHOLD_MW)
)

mask = (
    night_mask
    & ~reference_mask
    & ~negative_solar
    & ~missing_solar
    & ~invalid_time
)

df.loc[
    mask,
    "solar_quality_flag",
] = "SUSPECT_NIGHTTIME_SOLAR"

df.loc[
    mask,
    "solar_training_eligible",
] = False


# ============================================================
# 10. PRIORITY 6: APRIL 2024 SOURCE INCIDENT
# ============================================================

incident_mask = (
    df["Time"].between(
        INCIDENT_START,
        INCIDENT_END,
        inclusive="both",
    )
)

mask = (
    incident_mask
    & ~reference_mask
    & ~negative_solar
    & ~missing_solar
    & ~invalid_time
)

df.loc[
    mask,
    "solar_quality_flag",
] = "SOURCE_QUALITY_INCIDENT_2024_04_24"

df.loc[
    mask,
    "solar_training_eligible",
] = False


# ============================================================
# 11. CREATE CLEAN SOLAR TARGET
# ============================================================

# Original Solar and Solar_original remain unchanged.
# Excluded observations become NaN in Solar_clean.
# No zero-filling or interpolation is performed.

df["Solar_clean"] = df["Solar"].where(
    df["solar_training_eligible"]
)


# ============================================================
# 12. QUALITY COUNTS
# ============================================================

quality_counts = (
    df["solar_quality_flag"]
    .value_counts(dropna=False)
    .to_dict()
)

eligible = df[
    df["solar_training_eligible"]
].copy()

excluded = df[
    ~df["solar_training_eligible"]
].copy()


# ============================================================
# 13. SOURCE AND YEAR DIAGNOSTICS
# ============================================================

source_counts = {}

if "source_sampling_frequency" in df.columns:

    source_counts = {
        str(key): int(value)
        for key, value in (
            df["source_sampling_frequency"]
            .value_counts(dropna=False)
            .to_dict()
            .items()
        )
    }

year_counts = {}

valid_dates = df["Time"].notna()

if valid_dates.any():

    year_counts = {
        str(year): {
            str(flag): int(count)
            for flag, count in counts.items()
        }
        for year, counts in (
            df.loc[valid_dates]
            .assign(year=df.loc[valid_dates, "Time"].dt.year)
            .groupby("year")["solar_quality_flag"]
            .value_counts()
            .unstack(fill_value=0)
            .iterrows()
        )
    }


# ============================================================
# 14. CREATE REPORT
# ============================================================

report = {
    "status": "COMPLETED",

    "input_file": str(INPUT_FILE),

    "output_file": str(OUTPUT_FILE),

    "total_records": int(len(df)),

    "eligible_records": int(len(eligible)),

    "excluded_records": int(len(excluded)),

    "quality_flag_counts": {
        str(key): int(value)
        for key, value in quality_counts.items()
    },

    "source_frequency_counts": source_counts,

    "yearly_quality_counts": year_counts,

    "nighttime_screening": {
        "hours": NIGHT_HOURS,
        "threshold_mw": NIGHT_SOLAR_THRESHOLD_MW,
        "excluded_records": int(
            (
                df["solar_quality_flag"]
                == "SUSPECT_NIGHTTIME_SOLAR"
            ).sum()
        ),
    },

    "source_incident": {
        "start": str(INCIDENT_START),
        "end": str(INCIDENT_END),
        "excluded_records": int(
            (
                df["solar_quality_flag"]
                == "SOURCE_QUALITY_INCIDENT_2024_04_24"
            ).sum()
        ),
    },

    "eligible_date_range": {
        "start": (
            str(eligible["Time"].min())
            if not eligible.empty
            else None
        ),

        "end": (
            str(eligible["Time"].max())
            if not eligible.empty
            else None
        ),
    },

    "eligible_solar_statistics": (
        eligible["Solar_clean"]
        .describe()
        .to_dict()
        if not eligible.empty
        else {}
    ),

    "original_values_preserved": True,

    "zero_filling_performed": False,

    "interpolation_performed": False,

    "reference_only_priority": True,
}


# ============================================================
# 15. SAVE OUTPUTS
# ============================================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True,
)

REPORT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True,
)

df.to_csv(
    OUTPUT_FILE,
    index=False,
)

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        report,
        file,
        indent=4,
        default=str,
    )


# ============================================================
# 16. DISPLAY RESULTS
# ============================================================

print("\nQUALITY FLAG COUNTS")

for reason, count in quality_counts.items():
    print(f"{reason}: {count:,}")

print("\nTRAINING DATA SUMMARY")

print(f"Total records:       {len(df):,}")

print(f"Eligible records:    {len(eligible):,}")

print(f"Excluded records:    {len(excluded):,}")

print("\nELIGIBLE SOLAR STATISTICS")

if not eligible.empty:
    print(
        eligible["Solar_clean"]
        .describe()
        .round(2)
        .to_string()
    )

print("\nOUTPUT FILES")

print(OUTPUT_FILE)

print(REPORT_FILE)

print("\nSolar cleaning completed successfully.")

print("Original solar measurements preserved.")

print("No missing values filled with zero.")

print("No interpolation performed.")
