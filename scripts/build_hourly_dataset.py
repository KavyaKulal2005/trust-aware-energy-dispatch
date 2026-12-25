
from pathlib import Path
import json
import logging

import numpy as np
import pandas as pd


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

FULL_DATA_FILE = DATA_DIR / "energy_dataset_full.csv"

# Existing file is used only to recover records after June 24, 2025.
REFERENCE_HOURLY_FILE = (
    DATA_DIR / "energy_dataset_hourly_with_weather.csv"
)

SOLAR_AUDIT_FILE = REPORT_DIR / "solar_source_anomaly_audit.csv"

# New output: does not overwrite existing datasets.
OUTPUT_FILE = DATA_DIR / "energy_dataset_hourly_rebuilt.csv"

REPORT_FILE = REPORT_DIR / "hourly_rebuild_report.json"

LOG_FILE = REPORT_DIR / "hourly_rebuild.log"


# ============================================================
# DATA CONFIGURATION
# ============================================================

TIME_COLUMN = "Time"
SOURCE_COLUMN = "source_file"

NUMERIC_COLUMNS = [
    "TOTAL_THM_ONLY|P",
    "TOTAL_NLDC_HYD|P",
    "TOTAL_NLDC_GAS|P",
    "TOTAL_NLDC_NPC|P",
    "ALL_INDIA_WIND|P",
    "ALL_IND_SOLAR|P",
    "Solar",
    "Solar+Wind",
    "Total",
    "NLDC_DEMAND|P",
    "INTRA_SYSTEM_INTERTIA|P",
    "ER_Total_Inertia|P",
    "SYS_IN|P",
    "SPARE 05",
    "Wind+Solar",
]

POWER_COLUMNS = [
    "TOTAL_THM_ONLY|P",
    "TOTAL_NLDC_HYD|P",
    "TOTAL_NLDC_GAS|P",
    "TOTAL_NLDC_NPC|P",
    "ALL_INDIA_WIND|P",
    "ALL_IND_SOLAR|P",
    "Solar",
    "Solar+Wind",
    "Total",
    "NLDC_DEMAND|P",
]

EXPECTED_INTERVALS_SECONDS = {
    10: 360,
    300: 12,
    3600: 1,
}

# Only these verified audit records are flagged.
EXPECTED_SOLAR_ANOMALIES = 48


# ============================================================
# LOGGING
# ============================================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger("HOURLY DATA REBUILD")


# ============================================================
# HELPERS
# ============================================================

def require_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def load_source_data():
    require_file(FULL_DATA_FILE)

    logger.info("Loading mixed-frequency source dataset.")

    header = pd.read_csv(FULL_DATA_FILE, nrows=0).columns.tolist()

    required = [TIME_COLUMN, SOURCE_COLUMN]

    for col in required:
        if col not in header:
            raise ValueError(f"Missing required column: {col}")

    selected_columns = (
        required
        + [c for c in NUMERIC_COLUMNS if c in header]
    )

    df = pd.read_csv(
        FULL_DATA_FILE,
        usecols=selected_columns,
        low_memory=False,
    )

    df[TIME_COLUMN] = pd.to_datetime(
        df[TIME_COLUMN],
        errors="coerce",
    )

    invalid_times = int(df[TIME_COLUMN].isna().sum())

    if invalid_times:
        logger.warning(
            "Dropping %s rows with invalid timestamps.",
            invalid_times,
        )

        df = df.dropna(subset=[TIME_COLUMN])

    df[SOURCE_COLUMN] = (
        df[SOURCE_COLUMN]
        .fillna("UNKNOWN_SOURCE")
        .astype(str)
    )

    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce",
            )

    if df.empty:
        raise ValueError("The source dataset contains no valid records.")

    logger.info("Loaded %s source records.", len(df))

    return df


def detect_source_frequency(group, source_name):
    times = (
        group[TIME_COLUMN]
        .sort_values()
        .drop_duplicates()
    )

    if len(times) < 2:
        raise ValueError(
            f"Not enough timestamps to identify frequency: {source_name}"
        )

    intervals = times.diff().dropna()

    interval_seconds = (
        intervals.dt.total_seconds()
        .mode()
        .iloc[0]
    )

    interval_seconds = int(round(interval_seconds))

    if interval_seconds not in EXPECTED_INTERVALS_SECONDS:
        raise ValueError(
            f"Unsupported sampling interval for {source_name}: "
            f"{interval_seconds} seconds"
        )

    expected_samples = EXPECTED_INTERVALS_SECONDS[
        interval_seconds
    ]

    return interval_seconds, expected_samples


def aggregate_one_source(source_name, group):
    logger.info("Processing source: %s", source_name)

    group = group.sort_values(TIME_COLUMN).copy()

    if group[TIME_COLUMN].duplicated().any():
        raise ValueError(
            f"Duplicate timestamps found inside source: {source_name}"
        )

    interval_seconds, expected_samples = (
        detect_source_frequency(group, source_name)
    )

    numeric_columns = [
        col for col in NUMERIC_COLUMNS
        if col in group.columns
    ]

    # --------------------------------------------------------
    # Already-hourly records:
    # Preserve values directly; do not average them again.
    # --------------------------------------------------------

    if interval_seconds == 3600:

        if not (
            (group[TIME_COLUMN].dt.minute == 0).all()
            and (group[TIME_COLUMN].dt.second == 0).all()
        ):
            raise ValueError(
                f"Hourly source contains non-hourly timestamps: {source_name}"
            )

        hourly = group[
            [TIME_COLUMN] + numeric_columns
        ].copy()

        hourly["samples_in_hour"] = 1
        hourly["expected_samples_per_hour"] = 1
        hourly["coverage_ratio"] = 1.0

    # --------------------------------------------------------
    # Sub-hourly sources:
    # Group each source independently by its local hour.
    # --------------------------------------------------------

    else:

        group["_hour"] = group[TIME_COLUMN].dt.floor("h")

        grouped = group.groupby(
            "_hour",
            sort=True,
        )

        hourly_values = grouped[numeric_columns].mean()

        sample_counts = grouped.size()

        hourly = hourly_values.reset_index()
        hourly = hourly.rename(columns={"_hour": TIME_COLUMN})

        hourly["samples_in_hour"] = (
            sample_counts.to_numpy()
        )

        hourly["expected_samples_per_hour"] = (
            expected_samples
        )

        hourly["coverage_ratio"] = (
            hourly["samples_in_hour"]
            / expected_samples
        )

    hourly[SOURCE_COLUMN] = source_name

    hourly["source_sampling_frequency"] = (
        f"{interval_seconds}s"
    )

    logger.info(
        "%s | frequency=%ss | source rows=%s | hourly rows=%s",
        source_name,
        interval_seconds,
        len(group),
        len(hourly),
    )

    return hourly, {
        "source_file": source_name,
        "source_rows": int(len(group)),
        "sampling_interval_seconds": interval_seconds,
        "expected_samples_per_hour": expected_samples,
        "hourly_records": int(len(hourly)),
        "start": str(group[TIME_COLUMN].min()),
        "end": str(group[TIME_COLUMN].max()),
    }


# ============================================================
# BUILD HOURLY DATA FROM ALL SOURCE FILES
# ============================================================

def build_source_hourly_data(df):

    hourly_frames = []
    source_reports = []

    sources = list(df[SOURCE_COLUMN].unique())

    logger.info("Processing %s source files.", len(sources))

    for source_name, group in df.groupby(
        SOURCE_COLUMN,
        sort=True,
    ):

        hourly, source_report = aggregate_one_source(
            source_name,
            group,
        )

        hourly_frames.append(hourly)
        source_reports.append(source_report)

    if not hourly_frames:
        raise ValueError("No hourly source records were generated.")

    combined = pd.concat(
        hourly_frames,
        ignore_index=True,
        sort=False,
    )

    return combined, source_reports


# ============================================================
# RECOVER LATER RECORDS FROM EXISTING HOURLY REFERENCE
# ============================================================

def append_reference_tail(combined):

    require_file(REFERENCE_HOURLY_FILE)

    logger.info(
        "Checking existing hourly reference for later records."
    )

    reference_header = pd.read_csv(
        REFERENCE_HOURLY_FILE,
        nrows=0,
    ).columns.tolist()

    selected = [
        TIME_COLUMN,
        *[
            col for col in NUMERIC_COLUMNS
            if col in reference_header
        ],
    ]

    if SOURCE_COLUMN in reference_header:
        selected.append(SOURCE_COLUMN)

    reference = pd.read_csv(
        REFERENCE_HOURLY_FILE,
        usecols=selected,
        low_memory=False,
    )

    reference[TIME_COLUMN] = pd.to_datetime(
        reference[TIME_COLUMN],
        errors="coerce",
    )

    reference = reference.dropna(subset=[TIME_COLUMN])

    source_end = combined[TIME_COLUMN].max()

    # Only append records strictly after the latest source timestamp.
    tail = reference.loc[
        reference[TIME_COLUMN] > source_end
    ].copy()

    if tail.empty:
        logger.info("No later reference records to append.")
        return combined, 0

    if tail[TIME_COLUMN].duplicated().any():
        raise ValueError(
            "Duplicate timestamps found in the reference tail."
        )

    for col in NUMERIC_COLUMNS:
        if col not in tail.columns:
            tail[col] = np.nan

        tail[col] = pd.to_numeric(
            tail[col],
            errors="coerce",
        )

    if SOURCE_COLUMN not in tail.columns:
        tail[SOURCE_COLUMN] = "existing_hourly_reference_tail"
    else:
        tail[SOURCE_COLUMN] = (
            tail[SOURCE_COLUMN]
            .fillna("existing_hourly_reference_tail")
        )

    tail["samples_in_hour"] = 1
    tail["expected_samples_per_hour"] = 1
    tail["coverage_ratio"] = 1.0
    tail["source_sampling_frequency"] = "1h_reference"

    logger.info(
        "Appending %s later reference records: %s to %s",
        len(tail),
        tail[TIME_COLUMN].min(),
        tail[TIME_COLUMN].max(),
    )

    combined = pd.concat(
        [combined, tail],
        ignore_index=True,
        sort=False,
    )

    return combined, int(len(tail))


# ============================================================
# SOLAR ANOMALY HANDLING
# ============================================================

def apply_solar_anomaly_audit(df):

    require_file(SOLAR_AUDIT_FILE)

    audit = pd.read_csv(SOLAR_AUDIT_FILE)

    if "Timestamp" not in audit.columns:
        raise ValueError(
            "Solar audit does not contain a Timestamp column."
        )

    audit["Timestamp"] = pd.to_datetime(
        audit["Timestamp"],
        errors="coerce",
    )

    audit = audit.dropna(subset=["Timestamp"])

    audit_times = set(audit["Timestamp"].tolist())

    # Preserve original aggregated readings.
    if "Solar" in df.columns:
        df["Solar_raw"] = df["Solar"].copy()

    if "ALL_IND_SOLAR|P" in df.columns:
        df["ALL_IND_SOLAR_raw"] = (
            df["ALL_IND_SOLAR|P"].copy()
        )

    df["solar_anomaly_flag"] = (
        df[TIME_COLUMN].isin(audit_times)
    )

    reason_map = {}

    if "anomaly_reason" in audit.columns:
        reason_map = dict(
            zip(
                audit["Timestamp"],
                audit["anomaly_reason"],
            )
        )

    df["solar_anomaly_reason"] = (
        df[TIME_COLUMN].map(reason_map)
    )

    matched = int(df["solar_anomaly_flag"].sum())
    unmatched = sorted(audit_times - set(df[TIME_COLUMN]))

    logger.info(
        "Solar audit timestamps=%s | matched=%s | unmatched=%s",
        len(audit_times),
        matched,
        len(unmatched),
    )

    if matched != EXPECTED_SOLAR_ANOMALIES:
        logger.warning(
            "Expected %s matched anomalies, found %s. "
            "Review the audit timestamps before model training.",
            EXPECTED_SOLAR_ANOMALIES,
            matched,
        )

    # Do not delete raw values.
    # Mark suspect values missing in cleaned model columns.
    anomaly_mask = df["solar_anomaly_flag"]

    if "Solar" in df.columns:
        df.loc[anomaly_mask, "Solar"] = np.nan

    if "ALL_IND_SOLAR|P" in df.columns:
        df.loc[anomaly_mask, "ALL_IND_SOLAR|P"] = np.nan

    return df, {
        "audit_records": int(len(audit_times)),
        "matched_records": matched,
        "unmatched_timestamps": [
            str(value) for value in unmatched
        ],
        "raw_solar_values_preserved": True,
        "clean_solar_values_marked_missing": matched,
    }


# ============================================================
# VALIDATION
# ============================================================

def validate_hourly_dataset(df):

    df = df.sort_values(TIME_COLUMN).reset_index(drop=True)

    if df[TIME_COLUMN].duplicated().any():

        duplicates = df.loc[
            df[TIME_COLUMN].duplicated(keep=False),
            [TIME_COLUMN, SOURCE_COLUMN],
        ]

        raise ValueError(
            "Duplicate hourly timestamps found. "
            "The script will not silently merge overlapping sources.\n"
            + duplicates.head(20).to_string(index=False)
        )

    intervals = df[TIME_COLUMN].diff().dropna()

    missing_hours = int(
        sum(
            max(
                int(interval.total_seconds() // 3600) - 1,
                0,
            )
            for interval in intervals
            if interval.total_seconds() > 3600
        )
    )

    irregular_intervals = int(
        (
            intervals.dt.total_seconds() % 3600 != 0
        ).sum()
    )

    if irregular_intervals:
        raise ValueError(
            f"{irregular_intervals} timestamps are not aligned "
            "to hourly intervals."
        )

    if "coverage_ratio" in df.columns:
        low_coverage = int(
            (df["coverage_ratio"] < 0.90).sum()
        )
    else:
        low_coverage = 0

    critical_missing = {}

    for col in [
        "NLDC_DEMAND|P",
        "ALL_INDIA_WIND|P",
        "Solar",
    ]:
        if col in df.columns:
            critical_missing[col] = int(
                df[col].isna().sum()
            )

    report = {
        "records": int(len(df)),
        "unique_timestamps": int(df[TIME_COLUMN].nunique()),
        "start": str(df[TIME_COLUMN].min()),
        "end": str(df[TIME_COLUMN].max()),
        "duplicate_timestamps": 0,
        "missing_hour_intervals": missing_hours,
        "irregular_hourly_intervals": irregular_intervals,
        "records_below_90_percent_sample_coverage": low_coverage,
        "critical_column_missing_values": critical_missing,
        "solar_anomaly_records": int(
            df["solar_anomaly_flag"].sum()
        ),
        "solar_raw_column_available": (
            "Solar_raw" in df.columns
        ),
    }

    return df, report


# ============================================================
# MAIN
# ============================================================

def main():

    logger.info("=" * 70)
    logger.info("HOURLY DATASET REBUILD")
    logger.info("=" * 70)

    # 1. Load mixed-frequency data.
    source_data = load_source_data()

    # 2. Aggregate every source independently.
    hourly, source_reports = build_source_hourly_data(
        source_data
    )

    del source_data

    # 3. Recover later records from existing reference.
    hourly, appended_reference_rows = append_reference_tail(
        hourly
    )

    # 4. Ensure all expected numeric columns exist.
    for col in NUMERIC_COLUMNS:
        if col not in hourly.columns:
            hourly[col] = np.nan

    # 5. Preserve raw solar and flag audited anomalies.
    hourly, anomaly_report = apply_solar_anomaly_audit(
        hourly
    )

    # 6. Validate timestamps and coverage.
    hourly, validation_report = validate_hourly_dataset(
        hourly
    )

    # 7. Save the separate rebuilt dataset.
    hourly.to_csv(
        OUTPUT_FILE,
        index=False,
        date_format="%Y-%m-%d %H:%M:%S",
    )

    report = {
        "agent": "Hourly Dataset Rebuild",
        "status": "COMPLETED",
        "input_file": str(FULL_DATA_FILE),
        "reference_file": str(REFERENCE_HOURLY_FILE),
        "output_file": str(OUTPUT_FILE),
        "appended_reference_rows": appended_reference_rows,
        "aggregation_method": (
            "Per-source hourly arithmetic mean for sub-hourly "
            "measurements; already-hourly values preserved."
        ),
        "power_measurement_note": (
            "Hourly means represent average measured power, "
            "not hourly energy."
        ),
        "missing_values_policy": (
            "No interpolation or zero filling performed."
        ),
        "solar_anomaly_handling": anomaly_report,
        "validation": validation_report,
        "source_reports": source_reports,
    }

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.info("=" * 70)
    logger.info("HOURLY REBUILD COMPLETED")
    logger.info("Output: %s", OUTPUT_FILE)
    logger.info("Rows: %s", len(hourly))
    logger.info(
        "Date range: %s to %s",
        hourly[TIME_COLUMN].min(),
        hourly[TIME_COLUMN].max(),
    )
    logger.info(
        "Missing hourly intervals: %s",
        validation_report["missing_hour_intervals"],
    )
    logger.info(
        "Flagged solar anomalies: %s",
        anomaly_report["matched_records"],
    )
    logger.info("Report: %s", REPORT_FILE)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
