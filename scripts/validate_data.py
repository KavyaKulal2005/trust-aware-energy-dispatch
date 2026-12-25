
from pathlib import Path
import json

import pandas as pd


INPUT_FILE = Path("data/processed/energy_dataset_combined.csv")
REPORT_DIR = Path("reports")

TIME_COL = "Time"
SOURCE_COL = "source_file"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 65)
    print("TRUST-AWARE ENERGY DISPATCH")
    print("DATA VALIDATION")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

    print("\nLoading combined dataset...")
    df = pd.read_csv(INPUT_FILE, parse_dates=[TIME_COL])

    required = [TIME_COL, SOURCE_COL, "NLDC_DEMAND|P"]
    missing_columns = [c for c in required if c not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df = df.sort_values([SOURCE_COL, TIME_COL]).reset_index(drop=True)

    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    report = {
        "file": str(INPUT_FILE),
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "date_start": str(df[TIME_COL].min()),
        "date_end": str(df[TIME_COL].max()),
        "source_files": int(df[SOURCE_COL].nunique()),
        "global_duplicate_timestamps": int(
            df.duplicated(subset=[TIME_COL]).sum()
        ),
        "missing_values": {
            col: int(count)
            for col, count in df.isna().sum().items()
        },
        "numeric_checks": {},
        "source_analysis": {},
    }

    # Numeric data quality checks
    for col in numeric_cols:
        values = df[col]

        report["numeric_checks"][col] = {
            "minimum": float(values.min()) if values.notna().any() else None,
            "maximum": float(values.max()) if values.notna().any() else None,
            "mean": float(values.mean()) if values.notna().any() else None,
            "negative_values": int((values < 0).sum()),
            "zero_values": int((values == 0).sum()),
            "infinite_values": int(
                values.isin([float("inf"), float("-inf")]).sum()
            ),
        }

    frequency_rows = []

    # Analyze each workbook independently
    for source, group in df.groupby(SOURCE_COL, sort=True):
        timestamps = group[TIME_COL].sort_values().reset_index(drop=True)
        differences = timestamps.diff().dropna()

        if differences.empty:
            expected_interval = None
            interval_counts = {}
            gap_count = 0
            maximum_gap = None
        else:
            counts = differences.value_counts().sort_values(ascending=False)

            expected_interval = str(counts.index[0])
            interval_counts = {
                str(interval): int(count)
                for interval, count in counts.items()
            }

            expected = counts.index[0]
            gaps = differences[differences > expected]

            gap_count = int(len(gaps))
            maximum_gap = str(differences.max())

        out_of_order = int(
            (group[TIME_COL].diff().dropna() < pd.Timedelta(0)).sum()
        )

        source_report = {
            "rows": int(len(group)),
            "date_start": str(timestamps.min()),
            "date_end": str(timestamps.max()),
            "expected_interval": expected_interval,
            "interval_counts": interval_counts,
            "internal_gaps": gap_count,
            "maximum_interval": maximum_gap,
            "duplicate_timestamps": int(
                group.duplicated(subset=[TIME_COL]).sum()
            ),
            "out_of_order_timestamps": out_of_order,
        }

        report["source_analysis"][str(source)] = source_report

        frequency_rows.append({
            "source_file": str(source),
            "rows": int(len(group)),
            "start": str(timestamps.min()),
            "end": str(timestamps.max()),
            "expected_interval": expected_interval,
            "internal_gaps": gap_count,
            "maximum_interval": maximum_gap,
        })

        print(
            f"{source}: {len(group):,} rows | "
            f"cadence={expected_interval} | gaps={gap_count}"
        )

    # Save detailed report
    report_path = REPORT_DIR / "data_validation_report.json"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    frequency_path = REPORT_DIR / "sampling_frequency_by_source.csv"

    pd.DataFrame(frequency_rows).to_csv(
        frequency_path, index=False
    )

    print("\n" + "=" * 65)
    print("VALIDATION COMPLETED")
    print("=" * 65)

    print(f"Total rows: {len(df):,}")
    print(f"Source files: {df[SOURCE_COL].nunique()}")
    print(
        "Global duplicate timestamps:",
        report["global_duplicate_timestamps"]
    )
    print(f"Date range: {df[TIME_COL].min()} to {df[TIME_COL].max()}")
    print(f"\nDetailed report: {report_path}")
    print(f"Frequency report: {frequency_path}")

    print("\nIMPORTANT:")
    print("Review internal gaps and source frequencies before resampling.")
    print("Do not combine 10-second, 5-minute and hourly data directly.")


if __name__ == "__main__":
    main()
