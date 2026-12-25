
from pathlib import Path
import json
import re
import warnings

import pandas as pd


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
REPORT_DIR = Path("reports")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TIME_COL = "Time"
SOURCE_COL = "source_file"

# Consolidated workbook names mapped to SCADA names.
CONSOLIDATED_MAP = {
    "Timestamp": "Time",
    "Demand (MW)": "NLDC_DEMAND|P",
    "Wind (MW)": "ALL_INDIA_WIND|P",
    "Solar (MW)": "Solar",
    "Total Generation (MW)": "Total",
}


def clean_column_name(value):
    if pd.isna(value):
        return ""

    return str(value).strip()


def load_scada_sheet(path, sheet_name):
    raw = pd.read_excel(
        path,
        sheet_name=sheet_name,
        header=None
    )

    header_row = None

    # Find the row containing SCADA measurement labels.
    for i in range(min(30, len(raw))):
        row = [
            clean_column_name(x)
            for x in raw.iloc[i].tolist()
        ]

        if "NLDC_DEMAND|P" in row:
            header_row = i
            break

    if header_row is None:
        return None

    headers = [
        clean_column_name(x)
        for x in raw.iloc[header_row].tolist()
    ]

    headers[0] = TIME_COL

    # Preserve unnamed columns with unique names.
    used = set()

    for i, name in enumerate(headers):
        if not name:
            name = f"UNNAMED_{i}"

        original = name
        suffix = 1

        while name in used:
            name = f"{original}_{suffix}"
            suffix += 1

        headers[i] = name
        used.add(name)

    df = raw.iloc[header_row + 1:].copy()
    df.columns = headers

    df = df.loc[:, ~df.columns.duplicated()]
    df[TIME_COL] = pd.to_datetime(
        df[TIME_COL], errors="coerce"
    )

    df = df.dropna(subset=[TIME_COL])

    for col in df.columns:
        if col != TIME_COL:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def load_consolidated_sheet(path, sheet_name):
    df = pd.read_excel(path, sheet_name=sheet_name)

    df.columns = [
        clean_column_name(c) for c in df.columns
    ]

    df = df.rename(columns=CONSOLIDATED_MAP)

    if TIME_COL not in df.columns:
        return None

    if "NLDC_DEMAND|P" not in df.columns:
        return None

    df["Time"] = pd.to_datetime(
    df["Time"],
    format="%d-%m-%Y %H:%M:%S",
    errors="coerce"
)

    df = df.dropna(subset=[TIME_COL])

    for col in df.columns:
        if col != TIME_COL:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def is_consolidated_workbook(path):
    return "january 2024" in path.name.lower()


def load_workbook(path):
    excel = pd.ExcelFile(path)

    if is_consolidated_workbook(path):
        for sheet in excel.sheet_names:
            try:
                df = load_consolidated_sheet(path, sheet)

                if df is not None and not df.empty:
                    print(f"Consolidated worksheet: {sheet}")
                    return df
            except Exception as exc:
                print(f"Could not read {sheet}: {exc}")

    else:
        for sheet in excel.sheet_names:
            if sheet.lower().startswith("_"):
                continue

            try:
                df = load_scada_sheet(path, sheet)

                if df is not None and not df.empty:
                    print(f"SCADA worksheet: {sheet}")
                    return df

            except Exception as exc:
                print(f"Could not read {sheet}: {exc}")

    raise ValueError("No valid energy worksheet found")


def main():
    print("=" * 70)
    print("TRUST-AWARE ENERGY DISPATCH")
    print("FULL SCADA DATA INTEGRATION")
    print("=" * 70)

    files = sorted(
        list(RAW_DIR.glob("*.xlsx"))
        + list(RAW_DIR.glob("*.xls"))
    )

    frames = []
    failed = []

    print(f"\nExcel files found: {len(files)}")

    for path in files:
        print(f"\nReading: {path.name}")

        try:
            df = load_workbook(path)

            df[SOURCE_COL] = path.name

            print(f"Loaded rows: {len(df):,}")
            print(f"Columns retained: {len(df.columns)}")
            print(f"Date range: {df[TIME_COL].min()} to {df[TIME_COL].max()}")

            frames.append(df)

        except Exception as exc:
            failed.append({
                "file": path.name,
                "error": str(exc)
            })
            print(f"FAILED: {exc}")

    if not frames:
        raise RuntimeError("No workbooks could be integrated")

    # Union of all measurement columns.
    combined = pd.concat(
        frames,
        ignore_index=True,
        sort=False
    )

    combined = combined.sort_values(
        [TIME_COL, SOURCE_COL]
    ).reset_index(drop=True)

    # Convert numeric columns safely.
    for col in combined.columns:
        if col not in [TIME_COL, SOURCE_COL]:
            combined[col] = pd.to_numeric(
                combined[col], errors="coerce"
            )

    output_file = PROCESSED_DIR / "energy_dataset_full.csv"

    combined.to_csv(output_file, index=False)

    # Source-specific column availability.
    source_columns = {}

    for source, group in combined.groupby(SOURCE_COL):
        source_columns[source] = {
            col: int(group[col].notna().sum())
            for col in combined.columns
            if col not in [TIME_COL, SOURCE_COL]
        }

    # Sampling interval statistics per source.
    sampling = {}

    for source, group in combined.groupby(SOURCE_COL):
        differences = (
            group[TIME_COL]
            .sort_values()
            .diff()
            .dropna()
        )

        sampling[source] = {
            str(k): int(v)
            for k, v in differences.value_counts().items()
        }

    report = {
        "files_found": len(files),
        "files_loaded": len(frames),
        "files_failed": len(failed),
        "total_rows": len(combined),
        "total_columns": len(combined.columns),
        "date_start": str(combined[TIME_COL].min()),
        "date_end": str(combined[TIME_COL].max()),
        "duplicate_timestamp_rows": int(
            combined.duplicated(
                subset=[TIME_COL, SOURCE_COL]
            ).sum()
        ),
        "columns": list(combined.columns),
        "missing_values": {
            col: int(value)
            for col, value in combined.isna().sum().items()
        },
        "source_column_availability": source_columns,
        "sampling_intervals_by_source": sampling,
        "failed_files": failed,
    }

    report_file = REPORT_DIR / "full_integration_report.json"

    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\n" + "=" * 70)
    print("FULL INTEGRATION COMPLETED")
    print("=" * 70)

    print(f"Files loaded: {len(frames)}/{len(files)}")
    print(f"Total rows: {len(combined):,}")
    print(f"Total columns: {len(combined.columns)}")

    print("\nRetained columns:")
    for col in combined.columns:
        print(f" - {col}")

    print(f"\nDataset: {output_file}")
    print(f"Report: {report_file}")

    if failed:
        print("\nFailed files:")
        for item in failed:
            print(item)


if __name__ == "__main__":
    main()
