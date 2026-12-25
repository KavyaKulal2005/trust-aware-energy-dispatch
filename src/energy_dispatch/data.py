
from pathlib import Path
import pandas as pd


def _read_scada_excel(file_path, sheet_name="Sheet1"):
    """
    Read SCADA Excel files.

    Row 1: technical column identifiers
    Row 2: descriptive measurement names
    Row 3 onward: actual observations
    """

    raw = pd.read_excel(
        file_path,
        sheet_name=sheet_name,
        header=None,
        engine="openpyxl"
    )

    if len(raw) < 3:
        raise ValueError(
            f"Excel file has insufficient data: {file_path.name}"
        )

    technical_names = raw.iloc[0].tolist()
    descriptive_names = raw.iloc[1].tolist()

    columns = []

    for index, (technical, descriptive) in enumerate(
        zip(technical_names, descriptive_names)
    ):
        if pd.notna(descriptive):
            name = str(descriptive).strip()
        elif pd.notna(technical):
            name = str(technical).strip()
        else:
            name = f"unnamed_{index}"

        columns.append(name)

    # Actual observations start from Excel row 3
    df = raw.iloc[2:].copy()
    df.columns = columns
    df = df.reset_index(drop=True)

    # Remove completely empty columns
    df = df.dropna(axis=1, how="all")

    return df


def load_dataset(
    path,
    timestamp_col,
    demand_col,
    sheet_name="Sheet1"
):
    """
    Load one Excel/CSV file or combine all monthly Excel files
    from a directory.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset path not found: {path}"
        )

    if path.is_dir():

        files = sorted(path.glob("*.xlsx"))

        if not files:
            raise FileNotFoundError(
                f"No Excel files found in: {path}"
            )

        frames = []

        for file_path in files:
            print(f"Reading: {file_path.name}")

            df = _read_scada_excel(
                file_path,
                sheet_name
            )

            frames.append(df)

        combined = pd.concat(
            frames,
            ignore_index=True
        )

    elif path.suffix.lower() == ".xlsx":

        combined = _read_scada_excel(
            path,
            sheet_name
        )

    elif path.suffix.lower() == ".csv":

        combined = pd.read_csv(path)

    else:
        raise ValueError(
            "Supported formats are CSV and XLSX."
        )

    # Validate configured columns
    required = [timestamp_col, demand_col]

    missing = [
        col for col in required
        if col not in combined.columns
    ]

    if missing:
        raise ValueError(
            f"Missing configured columns: {missing}. "
            f"Available columns: {list(combined.columns)}"
        )

    # Parse timestamps
    combined[timestamp_col] = pd.to_datetime(
        combined[timestamp_col],
        errors="coerce"
    )

    # Convert measurement columns to numeric where possible
    for col in combined.columns:
        if col != timestamp_col:
            combined[col] = pd.to_numeric(
                combined[col],
                errors="coerce"
            )

    # Remove invalid timestamps and demand values
    combined = combined.dropna(
        subset=[timestamp_col, demand_col]
    )

    # Chronological sorting
    combined = combined.sort_values(
        timestamp_col
    )

    # Remove duplicate timestamps
    duplicate_count = combined.duplicated(
        subset=[timestamp_col]
    ).sum()

    if duplicate_count:
        print(
            f"Warning: Removing {duplicate_count} "
            "duplicate timestamps."
        )

    combined = combined.drop_duplicates(
        subset=[timestamp_col],
        keep="first"
    )

    combined = combined.reset_index(drop=True)

    if combined.empty:
        raise ValueError(
            "No valid observations remain after cleaning."
        )

    print("\nDataset loading completed.")
    print("Total records:", len(combined))
    print("Total columns:", len(combined.columns))
    print("Duplicate timestamps removed:", duplicate_count)

    return combined


def chronological_split(
    df,
    train_fraction=0.70,
    calibration_fraction=0.15
):
    """
    Split data chronologically into train,
    calibration and test partitions.
    """

    n = len(df)

    a = int(n * train_fraction)

    b = int(
        n * (train_fraction + calibration_fraction)
    )

    if a < 10 or b <= a or n - b < 1:
        raise ValueError(
            "Not enough rows for requested chronological split."
        )

    train = df.iloc[:a].copy()
    calibration = df.iloc[a:b].copy()
    test = df.iloc[b:].copy()

    return train, calibration, test
