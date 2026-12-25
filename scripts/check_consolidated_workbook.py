
import pandas as pd
from pathlib import Path

file = Path("data/raw/January 2024- June 2025.xlsx")

print("Checking original consolidated workbook...")
print("=" * 65)

excel = pd.ExcelFile(file)
print("Available sheets:", excel.sheet_names)

df = pd.read_excel(file, sheet_name="Report")

df["Timestamp"] = pd.to_datetime(
    df["Timestamp"], errors="coerce"
)

df = df.dropna(subset=["Timestamp"]).sort_values("Timestamp")

print("\nTotal valid records:", len(df))
print("First timestamp:", df["Timestamp"].min())
print("Last timestamp:", df["Timestamp"].max())

df["month"] = df["Timestamp"].dt.to_period("M")

monthly = df.groupby("month")["Timestamp"].agg(
    first_record="min",
    last_record="max",
    records="count"
)

print("\nMONTHLY COVERAGE")
print("=" * 85)
print(monthly.to_string())

print("\nEXPECTED HOURLY RECORDS VS ACTUAL")
print("=" * 65)

for month, row in monthly.iterrows():
    expected = month.days_in_month * 24
    actual = int(row["records"])

    print(
        f"{month}: "
        f"actual={actual:4d}, "
        f"expected={expected:4d}, "
        f"missing={expected - actual:4d}"
    )
