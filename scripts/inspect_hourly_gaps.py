
import pandas as pd
from pathlib import Path

file = Path("data/processed/energy_dataset_combined.csv")

df = pd.read_csv(file, parse_dates=["Time"])

report = df[
    df["source_file"].str.contains(
        "January 2024", case=False, na=False
    )
].sort_values("Time")

report["interval"] = report["Time"].diff()

gaps = report[
    report["interval"] > pd.Timedelta(hours=1)
]

print("\nCONSOLIDATED WORKBOOK TIMESTAMP GAPS")
print("=" * 65)

print("Rows:", len(report))
print("Start:", report["Time"].min())
print("End:", report["Time"].max())
print("\nGaps found:", len(gaps))

for _, row in gaps.iterrows():
    previous = report.loc[row.name - 1, "Time"] if row.name > report.index.min() else None
    print(
        f"Previous: {previous} | "
        f"Next: {row['Time']} | "
        f"Interval: {row['interval']}"
    )

print("\nFirst 10 timestamps:")
print(report["Time"].head(10).to_string(index=False))

print("\nLast 10 timestamps:")
print(report["Time"].tail(10).to_string(index=False))
