
import yaml
import pandas as pd

from energy_dispatch.data import load_dataset

with open("configs/project.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

d = cfg["data"]

df = load_dataset(
    d["file"],
    d["timestamp_col"],
    d["demand_col"],
    d.get("sheet_name", "Sheet1")
)

solar = "ALL_IND_SOLAR|P"
timestamp = d["timestamp_col"]

# Find negative solar observations
negative = df[df[solar] < 0].copy()

print("\n========== SOLAR ANOMALY SUMMARY ==========")
print("Negative observations:", len(negative))
print("Minimum solar value:", df[solar].min())
print("Maximum solar value:", df[solar].max())

print("\n========== NEGATIVE SOLAR RECORDS ==========")

columns = [
    timestamp,
    solar,
    "Solar",
    "Solar+Wind",
    "NLDC_DEMAND|P"
]

print(negative[columns].to_string(index=False))

# Examine surrounding measurements
if not negative.empty:
    first_time = negative[timestamp].min()
    last_time = negative[timestamp].max()

    context = df[
        (df[timestamp] >= first_time - pd.Timedelta(minutes=2))
        & (df[timestamp] <= last_time + pd.Timedelta(minutes=2))
    ]

    context.to_csv(
        "reports/solar_anomaly_context.csv",
        index=False
    )

    print("\nSaved reports/solar_anomaly_context.csv")
