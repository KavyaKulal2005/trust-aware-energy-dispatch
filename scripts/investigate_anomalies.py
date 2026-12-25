
import yaml
import pandas as pd

from energy_dispatch.data import load_dataset

# Load configuration
with open("configs/project.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

d = cfg["data"]

# Load dataset
df = load_dataset(
    d["file"],
    d["timestamp_col"],
    d["demand_col"],
    d.get("sheet_name", "Sheet1")
)

timestamp = d["timestamp_col"]

# Columns to investigate
demand = d["demand_col"]
inertia = "ER_Total_Inertia|P"
solar = "ALL_IND_SOLAR|P"

def inspect_anomaly(name, condition, columns):
    subset = df.loc[condition, columns]

    print(f"\n========== {name} ==========")
    print("Number of observations:", len(subset))

    if not subset.empty:
        print(subset.to_string(index=False))

# 1. Zero demand
inspect_anomaly(
    "ZERO DEMAND",
    df[demand] == 0,
    [timestamp, demand]
)

# 2. Zero inertia
if inertia in df.columns:
    inspect_anomaly(
        "ZERO INERTIA",
        df[inertia] == 0,
        [timestamp, inertia]
    )

# 3. Extreme inertia
if inertia in df.columns:
    inspect_anomaly(
        "EXTREME INERTIA ABOVE 10",
        df[inertia] > 10,
        [timestamp, inertia]
    )

# 4. Negative solar generation
if solar in df.columns:
    inspect_anomaly(
        "NEGATIVE SOLAR GENERATION",
        df[solar] < 0,
        [timestamp, solar]
    )

# Save complete anomaly records
conditions = df[demand] == 0

if inertia in df.columns:
    conditions |= (df[inertia] == 0) | (df[inertia] > 10)

if solar in df.columns:
    conditions |= df[solar] < 0

anomalies = df.loc[conditions].copy()

anomalies.to_csv(
    "reports/anomaly_records.csv",
    index=False
)

print("\nSaved reports/anomaly_records.csv")
