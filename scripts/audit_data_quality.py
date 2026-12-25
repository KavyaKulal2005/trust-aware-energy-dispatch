
import yaml
import pandas as pd
from pathlib import Path

from energy_dispatch.data import load_dataset

# Load project configuration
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

numeric = df.select_dtypes(include="number")

# Zero-value analysis
zero_report = pd.DataFrame({
    "zero_count": (numeric == 0).sum(),
    "zero_percentage": (numeric == 0).mean() * 100,
    "negative_count": (numeric < 0).sum(),
    "minimum": numeric.min(),
    "median": numeric.median(),
    "maximum": numeric.max()
})

print("\n========== ZERO AND NEGATIVE VALUE AUDIT ==========")
print(zero_report.to_string())

# Timestamp interval analysis
timestamps = df[d["timestamp_col"]]
intervals = timestamps.diff().dropna()

print("\n========== TIMESTAMP GAP AUDIT ==========")
print("Expected interval:", d.get("expected_frequency"))
print("Actual interval counts:")
print(intervals.value_counts().head(10))

# Large interval gaps
expected = pd.Timedelta(d.get("expected_frequency", "10s"))
gaps = intervals[intervals > expected]

print("Unexpected gaps:", len(gaps))

# Inertia investigation
if "ER_Total_Inertia|P" in numeric.columns:
    inertia = numeric["ER_Total_Inertia|P"]

    print("\n========== INERTIA AUDIT ==========")
    print("Zero observations:", int((inertia == 0).sum()))
    print("Values above 10:", int((inertia > 10).sum()))
    print("99th percentile:", inertia.quantile(0.99))
    print("Maximum:", inertia.max())

# Save report
Path("reports").mkdir(exist_ok=True)

zero_report.to_csv(
    "reports/data_quality_audit.csv"
)

print("\nAudit saved to reports/data_quality_audit.csv")
