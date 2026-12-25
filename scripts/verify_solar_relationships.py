
import yaml
import numpy as np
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

raw_solar = "ALL_IND_SOLAR|P"
solar = "Solar"
wind = "ALL_INDIA_WIND|P"
combined = "Solar+Wind"

# Test whether Solar is clipped raw solar
expected_solar = df[raw_solar].clip(lower=0)

solar_error = (df[solar] - expected_solar).abs()

# Test whether Solar+Wind equals Solar plus wind
expected_combined = df[solar] + df[wind]

combined_error = (df[combined] - expected_combined).abs()

print("\n========== SOLAR RELATIONSHIP AUDIT ==========")

print("\nSolar versus clipped raw solar:")
print("Matching observations:", int(np.isclose(
    df[solar], expected_solar, atol=1e-5
).sum()))
print("Maximum absolute difference:", solar_error.max())

print("\nSolar+Wind versus Solar plus Wind:")
print("Matching observations:", int(np.isclose(
    df[combined], expected_combined, atol=1e-5
).sum()))
print("Maximum absolute difference:", combined_error.max())

print("\nNegative raw solar observations:",
      int((df[raw_solar] < 0).sum()))

print("\nSolar observations below zero:",
      int((df[solar] < 0).sum()))

print("\n========== SAMPLE NEGATIVE SOLAR RECORDS ==========")

sample = df.loc[
    df[raw_solar] < 0,
    [d["timestamp_col"], raw_solar, solar, wind, combined]
].head(20)

print(sample.to_string(index=False))

print("\nSolar relationship audit completed.")
