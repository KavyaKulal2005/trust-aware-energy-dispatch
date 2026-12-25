import json
from pathlib import Path
import yaml
from energy_dispatch.data import load_dataset

cfg = yaml.safe_load(open("configs/project.yaml", encoding="utf-8"))
d = cfg["data"]
df = load_dataset(d["file"], d["timestamp_col"], d["demand_col"])
ts = df[d["timestamp_col"]].sort_values()
deltas = ts.diff().dropna().value_counts().head(10)
profile = {
    "rows": int(len(df)),
    "columns": list(df.columns),
    "date_start": str(ts.min()),
    "date_end": str(ts.max()),
    "missing_values": {k: int(v) for k, v in df.isna().sum().items()},
    "timestamp_duplicates_after_cleaning": int(ts.duplicated().sum()),
    "most_common_intervals": {str(k): int(v) for k, v in deltas.items()},
    "numeric_summary": df.select_dtypes("number").describe().to_dict()
}
Path("reports").mkdir(exist_ok=True)
Path("reports/dataset_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
print(json.dumps({k:v for k,v in profile.items() if k != "numeric_summary"}, indent=2))
print("Saved reports/dataset_profile.json")
