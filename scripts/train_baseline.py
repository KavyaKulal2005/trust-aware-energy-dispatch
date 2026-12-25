import json
from pathlib import Path
import joblib
import yaml
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from energy_dispatch.data import load_dataset, chronological_split
from energy_dispatch.forecasting import make_features
from energy_dispatch.uncertainty import conformal_quantile, prediction_interval

cfg = yaml.safe_load(open("configs/project.yaml", encoding="utf-8"))
d, f = cfg["data"], cfg["forecasting"]
df = load_dataset(d["file"], d["timestamp_col"], d["demand_col"])
train, calib, test = chronological_split(df, f["train_fraction"], f["calibration_fraction"])

# Create features across the full timeline so test lags can use prior observed history.
featured, feature_cols = make_features(df, d["timestamp_col"], d["demand_col"], f["lag_steps"])
train_end = len(train)
calib_end = train_end + len(calib)
train_feat = featured[featured.index < train_end]
calib_feat = featured[(featured.index >= train_end) & (featured.index < calib_end)]
test_feat = featured[featured.index >= calib_end]
if min(len(train_feat), len(calib_feat), len(test_feat)) == 0:
    raise ValueError("Empty split after lag creation. Check dataset size and lag_steps.")

from sklearn.ensemble import HistGradientBoostingRegressor
model = HistGradientBoostingRegressor(random_state=f["random_state"])
model.fit(train_feat[feature_cols], train_feat[d["demand_col"]])
cal_pred = model.predict(calib_feat[feature_cols])
radius = conformal_quantile(calib_feat[d["demand_col"]], cal_pred, f["target_coverage"])
pred = model.predict(test_feat[feature_cols])
lower, upper = prediction_interval(pred, radius)
actual = test_feat[d["demand_col"]].to_numpy()
metrics = {
    "mae": float(mean_absolute_error(actual, pred)),
    "rmse": float(np.sqrt(mean_squared_error(actual, pred))),
    "r2": float(r2_score(actual, pred)),
    "target_coverage": float(f["target_coverage"]),
    "empirical_interval_coverage": float(np.mean((actual >= lower) & (actual <= upper))),
    "mean_interval_width": float(np.mean(upper - lower)),
    "calibration_radius": float(radius),
    "n_train": int(len(train_feat)), "n_calibration": int(len(calib_feat)),
    "n_test": int(len(test_feat))
}
Path("models").mkdir(exist_ok=True); Path("reports").mkdir(exist_ok=True)
joblib.dump({"model": model, "feature_cols": feature_cols, "config": cfg}, "models/demand_baseline.joblib")
Path("reports/baseline_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
out = test_feat[[d["timestamp_col"], d["demand_col"]]].copy()
out["prediction"] = pred; out["lower"] = lower; out["upper"] = upper
out.to_csv("reports/test_predictions.csv", index=False)
print(json.dumps(metrics, indent=2))
