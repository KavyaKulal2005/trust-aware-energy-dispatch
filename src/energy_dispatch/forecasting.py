import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

def make_features(df, timestamp_col, demand_col, lag_steps):
    out = df.copy()
    ts = out[timestamp_col]
    out["hour"] = ts.dt.hour
    out["dayofweek"] = ts.dt.dayofweek
    out["month"] = ts.dt.month
    for lag in lag_steps:
        out[f"lag_{lag}"] = out[demand_col].shift(lag)
    # Keep additional numeric covariates, excluding target and timestamp.
    excluded = {timestamp_col, demand_col}
    feature_cols = [c for c in out.columns if c not in excluded and
                    (c.startswith("lag_") or c in {"hour","dayofweek","month"})]
    return out.dropna(subset=feature_cols), feature_cols

def fit_model(train_df, timestamp_col, demand_col, lag_steps, random_state=42):
    featured, cols = make_features(train_df, timestamp_col, demand_col, lag_steps)
    if len(featured) < 20:
        raise ValueError("Too few rows after lag creation. Reduce lag_steps or add data.")
    model = HistGradientBoostingRegressor(random_state=random_state)
    model.fit(featured[cols], featured[demand_col])
    return model, cols

def predict(model, df, timestamp_col, demand_col, lag_steps, feature_cols):
    featured, _ = make_features(df, timestamp_col, demand_col, lag_steps)
    return featured, model.predict(featured[feature_cols])
