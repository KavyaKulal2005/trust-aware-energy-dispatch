import numpy as np
from energy_dispatch.uncertainty import conformal_quantile, prediction_interval
from energy_dispatch.drift import detect_mean_shift
from energy_dispatch.trust import forecast_trust
from energy_dispatch.dispatch import economic_dispatch

def test_conformal_interval_contains_prediction():
    q = conformal_quantile([1,2,3], [1,2,3], .9)
    lo, hi = prediction_interval([5], q)
    assert lo[0] <= 5 <= hi[0]

def test_drift_detects_large_mean_change():
    result = detect_mean_shift([0,1,0,1]*20, [10,11,10,11]*20, threshold=1)
    assert result["drift_detected"]

def test_trust_is_bounded():
    assert 0 <= forecast_trust(.02, .2) <= 1

def test_dispatch_meets_demand():
    result = economic_dispatch(50, [10,20], [40,40], renewable_available_mw=10)
    assert abs(sum(result["thermal_mw"]) + result["renewable_mw"] - 50) < 1e-6
