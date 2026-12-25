import numpy as np
from scipy.optimize import linprog

def economic_dispatch(demand_mw, costs, capacities, renewable_available_mw=0.0):
    """
    One-interval LP: minimize thermal generation cost while meeting demand.
    Renewable is treated as zero-marginal-cost and used up to availability.
    Returns an illustrative dispatch; extend with ramp, reserve and network constraints.
    """
    demand = float(demand_mw)
    renewable = min(max(float(renewable_available_mw), 0.0), demand)
    residual = max(demand - renewable, 0.0)
    costs = np.asarray(costs, dtype=float)
    capacities = np.asarray(capacities, dtype=float)
    if len(costs) != len(capacities):
        raise ValueError("costs and capacities must have equal length")
    result = linprog(c=costs, A_eq=np.ones((1, len(costs))),
                     b_eq=[residual], bounds=[(0, float(c)) for c in capacities],
                     method="highs")
    if not result.success:
        raise RuntimeError(f"Dispatch infeasible: {result.message}")
    return {"renewable_mw": renewable, "thermal_mw": result.x.tolist(),
            "total_cost": float(result.fun)}
