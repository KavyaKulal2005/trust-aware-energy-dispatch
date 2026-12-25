
import numpy as np
from scipy.optimize import linprog

# =========================================================
# CONFIGURATION
# =========================================================

DEFAULT_COSTS = {
    "thermal": 3500,
    "hydro": 2500,
    "gas": 6500,
    "nuclear": 1800,
    "wind": 0,
    "solar": 0,
}

SOURCES = list(DEFAULT_COSTS.keys())
RENEWABLES = {"wind", "solar"}


# =========================================================
# VALIDATION
# =========================================================

def validate_nonnegative(value, name):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a valid number.")

    if not np.isfinite(value) or value < 0:
        raise ValueError(
            f"{name} must be finite and non-negative."
        )

    return value


# =========================================================
# TWO-STAGE ECONOMIC DISPATCH
# =========================================================

def optimize_dispatch(
    demand_mw,
    available_capacity_mw,
    trust_scores=None,
    reserve_requirement_mw=0,
    generation_costs=None,
    inertia_mw_s=None,
    minimum_inertia_mw_s=None,
):
    """
    Two-stage demand-priority economic dispatch.

    Stage 1:
        Minimize unmet electricity demand.

    Stage 2:
        Minimize generation cost while maintaining
        the minimum unmet demand found in Stage 1.

    Reserve shortage is calculated separately.

    IMPORTANT:
        This is a simplified single-period optimization model.
        It does not enforce network, ramping, unit commitment,
        or inertia constraints.
    """

    # -----------------------------------------------------
    # 1. VALIDATE INPUTS
    # -----------------------------------------------------

    demand = validate_nonnegative(
        demand_mw, "Demand"
    )

    reserve = validate_nonnegative(
        reserve_requirement_mw,
        "Reserve requirement"
    )

    if not isinstance(available_capacity_mw, dict):
        raise ValueError(
            "Available capacity must be a dictionary."
        )

    trust_scores = trust_scores or {}
    generation_costs = generation_costs or {}

    capacities = {}
    normalized_trust = {}
    costs = {}

    for source in SOURCES:

        capacity = validate_nonnegative(
            available_capacity_mw.get(source, 0),
            f"Capacity for {source}"
        )

        trust = validate_nonnegative(
            trust_scores.get(source, 100),
            f"Trust score for {source}"
        )

        if trust > 100:
            raise ValueError(
                f"Trust score for {source} must be between 0 and 100."
            )

        cost = validate_nonnegative(
            generation_costs.get(
                source, DEFAULT_COSTS[source]
            ),
            f"Generation cost for {source}"
        )

        normalized_trust[source] = trust
        costs[source] = cost

        # Apply trust derating only to renewable sources.
        if source in RENEWABLES:
            capacity *= trust / 100.0

        capacities[source] = capacity

    total_capacity = sum(capacities.values())

    bounds = [
        (0, capacities[source])
        for source in SOURCES
    ]

    # -----------------------------------------------------
    # 2. STAGE 1: MINIMIZE UNMET DEMAND
    # -----------------------------------------------------

    # Variables:
    # thermal, hydro, gas, nuclear, wind, solar, unmet

    stage1 = linprog(
        c=[0.0] * len(SOURCES) + [1.0],

        A_eq=[
            [1.0] * len(SOURCES) + [1.0]
        ],

        b_eq=[demand],

        bounds=bounds + [(0, None)],

        method="highs"
    )

    if not stage1.success:
        raise RuntimeError(
            "Stage 1 optimization failed: "
            + stage1.message
        )

    minimum_unmet = max(
        0.0, float(stage1.x[-1])
    )

    if minimum_unmet < 1e-7:
        minimum_unmet = 0.0

    served_demand = demand - minimum_unmet

    # -----------------------------------------------------
    # 3. STAGE 2: MINIMIZE GENERATION COST
    # -----------------------------------------------------

    stage2 = linprog(
        c=[
            costs[source]
            for source in SOURCES
        ],

        A_eq=[
            [1.0] * len(SOURCES)
        ],

        b_eq=[served_demand],

        bounds=bounds,

        method="highs"
    )

    if not stage2.success:
        raise RuntimeError(
            "Stage 2 optimization failed: "
            + stage2.message
        )

    # -----------------------------------------------------
    # 4. EXTRACT DISPATCH
    # -----------------------------------------------------

    dispatch = {
        source: max(
            0.0, float(stage2.x[i])
        )
        for i, source in enumerate(SOURCES)
    }

    generation_total = sum(dispatch.values())

    unmet_demand = max(
        0.0, demand - generation_total
    )

    if unmet_demand < 1e-7:
        unmet_demand = 0.0

    demand_met = unmet_demand <= 0.01

    # -----------------------------------------------------
    # 5. RESERVE CALCULATION
    # -----------------------------------------------------

    reserve_available = max(
        0.0,
        total_capacity - generation_total
    )

    reserve_shortfall = max(
        0.0,
        reserve - reserve_available
    )

    # -----------------------------------------------------
    # 6. COST AND RENEWABLE CALCULATION
    # -----------------------------------------------------

    generation_cost = sum(
        dispatch[source] * costs[source]
        for source in SOURCES
    )

    renewable_generation = (
        dispatch["wind"] + dispatch["solar"]
    )

    renewable_share = (
        100.0 * renewable_generation / generation_total
        if generation_total > 0
        else 0.0
    )

    # -----------------------------------------------------
    # 7. WARNINGS
    # -----------------------------------------------------

    warnings = []

    if not demand_met:
        warnings.append(
            "Demand cannot be fully met because available "
            "trust-adjusted generation capacity is insufficient."
        )

    if reserve_shortfall > 0.01:
        warnings.append(
            "Demand-priority dispatch was maintained, but "
            "the required operating reserve is insufficient."
        )

    if (
        inertia_mw_s is not None
        and minimum_inertia_mw_s is not None
    ):

        measured = float(inertia_mw_s)
        minimum = float(minimum_inertia_mw_s)

        if (
            not np.isfinite(measured)
            or not np.isfinite(minimum)
        ):
            raise ValueError(
                "Inertia values must be finite."
            )

        if measured < minimum:
            warnings.append(
                "System inertia is below the specified minimum. "
                "This optimizer does not enforce inertia constraints."
            )

    # -----------------------------------------------------
    # 8. RETURN RESULTS
    # -----------------------------------------------------

    return {
        "status": "optimal",

        "stage1_status": stage1.message,
        "stage2_status": stage2.message,

        "demand_mw": demand,

        "dispatch_mw": dispatch,

        "total_generation_mw": generation_total,

        "unmet_demand_mw": unmet_demand,

        "demand_met": demand_met,

        "total_effective_capacity_mw": total_capacity,

        "reserve_requirement_mw": reserve,

        "reserve_available_mw": reserve_available,

        "reserve_shortfall_mw": reserve_shortfall,

        "generation_cost_inr_per_hour": float(
            generation_cost
        ),

        "renewable_generation_mw": renewable_generation,

        "renewable_share_percent": renewable_share,

        "effective_capacity_mw": capacities,

        "trust_scores": normalized_trust,

        "warnings": warnings,

        "assumptions": [
            "Stage 1 minimizes unmet electricity demand.",
            "Stage 2 minimizes generation cost.",
            "Demand satisfaction has priority over cost and reserve.",
            "Wind and solar capacities are derated using trust scores.",
            "Conventional capacities are treated as fully available.",
            "Generation costs are illustrative.",
            "Reserve shortage is calculated separately.",
            "This is a simplified single-period dispatch model.",
            "Network constraints, ramp rates, start-up costs, "
            "unit commitment and inertia constraints are not enforced."
        ]
    }
