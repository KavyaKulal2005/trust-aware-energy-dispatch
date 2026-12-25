from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dispatch_optimizer import optimize_dispatch


def main():

    # Illustrative test scenario.
    # Replace these values with actual operating inputs later.
    demand = 50000

    capacities = {
        "thermal": 25000,
        "hydro": 8000,
        "gas": 5000,
        "nuclear": 3000,
        "wind": 7000,
        "solar": 10000,
    }

    trust = {
        "wind": 82.90,
        "solar": 43.12,
    }

    reserve = 5000

    result = optimize_dispatch(
        demand_mw=demand,
        available_capacity_mw=capacities,
        trust_scores=trust,
        reserve_requirement_mw=reserve,
    )

    print("=" * 65)
    print("TRUST-AWARE ENERGY DISPATCH RESULTS")
    print("=" * 65)

    print(f"Demand: {result['demand_mw']:,.2f} MW")

    print("\nRecommended generation:")
    for source, value in result["dispatch_mw"].items():
        print(f"{source.upper():12s}: {value:,.2f} MW")

    print(f"\nTotal generation: {result['total_generation_mw']:,.2f} MW")
    print(f"Unmet demand: {result['unmet_demand_mw']:,.2f} MW")
    print(f"Renewable share: {result['renewable_share_percent']:.2f}%")
    print(f"Reserve available: {result['reserve_available_mw']:,.2f} MW")
    print(f"Reserve shortfall: {result['reserve_shortfall_mw']:,.2f} MW")
    print(
        "Estimated generation cost: "
        f"₹{result['generation_cost_inr_per_hour']:,.2f}/hour"
    )

    if result["warnings"]:
        print("\nWARNINGS:")
        for warning in result["warnings"]:
            print(f"- {warning}")
    else:
        print("\nNo demand or reserve shortfall in this test scenario.")

    output = ROOT / "reports" / "dispatch_test_result.json"
    output.parent.mkdir(exist_ok=True)

    with open(output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)

    print(f"\nSaved result: {output}")


if __name__ == "__main__":
    main()