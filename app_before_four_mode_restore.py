import json
from pathlib import Path

import streamlit as st
import plotly.express as px
from datetime import datetime, timezone
from src.research_demo import build_research_scenario

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
def save_research_scenario_report(result, assumptions):
    """Save an evidence-based report for the latest research simulation."""

    forecast = result["forecast"].copy()
    dispatch = result["dispatch"].copy()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    def scenario_summary(frame):
        return {
            "hours": int(len(frame)),
            "demand_met_hours": int(frame["demand_met"].sum()),
            "demand_unmet_hours": int((~frame["demand_met"]).sum()),
            "total_unmet_energy_mwh": float(
                frame["unmet_demand_mw"].sum()
            ),
            "average_generation_mw": float(
                frame["total_generation_mw"].mean()
            ),
            "average_renewable_share_percent": float(
                frame["renewable_share_percent"].mean()
            ),
            "average_generation_cost_inr_per_hour": float(
                frame["generation_cost_inr_per_hour"].mean()
            ),
            "reserve_shortfall_hours": int(
                (frame["reserve_shortfall_mw"] > 0).sum()
            ),
            "total_reserve_shortfall_mwh": float(
                frame["reserve_shortfall_mw"].sum()
            ),
        }

    expected = dispatch[
        dispatch["scenario"] == "expected"
    ]

    conservative = dispatch[
        dispatch["scenario"] == "conservative"
    ]

    if expected.empty or conservative.empty:
        raise ValueError(
            "Both expected and conservative dispatch scenarios are required."
        )

    report = {
        "status": "RESEARCH_SCENARIO_COMPLETED",
        "run_time_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": "Open-Meteo Forecast API",
        "forecast_hours": int(result["hours"]),
        "forecast_start": str(forecast["time"].min()),
        "forecast_end": str(forecast["time"].max()),
        "number_of_regions_min": int(
            result["regions_per_hour_min"]
        ),
        "number_of_regions_max": int(
            result["regions_per_hour_max"]
        ),
        "regional_wind_aggregation": (
            "Installed-capacity-weighted regional wind power factors."
        ),
        "wind_capacity_weight_sum": float(
            result["wind_capacity_weight_sum"]
        ),
        "input_assumptions": assumptions,
        "methodology": {
            "wind": (
                "Regional wind power factors aggregated using "
                "installed wind capacity weights."
            ),
            "solar": (
                "Simplified solar radiation proxy; not a plant-level "
                "generation forecast."
            ),
            "dispatch_optimizer": (
                "Existing simplified two-stage economic dispatch."
            ),
        },
        "expected_scenario": scenario_summary(expected),
        "conservative_scenario": scenario_summary(conservative),
        "outputs": {
            "research_scenario_forecast": str(
                result["forecast_file"]
            ),
            "research_scenario_dispatch": str(
                result["dispatch_file"]
            ),
            "report": str(
                REPORT_DIR / "research_scenario_report.json"
            ),
        },
        "operational_files_modified": False,
        "operational_readiness": (
            "Not established by this research simulation. "
            "Operational freshness and safety gates remain separate."
        ),
        "limitations": result["assumptions"],
    }

    report_path = REPORT_DIR / "research_scenario_report.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    return report_path
mode = st.sidebar.selectbox(
    "Select application mode",
    ["Research Scenario Demonstration"],
)
# =========================================================
# MODE 2: RESEARCH SCENARIO DEMONSTRATION
if mode == "Research Scenario Demonstration":
    st.divider()
    st.header("168-hour weather-driven research demonstration")

    st.warning(
        "RESEARCH SIMULATION ONLY. This page uses future regional "
        "weather data and user-entered scenario assumptions. It is "
        "not a validated live electricity forecast or an instruction "
        "to control grid generators."
    )

    st.write(
        "Set illustrative demand, renewable baselines and conventional "
        "generation capacities. The system will build a 168-hour "
        "scenario and compare expected and conservative dispatch."
    )

    with st.form("research_scenario_form"):
        st.subheader("1. Scenario assumptions")

        col1, col2, col3 = st.columns(3)

        with col1:
            demand_baseline = st.number_input(
                "Baseline demand (MW)",
                min_value=0.0,
                value=100000.0,
                step=1000.0,
            )

        with col2:
            wind_baseline = st.number_input(
                "Wind baseline (MW)",
                min_value=0.0,
                value=20000.0,
                step=500.0,
            )

        with col3:
            solar_baseline = st.number_input(
                "Solar baseline (MW)",
                min_value=0.0,
                value=30000.0,
                step=500.0,
            )

        peak_multiplier = st.number_input(
            "Evening demand multiplier",
            min_value=1.0,
            max_value=2.0,
            value=1.10,
            step=0.05,
        )

        st.subheader("2. Conventional generation capacities")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            thermal_capacity = st.number_input(
                "Thermal capacity (MW)",
                min_value=0.0,
                value=60000.0,
                step=1000.0,
            )

        with col2:
            hydro_capacity = st.number_input(
                "Hydro capacity (MW)",
                min_value=0.0,
                value=15000.0,
                step=500.0,
            )

        with col3:
            gas_capacity = st.number_input(
                "Gas capacity (MW)",
                min_value=0.0,
                value=5000.0,
                step=500.0,
            )

        with col4:
            nuclear_capacity = st.number_input(
                "Nuclear capacity (MW)",
                min_value=0.0,
                value=7000.0,
                step=500.0,
            )

        reserve = st.number_input(
            "Reserve requirement (MW)",
            min_value=0.0,
            value=5000.0,
            step=500.0,
        )

        st.subheader("3. Scenario uncertainty assumptions")

        col1, col2, col3 = st.columns(3)

        with col1:
            demand_uncertainty = st.slider(
                "Demand uncertainty (%)",
                min_value=0,
                max_value=30,
                value=5,
            ) / 100.0

        with col2:
            wind_uncertainty = st.slider(
                "Wind uncertainty (%)",
                min_value=0,
                max_value=50,
                value=15,
            ) / 100.0

        with col3:
            solar_uncertainty = st.slider(
                "Solar uncertainty (%)",
                min_value=0,
                max_value=50,
                value=20,
            ) / 100.0

        run_research = st.form_submit_button(
            "Run 168-hour research simulation",
            type="primary",
            use_container_width=True,
        )

    # -----------------------------------------------------
    # RUN SIMULATION AND SAVE REPORT
    # -----------------------------------------------------

    if run_research:
        try:
            with st.spinner(
                "Building weather scenarios and optimizing 336 dispatch cases..."
            ):
                result = build_research_scenario(
                    demand_baseline_mw=demand_baseline,
                    wind_baseline_mw=wind_baseline,
                    solar_baseline_mw=solar_baseline,
                    conventional_capacities={
                        "thermal": thermal_capacity,
                        "hydro": hydro_capacity,
                        "gas": gas_capacity,
                        "nuclear": nuclear_capacity,
                    },
                    reserve_requirement_mw=reserve,
                    demand_peak_multiplier=peak_multiplier,
                    demand_uncertainty=demand_uncertainty,
                    wind_uncertainty=wind_uncertainty,
                    solar_uncertainty=solar_uncertainty,
                )

            report_assumptions = {
                "demand_baseline_mw": float(demand_baseline),
                "wind_baseline_mw": float(wind_baseline),
                "solar_baseline_mw": float(solar_baseline),
                "thermal_capacity_mw": float(thermal_capacity),
                "hydro_capacity_mw": float(hydro_capacity),
                "gas_capacity_mw": float(gas_capacity),
                "nuclear_capacity_mw": float(nuclear_capacity),
                "reserve_requirement_mw": float(reserve),
                "evening_demand_multiplier": float(peak_multiplier),
                "demand_uncertainty": float(demand_uncertainty),
                "wind_uncertainty": float(wind_uncertainty),
                "solar_uncertainty": float(solar_uncertainty),
            }

            report_path = save_research_scenario_report(
                result,
                report_assumptions,
            )

            st.session_state["research_demo_result"] = result

            st.success("168-hour research simulation completed.")
            st.success(
                f"Research JSON report saved: {report_path}"
            )

        except Exception as error:
            st.error(
                f"Research simulation failed: "
                f"{type(error).__name__}: {error}"
            )

    # -----------------------------------------------------
    # DISPLAY LATEST SUCCESSFUL SIMULATION
    # -----------------------------------------------------

    result = st.session_state.get("research_demo_result")

    if result:
        forecast = result["forecast"].copy()
        dispatch = result["dispatch"].copy()

        st.divider()
        st.subheader("Simulation overview")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Forecast horizon",
            f'{result["hours"]} hours',
        )

        c2.metric(
            "Minimum regions represented per hour",
            str(result["regions_per_hour_min"]),
        )

        c3.metric(
            "Dispatch optimizations",
            str(len(dispatch)),
        )

        st.caption(
            "Regional wind generation factors are aggregated using "
            "state-wise installed wind capacity weights. Weather "
            "observations are collected for six regions and wind speed "
            "is evaluated region by region before aggregation. This "
            "remains an illustrative research proxy, not a validated "
            "plant-level generation forecast."
        )

        st.subheader("Weather-driven forecast")

        st.plotly_chart(
            px.line(
                forecast,
                x="time",
                y=[
                    "demand_forecast_mw",
                    "wind_forecast_mw",
                    "solar_forecast_mw",
                ],
                title="168-hour demand and renewable scenario",
                labels={
                    "time": "Forecast time",
                    "value": "Power (MW)",
                    "variable": "Series",
                },
            ),
            use_container_width=True,
        )

        st.plotly_chart(
            px.line(
                forecast,
                x="time",
                y=[
                    "wind_speed_100m",
                    "shortwave_radiation",
                ],
                title="Regional-average weather inputs",
                labels={
                    "time": "Forecast time",
                    "value": "Weather value",
                    "variable": "Weather variable",
                },
            ),
            use_container_width=True,
        )

        # -------------------------------------------------
        # DISPATCH COMPARISON
        # -------------------------------------------------

        st.subheader("Expected vs conservative dispatch")

        expected = dispatch[
            dispatch["scenario"] == "expected"
        ]

        conservative = dispatch[
            dispatch["scenario"] == "conservative"
        ]

        c1, c2 = st.columns(2)

        c1.metric(
            "Expected total unmet demand (MWh)",
            f"{expected['unmet_demand_mw'].sum():,.1f}",
        )

        c2.metric(
            "Conservative total unmet demand (MWh)",
            f"{conservative['unmet_demand_mw'].sum():,.1f}",
        )

        st.plotly_chart(
            px.line(
                dispatch,
                x="Time",
                y="unmet_demand_mw",
                color="scenario",
                title="Unmet demand: expected vs conservative",
                labels={
                    "Time": "Forecast time",
                    "unmet_demand_mw": "Unmet demand (MW)",
                    "scenario": "Scenario",
                },
            ),
            use_container_width=True,
        )

        st.plotly_chart(
            px.line(
                dispatch,
                x="Time",
                y="renewable_share_percent",
                color="scenario",
                title="Renewable share of dispatched generation",
                labels={
                    "Time": "Forecast time",
                    "renewable_share_percent": "Renewable share (%)",
                    "scenario": "Scenario",
                },
            ),
            use_container_width=True,
        )

        st.subheader("Dispatch schedule")

        st.dataframe(
            dispatch,
            use_container_width=True,
            hide_index=True,
        )

        # -------------------------------------------------
        # DOWNLOAD OUTPUTS
        # -------------------------------------------------

        st.subheader("Download research outputs")

        st.download_button(
            "Download 168-hour forecast CSV",
            data=forecast.to_csv(index=False).encode("utf-8"),
            file_name="research_scenario_forecast.csv",
            mime="text/csv",
        )

        st.download_button(
            "Download expected and conservative dispatch CSV",
            data=dispatch.to_csv(index=False).encode("utf-8"),
            file_name="research_scenario_dispatch.csv",
            mime="text/csv",
        )

        report_path = REPORT_DIR / "research_scenario_report.json"

        if report_path.exists():
            with report_path.open("r", encoding="utf-8") as file:
                saved_research_report = json.load(file)

            st.download_button(
                "Download research scenario JSON report",
                data=json.dumps(
                    saved_research_report,
                    indent=4,
                    ensure_ascii=False,
                ),
                file_name="research_scenario_report.json",
                mime="application/json",
            )

        st.subheader("Research assumptions and limitations")

        for assumption in result["assumptions"]:
            st.write(f"- {assumption}")
