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
    [
        "Manual Dispatch",
        "Historical Simulation",
        "Automatic Future Forecast",
        "Research Scenario Demonstration",
    ],
)

# =========================================================
# MODE 1: MANUAL DISPATCH
# =========================================================

# =========================================================
# MODE 1: MANUAL DISPATCH
# =========================================================
if mode == "Manual Dispatch":
    import pandas as pd
    import plotly.express as px
    from src.dispatch_optimizer import optimize_dispatch

    st.header("Manual Dispatch")
    st.caption(
        "Trust-aware economic dispatch for research "
        "and decision-support demonstrations."
    )

    st.info(
        "Research decision-support demonstration only. "
        "Results are not instructions for controlling grid generators."
    )

    with st.form("manual_dispatch_form"):
        st.subheader("Demand and generation capacity")

        demand = st.number_input(
            "Demand (MW)",
            min_value=0.0,
            value=100000.0,
            step=1000.0,
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            thermal = st.number_input(
                "Thermal capacity (MW)",
                min_value=0.0,
                value=60000.0,
            )
            hydro = st.number_input(
                "Hydro capacity (MW)",
                min_value=0.0,
                value=15000.0,
            )

        with col2:
            gas = st.number_input(
                "Gas capacity (MW)",
                min_value=0.0,
                value=5000.0,
            )
            nuclear = st.number_input(
                "Nuclear capacity (MW)",
                min_value=0.0,
                value=7000.0,
            )

        with col3:
            wind = st.number_input(
                "Wind capacity (MW)",
                min_value=0.0,
                value=20000.0,
            )
            solar = st.number_input(
                "Solar capacity (MW)",
                min_value=0.0,
                value=30000.0,
            )

        st.subheader("Trust and reserve assumptions")

        reserve = st.number_input(
            "Reserve requirement (MW)",
            min_value=0.0,
            value=5000.0,
        )

        trust_col1, trust_col2 = st.columns(2)

        with trust_col1:
            wind_trust = st.slider(
                "Wind trust (%)",
                0,
                100,
                100,
            )

        with trust_col2:
            solar_trust = st.slider(
                "Solar trust (%)",
                0,
                100,
                100,
            )

        run_manual = st.form_submit_button(
            "Optimize dispatch",
            type="primary",
            width="stretch",
        )

    if run_manual:
        try:
            result = optimize_dispatch(
                demand_mw=demand,
                available_capacity_mw={
                    "thermal": thermal,
                    "hydro": hydro,
                    "gas": gas,
                    "nuclear": nuclear,
                    "wind": wind,
                    "solar": solar,
                },
                trust_scores={
                    "wind": wind_trust,
                    "solar": solar_trust,
                },
                reserve_requirement_mw=reserve,
            )

            st.session_state["manual_dispatch_result"] = result

        except Exception as error:
            st.error(f"Dispatch optimization failed: {error}")

    result = st.session_state.get("manual_dispatch_result")

    if result and isinstance(result, dict):

        st.divider()
        st.subheader("Dispatch optimization results")

        if result.get("status") == "optimal":
            st.success("Economic dispatch optimization completed.")
        else:
            st.error(
                f"Optimization status: {result.get('status', 'Unknown')}"
            )

        # -------------------------------------------------
        # KEY PERFORMANCE INDICATORS
        # -------------------------------------------------

        metric1, metric2, metric3, metric4 = st.columns(4)

        metric1.metric(
            "Total generation",
            f"{result.get('total_generation_mw', 0):,.2f} MW",
        )

        metric2.metric(
            "Unmet demand",
            f"{result.get('unmet_demand_mw', 0):,.2f} MW",
        )

        metric3.metric(
            "Renewable share",
            f"{result.get('renewable_share_percent', 0):,.2f}%",
        )

        metric4.metric(
            "Reserve shortfall",
            f"{result.get('reserve_shortfall_mw', 0):,.2f} MW",
        )

        st.metric(
            "Estimated generation cost",
            f"₹ {result.get('generation_cost_inr_per_hour', 0):,.2f} / hour",
        )

        # -------------------------------------------------
        # DEMAND SATISFACTION
        # -------------------------------------------------

        if result.get("demand_met") is True:
            st.success("Demand fully satisfied.")
        else:
            st.warning(
                "Available trust-adjusted generation capacity "
                "is insufficient to satisfy total demand."
            )

        # -------------------------------------------------
        # GENERATION MIX CHART
        # -------------------------------------------------

        st.subheader("Generation mix")

        dispatch = result.get("dispatch_mw", {})

        dispatch_df = pd.DataFrame(
            [
                {
                    "Generation source": source.title(),
                    "Generation (MW)": float(value),
                }
                for source, value in dispatch.items()
            ]
        )

        if not dispatch_df.empty:
            fig = px.bar(
                dispatch_df,
                x="Generation source",
                y="Generation (MW)",
                color="Generation source",
                text_auto=".2f",
                title="Optimized generation by source",
            )

            fig.update_layout(
                showlegend=False,
                yaxis_title="Generation (MW)",
                xaxis_title="",
            )

            st.plotly_chart(
                fig,
                width="stretch",
            )

        # -------------------------------------------------
        # RESERVE ANALYSIS
        # -------------------------------------------------

        st.subheader("Reserve assessment")

        reserve_col1, reserve_col2, reserve_col3 = st.columns(3)

        reserve_col1.metric(
            "Reserve requirement",
            f"{result.get('reserve_requirement_mw', 0):,.2f} MW",
        )

        reserve_col2.metric(
            "Reserve available",
            f"{result.get('reserve_available_mw', 0):,.2f} MW",
        )

        reserve_col3.metric(
            "Effective capacity",
            f"{result.get('total_effective_capacity_mw', 0):,.2f} MW",
        )

        # -------------------------------------------------
        # TRUST-ADJUSTED CAPACITY
        # -------------------------------------------------

        st.subheader("Trust-adjusted generation capacity")

        effective_capacity = result.get(
            "effective_capacity_mw", {}
        )

        capacity_df = pd.DataFrame(
            [
                {
                    "Generation source": source.title(),
                    "Effective capacity (MW)": float(value),
                }
                for source, value in effective_capacity.items()
            ]
        )

        if not capacity_df.empty:
            st.dataframe(
                capacity_df,
                hide_index=True,
                width="stretch",
            )

        # -------------------------------------------------
        # WARNINGS
        # -------------------------------------------------

        warnings = result.get("warnings", [])

        if warnings:
            st.subheader("Dispatch warnings")

            for warning in warnings:
                st.warning(warning)
        else:
            st.success("No dispatch warnings reported.")

        # -------------------------------------------------
        # TECHNICAL DETAILS
        # -------------------------------------------------

        with st.expander("View technical optimization details"):
            st.write("**Optimization status**")
            st.write(result.get("status", "Unknown"))

            st.write("**Stage 1:**")
            st.caption(result.get("stage1_status", "Unavailable"))

            st.write("**Stage 2:**")
            st.caption(result.get("stage2_status", "Unavailable"))

            st.write("**Trust scores**")
            st.json(result.get("trust_scores", {}))

            st.write("**Model assumptions and limitations**")
            for assumption in result.get("assumptions", []):
                st.write(f"- {assumption}")

            st.write("**Complete technical result**")
            st.json(result)



# =========================================================
# MODE 2: HISTORICAL SIMULATION
# =========================================================
elif mode == "Historical Simulation":
    import pandas as pd

    st.header("Historical Simulation")
    st.caption(
        "Displays saved historical recursive backtesting results. "
        "These are research evaluations, not live forecasts."
    )

    metrics_path = ROOT / "data" / "processed" / "historical_backtest_metrics.csv"
    predictions_path = ROOT / "data" / "processed" / "historical_backtest_predictions.csv"

    if not metrics_path.exists() or not predictions_path.exists():
        st.error("Historical backtest result files are missing.")
    else:
        metrics = pd.read_csv(metrics_path)
        predictions = pd.read_csv(predictions_path)

        if metrics.empty or predictions.empty:
            st.warning("Historical backtest result files contain no records.")
        else:
            models = sorted(metrics["model"].dropna().unique().tolist())
            selected_model = st.selectbox("Forecast target", models)

            model_metrics = metrics[metrics["model"] == selected_model]
            horizons = sorted(
                model_metrics["horizon_hours"].dropna().astype(int).unique().tolist()
            )
            selected_horizon = st.selectbox("Forecast horizon (hours)", horizons)

            selected_metrics = model_metrics[
                model_metrics["horizon_hours"] == selected_horizon
            ]
            st.subheader("Backtesting performance")
            st.dataframe(selected_metrics, use_container_width=True, hide_index=True)

            selected_predictions = predictions[
                (predictions["model_name"] == selected_model)
                & (predictions["horizon_hours"] == selected_horizon)
            ].copy()

            if not selected_predictions.empty:
                selected_predictions["target_time"] = pd.to_datetime(
                    selected_predictions["target_time"], errors="coerce"
                )
                selected_predictions = selected_predictions.dropna(
                    subset=["target_time"]
                ).sort_values("target_time")

                st.subheader("Actual vs predicted generation/demand")
                st.plotly_chart(
                    px.line(
                        selected_predictions,
                        x="target_time",
                        y=["actual_mw", "predicted_mw", "persistence_mw"],
                        labels={
                            "target_time": "Target time",
                            "value": "Power (MW)",
                            "variable": "Series",
                        },
                    ),
                    use_container_width=True,
                )
                st.dataframe(
                    selected_predictions,
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No prediction records are available for this selection.")

            st.download_button(
                "Download historical metrics CSV",
                data=metrics.to_csv(index=False).encode("utf-8"),
                file_name="historical_backtest_metrics.csv",
                mime="text/csv",
            )


# =========================================================
# MODE 3: AUTOMATIC FUTURE FORECAST
# =========================================================

# =========================================================
# MODE 3: AUTOMATIC FUTURE FORECAST
# =========================================================
elif mode == "Automatic Future Forecast":
    from src.agents.multiagent_coordinator import MultiAgentCoordinator

    st.header("Automatic Future Forecast")
    st.caption(
        "Multi-agent forecasting and dispatch decision support "
        "with operational data validation."
    )

    st.info(
        "Operational forecasting requires fresh, complete and "
        "authorized live grid data. Historical data cannot be "
        "used as a substitute."
    )

    with st.form("automatic_forecast_form"):
        st.subheader("Generation capacity assumptions")

        col1, col2 = st.columns(2)

        with col1:
            capacities = {
                "thermal": st.number_input(
                    "Thermal capacity (MW)",
                    min_value=0.0,
                    value=60000.0,
                ),
                "hydro": st.number_input(
                    "Hydro capacity (MW)",
                    min_value=0.0,
                    value=15000.0,
                ),
                "gas": st.number_input(
                    "Gas capacity (MW)",
                    min_value=0.0,
                    value=5000.0,
                ),
                "nuclear": st.number_input(
                    "Nuclear capacity (MW)",
                    min_value=0.0,
                    value=7000.0,
                ),
            }

        with col2:
            capacities["wind"] = st.number_input(
                "Wind capacity (MW)",
                min_value=0.0,
                value=20000.0,
            )
            capacities["solar"] = st.number_input(
                "Solar capacity (MW)",
                min_value=0.0,
                value=30000.0,
            )
            reserve = st.number_input(
                "Reserve requirement (MW)",
                min_value=0.0,
                value=5000.0,
            )

        run_forecast = st.form_submit_button(
            "Run automatic forecast pipeline",
            type="primary",
            width="stretch",
        )

    if run_forecast:
        try:
            with st.spinner(
                "Running multi-agent pipeline and operational safety checks..."
            ):
                coordinator = MultiAgentCoordinator(
                    refresh_weather=True,
                    stale_after_hours=48,
                )

                report = coordinator.run(
                    capacities=capacities,
                    reserve=reserve,
                )

            st.session_state["automatic_forecast_report"] = report

        except Exception as error:
            st.error(
                f"Automatic forecast pipeline failed: {error}"
            )

    report = st.session_state.get("automatic_forecast_report")

    if report and isinstance(report, dict):

        freshness = (
            report.get("agents", {}).get("data_freshness", {})
        )

        operational_ready = (
            freshness.get("operational_data_ready") is True
        )

        st.divider()
        st.subheader("Operational readiness")

        if operational_ready:
            st.success(
                "Authorized data readiness was established."
            )
        else:
            st.warning(
                "Forecasting is currently blocked because the "
                "grid data does not meet operational freshness "
                "and authorization requirements."
            )

        # -------------------------------------------------
        # DATA FRESHNESS SUMMARY
        # -------------------------------------------------

        st.subheader("Grid data health")

        age_hours = freshness.get("age_hours")
        stale_threshold = freshness.get("stale_threshold_hours")

        age_display = (
            f"{age_hours:,.1f} hours"
            if isinstance(age_hours, (int, float))
            else "Unavailable"
        )

        threshold_display = (
            f"{stale_threshold:,.0f} hours"
            if isinstance(stale_threshold, (int, float))
            else "Unavailable"
        )

        metric1, metric2, metric3, metric4 = st.columns(4)

        metric1.metric(
            "Data age",
            age_display,
        )

        metric2.metric(
            "Maximum permitted age",
            threshold_display,
        )

        metric3.metric(
            "Data source",
            str(freshness.get("data_source", "Unknown")),
        )

        metric4.metric(
            "Authorized live source",
            "Yes" if freshness.get("authorized_live_source") else "No",
        )

        st.caption(
            f"Latest grid measurement: "
            f"{freshness.get('latest_timestamp', 'Unavailable')}"
        )

        # -------------------------------------------------
        # PIPELINE STATUS
        # -------------------------------------------------

        st.subheader("Multi-agent pipeline status")

        agents = report.get("agents", {})

        if agents:
            agent_columns = st.columns(2)

            for index, (agent_name, agent_report) in enumerate(
                agents.items()
            ):
                if not isinstance(agent_report, dict):
                    continue

                status = agent_report.get(
                    "status",
                    "Not reported",
                )

                with agent_columns[index % 2]:
                    st.write(
                        f"**{agent_name.replace('_', ' ').title()}**"
                    )
                    st.caption(f"Status: {status}")

        # -------------------------------------------------
        # FINAL PIPELINE RESULT
        # -------------------------------------------------

        st.subheader("Pipeline result")

        final_status = report.get(
            "final_status",
            "UNKNOWN",
        )

        if final_status == "SUCCESS":
            st.success("Pipeline completed successfully.")

        elif final_status == "BLOCKED":
            st.warning(
                "Pipeline blocked by the operational safety gate. "
                "No operational forecast or dispatch schedule was generated."
            )

            if report.get("blocking_reason"):
                st.write(
                    f"**Reason:** {report['blocking_reason']}"
                )

        else:
            st.info(f"Pipeline status: {final_status}")

        # -------------------------------------------------
        # TECHNICAL DETAILS
        # -------------------------------------------------

        with st.expander("View technical pipeline report"):
            st.json(report)

        output_files = report.get("output_files", {})

        if output_files:
            with st.expander("View generated report locations"):
                for file_name, file_path in output_files.items():
                    st.write(f"**{file_name.replace('_', ' ').title()}**")
                    st.code(str(file_path))



# =========================================================
# MODE 4: RESEARCH SCENARIO DEMONSTRATION
# =========================================================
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
