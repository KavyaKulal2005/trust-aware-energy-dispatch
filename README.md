# Trust-Aware Energy Dispatch

## Research Prototype for Renewable Energy Forecasting, Trust Assessment and Dispatch Optimization

### 1. Project Overview

Trust-Aware Energy Dispatch is a Python-based research prototype that integrates renewable energy forecasting, weather data processing, uncertainty assessment, data freshness monitoring, trust evaluation and constrained energy dispatch.

The project combines forecasting and multi-agent components with a Streamlit dashboard to demonstrate how data quality and forecast uncertainty can influence energy dispatch decisions.

**Project status:** Research prototype. Not certified or approved for real-world grid control.

### 2. Main Features

- Historical energy dataset processing and validation.
- Solar and wind forecasting research.
- Weather forecast integration using the Open-Meteo API.
- Six-region weather monitoring:
  - Andhra Pradesh
  - Gujarat
  - Karnataka
  - Maharashtra
  - Rajasthan
  - Tamil Nadu
- Regional installed wind-capacity-weighted wind generation proxy.
- Forecast uncertainty and trust assessment components.
- Historical recursive forecasting backtesting.
- Grid-data freshness and operational-readiness checks.
- Multi-agent coordination.
- Constrained dispatch optimization.
- 168-hour research scenario demonstration.
- Streamlit dashboard with forecast and dispatch visualizations.

### 3. System Architecture

The project is organized into the following major components.

#### Data processing
Processes historical energy datasets, validates measurements, checks missing values and generates data-quality reports.

#### Weather agent
Retrieves regional weather forecasts and prepares weather features for renewable energy research.

#### Forecasting agents
Support historical forecasting, future forecasting and forecast-related evaluation.

#### Data freshness agent
Evaluates grid-data freshness and determines whether operational forecasting is permitted.

#### Uncertainty agent
Supports uncertainty assessment for forecast outputs.

#### Trust agent
Evaluates forecast and data reliability for trust-aware decision support.

#### Dispatch optimizer
Uses constrained optimization to allocate available generation resources while minimizing unmet demand and generation cost.

#### Multi-agent coordinator
Coordinates the data, weather, forecasting, uncertainty, trust and dispatch components.

#### Streamlit dashboard
Provides a graphical interface for historical simulation, future forecasting, research scenarios and manual dispatch demonstrations.

### 4. Regional Wind Generation Methodology

The research scenario uses weather forecasts from six Indian states.

Regional wind speeds are evaluated individually using a simplified turbine power-curve proxy.

Regional wind generation factors are then aggregated using state-wise installed wind-capacity weights.

This improves the aggregation method compared with applying a nonlinear turbine power curve to an equally averaged national wind speed.

Important assumptions and limitations:

- Installed wind capacity is used to construct regional weights.
- The aggregate wind baseline is a user-provided research assumption.
- Weather data is not matched to individual wind farms.
- Wind speed at 100 metres may not match the actual turbine hub height.
- Turbine availability, curtailment, terrain and plant-level characteristics are not fully modelled.

Therefore, this is an illustrative regional generation proxy, not a validated plant-level wind generation forecast.

### 5. Research Scenario Demonstration

The Streamlit research scenario demonstrates:

- 168 forecast hours.
- Six weather regions represented per hour.
- Expected and conservative scenarios.
- 336 dispatch optimizations.
- Demand and renewable generation estimates.
- Uncertainty ranges.
- Dispatch generation and unmet-demand calculations.

The research scenario is independent of operational forecasting readiness.

Its results must not be interpreted as certified real-time electricity-grid forecasts.

### 6. Dispatch Optimization

The dispatch optimizer considers:

- Thermal generation.
- Hydro generation.
- Gas generation.
- Nuclear generation.
- Wind generation.
- Solar generation.

The optimization prioritizes minimizing unmet demand, followed by minimizing generation cost.

The current implementation is a simplified single-period optimization model.

It does not fully model:

- Transmission network constraints.
- Unit commitment.
- Generator ramping constraints.
- Inter-regional power flows.
- Detailed reserve procurement.
- Fully validated inertia and frequency-response constraints.

### 7. Project Structure

```text
trust_aware_energy_dispatch/
│
├── app.py
├── research_scenario.py
├── README.md
├── requirements.txt
├── pyproject.toml
│
├── configs/
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── references/
├── reports/
├── scripts/
├── tests/
│
└── src/
    ├── agents/
    │   ├── coordinator.py
    │   ├── dispatch_forecast_agent.py
    │   ├── future_forecast_agent.py
    │   ├── grid_data_agent.py
    │   ├── multiagent_coordinator.py
    │   └── weather_agent.py
    │
    ├── energy_dispatch/
    │   ├── data.py
    │   ├── dispatch.py
    │   ├── drift.py
    │   ├── forecasting.py
    │   ├── trust.py
    │   └── uncertainty.py
    │
    ├── dispatch_optimizer.py
    └── research_demo.py
```

### 8. Installation

The following instructions assume Python 3.11 and Windows PowerShell.

Open a terminal in the project directory.

Create and activate a virtual environment if one does not already exist:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the project is already configured with a virtual environment, activate that existing environment instead of creating another one.

### 9. Running the Application

Start the Streamlit dashboard:

```powershell
streamlit run app.py
```

The dashboard provides the available forecasting, research simulation, historical simulation and manual dispatch workflows.

For a regional weather forecast refresh:

```powershell
python src/agents/weather_agent.py
```

Run the research scenario through the Research Scenario Demonstration mode in the dashboard.

### 10. Automated Testing

Run the automated test suite:

```powershell
python -m pytest -q
```

The current recorded test result is:

**4 tests passed.**

Additional research-scenario validation has recorded:

| Validation | Result |
|---|---:|
| Earlier structural and mathematical checks | 16/16 passed |
| Regional wind calculation checks | 6/6 passed |
| Dispatch output checks | 8/8 passed |

These checks establish software and mathematical consistency for the tested outputs. They do not establish real-world forecast accuracy or operational safety.

### 11. Reports and Evaluation

The `reports/` directory contains generated project evidence, including:

- Dataset profiling and data-quality audits.
- Data validation reports.
- Historical backtesting reports.
- Solar model training and recursive evaluation reports.
- Weather agent and weather forecasting reports.
- Forecasting and trust reports.
- Grid-data integration reports.
- Multi-agent coordination reports.
- Future forecast and dispatch reports.
- Research scenario reports.

These reports should be consulted when reviewing model performance, data quality and experimental results.

### 12. Operational Safety and Data Freshness

The operational pipeline includes a data freshness gate.

Historical or stale grid measurements must not be treated as authorized live operational data.

Operational forecasting and dispatch are blocked unless the required data validation, freshness and authorized-source conditions are satisfied.

The current historical grid dataset is stale relative to the configured 48-hour threshold. Consequently, operational readiness has not been established.

A weather forecast API connection does not establish an authorized live grid-data connection.

Real operational deployment requires:

- An authorized grid-data or SCADA provider.
- Fresh and validated operational measurements.
- Forecast validation against actual observations.
- Calibrated uncertainty intervals.
- Appropriate grid and engineering constraints.
- Independent safety testing and operational approval.

### 13. Known Research Limitations

1. Regional weather data is not plant-level weather data.
2. Wind generation is estimated using a simplified power-curve proxy.
3. The wind baseline is an assumed research input.
4. Weather ensemble uncertainty requires further evaluation.
5. Forecast uncertainty requires calibration and validation.
6. Dispatch optimization does not represent a complete electricity-grid model.
7. Operational readiness has not been established.

### 14. Future Work

- Improve plant-level renewable generation modelling.
- Validate forecasts across multiple horizons.
- Calibrate uncertainty intervals using historical observations.
- Investigate weather ensemble spread calculations.
- Improve dispatch constraints and operational realism.
- Expand automated unit and integration tests.
- Integrate authorized live grid-data sources.
- Complete independent validation and deployment safety reviews.

### 15. Conclusion

Trust-Aware Energy Dispatch demonstrates an integrated research approach to renewable energy forecasting, data freshness monitoring, uncertainty assessment, trust-aware decision support and constrained dispatch optimization.

The prototype provides a foundation for further research and engineering development.

It is not a certified electricity-grid control system and must not be used for autonomous real-world grid dispatch without the required data authorization, engineering validation and operational approvals.