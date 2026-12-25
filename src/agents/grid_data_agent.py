
from pathlib import Path
from datetime import datetime, timezone
import json
import logging
import os

import pandas as pd
import requests


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REPORT_DIR = ROOT / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = PROCESSED_DIR / "validated_grid_data.csv"
REPORT_FILE = REPORT_DIR / "grid_data_integration_report.json"

HISTORICAL_FILE = PROCESSED_DIR / "energy_dataset_hourly.csv"

SOURCE_TIMEZONE = "Asia/Kolkata"

DEFAULT_MAX_DATA_AGE_MINUTES = 30

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | GRID DATA AGENT | %(levelname)s | %(message)s",
)

logger = logging.getLogger("grid_data_agent")


# =========================================================
# SOURCE COLUMN MAPPING
# =========================================================

COLUMN_MAPPING = {
    "Time": "timestamp",
    "Timestamp": "timestamp",
    "time": "timestamp",
    "datetime": "timestamp",
    "DateTime": "timestamp",

    "NLDC_DEMAND|P": "demand_mw",
    "STATE DEMAND": "demand_mw",
    "state_demand": "demand_mw",
    "demand": "demand_mw",

    "TOTAL_THM_ONLY|P": "thermal_mw",
    "THERMAL": "thermal_mw",

    "TOTAL_NLDC_HYD|P": "hydro_mw",
    "HYDRO": "hydro_mw",

    "TOTAL_NLDC_GAS|P": "gas_mw",
    "GAS": "gas_mw",

    "ALL_INDIA_WIND|P": "wind_mw",
    "WIND": "wind_mw",

    "Solar": "solar_mw",
    "SOLAR": "solar_mw",

    "TOTAL_NLDC_NPC|P": "nuclear_mw",
    "NUCLEAR": "nuclear_mw",

    "INTRA_SYSTEM_INTERTIA|P": "inertia",
    "ER_Total_Inertia|P": "regional_inertia",
    "SYS_IN|P": "system_input",

    "FREQUENCY": "frequency_hz",
    "Frequency": "frequency_hz",
    "FREQUENCY_HZ": "frequency_hz",
    "frequency": "frequency_hz",

    "VOLTAGE": "voltage_kv",
    "VOLTAGE_KV": "voltage_kv",
}

POWER_COLUMNS = [
    "demand_mw",
    "thermal_mw",
    "hydro_mw",
    "gas_mw",
    "nuclear_mw",
    "wind_mw",
    "solar_mw",
]

OPTIONAL_NUMERIC_COLUMNS = [
    "inertia",
    "regional_inertia",
    "system_input",
    "frequency_hz",
    "voltage_kv",
]


# =========================================================
# GRID DATA INTEGRATION AGENT
# =========================================================

class GridDataAgent:

    def __init__(
        self,
        csv_path=None,
        api_url=None,
        api_token=None,
        timeout=20,
        max_data_age_minutes=DEFAULT_MAX_DATA_AGE_MINUTES,
        source_timezone=SOURCE_TIMEZONE,
        source_type=None,
        excel_sheet_name=0,
    ):

        self.csv_path = Path(csv_path) if csv_path else None

        self.api_url = api_url or os.getenv("GRID_DATA_API_URL")

        self.api_token = (
            api_token or os.getenv("GRID_DATA_API_TOKEN")
        )

        self.timeout = timeout
        self.max_data_age_minutes = max_data_age_minutes
        self.source_timezone = source_timezone
        self.excel_sheet_name = excel_sheet_name

        # Historical is the safe default.
        # Set GRID_DATA_SOURCE_TYPE=authorized_live only
        # for a source explicitly approved for live use.
        self.source_type = (
            source_type
            or os.getenv("GRID_DATA_SOURCE_TYPE", "historical")
        ).strip().lower()

        allowed_types = {
            "historical",
            "simulated",
            "authorized_live",
        }

        if self.source_type not in allowed_types:
            raise ValueError(
                "source_type must be historical, simulated, "
                "or authorized_live."
            )

        if self.max_data_age_minutes <= 0:
            raise ValueError(
                "max_data_age_minutes must be greater than zero."
            )

        self.report = {
            "agent": "GridDataAgent",
            "run_time": datetime.now(timezone.utc).isoformat(),
            "source": None,
            "source_type": self.source_type,
            "status": "NOT_STARTED",
            "operational_data_ready": False,
            "records_received": 0,
            "records_validated": 0,
            "records_rejected": 0,
            "duplicate_records": 0,
            "invalid_measurements": {},
            "missing_measurements": {},
            "latest_measurement": None,
            "measurement_age_minutes": None,
            "warnings": [],
            "errors": [],
        }

    # -----------------------------------------------------
    # 1. COLLECT CSV DATA
    # -----------------------------------------------------

    def collect_csv(self):

        if not self.csv_path:
            raise ValueError("CSV source path was not configured.")

        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"Grid dataset not found: {self.csv_path}"
            )

        logger.info("Collecting grid data from CSV.")

        data = pd.read_csv(self.csv_path)

        self.report["source"] = "CSV"
        self.report["source_file"] = str(self.csv_path)
        self.report["records_received"] = len(data)

        return data

    # -----------------------------------------------------
    # 2. COLLECT EXCEL DATA
    # -----------------------------------------------------

    def collect_excel(self):

        if not self.csv_path:
            raise ValueError("Excel source path was not configured.")

        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"Grid dataset not found: {self.csv_path}"
            )

        logger.info("Collecting grid data from Excel.")

        data = pd.read_excel(
            self.csv_path,
            sheet_name=self.excel_sheet_name,
        )

        self.report["source"] = "EXCEL"
        self.report["source_file"] = str(self.csv_path)
        self.report["records_received"] = len(data)

        return data

    # -----------------------------------------------------
    # 3. COLLECT AUTHORIZED API DATA
    # -----------------------------------------------------

    def collect_api(self):

        if not self.api_url:
            raise ValueError(
                "GRID_DATA_API_URL is not configured."
            )

        headers = {
            "Accept": "application/json",
        }

        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"

        logger.info("Collecting data from configured API endpoint.")

        response = requests.get(
            self.api_url,
            headers=headers,
            timeout=self.timeout,
        )

        response.raise_for_status()

        payload = response.json()

        if isinstance(payload, dict):

            for key in ("data", "records", "results"):
                if key in payload:
                    payload = payload[key]
                    break

        if not isinstance(payload, list):
            raise ValueError(
                "API response must contain a list of measurement records. "
                "Check the API response format."
            )

        data = pd.DataFrame(payload)

        self.report["source"] = "AUTHORIZED_API"
        self.report["records_received"] = len(data)

        return data

    # -----------------------------------------------------
    # 4. NORMALIZE TIMESTAMPS
    # -----------------------------------------------------

    def normalize_timestamps(self, values):

        def convert_one(value):

            if pd.isna(value):
                return pd.NaT

            try:
                timestamp = pd.Timestamp(value)

                if timestamp.tzinfo is None:
                    timestamp = timestamp.tz_localize(
                        self.source_timezone,
                        ambiguous="NaT",
                        nonexistent="NaT",
                    )

                if pd.isna(timestamp):
                    return pd.NaT

                return timestamp.tz_convert("UTC")

            except Exception:
                return pd.NaT

        converted = values.map(convert_one)

        return pd.to_datetime(
            converted,
            utc=True,
            errors="coerce",
        )

    # -----------------------------------------------------
    # 5. NORMALIZE DATA
    # -----------------------------------------------------

    def normalize(self, raw_data):

        data = raw_data.copy()

        if data.empty:
            raise ValueError("The selected data source contains no records.")

        # Remove accidental whitespace from column names.
        data.columns = [
            str(column).strip()
            for column in data.columns
        ]

        # Map source-specific names to standard names.
        data = data.rename(columns=COLUMN_MAPPING)

        # Do not silently accept multiple columns mapped to
        # the same standard field.
        if data.columns.duplicated().any():
            duplicate_names = data.columns[
                data.columns.duplicated()
            ].tolist()

            raise ValueError(
                f"Multiple source columns map to the same field: "
                f"{duplicate_names}. Resolve the column mapping first."
            )

        if "timestamp" not in data.columns:
            raise ValueError(
                "Timestamp column is missing. Expected Time, Timestamp "
                "or another explicitly mapped timestamp column."
            )

        if "region" not in data.columns:
            data["region"] = "INDIA"

        data["region"] = (
            data["region"].astype("string").str.strip()
        )

        if "source" not in data.columns:
            data["source"] = self.report["source"]

        # Standardise timestamps as UTC.
        data["timestamp"] = self.normalize_timestamps(
            data["timestamp"]
        )

        # Add standard measurement columns when absent.
        for column in POWER_COLUMNS + OPTIONAL_NUMERIC_COLUMNS:

            if column not in data.columns:
                data[column] = pd.NA

            data[column] = pd.to_numeric(
                data[column],
                errors="coerce",
            )

        # Preserve secondary solar readings when available.
        if "ALL_IND_SOLAR|P" in data.columns:

            data["solar_secondary_raw_mw"] = pd.to_numeric(
                data["ALL_IND_SOLAR|P"],
                errors="coerce",
            )

        return data

    # -----------------------------------------------------
    # 6. VALIDATE DATA
    # -----------------------------------------------------

    def validate(self, raw_data):

        data = self.normalize(raw_data)

        # Mandatory fields: timestamp, region and demand.
        valid = (
            data["timestamp"].notna()
            & data["region"].notna()
            & data["region"].astype(str).str.strip().ne("")
            & data["demand_mw"].notna()
            & (data["demand_mw"] >= 0)
        )

        rejected_count = int((~valid).sum())

        validated = data.loc[valid].copy()

        self.report["records_rejected"] = rejected_count

        if validated.empty:
            raise ValueError(
                "No valid grid records remain after mandatory checks."
            )

        invalid_measurements = {}

        # Negative generation values invalidate only that
        # measurement, not the entire record.
        for column in POWER_COLUMNS:

            negative = validated[column].notna() & (
                validated[column] < 0
            )

            count = int(negative.sum())

            if count:
                invalid_measurements[column] = count
                validated.loc[negative, column] = float("nan")

        # Check physically implausible frequency values.
        invalid_frequency = (
            validated["frequency_hz"].notna()
            & ~validated["frequency_hz"].between(45, 55)
        )

        frequency_count = int(invalid_frequency.sum())

        if frequency_count:
            invalid_measurements["frequency_hz"] = frequency_count
            validated.loc[
                invalid_frequency, "frequency_hz"
            ] = float("nan")

        self.report["invalid_measurements"] = invalid_measurements

        if invalid_measurements:
            self.report["warnings"].append(
                "Invalid individual measurements were marked missing. "
                "Other valid measurements in those records were retained."
            )

        # Count missing measurements.
        missing = validated[POWER_COLUMNS].isna().sum()

        missing_summary = {
            column: int(count)
            for column, count in missing.items()
            if count > 0
        }

        self.report["missing_measurements"] = missing_summary

        if missing_summary:
            self.report["warnings"].append(
                "Some generation measurements are unavailable. "
                "Missing values must not be interpreted as zero generation."
            )

        # Detect duplicates, but retain them for investigation.
        duplicates = validated.duplicated(
            subset=["timestamp", "region"],
            keep="first",
        )

        duplicate_count = int(duplicates.sum())

        self.report["duplicate_records"] = duplicate_count

        if duplicate_count:
            self.report["warnings"].append(
                "Duplicate timestamp and region records were detected. "
                "They have been retained and must be investigated."
            )

        # Detect future-dated measurements.
        latest = validated["timestamp"].max()
        now = pd.Timestamp.now(tz="UTC")

        age_minutes = (
            now - latest
        ).total_seconds() / 60

        self.report["latest_measurement"] = latest.isoformat()

        self.report["measurement_age_minutes"] = round(
            age_minutes, 2
        )

        if age_minutes < 0:
            self.report["warnings"].append(
                "Future-dated measurements detected. "
                "Data cannot be considered operationally ready."
            )

        elif age_minutes > self.max_data_age_minutes:
            self.report["warnings"].append(
                "GRID DATA IS STALE. It must not be treated as live data."
            )

        self.report["records_validated"] = len(validated)

        # -------------------------------------------------
        # FINAL STATUS
        # -------------------------------------------------

        if age_minutes < 0:
            status = "INVALID_TIMESTAMP_RANGE"

        elif age_minutes > self.max_data_age_minutes:
            status = "STALE_DATA"

        elif (
            missing_summary
            or invalid_measurements
            or duplicate_count
            or rejected_count
        ):
            status = "INCOMPLETE_DATA"

        else:
            status = "VALIDATED"

        self.report["status"] = status

        # A recent timestamp alone does not prove that a source
        # is authorised or that the data is suitable for operation.
        self.report["operational_data_ready"] = (
            status == "VALIDATED"
            and self.source_type == "authorized_live"
            and self.report["source"] == "AUTHORIZED_API"
        )

        if (
            status == "VALIDATED"
            and not self.report["operational_data_ready"]
        ):
            self.report["warnings"].append(
                "Measurements passed basic validation, but the source "
                "is not configured as an authorised live API. "
                "Operational readiness remains false."
            )

        return validated

    # -----------------------------------------------------
    # 7. SAVE VALIDATED DATA
    # -----------------------------------------------------

    def save(self, data):

        # Store timestamps in ISO-compatible UTC format.
        output = data.copy()

        output["timestamp"] = output["timestamp"].map(
            lambda value: value.isoformat()
            if pd.notna(value)
            else None
        )

        output.to_csv(
            OUTPUT_FILE,
            index=False,
        )

        logger.info(
            "Validated grid data saved to %s",
            OUTPUT_FILE,
        )

    # -----------------------------------------------------
    # 8. SAVE REPORT
    # -----------------------------------------------------

    def save_report(self):

        self.report["completion_time"] = (
            datetime.now(timezone.utc).isoformat()
        )

        with open(
            REPORT_FILE,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                self.report,
                file,
                indent=4,
                default=str,
            )

    # -----------------------------------------------------
    # 9. EXECUTE AGENT
    # -----------------------------------------------------

    def run(self):

        logger.info("Starting Grid Data Integration Agent.")

        try:

            if self.csv_path:

                extension = self.csv_path.suffix.lower()

                if extension == ".csv":
                    raw_data = self.collect_csv()

                elif extension in (".xlsx", ".xls"):
                    raw_data = self.collect_excel()

                else:
                    raise ValueError(
                        "Unsupported file type. Use CSV, XLSX or XLS."
                    )

            elif self.api_url:

                raw_data = self.collect_api()

            else:

                raise ValueError(
                    "No data source configured. "
                    "Provide a CSV/Excel file or an authorised API."
                )

            validated_data = self.validate(raw_data)

            self.save(validated_data)

            logger.info(
                "Grid data validation status: %s",
                self.report["status"],
            )

            return {
                "status": self.report["status"],
                "data": validated_data,
                "report": self.report,
                "output_file": str(OUTPUT_FILE),
                "operational_data_ready": (
                    self.report["operational_data_ready"]
                ),
            }

        except Exception as error:

            self.report["status"] = "FAILED"
            self.report["operational_data_ready"] = False

            self.report["errors"].append(str(error))

            logger.exception("Grid data integration failed.")

            raise

        finally:
            self.save_report()


# =========================================================
# STANDALONE EXECUTION
# =========================================================

if __name__ == "__main__":

    agent = GridDataAgent(
        csv_path=HISTORICAL_FILE,
        source_type="historical",
    )

    try:

        result = agent.run()
        report = result["report"]

        print("\nGRID DATA INTEGRATION REPORT")
        print("=" * 55)

        print("Status:", result["status"])
        print("Source type:", report["source_type"])

        print(
            "Records received:",
            report["records_received"],
        )

        print(
            "Records validated:",
            report["records_validated"],
        )

        print(
            "Records rejected:",
            report["records_rejected"],
        )

        print(
            "Duplicate records:",
            report["duplicate_records"],
        )

        print(
            "Latest measurement:",
            report["latest_measurement"],
        )

        print(
            "Measurement age (minutes):",
            report["measurement_age_minutes"],
        )

        print(
            "Operational data ready:",
            report["operational_data_ready"],
        )

        print("\nInvalid measurements:")
        print(
            json.dumps(
                report["invalid_measurements"],
                indent=4,
            )
        )

        print("\nMissing measurements:")
        print(
            json.dumps(
                report["missing_measurements"],
                indent=4,
            )
        )

        print("\nWarnings:")

        for warning in report["warnings"]:
            print("-", warning)

        print("\nOutput:", OUTPUT_FILE)
        print("Report:", REPORT_FILE)

    except Exception as error:

        print("\nGRID DATA AGENT FAILED")
        print("Reason:", error)
        print("Report:", REPORT_FILE)
        raise
