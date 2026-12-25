
import requests
import pandas as pd

URL = "https://ensemble-api.open-meteo.com/v1/ensemble"

MODELS = [
    "ncep_gefs025",
    "ecmwf_ifs025_ensemble",
    "ecmwf_aifs025_ensemble",
    "ncep_gefs_seamless",
]

LATITUDE = 26.91
LONGITUDE = 70.91

for model in MODELS:
    print("\n" + "=" * 65)
    print("MODEL:", model)

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": "wind_speed_10m,wind_speed_100m",
        "models": model,
        "forecast_days": 2,
        "timezone": "Asia/Kolkata",
        "wind_speed_unit": "ms",
    }

    try:
        response = requests.get(URL, params=params, timeout=60)
        response.raise_for_status()
        data = response.json()

        hourly = data.get("hourly", {})

        for height in ["10m", "100m"]:
            prefix = f"wind_speed_{height}_member"
            columns = [
                key for key in hourly
                if key.startswith(prefix)
            ]

            if not columns:
                print(f"{height}: No member columns returned")
                continue

            df = pd.DataFrame({
                key: hourly[key] for key in columns
            })

            valid = int(df.notna().sum().sum())

            print(f"{height}:")
            print("  Members:", len(columns))
            print("  Valid values:", valid)
            print("  Sample:")
            print(df.head(3).to_string(index=False))

    except Exception as exc:
        print("ERROR:", exc)
