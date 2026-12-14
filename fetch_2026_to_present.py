import os
import time
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests


START_DATE = date(2026, 1, 1)
LOOKBACK_DAYS = 7
REQUEST_ATTEMPTS = 3
BANGKOK_TIMEZONE = timezone(timedelta(hours=7))
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "cloud_cover",
    "shortwave_radiation",
    "direct_normal_irradiance",
    "diffuse_radiation",
]
RAW_DATA_DIR = "data/2026_present/raw_provinces"
COMBINED_FILE = "data/2026_present/historical_2026_present.parquet"


def request_open_meteo(params):
    for attempt in range(1, REQUEST_ATTEMPTS + 1):
        try:
            response = requests.get(ARCHIVE_URL, params=params, timeout=180)
            response.raise_for_status()
            return response
        except (requests.Timeout, requests.ConnectionError):
            if attempt == REQUEST_ATTEMPTS:
                raise

            delay = 5 * (2 ** (attempt - 1))
            print(
                f"Open-Meteo request failed; retrying "
                f"({attempt + 1}/{REQUEST_ATTEMPTS}) in {delay} seconds."
            )
            time.sleep(delay)


def get_last_complete_day():
    return datetime.now(BANGKOK_TIMEZONE).date() - timedelta(days=1)


def get_fetch_start_date(output_file):
    if not os.path.exists(output_file):
        return START_DATE

    existing_df = pd.read_parquet(output_file)
    if existing_df.empty:
        return START_DATE

    latest_date = pd.to_datetime(existing_df["time"]).max().date()
    return max(START_DATE, latest_date - timedelta(days=LOOKBACK_DAYS - 1))


def fetch_province_records(province_df, start_date, end_date):
    params = {
        "latitude": ",".join(province_df["latitude"].astype(str)),
        "longitude": ",".join(province_df["longitude"].astype(str)),
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": "Asia/Bangkok",
    }
    response = request_open_meteo(params)
    data = response.json()

    if isinstance(data, dict):
        if data.get("error"):
            raise RuntimeError(f"Open-Meteo API error: {data.get('reason')}")
        data = [data]
    if not isinstance(data, list) or len(data) != len(province_df):
        raise RuntimeError(
            "Open-Meteo returned an unexpected number of location results "
            f"({len(data) if isinstance(data, list) else 'invalid'} "
            f"for {len(province_df)} districts)."
        )

    records = []
    for location_index, result in enumerate(data):
        hourly = result.get("hourly")
        if not isinstance(hourly, dict) or not all(
            key in hourly for key in ["time", *HOURLY_VARIABLES]
        ):
            raise RuntimeError(
                f"Open-Meteo returned incomplete hourly data for location "
                f"{location_index + 1}."
            )

        district = province_df.iloc[location_index]
        district_df = pd.DataFrame(hourly)
        if district_df.empty:
            raise RuntimeError(
                f"Open-Meteo returned no hourly rows for "
                f"{district['districtNameEn']}."
            )
        if pd.to_datetime(district_df["time"]).max().date() < end_date:
            raise RuntimeError(
                f"Open-Meteo data for {district['districtNameEn']} does not "
                f"reach the requested end date {end_date.isoformat()}."
            )

        district_df["province"] = district["provinceNameEn"]
        district_df["district"] = district["districtNameEn"]
        district_df["latitude"] = district["latitude"]
        district_df["longitude"] = district["longitude"]
        district_df["elevation"] = district["elevation"]
        records.append(district_df)

    return pd.concat(records, ignore_index=True)


def write_parquet_atomic(dataframe, output_file):
    temporary_file = f"{output_file}.tmp"
    try:
        dataframe.to_parquet(temporary_file, index=False, compression="zstd")
        os.replace(temporary_file, output_file)
    finally:
        if os.path.exists(temporary_file):
            os.remove(temporary_file)


def update_province(province, locations_df, end_date):
    province_df = locations_df[locations_df["provinceNameEn"] == province].reset_index(
        drop=True
    )
    filename = f"{province.lower().replace(' ', '_')}.parquet"
    output_file = os.path.join(RAW_DATA_DIR, filename)
    start_date = get_fetch_start_date(output_file)

    if start_date > end_date:
        print(f"Skipping {province}: data is already current.")
        return output_file

    district_names = ", ".join(province_df["districtNameEn"])
    print(
        f"Fetching {province}, {len(province_df)} districts, "
        f"{start_date.isoformat()} to {end_date.isoformat()}. "
        f"Districts: {district_names}"
    )
    new_data = fetch_province_records(province_df, start_date, end_date)

    if os.path.exists(output_file):
        existing_data = pd.read_parquet(output_file)
        new_data = pd.concat([existing_data, new_data], ignore_index=True)

    new_data = new_data.drop_duplicates(
        subset=["time", "province", "district"], keep="last"
    ).sort_values(["time", "district"], ignore_index=True)

    float_columns = new_data.select_dtypes(include=["float64"]).columns
    new_data[float_columns] = new_data[float_columns].astype("float32")
    write_parquet_atomic(new_data, output_file)
    print(f"Saved {province}: {len(new_data):,} rows.")
    return output_file


def fetch_2026_to_present():
    locations_df = pd.read_csv("locations.csv")
    if locations_df.empty:
        raise RuntimeError("locations.csv contains no districts.")

    end_date = get_last_complete_day()
    if end_date < START_DATE:
        print("No 2026 historical data is available yet.")
        return

    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    provinces = locations_df["provinceNameEn"].drop_duplicates().tolist()
    province_files = []

    for index, province in enumerate(provinces, 1):
        print(f"[{index}/{len(provinces)}]")
        province_files.append(update_province(province, locations_df, end_date))
        if index < len(provinces):
            time.sleep(2)

    combined_data = pd.concat(
        [pd.read_parquet(path) for path in province_files], ignore_index=True
    )
    write_parquet_atomic(combined_data, COMBINED_FILE)
    print(
        f"Updated {COMBINED_FILE}: {len(combined_data):,} rows "
        f"through {end_date.isoformat()} (Asia/Bangkok)."
    )


if __name__ == "__main__":
    fetch_2026_to_present()
