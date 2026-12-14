import os
import time
from datetime import date

import pandas as pd
import pyarrow.parquet as pq
import requests


START_YEAR = 2015
END_YEAR = 2025
MAX_YEARLY_CHUNKS_PER_RUN = int(os.getenv("HISTORICAL_CHUNKS_PER_RUN", "10"))
REQUEST_ATTEMPTS = 3
RAW_DATA_DIR = "data/2015_2025/raw_provinces"
YEARLY_CHUNK_DIR = "data/2015_2025/yearly_chunks"
COMBINED_FILE = "data/2015_2025/historical_2015_2025.parquet"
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


def write_parquet_atomic(dataframe, output_file):
    temporary_file = f"{output_file}.tmp"
    try:
        dataframe.to_parquet(temporary_file, index=False, compression="zstd")
        os.replace(temporary_file, output_file)
    finally:
        if os.path.exists(temporary_file):
            os.remove(temporary_file)


def combine_parquet_files(input_files, output_file):
    temporary_file = f"{output_file}.tmp"
    writer = None
    try:
        for input_file in input_files:
            parquet_file = pq.ParquetFile(input_file)
            for batch in parquet_file.iter_batches(batch_size=65536):
                if writer is None:
                    writer = pq.ParquetWriter(
                        temporary_file, batch.schema, compression="zstd"
                    )
                writer.write_batch(batch)

        if writer is None:
            raise RuntimeError("No Parquet rows were available to combine.")

        writer.close()
        writer = None
        os.replace(temporary_file, output_file)
    finally:
        if writer is not None:
            writer.close()
        if os.path.exists(temporary_file):
            os.remove(temporary_file)


def fetch_province_year(province_df, year):
    year_start = date(year, 1, 1)
    year_end = date(year, 12, 31)
    expected_hours = (year_end - year_start).days * 24 + 24
    params = {
        "latitude": ",".join(province_df["latitude"].astype(str)),
        "longitude": ",".join(province_df["longitude"].astype(str)),
        "start_date": year_start.isoformat(),
        "end_date": year_end.isoformat(),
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
                f"{location_index + 1} in {year}."
            )

        district_df = pd.DataFrame(hourly)
        if len(district_df) != expected_hours:
            raise RuntimeError(
                f"Expected {expected_hours} hourly rows for location "
                f"{location_index + 1} in {year}; got {len(district_df)}."
            )
        timestamps = pd.to_datetime(district_df["time"])
        if (
            timestamps.min().date() != year_start
            or timestamps.max().date() != year_end
        ):
            raise RuntimeError(
                f"Hourly data for location {location_index + 1} "
                f"does not cover all of {year}."
            )

        district = province_df.iloc[location_index]
        district_df["province"] = district["provinceNameEn"]
        district_df["district"] = district["districtNameEn"]
        district_df["latitude"] = district["latitude"]
        district_df["longitude"] = district["longitude"]
        district_df["elevation"] = district["elevation"]
        records.append(district_df)

    return pd.concat(records, ignore_index=True)


def fetch_historical_data():
    if MAX_YEARLY_CHUNKS_PER_RUN < 1:
        raise ValueError("HISTORICAL_CHUNKS_PER_RUN must be at least 1.")

    if os.path.exists(COMBINED_FILE):
        print(f"Historical dataset already exists: {COMBINED_FILE}")
        return True

    locations_df = pd.read_csv("locations.csv")
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    os.makedirs(YEARLY_CHUNK_DIR, exist_ok=True)

    provinces = locations_df["provinceNameEn"].drop_duplicates().tolist()
    province_files = {}
    completed_provinces = set()

    for province in provinces:
        filename = f"{province.lower().replace(' ', '_')}.parquet"
        output_file = os.path.join(RAW_DATA_DIR, filename)
        province_files[province] = output_file
        if os.path.exists(output_file):
            completed_provinces.add(province)
            print(f"Using completed local data for {province}.")

    downloaded_chunks = 0
    for province in provinces:
        if province in completed_provinces:
            continue

        province_df = locations_df[
            locations_df["provinceNameEn"] == province
        ].reset_index(drop=True)
        district_names = ", ".join(province_df["districtNameEn"])
        chunk_dir = os.path.join(
            YEARLY_CHUNK_DIR, province.lower().replace(" ", "_")
        )
        os.makedirs(chunk_dir, exist_ok=True)
        year_files = []

        print(
            f"Preparing {province} ({len(province_df)} districts): "
            f"{district_names}"
        )

        for year in range(START_YEAR, END_YEAR + 1):
            chunk_file = os.path.join(chunk_dir, f"{year}.parquet")
            year_files.append(chunk_file)
            if os.path.exists(chunk_file):
                print(f"  Skipping {year}: completed checkpoint exists.")
                continue

            if downloaded_chunks >= MAX_YEARLY_CHUNKS_PER_RUN:
                print(
                    f"Reached the per-run limit of "
                    f"{MAX_YEARLY_CHUNKS_PER_RUN} yearly chunks. "
                    "Saved checkpoints will resume on the next run."
                )
                return False

            print(f"  Fetching {province} for {year}...")
            try:
                year_df = fetch_province_year(province_df, year)
            except requests.HTTPError as error:
                if error.response is not None and error.response.status_code == 429:
                    print(
                        "Open-Meteo rate limit reached. Completed yearly "
                        "checkpoints are saved; the next run will resume."
                    )
                    return False
                raise

            float_columns = year_df.select_dtypes(include=["float64"]).columns
            year_df[float_columns] = year_df[float_columns].astype("float32")
            write_parquet_atomic(year_df, chunk_file)
            downloaded_chunks += 1
            print(f"  Saved {year}: {len(year_df):,} rows.")
            time.sleep(2)

        combine_parquet_files(year_files, province_files[province])
        for year_file in year_files:
            os.remove(year_file)
        os.rmdir(chunk_dir)
        print(f"Completed {province}.")

    if all(os.path.exists(path) for path in province_files.values()):
        print("Combining all province files...")
        combine_parquet_files(list(province_files.values()), COMBINED_FILE)
        print(f"Done! Saved {COMBINED_FILE}.")
        return True

    print("Historical data is incomplete; rerun to resume saved checkpoints.")
    return False


if __name__ == "__main__":
    fetch_historical_data()
