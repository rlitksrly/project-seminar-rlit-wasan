import csv
import json
from urllib.parse import urlencode
from urllib.request import urlopen


TARGET_PROVINCES = {
    "พิษณุโลก",
    "สุโขทัย",
    "อุตรดิตถ์",
    "เพชรบูรณ์",
    "พิจิตร",
    "กำแพงเพชร",
    "นครสวรรค์",
    "อุทัยธานี",
    "ตาก",
}

DISTRICTS_URL = (
    "https://raw.githubusercontent.com/chingchai/OpenGISData-Thailand/"
    "fafcea179cda88b689f5697c3866a449e79cd298/districts.geojson"
)
DISTRICTS_ATTRIBUTION = (
    "OpenGISData-Thailand by Chingchai Humhong, CC BY 4.0 "
    "(https://github.com/chingchai/OpenGISData-Thailand)"
)
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
OUTPUT_FILE = "locations.csv"
MAX_ELEVATION_LOCATIONS = 100


def download_json(url):
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def fetch_elevations(locations):
    elevations = []
    for start in range(0, len(locations), MAX_ELEVATION_LOCATIONS):
        batch = locations[start : start + MAX_ELEVATION_LOCATIONS]
        params = {
            "latitude": ",".join(str(row["latitude"]) for row in batch),
            "longitude": ",".join(str(row["longitude"]) for row in batch),
        }
        url = f"{ELEVATION_URL}?{urlencode(params)}"
        result = download_json(url)

        if result.get("error"):
            raise RuntimeError(f"Open-Meteo Elevation API error: {result.get('reason')}")

        batch_elevations = result.get("elevation")
        if not isinstance(batch_elevations, list) or len(batch_elevations) != len(batch):
            raise RuntimeError(
                "Open-Meteo returned an unexpected number of elevation values "
                f"({len(batch_elevations) if isinstance(batch_elevations, list) else 'invalid'} "
                f"for {len(batch)} locations)."
            )
        elevations.extend(batch_elevations)

    return elevations


def generate_lower_north_locations():
    print("Downloading district centroid coordinates for Thailand...")
    geo_data = download_json(DISTRICTS_URL)
    if "features" not in geo_data:
        raise RuntimeError("The district GeoJSON contains no features.")

    locations = []
    for feature in geo_data["features"]:
        props = feature.get("properties", {})
        if props.get("pro_th") not in TARGET_PROVINCES:
            continue

        latitude = props.get("lat")
        longitude = props.get("lon")
        if not isinstance(latitude, (int, float)) or not isinstance(
            longitude, (int, float)
        ):
            raise RuntimeError(
                f"Missing centroid coordinates for district {props.get('amp_en')} "
                f"in {props.get('pro_en')}."
            )

        locations.append(
            {
                "provinceNameEn": props["pro_en"],
                "provinceNameTh": props["pro_th"],
                "districtNameEn": props["amp_en"],
                "districtNameTh": props["amp_th"],
                "latitude": round(latitude, 6),
                "longitude": round(longitude, 6),
                "districtCode": props["amp_code"],
            }
        )

    found_provinces = {row["provinceNameTh"] for row in locations}
    missing_provinces = TARGET_PROVINCES - found_provinces
    if missing_provinces:
        raise RuntimeError("One or more target provinces are missing from the geodata.")
    if len({row["districtCode"] for row in locations}) != len(locations):
        raise RuntimeError("Duplicate district codes found in the geodata.")

    print(f"Found {len(locations)} districts in 9 provinces. Fetching elevations...")
    elevations = fetch_elevations(locations)
    for location, elevation in zip(locations, elevations):
        if not isinstance(elevation, (int, float)):
            raise RuntimeError(
                f"Open-Meteo returned an invalid elevation for "
                f"{location['districtNameEn']}."
            )
        location["elevation"] = elevation

    fieldnames = [
        "provinceNameEn",
        "provinceNameTh",
        "districtNameEn",
        "districtNameTh",
        "latitude",
        "longitude",
        "elevation",
    ]
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            {field: location[field] for field in fieldnames}
            for location in locations
        )

    print(
        f"Saved {OUTPUT_FILE} with {len(locations)} districts. "
        f"Centroid source: {DISTRICTS_ATTRIBUTION}."
    )


if __name__ == "__main__":
    generate_lower_north_locations()
