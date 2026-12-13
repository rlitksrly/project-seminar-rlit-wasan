import os
import time
import pandas as pd
import requests


def fetch_historical_data():
  locations_df = pd.read_csv("locations.csv")
  os.makedirs("data/raw_provinces", exist_ok=True)

  start_date = "2015-01-01"
  end_date = "2025-12-31"
  url = "https://archive-api.open-meteo.com/v1/archive"

  provinces = locations_df["provinceNameEn"].unique()
  all_province_files = []

  for idx, prov in enumerate(provinces, 1):
    output_file = f"data/raw_provinces/{prov.lower().replace(' ', '_')}.parquet"
    all_province_files.append(output_file)

    # ถ้าเคยดึงจังหวัดนี้เสร็จแล้วให้ข้ามไปเลย (เผื่อเน็ตหลุดแล้วมารันใหม่)
    if os.path.exists(output_file):
      print(f"[{idx}/{len(provinces)}] ข้าม {prov} (มีไฟล์อยู่แล้ว)")
      continue

    prov_df = locations_df[locations_df["provinceNameEn"] == prov].reset_index(
        drop=True
    )
    lats = ",".join(prov_df["latitude"].astype(str))
    lons = ",".join(prov_df["longitude"].astype(str))

    print(
        f"[{idx}/{len(provinces)}] กำลังดึงข้อมูลจังหวัด {prov}"
        f" ({len(prov_df)} อำเภอ) ปี 2015-2025..."
    )

    params = {
        "latitude": lats,
        "longitude": lons,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed_10m",
            "cloud_cover",
            "shortwave_radiation",
            "direct_normal_irradiance",
            "diffuse_radiation",
        ],
        "timezone": "Asia/Bangkok",
    }

    try:
      response = requests.get(url, params=params, timeout=120)
      response.raise_for_status()
      data = response.json()

      if isinstance(data, dict):
        data = [data]

      prov_records = []
      for d_idx, res in enumerate(data):
        df_temp = pd.DataFrame(res["hourly"])
        df_temp["province"] = prov_df.loc[d_idx, "provinceNameEn"]
        df_temp["district"] = prov_df.loc[d_idx, "districtNameEn"]
        df_temp["latitude"] = prov_df.loc[d_idx, "latitude"]
        df_temp["longitude"] = prov_df.loc[d_idx, "longitude"]
        df_temp["elevation"] = prov_df.loc[d_idx, "elevation"]
        prov_records.append(df_temp)

      final_prov_df = pd.concat(prov_records, ignore_index=True)

      # แปลงชนิดข้อมูลให้ประหยัดแรมและพื้นที่จัดเก็บ (float64 -> float32)
      float_cols = final_prov_df.select_dtypes(include=["float64"]).columns
      final_prov_df[float_cols] = final_prov_df[float_cols].astype("float32")

      final_prov_df.to_parquet(output_file, index=False, compression="zstd")
      print(
          f"   -> บันทึก {prov} สำเร็จ ({len(final_prov_df):,} แถว)"
          " พัก 15 วินาที..."
      )

      # หน่วงเวลาป้องกันติด Rate Limit ของ Open-Meteo
      time.sleep(15)

    except Exception as e:
      print(f"   -> เกิดข้อผิดพลาดที่จังหวัด {prov}: {e}")
      print("   -> หยุดการทำงานชั่วคราว (สามารถรันสคริปต์ซ้ำเพื่อทำต่อจากจุดเดิมได้)")
      break

  # รวมไฟล์ทุกจังหวัดเข้าด้วยกันเมื่อครบทั้ง 9 จังหวัด
  if all(os.path.exists(f) for f in all_province_files):
    print("\nกำลังรวมข้อมูลทั้ง 9 จังหวัดเป็นไฟล์หลักไฟล์เดียว...")
    combined_df = pd.concat(
        [pd.read_parquet(f) for f in all_province_files], ignore_index=True
    )
    combined_df.to_parquet(
        "data/historical_2015_2025.parquet", index=False, compression="zstd"
    )
    print(f"เสร็จสมบูรณ์! ข้อมูลทั้งหมด {len(combined_df):,} แถว")


if __name__ == "__main__":
  fetch_historical_data()