# Solar Radiation Forecasting — Model Comparison Pipeline

พยากรณ์รังสีแสงอาทิตย์รายชั่วโมง (`shortwave_radiation`, W/m²) จากข้อมูลสภาพอากาศ Open-Meteo
สำหรับ 9 จังหวัด 93 อำเภอ ทางภาคเหนือและภาคกลางตอนบนของประเทศไทย (ปี 2015–2026)
พร้อมเปรียบเทียบโมเดล 3 ตัว: Multiple Linear Regression (baseline), LightGBM และ XGBoost

## Pipeline Diagram

![Solar radiation model comparison pipeline](results/pipeline_diagram.png)

แผนภาพด้านบนสร้างจาก `make_pipeline_diagram.py` (matplotlib, 16:9, 300 dpi) — รันใหม่ได้ด้วย
`venv\Scripts\python.exe make_pipeline_diagram.py`

### Mermaid Diagram

```mermaid
flowchart TB
    subgraph TRIG["GitHub Actions Triggers"]
        direction LR
        T1["Schedule · cron 00:20 UTC"]
        T2["Manual dispatch · workflow_dispatch"]
    end

    subgraph DS["Data Sources · read-only"]
        direction LR
        D1["historical_2015_2025.parquet<br/>8,968,176 rows · 2015–2025"]
        D2["historical_2026_present.parquet<br/>787,896 rows · 2026-01-01 → 2026-12-19"]
        D3["locations.csv<br/>93 districts · lat / lon / elevation"]
    end

    subgraph PREP["Preprocessing & Temporal Split"]
        direction LR
        P1["Concatenate 2 files → 9,756,072 hourly rows<br/>13 shared features · no shuffle"]
        P2["Train 2015–2024<br/>8,153,496 rows"]
        P3["Validation 2025<br/>814,680 rows"]
        P4["Test 2026<br/>787,896 rows"]
    end

    subgraph MODEL["Model Training & Evaluation"]
        direction LR
        M1["Multiple Linear Regression<br/>(Baseline)"]
        M2["LightGBM Regressor"]
        M3["XGBoost Regressor"]
        EV["Evaluate on Test Set · MAE · RMSE · R²<br/>Full test: 787,896 rows<br/>Daytime-only: 417,753 rows (radiation > 0)"]
    end

    subgraph OUT["Output Artifacts · results/"]
        direction LR
        A1["data_summary.txt"]
        A2["model_comparison.csv<br/>model_comparison_daytime.csv"]
        A3["model_comparison_bar.png<br/>prediction_vs_actual.png"]
        A4["run_log.txt"]
    end

    subgraph GIT["Auto Commit & Push · github-actions bot"]
        direction LR
        G1["git add results/"]
        G2["git commit"]
        G3["git push origin exp/model-comparison"]
        G4["main untouched — merge via Pull Request"]
    end

    TRIG -->|trigger| DS
    D1 --> P1
    D2 --> P1
    D3 -.->|validate locations| P1
    P1 --> P2
    P1 --> P3
    P1 --> P4
    P2 --> M1
    P2 --> M2
    P2 --> M3
    P3 -.->|early stopping| M2
    P3 -.->|early stopping| M3
    P4 --> EV
    M1 --> EV
    M2 --> EV
    M3 --> EV
    EV --> A2
    EV --> A3
    P1 --> A1
    EV --> A4
    A1 --> G1
    A2 --> G1
    A3 --> G1
    A4 --> G1
    G1 --> G2
    G2 --> G3
    G3 -.-> G4

    classDef trig fill:#EEF2FF,stroke:#4F46E5,stroke-width:2px,color:#1E1B4B
    classDef data fill:#EFF6FF,stroke:#2563EB,stroke-width:2px,color:#1E3A8A
    classDef prep fill:#F5F3FF,stroke:#7C3AED,stroke-width:2px,color:#4C1D95
    classDef model fill:#F0FDFA,stroke:#0D9488,stroke-width:2px,color:#134E4A
    classDef out fill:#FFFBEB,stroke:#D97706,stroke-width:2px,color:#78350F
    classDef git fill:#FDF2F8,stroke:#DB2777,stroke-width:2px,color:#831843

    class T1,T2 trig
    class D1,D2,D3 data
    class P1,P2,P3,P4 prep
    class M1,M2,M3,EV model
    class A1,A2,A3,A4 out
    class G1,G2,G3,G4 git

    style TRIG fill:#F8FAFF,stroke:#4F46E5,stroke-width:1.5px
    style DS fill:#F8FBFF,stroke:#2563EB,stroke-width:1.5px
    style PREP fill:#FAF8FF,stroke:#7C3AED,stroke-width:1.5px
    style MODEL fill:#F7FEFD,stroke:#0D9488,stroke-width:1.5px
    style OUT fill:#FFFCF5,stroke:#D97706,stroke-width:1.5px
    style GIT fill:#FFF7FB,stroke:#DB2777,stroke-width:1.5px
    linkStyle default stroke:#64748B,stroke-width:1.5px
```

## ขั้นตอนของ Pipeline

| ขั้น | รายละเอียด |
| --- | --- |
| 0. GitHub Actions Triggers | `weather-data.yml` (schedule cron 00:20 UTC + `workflow_dispatch`) และ `historical-weather-data.yml` (`workflow_dispatch`) ดึงข้อมูลจาก Open-Meteo API แล้ว commit เข้า `data/` |
| 1. Data Sources (read-only) | `data/2015_2025/historical_2015_2025.parquet` (8,968,176 แถว, 2015–2025), `data/2026_present/historical_2026_present.parquet` (787,896 แถว, 2026-01-01 ถึง 2026-12-19), `locations.csv` (93 อำเภอ) — ไม่มี missing values, panel ครบทุกชั่วโมงของทุกอำเภอ และ pipeline ไม่แก้ไฟล์ใน `data/` |
| 2. Preprocessing & Temporal Split | ต่อ 2 ไฟล์ → 9,756,072 แถว; 13 ฟีเจอร์ร่วม (เวลา: hour/month/sin-cos, สภาพอากาศชั่วโมงเดียวกัน: temperature_2m, relative_humidity_2m, wind_speed_10m, cloud_cover, ตำแหน่ง: latitude/longitude/elevation); ตัด `direct_normal_irradiance` และ `diffuse_radiation` ออกเพราะเป็นองค์ประกอบของ target (leakage); แบ่งตามลำดับเวลาโดยไม่สุ่มแถว: Train 2015–2024 = 8,153,496 แถว, Validation 2025 = 814,680 แถว (early stopping), Test 2026 = 787,896 แถว |
| 3. Model Training & Evaluation | ฝึก 3 โมเดลด้วยฟีเจอร์ชุดเดียวกัน (seed 42) ประเมิน MAE, RMSE, R² บน Test Set ทั้ง Full test set (787,896 แถว) และ Daytime-only (`shortwave_radiation > 0`, 417,753 แถว = 53.0%) |
| 4. Output Artifacts | บันทึกทุกอย่างลง `results/` (ดูตารางด้านล่าง) |
| 5. Auto Commit & Push | commit `results/` แล้ว push กลับไปที่ branch `exp/model-comparison` ซึ่งแยกจาก `main` — รวมกลับเข้า `main` ผ่าน Pull Request เท่านั้น |

## ผลลัพธ์ (Test Set ปี 2026)

| Model | MAE | RMSE | R² | MAE (daytime) | RMSE (daytime) | R² (daytime) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Multiple Linear Regression (Baseline) | 81.3903 | 115.6433 | 0.8447 | 127.2476 | 149.3870 | 0.7207 |
| LightGBM Regressor | 21.7298 | 47.3872 | 0.9739 | 40.7377 | 65.0722 | 0.9470 |
| XGBoost Regressor | 21.6742 | 47.3578 | 0.9740 | 40.4688 | 65.0272 | 0.9471 |

- Daytime-only = เฉพาะแถวที่ `shortwave_radiation > 0` (ตัดแถวกลางคืนที่มีค่าเป็น 0 ออก 46.98% ของ Test)
- XGBoost และ LightGBM ให้ผลต่างกันเพียง ~0.06% ใน RMSE (ถือว่าเสมอกัน) แต่ LightGBM เทรนเร็วกว่า ~2 เท่า

## ไฟล์ในโปรเจกต์

```
compare_models.py            # pipeline: ตรวจสอบข้อมูล -> split -> เทรน 3 โมเดล -> CSV + กราฟ
make_pipeline_diagram.py     # สร้าง results/pipeline_diagram.png (แผนภาพในหน้านี้)
fetch_historical_2015_2025.py, fetch_2026_to_present.py, build_location.py
                             # ดึงข้อมูล Open-Meteo และสร้าง locations.csv
locations.csv                # 93 อำเภอ (พิกัด + elevation)
data/                        # Parquet (read-only สำหรับ pipeline ของโมเดล)
results/                     # ผลลัพธ์ทั้งหมด (ดูด้านล่าง)
.github/workflows/           # GitHub Actions: อัปเดตข้อมูลรายวัน + backfill
```

ไฟล์ใน `results/`:

| ไฟล์ | เนื้อหา |
| --- | --- |
| `data_summary.txt` | โครงสร้างข้อมูลทั้ง 2 Parquet + locations.csv, missing values, ความครบถ้วนของ panel |
| `model_comparison.csv` | MAE / RMSE / R² บน Test Set (full) + validation + เวลาเทรน |
| `model_comparison_daytime.csv` | MAE / RMSE / R² เฉพาะแถว daytime (`shortwave_radiation > 0`) |
| `model_comparison_bar.png` | กราฟแท่ง 3 แผง grouped bars (full vs daytime-only), 300 dpi |
| `prediction_vs_actual.png` | ค่าจริงเทียบค่าพยากรณ์ 168 ชั่วโมงแรกของ Test Set + แผง error, 300 dpi |
| `run_log.txt` | log การรันทั้งหมดของ `compare_models.py` |
| `pipeline_diagram.png` | แผนภาพ Pipeline (16:9, 300 dpi) สำหรับสไลด์ |

## วิธีรัน

```bash
# venv มี pandas, pyarrow, numpy, scikit-learn, lightgbm, xgboost, matplotlib
venv\Scripts\python.exe compare_models.py         # ~10-13 นาที (train 8.15M แถว, 12 threads)
venv\Scripts\python.exe make_pipeline_diagram.py  # ไม่กี่วินาที
```

## หมายเหตุ

- เวลาในข้อมูลเป็นเวลาท้องถิ่น Asia/Bangkok (UTC+7) ตามสคริปต์ดึงข้อมูล
- ฟีเจอร์สภาพอากาศเป็นค่า ณ ชั่วโมงเดียวกับเป้าหมาย (nowcasting) ไม่ใช่การพยากรณ์ล่วงหน้า
- R² ของ Full test set สูงเพราะแถวกลางคืน (~47%) มีค่าเป็น 0 ซึ่งทุกโมเดลทำนายได้แม่น — ควรดูตาราง daytime-only คู่กัน
- dependencies ของโมเดล (`scikit-learn`, `lightgbm`, `xgboost`, `matplotlib`) ไม่ได้อยู่ใน `requirements.txt` เพราะ workflow ใช้ไฟล์นั้นสำหรับดึงข้อมูลเท่านั้น (ติดตั้งไว้ใน `venv/` ของเครื่อง)
