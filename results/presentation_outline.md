# Presentation Outline — Multi-Domain Spatio-Temporal Forecasting System
### 9 จังหวัดภาคเหนือตอนล่าง (93 อำเภอ) | ข้อมูลรายชั่วโมง 2015–2026 | Offline Pipeline (CPU-only)

> ตัวเลขทั้งหมดในไฟล์นี้ดึงจากตารางจริงใน `results/tables/` (01–13, 15) และ `results/logs/` — ไม่ได้สมมติขึ้นเอง  
> รูปกราฟทั้งหมดอยู่ใน `results/figures/` (PNG 300 dpi, English labels)

---

## Slide 1 — ปัญหาและข้อมูล (Problem & Data)

**Bullet points สำหรับสไลด์**
- เป้าหมาย: พยากรณ์ตัวชี้วัดพลังงาน/เกษตร/ความร้อน/ความเสี่ยง ล่วงหน้า **1 ชั่วโมง (t+1h)** เชิงพื้นที่-เวลา ครบ 9 จังหวัดภาคเหนือตอนล่าง
- ข้อมูลจริงจาก Open-Meteo (รายชั่วโมง 93 อำเภอ) + `locations.csv` — ใช้ 2 ไฟล์ Parquet ที่รวมแล้วเท่านั้น
- ตัวแปรอากาศ 7 ตัว: อุณหภูมิ 2 ม., RH, ลม 10 ม., เมฆ, GHI, DNI, DHI (units: °C, %, km/h, %, W/m²)
- Timezone: Asia/Bangkok (UTC+7, wall-clock ไม่มี DST) — ตรวจครบทุกแถว
- Temporal split เท่านั้น: Train 2015–2024 / Val 2025 / Test 2026 (ห้าม shuffle)

**Key numbers (จาก 01_data_integrity_report.csv, 04_split_summary.csv)**
- รวม **9,756,072 แถว** = 93 อำเภอ × 104,904 ชั่วโมง (2015-01-01 00:00 ถึง 2026-12-19 23:00)
- ไฟล์ 2015–2025: 8,968,176 แถว | ไฟล์ 2026–present: 787,896 แถว
- Null 0 ทุกคอลัมน์, duplicate 0, hourly grid ครบ 100%, ไม่มีช่วงเวลาซ้ำซ้อนระหว่าง 2 ไฟล์
- QC ผ่าน: Step 1 = **32/32**, Step 2 = **18/18**, Step 3 = **13/13**
- Hourly rows: train **8,151,171** (83.57%) / val **814,680** (8.35%) / test **787,896** (8.08%)
- Daily rows: train 331,359 / val 33,945 / test 32,829

**Figures**
- `results/figures/F01_data_coverage.png` — heatmap ความครบถ้วนรายเดือน ปี 2015–2026
- (ถ้าต้องการโชว์ภาพรวมทั้งระบบ) `results/figures/F16_pipeline_diagram.png`

---

## Slide 2 — Pipeline และ Anti-Leakage

**Bullet points สำหรับสไลด์**
- Offline 8 ขั้น: Load/Merge → 5 Physics Modules → Framing & Temporal Split → Regression (MLR/LightGBM/XGBoost/LSTM) → Risk Models → SHAP → Report & Plots
- โครงสร้างโมเดล: hourly matrix **72 features, 8 targets** (4 primary + 4 secondary); daily matrix **20 features, 2 targets**
- **Anti-leakage 4 ชั้น**:
  1. ทุก feature ใช้ข้อมูลที่เวลา **≤ t** เท่านั้น; target อยู่ที่ **t + 1h**
  2. Lags (1, 2, 3, 24) และ rolling 3h/24h เป็น causal — window สิ้นสุดที่ t
  3. แบ่ง split ตาม **ปีของ target timestamp** (ไม่ใช่ feature timestamp) → ข้ามขอบ split ไม่ได้
  4. Scaler / climatology / quantile / class weights fit บน **train เท่านั้น**
- Warm-up drop: hourly 24 ชม.แรกต่ออำเภอ (lag 24/rolling 24); daily drop 89 วันแรก (drought 90d ยังไม่ครบ)
- ตรวจ leakage จริง: `feature_time + 1h == target_time` ทุกแถว; `target_p_pv == p_pv(target_time)` max diff **0.0**; `lag1` diff **0.0**; rolling diff **1.9e-06** (float32); NaN **0** ทุก split

**Key numbers**
- Train 2015–2024 = 8,151,171 แถว; Val 2025 = 814,680; Test 2026 (ถึง 19 ธ.ค.) = 787,896
- Daily matrix: 398,133 แถว = 93 อำเภอ × 4,281 วัน (หลังตัด 89 วัน warm-up)
- 72 features = 26 physics/raw + 36 temporal (lags 20 + rolling 16) + 6 cyclic + 3 static + 1 categorical (`district_id`)
- Daily features 20 ตัว: สรุปรายวัน 10 ตัว (t_mean, t_max, t_min, rh_mean, wind_mean, cloud_mean, et0_day, cdh_day, heat_index_max, kt_day) + drought 7/30/90d + cyclic 4 + static 3
- Warm-up: 53 NaN cells/district ในไฟล์ hourly (lag/rolling/24h) → ถูกตัดทิ้งก่อนสร้าง model matrix ทั้งหมด

**Figures**
- `results/figures/F16_pipeline_diagram.png` — แผนภาพ offline pipeline ตั้งแต่ input ถึง report
- เอกสารประกอบ: `results/tables/03_feature_dictionary.csv` (133 แถว), `artifacts/models/features_manifest.json`

---

## Slide 3 — 5 Physics Modules (Feature & Target Engineering)

**Bullet points สำหรับสไลด์**
- **M1 Solar:** solar geometry (Spencer + EoT/longitude) → POA (tilt = latitude, albedo 0.2) → T_cell (NOCT 45°C) → **P_PV** (temp derating −0.004/°C) + **ramp rate**
- **M2 Microclimate:** Haversine 93×93 → k=5 เพื่อนบ้านใกล้สุดภายใน 100 km → IDW weight (power 1) → neighbor lags ของ cloud & wind ที่ **t−1, t−2** + own-minus-neighbor anomaly
- **M3 Agriculture:** **FAO-56 hourly Penman-Monteith** (u2 = 0.748×u10, cloud-based nighttime Rnl) → ET0 + VPD + ET0 24h; drought รายวัน = EDDI-style ET0 anomaly rolling 7/30/90 วัน (climatology จาก train)
- **M4 Cooling:** **Heat Index** (NOAA/Rothfusz, dry/humid adjustments, floor ที่ T_air) + **CDH = max(T − 26°C, 0)** + CDH 24h
- **M5 Risk:** Clearness Index Kt = GHI/G_ext (hourly/day) → daily 3-class: **Cloudy < 0.35 ≤ Partly < 0.65 ≤ Clear** (fixed thresholds) + Isolation Forest anomaly features

**Key numbers (จาก 02_feature_qc_report.csv)**
- ET0 daily mean **4.07 mm/day** (min 0.20, max 9.23); ET0 hourly max **0.949 mm/h**
- P_PV max **0.928 kW/kWp**; P_PV = 0 เมื่อ radiation ทั้ง 3 ตัวเป็น 0; ramp |max| **0.721 kW/kWp/h**
- CDH hourly max **18.70 °C·h**; Heat Index ≥ T_air ทุกแถว; VPD ≥ 0
- Kt_day range **0.039–0.753**; Kt hourly ถูก clip 0–1.5 (เฉพาะชั่วโมงแสงอ่อน)
- Daily class counts (ทั้งชุด): Cloudy **43,490** / Partly **304,845** / Clear **49,798** (daily matrix 398,133 แถว)

**Figures / เอกสาร**
- ใช้รูปประกอบได้: `results/figures/F04_actual_vs_predicted_p_pv.png` (ตัวอย่างพฤติกรรม P_PV รายชั่วโมง)
- `results/tables/03_feature_dictionary.csv` — สูตร/หน่วย/time semantics ของทุกคอลัมน์ (133 แถว)

---

## Slide 4 — Regression: 4 โมเดลเปรียบเทียบ + Trade-off เวลาเทรน

**Bullet points สำหรับสไลด์**
- เปรียบเทียบ **MLR / LightGBM / XGBoost / Multi-Output LSTM** บน test 2026 (n = 787,896) ต่อ 4 primary targets
- **XGBoost ชนะ 3/4 โมดูล** (p_pv, et0_h, cdh_hour); **LightGBM ชนะ cloud_cover** แต่ห่างจาก XGB เพียง 0.007 RMSE (เสมอในทางปฏิบัติ)
- GBDT ชนะ MLR ชัด: RMSE ลดลง **26.4%** (p_pv), **24.0%** (et0_h), **18.6%** (cdh_hour), **1.8%** (cloud_cover)
- LSTM ชนะ MLR 3/4 โมดูล แต่แพ้ GBDT ทุกโมดูล (และแพ้ MLR เล็กน้อยใน cloud_cover)
- Trade-off เวลา: LightGBM เร็วกว่า XGBoost ~2.2–2.3× โดยแลก RMSE ~1%; LSTM แพงที่สุด (train 970s + inference 641s)

**Key numbers — TEST 2026 (จาก 05_model_comparison_regression.csv, 15_best_model_scorecard.csv)**

| Module | Target | Model | MAE | RMSE | R² | train_s | best_iter |
|---|---|---|---|---|---|---|---|
| M1 Solar | target_p_pv | MLR | 0.0247 | 0.0428 | 0.9746 | 86.5* | – |
| M1 Solar | target_p_pv | LightGBM | 0.0143 | 0.0318 | 0.9860 | 133.4 | 347 |
| M1 Solar | target_p_pv | XGBoost | **0.0140** | **0.0315** | **0.9862** | 301.5 | 349 |
| M1 Solar | target_p_pv | LSTM | 0.0208 | 0.0384 | 0.9795 | 969.9 | ep 8 |
| M2 Microclimate | target_cloud_cover | MLR | 10.4446 | 16.7487 | 0.8261 | 86.5* | – |
| M2 Microclimate | target_cloud_cover | LightGBM | **10.2131** | **16.4481** | **0.8323** | 134.6 | 349 |
| M2 Microclimate | target_cloud_cover | XGBoost | 10.2180 | 16.4552 | 0.8321 | 275.0 | 260 |
| M2 Microclimate | target_cloud_cover | LSTM | 11.1782 | 17.0753 | 0.8192 | 969.9 | ep 8 |
| M3 Agriculture | target_et0_h | MLR | 0.0236 | 0.0381 | 0.9709 | 86.5* | – |
| M3 Agriculture | target_et0_h | LightGBM | 0.0161 | 0.0293 | 0.9827 | 142.5 | 350 |
| M3 Agriculture | target_et0_h | XGBoost | **0.0158** | **0.0290** | **0.9832** | 305.3 | 349 |
| M3 Agriculture | target_et0_h | LSTM | 0.0213 | 0.0348 | 0.9757 | 969.9 | ep 8 |
| M4 Cooling | target_cdh_hour | MLR | 0.3658 | 0.6189 | 0.9515 | 86.5* | – |
| M4 Cooling | target_cdh_hour | LightGBM | 0.2640 | 0.5085 | 0.9673 | 133.1 | 350 |
| M4 Cooling | target_cdh_hour | XGBoost | **0.2609** | **0.5040** | **0.9679** | 305.6 | 348 |
| M4 Cooling | target_cdh_hour | LSTM | 0.3541 | 0.5882 | 0.9562 | 969.9 | ep 8 |

\* MLR fit ทั้ง 4 targets พร้อมกันในครั้งเดียว (streaming Gram, float64) — train_seconds 86.5s รวมทั้ง 4 targets; predict_seconds 3.63s  
- Time อื่นๆ: LGBM train 133.1–142.5s/target, predict 32.1–35.8s; XGB train 275.0–305.6s/target, predict 6.5–8.9s; LSTM train 969.9s (ทั้ง 4 targets) + inference 640.6s

**หมายเหตุในตาราง (ต้องพูดบนสไลด์)**
- MLR: train เต็ม 8,151,171 แถว, 71 numeric features (ไม่รวม `district_id`)
- LightGBM/XGBoost: systematic subsample 1-in-5 = **1,630,235** จาก 8,151,171 แถว; ประเมินบน val/test เต็ม
- LSTM: lazy window seq 24h, 2×96 hidden + district embedding 8d; train 1-in-101 = **80,724** windows; best epoch 8/8

**Figures**
- `results/figures/F02_model_comparison_regression.png` — 4 modules × 3 metrics (MAE/RMSE/R²) grouped bars
- `results/figures/F15_model_scorecard.png` — heatmap R² และ RMSE rank (1 = best)

---

## Slide 5 — All-rows vs Daylight และ Seasonal Error

**Bullet points สำหรับสไลด์**
- P_PV มีstructural zeros กลางคืน (~47% ของ test) → R² all-rows ดูดีเกินจริง ต้องรายงาน **daylight subset (P_PV > 0)** คู่กันเสมอ
- Daylight = **417,753 แถว = 53.02%** ของ test; ทุกโมเดลยังทำได้ดี (XGB R² 0.9714, RMSE 0.0433; LSTM R² 0.9588, RMSE 0.0519)
- Seasonal error: **ฤดูฝนแย่สุด** สำหรับ p_pv (RMSE 0.0400 vs cool 0.0218) และ et0_h (0.0354 vs 0.0175); **ฤดูร้อนแย่สุด** สำหรับ CDH (0.5753 vs cool 0.3209); **ฤดูหนาวแย่สุด** สำหรับ cloud_cover (19.2256, R² 0.7261)
- แนวโน้มเดียวกันทุกโมเดล → เป็นข้อจำกัดของข้อมูล/ฤดูกาล ไม่ใช่ของโมเดลใดโมเดลหนึ่ง

**Key numbers — Daylight P_PV (06_model_comparison_daylight.csv, test, n=787,896 / daylight n=417,753)**

| Model | Subset | MAE | RMSE | R² |
|---|---|---|---|---|
| MLR | all | 0.0247 | 0.0428 | 0.9746 |
| MLR | daylight | 0.0395 | 0.0574 | 0.9497 |
| LightGBM | all | 0.0143 | 0.0318 | 0.9860 |
| LightGBM | daylight | 0.0267 | 0.0437 | 0.9709 |
| XGBoost | all | 0.0140 | 0.0315 | 0.9862 |
| XGBoost | daylight | 0.0261 | 0.0433 | 0.9714 |
| LSTM | all | 0.0208 | 0.0384 | 0.9795 |
| LSTM | daylight | 0.0350 | 0.0519 | 0.9588 |

**Key numbers — Seasonal (07_model_comparison_by_season.csv, test; best model per module: XGB ยกเว้น cloud = LightGBM)**

| Module | Season | n | MAE | RMSE | R² |
|---|---|---|---|---|---|
| M1 p_pv (XGB) | cool | 241,056 | 0.0090 | 0.0218 | 0.9941 |
| M1 p_pv (XGB) | hot | 205,344 | 0.0102 | 0.0245 | 0.9921 |
| M1 p_pv (XGB) | rainy | 341,496 | 0.0197 | 0.0400 | 0.9749 |
| M2 cloud (LGBM) | cool | 241,056 | 12.8850 | 19.2256 | 0.7261 |
| M2 cloud (LGBM) | hot | 205,344 | 10.6702 | 17.3385 | 0.8157 |
| M2 cloud (LGBM) | rainy | 341,496 | 8.0522 | 13.5098 | 0.7740 |
| M3 et0_h (XGB) | cool | 241,056 | 0.0098 | 0.0175 | 0.9930 |
| M3 et0_h (XGB) | hot | 205,344 | 0.0166 | 0.0279 | 0.9876 |
| M3 et0_h (XGB) | rainy | 341,496 | 0.0195 | 0.0354 | 0.9724 |
| M4 cdh_hour (XGB) | cool | 241,056 | 0.1499 | 0.3209 | 0.9798 |
| M4 cdh_hour (XGB) | hot | 205,344 | 0.3209 | 0.5753 | 0.9736 |
| M4 cdh_hour (XGB) | rainy | 341,496 | 0.3031 | 0.5606 | 0.9441 |

**Figures**
- `results/figures/F03_solar_daylight_comparison.png` — all vs daylight (MAE/RMSE/R²)
- `results/figures/F06_error_by_season.png` — MAE/RMSE แยก 3 ฤดู ต่อโมดูล (4 models)
- `results/figures/F04_actual_vs_predicted_*.png` (4 ไฟล์), `F05_scatter_pred_vs_actual.png`, `F07_spatial_error_map.png`

---

## Slide 6 — Classification & Anomaly (Module 5: Risk)

**Bullet points สำหรับสไลด์**
- **XGBoost 3-class classifier** พยากรณ์คลาส Kt รายวันแบบ day-ahead: ใช้ daily features ของวัน d → พยากรณ์คลาสของวัน d+1 (ไม่มีข้อมูลวันเป้าหมาย)
- Class imbalance สูง (Partly **75.6%** ของ train = 250,662/331,359) → ใช้ balanced sample weights [2.7972, 0.4406, 2.6802]; prune ด้วย early stopping mlogloss (val)
- **Isolation Forest** (200 trees, max_samples=0.5, contamination=1%) fit บน train เท่านั้น (331,359 วัน) — ตรวจ anomaly แบบ multivariate
- ผลทดสอบ: flagged **306 วัน (0.93%)**; ค่า Kt ของวันที่ถูก flag เฉลี่ยใกล้เคียงวันปกติ (0.5562 vs 0.5567) → ไม่ใช่แค่ "วันฟ้าขุ่น" แต่จับความผิดปกติร่วมของหลายตัวแปร
- Hotspot: Nam Nao 15.86%, Ban Khok 14.45%, Khao Kho 12.75% ของวันใน test

**Key numbers — Classification (08_classification_metrics.csv)**

| Split | n | Accuracy | Macro-F1 | Weighted-F1 | Log loss |
|---|---|---|---|---|---|
| val (2025) | 33,945 | 0.7283 | 0.6108 | 0.7622 | 0.5933 |
| test (2026) | 32,829 | **0.7355** | **0.5749** | **0.7696** | **0.5751** |

Per-class (test): Cloudy P 0.2285 / R 0.6752 / F1 0.3414 (n=1,755); Partly P 0.9309 / R 0.7410 / F1 0.8252 (n=27,412); Clear P 0.4547 / R 0.7228 / F1 0.5582 (n=3,662)  
Confusion matrix (test counts): Cloudy [1,185 / 545 / 25]; Partly [3,949 / 20,313 / 3,150]; Clear [53 / 962 / 2,647] (rows = true, cols = predicted)  
notes: best_iteration = 599 (ชนเพดาน 600 rounds)

**Key numbers — Anomaly (11_anomaly_summary.csv, 12_top_anomalies.csv)**

| Split | n_rows | n_flagged | flagged_% | mean_score |
|---|---|---|---|---|
| train | 331,359 | 3,314 | 1.0001 | 0.4318 |
| val | 33,945 | 406 | 1.1961 | 0.4319 |
| test | 32,829 | 306 | 0.9321 | 0.4350 |

- Diagnostics (test): flagged mean Kt_day 0.5562 vs normal 0.5567; flagged share ในกลุ่ม Kt ต่ำสุด 5% = **3.05%**
- Top flagged districts (test): Nam Nao 56/353 = **15.86%**; Ban Khok 51/353 = **14.45%**; Khao Kho 45/353 = **12.75%**; Tha Song Yang 19/353 = 5.38%
- Top flagged months (test): Oct 61/2,883 = **2.12%**; Sep 56/2,790 = **2.01%**; Apr 47/2,790 = **1.68%**
- Top anomaly: 2026-04-16 Phetchabun: Nam Nao, score **0.6271**, drought_30d **41.90**, t_max **35.8°C**; รองลงมา 2026-04-17 Nam Nao (0.6000, drought 44.34) และ 2026-04-15 Nam Nao (0.5967, drought 38.54)

**Figures**
- `results/figures/F08_confusion_matrix.png` — confusion matrix + per-class P/R/F1
- `results/figures/F09_anomaly_timeseries.png` — Kt_day + anomaly score + จุดที่ flagged (district ที่ flag มากสุด)
- `results/figures/F10_anomaly_by_month_district.png` — flagged rate (%) month × district

---

## Slide 7 — SHAP Explainability แยกตามฤดูกาล

**Bullet points สำหรับสไลด์**
- ใช้ **SHAP TreeExplainer** กับโมเดล GBDT ที่ชนะต่อโมดูล: M1 XGBoost, M2 LightGBM, M3 XGBoost, M4 XGBoost; Module 5 = XGBoost classifier
- Sample: test 30,000 แถว stratified by season (cool 9,178 / hot 7,819 / rainy 13,003); classifier 20,000 วัน
- **M1 Solar:** `hour_cos` สำคัญสุดทุกฤดู (0.1494 cool / 0.1495 hot / 0.1397 rainy) → ตามด้วย `p_pv`, `ghi_ext` — โมเดลเรียนรู้ฟิสิกส์แสงอาทิตย์ตามเวลาของวัน
- **M2 Microclimate:** `cloud_cover` เด่นสุด (35.68 / 37.88 / 29.73) → `cloud_minus_nbr` (5.52 / 4.59 / 3.62) และ `nbr_cloud_lag1` (2.27 / 2.23) — spatial lag ช่วยจริง; ฤดูฝนตัวที่ 3 เป็น `cloud_cover_roll24_mean` (1.74)
- **M3 Agriculture:** `hour_cos` (0.098 / 0.106 / 0.098) → `et0_h` → `t_cell`
- **M4 Cooling:** `temperature_2m` เด่นสุด (1.570 cool / 2.267 hot / 1.547 rainy; hot สูงกว่า cool ~44%) → `cdh_hour`; ฤดูร้อนตัวที่ 3 เป็น `ramp_pv` (0.157)
- **M5 Risk classifier:** `kt_day` (2.461 / 1.931 / 2.099) กับ `cloud_mean` (1.688 / 2.099 / 1.677) — ฤดูร้อน `cloud_mean` แซงขึ้นมาเป็นอันดับ 1; `doy_sin`/`doy_cos` สะท้อนฤดูกาล

**Key numbers (13_shap_importance_by_season.csv, 1,232 rows = 72 features × 4 season × 4 modules + 20 features × 4 × 1 classifier)**
- mean |SHAP| ต่อฤดู (cool/hot/rainy) ของ top-1 ต่อโมดูล: M1 0.1494/0.1495/0.1397; M2 35.6774/37.8788/29.7339; M3 0.0979/0.1060/0.0982; M4 1.5701/2.2669/1.5472; M5 classifier 2.4608/2.0986/2.0988
- คอลัมน์ในตาราง: module, target, model, season (all/cool/hot/rainy), feature, mean_abs_shap, mean_signed_shap, rank_in_season, rank_global, n_samples

**Figures**
- `results/figures/F11_shap_summary_p_pv.png`, `F11_shap_summary_cloud_cover.png`, `F11_shap_summary_et0_h.png`, `F11_shap_summary_cdh_hour.png` — beeswarm top 15 features
- `results/figures/F12_shap_seasonal_importance.png` — heatmap top 8 features × 3 ฤดู ต่อโมดูล
- `results/figures/F13_shap_dependence_top.png` — dependence ของ top 3 features ต่อโมดูล (colored by season)
- `results/figures/F14_shap_waterfall_case.png` — ตัวอย่าง contributions ของชั่วโมง P_PV สูงสุด/ต่ำสุดใน sample

---

## Slide 8 — ข้อจำกัด สรุป และแนวทางต่อยอด

**Bullet points สำหรับสไลด์**
- **ข้อจำกัดหลัก (ต้องพูดตรงไปตรงมา)**
  1. Target ทั้งหมดเป็น **physics-derived proxy** (P_PV, ET0, CDH, Kt, drought) คำนวณจากตัวแปรอากาศชุดเดียวกับ input — ไม่ใช่ค่าที่วัดจากโรงไฟฟ้า/เซนเซอร์จริง
  2. Horizon = **t+1h เท่านั้น** (config เตรียม multi-horizon 1/3/6/24 ไว้แต่ยังไม่รัน)
  3. ไม่มีข้อมูลฝน → drought เป็น **EDDI-style ET0 anomaly** ไม่ใช่ water balance
  4. Radiation ของ Open-Meteo เป็น hourly mean แต่ solar geometry เป็น instantaneous → ค่าต่างเล็กน้อยช่วง sunrise/sunset (P_PV สูงสุด 0.077 kW/kWp ขณะ ghi_ext=0)
  5. CPU budget: GBDT ใช้ 1-in-5 subsample; LSTM ใช้ 1-in-101 endpoints; หลายโมเดลชนเพดาน rounds (GBDT 350, classifier 600→best_iter 599, LSTM epoch 8/8 ที่ val loss ยังลด)
- **สิ่งที่พิสูจน์ได้:** pipeline ตรวจ leakage ได้จริง, GBDT ชนะ MLR อย่างมีนัยสำคัญ 3/4 โมดูล, spatial lag สำคัญต่อ cloud, SHAP สอดคล้องฟิสิกส์ทุกโมดูล, anomaly hotspots ตรงพื้นที่สูง/แล้งจัด
- **แนวทางต่อยอด:** multi-horizon + prediction intervals (quantile), เพิ่มฝน/ความชื้นดิน, validate กับข้อมูล PV/soil จริง, fine-tune รายอำเภอ, drift monitoring, ทำ daily pipeline/deployment เมื่อพร้อม

**Key numbers (สรุปทั้งงาน)**
- ข้อมูล 9,756,072 แถว | 93 อำเภอ | 104,904 ชั่วโมง | QC 32/32 + 18/18 + 13/13
- โมเดลทั้งหมด: MLR 4, LightGBM 4, XGBoost 4, LSTM 1 (multi-output), XGBoost classifier 1, Isolation Forest 1 = 15 โมเดล
- ผลลัพธ์: 16 ตาราง CSV (01–15 + 05_step3_qc + 05b_history) + 22 รูป PNG (300 dpi) + โมเดล/predictions/SHAP arrays + `results/final_report.md`

**Figures**
- `results/figures/F16_pipeline_diagram.png` (สรุปภาพรวม)
- `results/final_report.md` (รายงานฉบับเต็ม)

---

## Q&A — คำถามที่อาจารย์มักถาม (พร้อมคำตอบสั้น)

1. **ป้องกัน Data Leakage อย่างไร?**  
   ใช้ feature ที่เวลา ≤ t เท่านั้น target อยู่ที่ t+1h; lag/rolling เป็น causal (window สิ้นสุดที่ t); แบ่ง split ตามปีของ target timestamp; fit scaler/climatology/class weights บน train เท่านั้น; ตรวจด้วยการเทียบ target กับ features_hourly ที่ target_time ได้ diff 0.0 และ NaN หลัง warm-up = 0

2. **ทำไมใช้ Subsample กับ GBDT/LSTM — เปรียบเทียบยุติธรรมหรือไม่?**  
   เป็นข้อจำกัด CPU/RAM ล้วนๆ: GBDT ใช้ 1-in-5 systematic stride (1,630,235/8,151,171 แถว; stride 5 coprime กับ 24 ชม. จึงครบทุกชั่วโมง/ฤดู/ปี) และ LSTM ใช้ 1-in-101 endpoints (80,724 windows); MLR ใช้ train เต็ม; **val/test ประเมินบนข้อมูลเต็มทุกโมเดล**; บันทึกหมายเหตุไว้ในคอลัมน์ notes ของตาราง 05/06/07 และ final_report แล้ว; หากมี GPU/เวลามากขึ้น ควรเทรน GBDT/LSTM บน train เต็มเพื่อเปรียบเทียบแบบ apples-to-apples สมบูรณ์

3. **Physics Proxy Target หมายความว่าอย่างไร — ผลจะเชื่อถือได้แค่ไหน?**  
   P_PV คำนวณจาก POA + cell temperature (NOCT 45°C, derating −0.004/°C), ET0 จาก FAO-56, CDH = max(T−26,0), Kt = GHI/G_ext, drought = EDDI-style; ทั้งหมด derive จากอากาศชุดเดียวกับ input จึงเป็น "benchmark การพยากรณ์ดัชนีเชิงฟิสิกส์ล่วงหน้า 1 ชม." ไม่ใช่การทำนายโรงไฟฟ้าจริง — การนำไปใช้จริงต้อง validate กับข้อมูลวัดจริงก่อน

4. **ทำไมไม่เพิ่ม rounds / epochs?**  
   หลายตัวชนเพดานอยู่ (GBDT 347–350, classifier 599/600, LSTM best epoch 8/8 ที่ val loss 0.0674 ยังลด) แต่กำไรส่วนเพิ่มลดลงและใช้เวลา CPU สูง (XGB ~300s/target, LSTM 970s train + 641s inference); LGBM @350 rounds ได้ val RMSE 0.0368 เทียบกับ 0.0393 @50 rounds — จึงเลือกจุด trade-off นี้และบันทึกไว้เป็นข้อจำกัด

5. **ทำไม MLR ไม่มี district_id แต่ GBDT มี?**  
   district_id เป็น categorical 93 ค่า; MLR ใช้ 71 numeric features แบบ standardized + intercept และแก้ผ่าน streaming Gram (condition number ~4.3e16 → ใช้ lstsq rcond=1e-9); GBDT รับ district_id เป็น categorical (LightGBM) หรือ numeric code (XGBoost) ร่วมกับ lat/lon/elev

6. **ทำไม R² ของ p_pv/et0_h สูงถึง ~0.98?**  
   target เป็นฟิสิกส์ที่คำนวณจากตัวแปรอากาศ + มี lag/rolling/persistence ที่แข็งแรง และพยากรณ์เพียง 1 ชม. ล่วงหน้า; อย่างไรก็ดี R² all-rows ถูกทำให้สูงขึ้นจากคืนที่ P_PV = 0 (~47% ของแถว) จึงต้องดู daylight subset (XGB R² 0.9714, RMSE 0.0433) ประกอบเสมอ

7. **Classification macro-F1 ลดจาก val 0.6108 → test 0.5749 เพราะอะไร?**  
   ข้อมูลปี 2026 มีสัดส่วนคลาสต่างจาก 2025 (Partly 27,412/32,829 = 83.5% ของ test) และคลาส Cloudy มี precision เพียง 0.2285 (แม้ recall 0.6752) — เป็น distribution shift ตามฤดูกาล/ปี; ใช้ balanced class weights แล้วและรายงานทั้ง accuracy, macro-F1, weighted-F1 และ confusion matrix ครบ

8. **Anomaly ที่ Isolation Forest จับได้คืออะไรกันแน่?**  
   เป็น multivariate outlier ใน daily feature space (Kt_day, drought, T, cloud, wind ฯลฯ) ที่ contamination 1%; flag rate train 1.00% / val 1.20% / test 0.93% (306 วัน); flagged mean Kt 0.5562 ใกล้เคียง normal 0.5567 และมีเพียง 3.05% ของกลุ่ม Kt ต่ำสุด 5% ที่ถูก flag → ไม่ใช่แค่ฟ้าขุ่น แต่เป็นวันที่หลายตัวแปรผิดปกติพร้อมกัน เช่น Nam Nao เม.ย. 2026 (drought_30d 41.90, t_max 35.8)

9. **Spatial lag (Haversine) ช่วยจริงไหม?**  
   ใช่ในโมดูล cloud: `cloud_minus_nbr` เป็น feature อันดับ 2 ของ LightGBM ทุกฤดู (mean |SHAP| 5.52 cool / 4.59 hot / 3.62 rainy) และ `nbr_cloud_lag1` ติด top 3 ทุกฤดู; ใช้ k=5 เพื่อนบ้านใกล้สุดภายใน 100 km แบบ IDW (บางอำเภอมีเพื่อนบ้านในรัศมี 2–3 ราย จึง fallback เป็น k nearest)

10. **งานนี้ deploy ได้หรือยัง / ใช้กับข้อมูลจริงได้ไหม?**  
    ยังเป็น offline academic prototype: ไม่มี daily pipeline/GitHub Actions/deployment ตามข้อกำหนด; ก่อนใช้งานจริงต้อง validate กับข้อมูลวัดจริง, เพิ่ม multi-horizon/prediction interval, จัดการ drift และทำ monitoring/retraining pipeline

11. **ทำไม Kt class ใช้ threshold 0.35/0.65 แบบ fix?**  
    เป็นเกณฑ์เชิงฟิสิกส์มาตรฐาน (Cloudy < 0.35, Partly 0.35–0.65, Clear ≥ 0.65) และ config รองรับโหมด tercile (q33/q67 จาก train) ไว้ด้วยหากต้องการสมดุลคลาส; ผลคือ Cloudy มีเพียง ~5.4% ของ test (1,755 วัน) จึงเป็นคลาสที่ทำนายยากสุด

12. **ตัวเลข QC ที่ยืนยันความถูกต้องของข้อมูลมีอะไรบ้าง?**  
    Step 1 ผ่าน 32/32 (schema/dtype/null/dup/grid/merge 93/93 อำเภอ, coord delta 3.8e-6, 9,756,072 แถว), Step 2 ผ่าน 18/18 (physics ranges: ET0 4.07 mm/day, P_PV 0–0.928, CDH ≤18.70, Kt_day 0.039–0.753, class counts), Step 3 ผ่าน 13/13 (split ranges, NaN=0, scaler rows = train rows 8,151,171, class ∈{0,1,2})
