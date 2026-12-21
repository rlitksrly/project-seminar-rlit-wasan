# รายงานสรุปผล — ระบบพยากรณ์และวิเคราะห์เชิงพื้นที่และเวลาแบบครบวงจร

Multi-Domain Spatio-Temporal Forecasting System — 9 จังหวัดภาคเหนือตอนล่าง (93 อำเภอ), ข้อมูลรายชั่วโมง 2015-01-01 ถึง 2026-12-19 (Asia/Bangkok), Offline Pipeline (CPU-only)

สร้างรายงานเมื่อ: 2026-12-21T03:42:55

## 1. บทสรุปผู้บริหาร

- ข้อมูลตั้งต้น 9,756,072 แถว (93 อำเภอ x 104,904 ชั่วโมง) ครบทุกช่อง ไม่มี missing; QC ผ่าน 32/32 (Step 1), 18/18 (Step 2), 13/13 (Step 3)
- โมเดลถดถอย 4 โมดูล (M1 P_PV ที่ t+1h, M2 cloud_cover, M3 ET0, M4 CDH) เปรียบเทียบ MLR / LightGBM / XGBoost / Multi-Output LSTM
- ผู้ชนะต่อโมดูล (test 2026, RMSE ต่ำสุด): module1_solar: xgb (RMSE 0.0315, R² 0.9862); module2_microclimate: lgbm (RMSE 16.4481, R² 0.8323); module3_agriculture: xgb (RMSE 0.0290, R² 0.9832); module4_cooling: xgb (RMSE 0.5040, R² 0.9679)
- โมดูล 5 (Risk): XGBoost 3-class classifier test accuracy=0.7355, macro-F1=0.5749; Isolation Forest (contamination 1%) ใช้ตรวจ anomalous days
- ข้อจำกัดสำคัญ: target ทั้งหมดเป็น physics-derived proxy จากตัวแปรอากาศชุดเดียวกับ input (ไม่ใช่ค่าที่วัดจากโรงไฟฟ้า/เซนเซอร์) และ horizon = 1 ชั่วโมง

## 2. ข้อมูลและการแบ่งช่วงเวลา

ตาราง 04_split_summary.csv:

| grain | split | target_time_min | target_time_max | rows | districts | share_pct | n_features | n_targets | cool_rows | hot_rows | rainy_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hourly | train | 2015-01-02 01:00:00 | 2024-12-31 23:00:00 | 8151171 | 93 | 83.570 | 72 | 8 | 2682771 | 2053440 | 3414960 |
| hourly | val | 2025-01-01 00:00:00 | 2025-12-31 23:00:00 | 814680 | 93 | 8.350 | 72 | 8 | 267840 | 205344 | 341496 |
| hourly | test | 2026-01-01 00:00:00 | 2026-12-19 23:00:00 | 787896 | 93 | 8.080 | 72 | 8 | 241056 | 205344 | 341496 |
| daily | train | 2015-04-01 00:00:00 | 2024-12-31 00:00:00 | 331359 | 93 | 83.230 | 20 | 2 | 106392 | 82677 | 142290 |
| daily | val | 2025-01-01 00:00:00 | 2025-12-31 00:00:00 | 33945 | 93 | 8.530 | 20 | 2 | 11160 | 8556 | 14229 |
| daily | test | 2026-01-01 00:00:00 | 2026-12-19 00:00:00 | 32829 | 93 | 8.250 | 20 | 2 | 10044 | 8556 | 14229 |

QC summaries — Step 1: 32/32 passed; Step 2: 18/18; Step 3: 13/13

## 3. ผลการเปรียบเทียบโมเดลถดถอย (test 2026, n=787,896)

| module | target | model | n | MAE | RMSE | R2 | train_seconds | best_iteration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| module1_solar | target_p_pv | mlr | 787896 | 0.0247 | 0.0428 | 0.9746 | 86.500 | -1.000 |
| module2_microclimate | target_cloud_cover | mlr | 787896 | 10.445 | 16.749 | 0.8261 | 86.500 | -1.000 |
| module3_agriculture | target_et0_h | mlr | 787896 | 0.0236 | 0.0381 | 0.9709 | 86.500 | -1.000 |
| module4_cooling | target_cdh_hour | mlr | 787896 | 0.3658 | 0.6189 | 0.9515 | 86.500 | -1.000 |
| module1_solar | target_p_pv | lgbm | 787896 | 0.0143 | 0.0318 | 0.9860 | 133.37 | 347.00 |
| module2_microclimate | target_cloud_cover | lgbm | 787896 | 10.213 | 16.448 | 0.8323 | 134.57 | 349.00 |
| module3_agriculture | target_et0_h | lgbm | 787896 | 0.0161 | 0.0293 | 0.9827 | 142.46 | 350.00 |
| module4_cooling | target_cdh_hour | lgbm | 787896 | 0.2640 | 0.5085 | 0.9673 | 133.10 | 350.00 |
| module1_solar | target_p_pv | xgb | 787896 | 0.0140 | 0.0315 | 0.9862 | 301.49 | 349.00 |
| module2_microclimate | target_cloud_cover | xgb | 787896 | 10.218 | 16.455 | 0.8321 | 274.96 | 260.00 |
| module3_agriculture | target_et0_h | xgb | 787896 | 0.0158 | 0.0290 | 0.9832 | 305.30 | 349.00 |
| module4_cooling | target_cdh_hour | xgb | 787896 | 0.2609 | 0.5040 | 0.9679 | 305.60 | 348.00 |
| module1_solar | target_p_pv | lstm | 787896 | 0.0208 | 0.0384 | 0.9795 | 969.94 | -1.000 |
| module2_microclimate | target_cloud_cover | lstm | 787896 | 11.178 | 17.075 | 0.8192 | 969.94 | -1.000 |
| module3_agriculture | target_et0_h | lstm | 787896 | 0.0213 | 0.0348 | 0.9757 | 969.94 | -1.000 |
| module4_cooling | target_cdh_hour | lstm | 787896 | 0.3541 | 0.5882 | 0.9562 | 969.94 | -1.000 |


Daylight subset ของ P_PV (target_p_pv > 0; 417,753 แถว = 53.02% ของ test):

| model | subset | n | share_pct | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- | --- | --- |
| mlr | all | 787896 | 100.00 | 0.0247 | 0.0428 | 0.9746 |
| mlr | daylight | 417753 | 53.020 | 0.0395 | 0.0574 | 0.9497 |
| lgbm | all | 787896 | 100.00 | 0.0143 | 0.0318 | 0.9860 |
| lgbm | daylight | 417753 | 53.020 | 0.0267 | 0.0437 | 0.9709 |
| xgb | all | 787896 | 100.00 | 0.0140 | 0.0315 | 0.9862 |
| xgb | daylight | 417753 | 53.020 | 0.0261 | 0.0433 | 0.9714 |
| lstm | all | 787896 | 100.00 | 0.0208 | 0.0384 | 0.9795 |
| lstm | daylight | 417753 | 53.020 | 0.0350 | 0.0519 | 0.9588 |


ตารางคะแนนสรุป (15_best_model_scorecard.csv):

| module | target | task | best_model | best_MAE | best_RMSE | best_R2 | best_accuracy | best_macro_f1 | MLR_RMSE | LGBM_RMSE | XGB_RMSE | LSTM_RMSE | MLR_R2 | LGBM_R2 | XGB_R2 | LSTM_R2 | n_test | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| module1_solar | target_p_pv | regression | xgb | 0.0140 | 0.0315 | 0.9862 |  |  | 0.0428 | 0.0318 | 0.0315 | 0.0384 | 0.9746 | 0.9860 | 0.9862 | 0.9795 | 787896 | best model = lowest test RMSE among MLR/LightGBM/XGBoost/LSTM |
| module2_microclimate | target_cloud_cover | regression | lgbm | 10.213 | 16.448 | 0.8323 |  |  | 16.749 | 16.448 | 16.455 | 17.075 | 0.8261 | 0.8323 | 0.8321 | 0.8192 | 787896 | best model = lowest test RMSE among MLR/LightGBM/XGBoost/LSTM |
| module3_agriculture | target_et0_h | regression | xgb | 0.0158 | 0.0290 | 0.9832 |  |  | 0.0381 | 0.0293 | 0.0290 | 0.0348 | 0.9709 | 0.9827 | 0.9832 | 0.9757 | 787896 | best model = lowest test RMSE among MLR/LightGBM/XGBoost/LSTM |
| module4_cooling | target_cdh_hour | regression | xgb | 0.2609 | 0.5040 | 0.9679 |  |  | 0.6189 | 0.5085 | 0.5040 | 0.5882 | 0.9515 | 0.9673 | 0.9679 | 0.9562 | 787896 | best model = lowest test RMSE among MLR/LightGBM/XGBoost/LSTM |
| module5_risk | target_kt_class | classification | xgb_classifier |  |  |  | 0.7355 | 0.5749 |  |  |  |  |  |  |  |  | 32829 | accuracy and macro-F1 on day-ahead daily 3-class clearness (test 2026) |


หมายเหตุวิธีวิทยา: MLR ใช้ train เต็ม 8,151,171 แถว (streaming Gram, 71 numeric features ไม่รวม district_id); LightGBM/XGBoost ใช้ systematic subsample 1-in-5 (1,630,235 แถว); Multi-Output LSTM ใช้ lazy window sequences ยาว 24 ชม. และ sample 1-in-101 (80,724 endpoints) พร้อม early stopping บน val subset

## 4. โมดูล 5 — Classification และ Anomaly Detection

ตาราง 08_classification_metrics.csv (test):

| model | split | n | accuracy | macro_f1 | weighted_f1 | log_loss | precision_cloudy | recall_cloudy | f1_cloudy | support_cloudy | precision_partly | recall_partly | f1_partly | support_partly | precision_clear | recall_clear | f1_clear | support_clear | best_iteration | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgb_classifier | test | 32829 | 0.7355 | 0.5749 | 0.7695 | 0.5751 | 0.2285 | 0.6752 | 0.3414 | 1755 | 0.9309 | 0.7410 | 0.8252 | 27412 | 0.4547 | 0.7228 | 0.5582 | 3662 | 599 | XGBoost multi:softprob; balanced class sample weights; day-ahead daily features (features of day d -> class of day d+1); early stopping on val mlogloss |


Confusion matrix (test, counts):

| model | split | true_class | pred_Cloudy | pred_Partly | pred_Clear |
| --- | --- | --- | --- | --- | --- |
| xgb_classifier | test | Cloudy | 1185 | 545 | 25 |
| xgb_classifier | test | Partly | 3949 | 20313 | 3150 |
| xgb_classifier | test | Clear | 53 | 962 | 2647 |


Confusion matrix (test, row-normalised):

| model | split | true_class | pred_Cloudy | pred_Partly | pred_Clear |
| --- | --- | --- | --- | --- | --- |
| xgb_classifier | test | Cloudy | 0.6752 | 0.3105 | 0.0142 |
| xgb_classifier | test | Partly | 0.1441 | 0.7410 | 0.1149 |
| xgb_classifier | test | Clear | 0.0145 | 0.2627 | 0.7228 |


Anomaly summary (Isolation Forest, contamination=0.01):

| split | n_rows | n_flagged | flagged_pct | mean_anomaly_score |
| --- | --- | --- | --- | --- |
| train | 331359 | 3314 | 1.000 | 0.4318 |
| val | 33945 | 406 | 1.196 | 0.4319 |
| test | 32829 | 306 | 0.9321 | 0.4350 |

Diagnostics (test): flagged mean Kt_day=0.5562335447061295, normal mean Kt_day=0.5566753313977172, flagged share within lowest-5% Kt days=0.030450669914738125

Top anomalies (12_top_anomalies.csv, test top 10):

| rank | split | target_date | feature_date | district_id | province | district | anomaly_score | anomaly_flag | kt_day | target_kt_class | drought_30d | t_max | cloud_mean | wind_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | test | 2026-04-16 | 2026-04-15 | 32 | Phetchabun | Nam Nao | 0.6271 | 1 | 0.6776 | 1 | 41.895 | 35.800 | 2.290 | 13.880 |
| 2 | test | 2026-04-17 | 2026-04-16 | 32 | Phetchabun | Nam Nao | 0.6000 | 1 | 0.6201 | 1 | 44.337 | 36.000 | 5.330 | 11.680 |
| 3 | test | 2026-04-15 | 2026-04-14 | 32 | Phetchabun | Nam Nao | 0.5967 | 1 | 0.6378 | 2 | 38.542 | 36.600 | 3.080 | 11.980 |
| 4 | test | 2026-11-12 | 2026-11-11 | 84 | Uttaradit | Ban Khok | 0.5953 | 1 | 0.2868 | 1 | 12.339 | 21.300 | 96.830 | 5.950 |
| 5 | test | 2026-04-17 | 2026-04-16 | 84 | Uttaradit | Ban Khok | 0.5865 | 1 | 0.6701 | 1 | 38.039 | 37.900 | 0.9200 | 9.700 |
| 6 | test | 2026-04-12 | 2026-04-11 | 32 | Phetchabun | Nam Nao | 0.5819 | 1 | 0.6745 | 2 | 30.499 | 34.200 | 1.620 | 13.320 |
| 7 | test | 2026-04-18 | 2026-04-17 | 32 | Phetchabun | Nam Nao | 0.5808 | 1 | 0.5911 | 1 | 46.211 | 35.800 | 13.290 | 10.750 |
| 8 | test | 2026-04-10 | 2026-04-09 | 32 | Phetchabun | Nam Nao | 0.5801 | 1 | 0.6629 | 2 | 24.604 | 34.900 | 5.580 | 13.620 |
| 9 | test | 2026-04-14 | 2026-04-13 | 32 | Phetchabun | Nam Nao | 0.5800 | 1 | 0.6427 | 1 | 35.914 | 34.700 | 4.790 | 12.900 |
| 10 | test | 2026-04-08 | 2026-04-07 | 32 | Phetchabun | Nam Nao | 0.5760 | 1 | 0.6575 | 2 | 20.365 | 34.900 | 22.540 | 14.580 |


## 5. SHAP Explainability (13_shap_importance_by_season.csv)

ผู้ชนะ GBDT ที่ใช้อธิบายต่อโมดูล: target_p_pv: xgb, target_cloud_cover: lgbm, target_et0_h: xgb, target_cdh_hour: xgb

Top 8 features (season = all) ต่อโมดูล:

| module | target | model | feature | mean_abs_shap | rank_global |
| --- | --- | --- | --- | --- | --- |
| module1_solar | target_p_pv | xgb | hour_cos | 0.1452 | 1 |
| module1_solar | target_p_pv | xgb | p_pv | 0.0251 | 2 |
| module1_solar | target_p_pv | xgb | ghi_ext | 0.0216 | 3 |
| module1_solar | target_p_pv | xgb | direct_normal_irradiance | 0.0181 | 4 |
| module1_solar | target_p_pv | xgb | hour_sin | 0.0157 | 5 |
| module1_solar | target_p_pv | xgb | kt_hour | 0.0149 | 6 |
| module1_solar | target_p_pv | xgb | cloud_cover | 0.0121 | 7 |
| module1_solar | target_p_pv | xgb | poa | 0.0097 | 8 |
| module2_microclimate | target_cloud_cover | lgbm | cloud_cover | 33.675 | 1 |
| module2_microclimate | target_cloud_cover | lgbm | cloud_minus_nbr | 4.452 | 2 |
| module2_microclimate | target_cloud_cover | lgbm | nbr_cloud_lag1 | 1.992 | 3 |
| module2_microclimate | target_cloud_cover | lgbm | cloud_cover_roll24_mean | 1.693 | 4 |
| module2_microclimate | target_cloud_cover | lgbm | cloud_cover_lag1 | 0.8418 | 5 |
| module2_microclimate | target_cloud_cover | lgbm | district_id | 0.5726 | 6 |
| module2_microclimate | target_cloud_cover | lgbm | doy_cos | 0.4802 | 7 |
| module2_microclimate | target_cloud_cover | lgbm | relative_humidity_2m | 0.3106 | 8 |
| module3_agriculture | target_et0_h | xgb | hour_cos | 0.1001 | 1 |
| module3_agriculture | target_et0_h | xgb | et0_h | 0.0289 | 2 |
| module3_agriculture | target_et0_h | xgb | t_cell | 0.0266 | 3 |
| module3_agriculture | target_et0_h | xgb | ghi_ext | 0.0161 | 4 |
| module3_agriculture | target_et0_h | xgb | poa | 0.0144 | 5 |
| module3_agriculture | target_et0_h | xgb | hour_sin | 0.0132 | 6 |
| module3_agriculture | target_et0_h | xgb | p_pv | 0.0104 | 7 |
| module3_agriculture | target_et0_h | xgb | cloud_cover | 0.0083 | 8 |
| module4_cooling | target_cdh_hour | xgb | temperature_2m | 1.742 | 1 |
| module4_cooling | target_cdh_hour | xgb | cdh_hour | 0.2580 | 2 |
| module4_cooling | target_cdh_hour | xgb | hour_cos | 0.1373 | 3 |
| module4_cooling | target_cdh_hour | xgb | ramp_pv | 0.1365 | 4 |
| module4_cooling | target_cdh_hour | xgb | hour_sin | 0.1225 | 5 |
| module4_cooling | target_cdh_hour | xgb | temperature_2m_roll24_mean | 0.0763 | 6 |
| module4_cooling | target_cdh_hour | xgb | t_cell | 0.0746 | 7 |
| module4_cooling | target_cdh_hour | xgb | ghi_ext | 0.0652 | 8 |
| module5_risk | target_kt_class | xgb_classifier | kt_day | 2.165 | 1 |
| module5_risk | target_kt_class | xgb_classifier | cloud_mean | 1.790 | 2 |
| module5_risk | target_kt_class | xgb_classifier | doy_sin | 0.6103 | 3 |
| module5_risk | target_kt_class | xgb_classifier | doy_cos | 0.5587 | 4 |
| module5_risk | target_kt_class | xgb_classifier | heat_index_max | 0.5315 | 5 |
| module5_risk | target_kt_class | xgb_classifier | drought_30d | 0.3278 | 6 |
| module5_risk | target_kt_class | xgb_classifier | rh_mean | 0.3229 | 7 |
| module5_risk | target_kt_class | xgb_classifier | drought_90d | 0.2669 | 8 |


## 6. รายการรูปกราฟ (results/figures, 300 dpi, English labels)

### F01 — Hourly completeness by year x month (QC visual)

![F01 — Hourly completeness by year x month (QC visual)](figures/F01_data_coverage.png)

### F02 — Regression model comparison (MAE, RMSE, R²; 4 modules)

![F02 — Regression model comparison (MAE, RMSE, R²; 4 modules)](figures/F02_model_comparison_regression.png)

### F03 — Solar P_PV: all rows vs daylight rows

![F03 — Solar P_PV: all rows vs daylight rows](figures/F03_solar_daylight_comparison.png)

### F04 — Actual vs predicted: P_PV (district 0, 14-day test window)

![F04 — Actual vs predicted: P_PV (district 0, 14-day test window)](figures/F04_actual_vs_predicted_p_pv.png)

### F04 — Actual vs predicted: cloud cover

![F04 — Actual vs predicted: cloud cover](figures/F04_actual_vs_predicted_cloud_cover.png)

### F04 — Actual vs predicted: ET0

![F04 — Actual vs predicted: ET0](figures/F04_actual_vs_predicted_et0_h.png)

### F04 — Actual vs predicted: CDH

![F04 — Actual vs predicted: CDH](figures/F04_actual_vs_predicted_cdh_hour.png)

### F05 — Predicted vs actual density (best model per target)

![F05 — Predicted vs actual density (best model per target)](figures/F05_scatter_pred_vs_actual.png)

### F06 — Error by season (Cool/Hot/Rainy) per module

![F06 — Error by season (Cool/Hot/Rainy) per module](figures/F06_error_by_season.png)

### F07 — Spatial distribution of test MAE by district

![F07 — Spatial distribution of test MAE by district](figures/F07_spatial_error_map.png)

### F08 — Confusion matrix + per-class precision/recall/F1 (Module 5)

![F08 — Confusion matrix + per-class precision/recall/F1 (Module 5)](figures/F08_confusion_matrix.png)

### F09 — Isolation Forest anomalies over test 2026 (one district)

![F09 — Isolation Forest anomalies over test 2026 (one district)](figures/F09_anomaly_timeseries.png)

### F10 — Anomaly flagged rate by month x district (test 2026)

![F10 — Anomaly flagged rate by month x district (test 2026)](figures/F10_anomaly_by_month_district.png)

### F11 — SHAP summary beeswarm: P_PV

![F11 — SHAP summary beeswarm: P_PV](figures/F11_shap_summary_p_pv.png)

### F11 — SHAP summary beeswarm: cloud cover

![F11 — SHAP summary beeswarm: cloud cover](figures/F11_shap_summary_cloud_cover.png)

### F11 — SHAP summary beeswarm: ET0

![F11 — SHAP summary beeswarm: ET0](figures/F11_shap_summary_et0_h.png)

### F11 — SHAP summary beeswarm: CDH

![F11 — SHAP summary beeswarm: CDH](figures/F11_shap_summary_cdh_hour.png)

### F12 — SHAP seasonal importance (top 8 features per module)

![F12 — SHAP seasonal importance (top 8 features per module)](figures/F12_shap_seasonal_importance.png)

### F13 — SHAP dependence: top 3 features per module

![F13 — SHAP dependence: top 3 features per module](figures/F13_shap_dependence_top.png)

### F14 — SHAP contributions for highest/lowest P_PV test sample

![F14 — SHAP contributions for highest/lowest P_PV test sample](figures/F14_shap_waterfall_case.png)

### F15 — Model scorecard heatmap (R² and RMSE rank)

![F15 — Model scorecard heatmap (R² and RMSE rank)](figures/F15_model_scorecard.png)

### F16 — Offline pipeline diagram

![F16 — Offline pipeline diagram](figures/F16_pipeline_diagram.png)


## 7. ไฟล์ผลลัพธ์และที่ตั้ง

- ตาราง: `results/tables/01_data_integrity_report.csv` ... `15_best_model_scorecard.csv`
- โมเดล: `artifacts/models/step4` (MLR/LightGBM/XGBoost), `artifacts/models/step5/lstm_multioutput.pt`, `artifacts/models/step6` (classifier + IsolationForest)
- Predictions: `artifacts/predictions/step4`, `step5`, `step6_daily_predictions.parquet`, `step4_metrics.json`, `step6_metrics.json`, `step7_metrics.json`
- SHAP arrays: `artifacts/predictions/shap_values_*.npz`, `shap_classifier.npz`
- รูปกราฟ: `results/figures/`

## 8. วิธีรันซ้ำ (offline, จาก D:\seminar)

```
venv\Scripts\python.exe -u -m src.step1_load_merge
venv\Scripts\python.exe -u -m src.step2_features
venv\Scripts\python.exe -u -m src.step3_frame_split
venv\Scripts\python.exe -u -m src.step4_regression
venv\Scripts\python.exe -u -m src.step5_lstm
venv\Scripts\python.exe -u -m src.step6_risk_models
venv\Scripts\python.exe -u -m src.step7_explain_shap
venv\Scripts\python.exe -u -m src.step8_report
```

## 9. ข้อจำกัดและข้อควรระวัง

- Target เป็น physics-derived proxy (P_PV, ET0, CDH, Kt, drought) ไม่ใช่ค่าที่วัดจริง; งานนี้ประเมินความสามารถพยากรณ์ล่วงหน้า 1 ชม. ของดัชนีเชิงฟิสิกส์ ไม่ใช่การทำนายโรงไฟฟ้าจริง
- ไม่มีตัวแปรฝนในข้อมูล → drought index เป็น EDDI-style ET0 anomaly (ไม่ใช่ water balance)
- Open-Meteo radiation เป็น hourly mean ขณะที่ solar geometry เป็น instantaneous → ช่วงพระอาทิตย์ขึ้น/ตกมีค่าต่างเล็กน้อย
- CPU-only budget: LightGBM/XGBoost ใช้ 1-in-5 systematic subsample; LSTM ใช้ 1-in-101 sequence endpoints; ทุกโมเดลประเมินบน val/test เต็มชุด
- Timestamps เก็บเป็น naive local wall-clock + metadata timezone=Asia/Bangkok (ไม่มี DST)
- best_iteration ของ GBDT หลายตัวชนเพดาน rounds (350) — อาจยังลด loss ได้อีกเล็กน้อยถ้าเพิ่ม rounds
