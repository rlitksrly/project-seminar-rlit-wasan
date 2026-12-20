# Weather analytics experiment

This folder contains a reproducible, local experiment on the hourly weather
dataset. It uses only the **2020-2026** window from the 2015-2025 and
2026-present Parquet files.

## Forecast setup

- Forecast unit: one district-day. At the end of day *t*, use that day and the
  preceding six days to predict day *t+1*.
- Temporal split by target date, with no random row split:
  - Train: 2020-2024.
  - Validation: 2025.
  - Test: 2026 (currently available through December 19, 2026).
- The validation year selects the best regression model per target by RMSE
  and controls LSTM early stopping. The test year is held out from model and
  threshold selection.
- Model scalers, volatility class cutoffs, and anomaly thresholds are fit on
  2020-2024 training data only.
- Solar target: daily global shortwave irradiation, converted from the hourly
  `shortwave_radiation` values to MJ/m²/day. This is daily irradiation, not an
  instantaneous W/m² forecast.
- Temperature target: the next day's mean `temperature_2m`, in °C.
- ET target: daily FAO-56 Penman-Monteith reference evapotranspiration (ET0),
  in mm/day, calculated from the available weather. ET0 is a standardized
  estimate for a reference grass surface; it is **not measured ET** for a
  particular crop or location.

Regression module:

1. Multiple Linear Regression baseline.
2. LightGBM regression.
3. XGBoost regression.
4. Multi-output LSTM predicting all three targets together.

All models are compared using MAE, RMSE, and R² on both validation and test
data. The selected model for each target is chosen by 2025 validation RMSE;
2026 metrics provide its final holdout evaluation.

## Volatility classification and anomaly alerts

The XGBoost classifier predicts whether the next day's weather change is in
the low, medium, or high volatility group. Its score is the mean absolute
departure of next-day solar irradiation, mean temperature, and ET0 from their
preceding seven-day averages, normalized by each variable's standard deviation
in 2020-2024. The low/medium/high cutoffs are the training-set tertiles.
Classification is evaluated on both 2025 validation and 2026 test data with
accuracy, macro F1, and a confusion matrix.

Isolation Forest is fit on daily observations from 2020-2024 and scores 2025
and 2026.
A heatwave alert requires at least three consecutive days whose daily maximum
temperature is at or above that district's 2020-2024 95th percentile. A
`storm_like_proxy` alert requires an Isolation Forest anomaly and either
district-level high wind (95th percentile) or the combination of high cloud
cover (95th percentile) and low solar irradiation (5th percentile), with all
thresholds computed on 2020-2024. The
dataset has no precipitation or pressure, so this is an unusual-weather
proxy, **not confirmation or forecasting of a storm**.

## Run on Windows

Use Python 3.12 for the experiment environment:

```powershell
py -3.12 -m venv analytics\.venv
analytics\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6"
analytics\.venv\Scripts\python.exe -m pip install -r analytics\requirements.txt
analytics\.venv\Scripts\python.exe -m analytics.train
```

Machine-readable outputs are written to `analytics/results/`. A Thai-language
report is generated at `analytics/reports/index.html`. It explains the metrics
and temporal split, summarizes the selected models, compares them with a
previous-day persistence baseline, and includes actual-versus-predicted and
residual plots plus monthly and district-level error summaries. Classification
confusion matrices and anomaly-alert counts are also included. Open the HTML
file in a browser after a run. Generated results and reports are excluded from
Git.

The experiment is designed so GPT, OpenWorker, Hermes, and ZeroClaw can inspect
or rerun the same local pipeline. It does not call external LLM APIs or send
the weather data to an AI service.
