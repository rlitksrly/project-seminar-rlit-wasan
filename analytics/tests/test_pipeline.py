from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from analytics.pipeline import (
    add_volatility_score,
    build_daily_data,
    build_supervised_data,
    calculate_fao56_et0,
    load_daily_data,
    temporal_split,
)


class WeatherPipelineTests(unittest.TestCase):
    def test_fao56_et0_returns_a_finite_nonnegative_daily_estimate(self) -> None:
        daily = pd.DataFrame(
            {
                "date": [pd.Timestamp("2024-07-01")],
                "temperature_mean_c": [29.0],
                "temperature_min_c": [24.0],
                "temperature_max_c": [34.0],
                "humidity_min_pct": [40.0],
                "humidity_max_pct": [80.0],
                "wind_mean_10m_ms": [5.0],
                "solar_irradiation_mj_m2_day": [20.0],
                "latitude": [15.0],
                "elevation": [100.0],
            }
        )

        et0 = calculate_fao56_et0(daily)

        self.assertTrue(np.isfinite(et0.iloc[0]))
        self.assertGreater(et0.iloc[0], 0)
        self.assertLess(et0.iloc[0], 15)

    def test_daily_aggregation_integrates_hourly_radiation(self) -> None:
        times = pd.date_range("2024-01-01", periods=24, freq="h")
        hourly = pd.DataFrame(
            {
                "time": times,
                "date": times.floor("D"),
                "province": ["Test"] * 24,
                "district": ["One"] * 24,
                "temperature_2m": [25.0] * 24,
                "relative_humidity_2m": [60] * 24,
                "wind_speed_10m": [3.0] * 24,
                "cloud_cover": [20] * 24,
                "shortwave_radiation": [100.0] * 24,
                "latitude": [15.0] * 24,
                "longitude": [100.0] * 24,
                "elevation": [100.0] * 24,
            }
        )

        daily = build_daily_data(hourly)

        self.assertEqual(len(daily), 1)
        self.assertAlmostEqual(
            daily.loc[0, "solar_irradiation_mj_m2_day"],
            8.64,
        )
        self.assertTrue(np.isfinite(daily.loc[0, "et0_fao56_mm_day"]))

    def test_streaming_loader_uses_only_2020_through_2026(self) -> None:
        rows = []
        for day in [
            "2019-12-31",
            "2020-01-01",
            "2026-12-19",
            "2027-01-01",
        ]:
            times = pd.date_range(day, periods=24, freq="h")
            rows.append(
                pd.DataFrame(
                    {
                        "time": times.strftime("%Y-%m-%dT%H:%M"),
                        "temperature_2m": [25.0] * 24,
                        "relative_humidity_2m": [60] * 24,
                        "wind_speed_10m": [3.0] * 24,
                        "cloud_cover": [20] * 24,
                        "shortwave_radiation": [100.0] * 24,
                        "province": ["Test"] * 24,
                        "district": ["One"] * 24,
                        "latitude": [15.0] * 24,
                        "longitude": [100.0] * 24,
                        "elevation": [100.0] * 24,
                    }
                )
            )

        with tempfile.TemporaryDirectory() as temporary_directory:
            historical_path = Path(temporary_directory) / "historical.parquet"
            recent_path = Path(temporary_directory) / "recent.parquet"
            pd.concat(rows[:2], ignore_index=True).to_parquet(
                historical_path,
                index=False,
            )
            pd.concat(rows[2:], ignore_index=True).to_parquet(
                recent_path,
                index=False,
            )

            daily = load_daily_data([historical_path, recent_path])

        self.assertEqual(len(daily), 2)
        self.assertEqual(daily.loc[0, "date"], pd.Timestamp("2020-01-01"))
        self.assertEqual(daily.loc[1, "date"], pd.Timestamp("2026-12-19"))

    def test_temporal_split_keeps_year_boundaries_in_order(self) -> None:
        target_dates = pd.Series(
            pd.to_datetime(
                [
                    "2019-12-31",
                    "2020-01-01",
                    "2024-12-31",
                    "2025-01-01",
                    "2025-12-31",
                    "2026-01-01",
                    "2026-12-19",
                    "2027-01-01",
                ]
            )
        )

        train_mask, validation_mask, test_mask = temporal_split(target_dates)

        self.assertEqual(np.flatnonzero(train_mask).tolist(), [1, 2])
        self.assertEqual(np.flatnonzero(validation_mask).tolist(), [3, 4])
        self.assertEqual(np.flatnonzero(test_mask).tolist(), [5, 6])

    def test_supervised_rows_predict_the_following_day(self) -> None:
        days = pd.date_range("2020-01-01", periods=12, freq="D")
        daily = pd.DataFrame(
            {
                "province": ["Test"] * len(days),
                "district": ["One"] * len(days),
                "date": days,
                "temperature_mean_c": np.arange(len(days), dtype=float) + 20,
                "temperature_min_c": np.arange(len(days), dtype=float) + 15,
                "temperature_max_c": np.arange(len(days), dtype=float) + 25,
                "humidity_mean_pct": [60.0] * len(days),
                "wind_mean_10m_ms": [3.0] * len(days),
                "wind_max_10m_ms": [5.0] * len(days),
                "cloud_mean_pct": [30.0] * len(days),
                "solar_irradiation_mj_m2_day": (
                    np.arange(len(days), dtype=float) + 10
                ),
                "et0_fao56_mm_day": np.arange(len(days), dtype=float) / 10 + 2,
                "latitude": [15.0] * len(days),
                "longitude": [100.0] * len(days),
                "elevation": [100.0] * len(days),
                "day_of_year_sin": np.sin(np.arange(len(days))),
                "day_of_year_cos": np.cos(np.arange(len(days))),
            }
        )
        daily = add_volatility_score(daily)

        samples, feature_columns = build_supervised_data(daily)

        row = samples.loc[samples["date"] == days[7]].iloc[0]
        self.assertEqual(row["target_date"], days[8])
        self.assertEqual(row["temperature_mean_c_lag_0"], 27.0)
        self.assertEqual(row["target_temperature_mean_c"], 28.0)
        self.assertEqual(len(feature_columns), 7 * 14)


if __name__ == "__main__":
    unittest.main()
