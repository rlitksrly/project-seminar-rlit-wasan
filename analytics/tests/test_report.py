import unittest

import pandas as pd

from analytics.report import _add_persistence_baseline


class WeatherReportTests(unittest.TestCase):
    def test_persistence_baseline_uses_only_the_previous_calendar_day(self) -> None:
        predictions = pd.DataFrame(
            {
                "province": ["Test", "Test", "Test", "Test"],
                "district": ["One", "One", "One", "Two"],
                "target": ["temperature"] * 4,
                "target_date": pd.to_datetime(
                    [
                        "2025-01-01",
                        "2025-01-02",
                        "2025-01-04",
                        "2025-01-02",
                    ]
                ),
                "actual": [20.0, 21.0, 23.0, 30.0],
                "prediction": [20.5, 20.5, 22.5, 29.5],
            }
        )

        with_baseline = _add_persistence_baseline(predictions)

        self.assertEqual(
            with_baseline.loc[1, "persistence_prediction"],
            20.0,
        )
        self.assertTrue(
            pd.isna(with_baseline.loc[2, "persistence_prediction"])
        )
        self.assertTrue(
            pd.isna(with_baseline.loc[3, "persistence_prediction"])
        )


if __name__ == "__main__":
    unittest.main()
