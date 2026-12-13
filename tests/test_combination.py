
import unittest
import json
import pandas as pd

from unittest.mock import patch

from src.tools import executer

from src.recommendation import (
    find_slot_with_weather
)


class TestCombination(unittest.TestCase):

    def setUp(self):

        self.forecasts = pd.DataFrame({
            "date_heure": pd.date_range(
                start="2026-01-01 08:00",
                periods=6,
                freq="30min",
                tz="UTC"
            ),

            "co2_predit": [
                10, 10, 30, 30, 40, 40
            ]
        })

        self.weather = {
            "localisation": {
                "ville": "Besançon"
            },

            "previsions": [
                {
                    "date_heure":
                        "2026-01-01T10:00:00Z",

                    "sechage_favorable": True
                }
            ]
        }

    def test_weather_constraint(self):

        result = find_slot_with_weather(
            forecasts=self.forecasts,
            weather=self.weather,
            duration_minutes=60,
            energy_kwh=1,
            drying_hours=1
        )

        self.assertTrue(
            result["meteo"]["sechage_favorable"]
        )

        self.assertEqual(
            result["meilleur_creneau"]["co2_moyen"],
            30
        )

        self.assertEqual(
            result["nombre_creneaux_compatibles"],
            1
        )

        self.assertEqual(
            result["meilleur_creneau"]["debut"],
            "2026-01-01T10:00:00+01:00"
        )

    def test_no_compatible_slot(self):

        self.weather["previsions"] = []

        result = find_slot_with_weather(
            self.forecasts,
            self.weather,
            duration_minutes=60,
            energy_kwh=1,
            drying_hours=1
        )

        self.assertFalse(
            result["meteo"]["sechage_favorable"]
        )

        self.assertEqual(
            result["meilleur_creneau"]["co2_moyen"],
            10
        )

        self.assertEqual(
            result["nombre_creneaux_compatibles"],
            0
        )

    @patch("src.tools.get_weather")
    def test_weather_tool(self, mock_weather):

        mock_weather.return_value = self.weather

        result = json.loads(
            executer(
                "get_weather",
                '{"city": "Besançon", "hours": 3}'
            )
        )

        self.assertTrue(result["succes"])

        mock_weather.assert_called_once_with(
            city="Besançon",
            hours=3
        )

    def test_invalid_weather_hours(self):

        result = json.loads(
            executer(
                "get_weather",
                '{"city": "Belfort", "hours": 100}'
            )
        )

        self.assertFalse(result["succes"])

    def test_invalid_city(self):

        result = json.loads(
            executer(
                "get_weather",
                '{"city": "", "hours": 12}'
            )
        )

        self.assertFalse(result["succes"])


if __name__ == "__main__":
    unittest.main()
