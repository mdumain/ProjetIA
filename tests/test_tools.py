
import unittest
import json
import pandas as pd

from unittest.mock import patch

from src.tools import executer


class TestTools(unittest.TestCase):

    @patch("src.tools.get_carbon_forecast")
    def test_forecast(self, mock_forecast):

        dates = pd.date_range(
            start="2026-01-01 08:00",
            periods=48,
            freq="30min",
            tz="UTC"
        )

        mock_forecast.return_value = pd.DataFrame({
            "date_heure": dates,
            "co2_predit": [25.0] * 48,
            "generated_at": dates[0],
            "forecast_origin": dates[0]
                - pd.Timedelta(minutes=30)
        })

        result = json.loads(
            executer(
                "get_carbon_forecast",
                '{"hours": 3}'
            )
        )

        self.assertTrue(result["succes"])

        self.assertEqual(
            result["resultat"]["nombre_previsions"],
            6
        )

        self.assertEqual(
            result["resultat"]["co2_moyen"],
            25.0
        )

    @patch("src.tools.get_recommendation")
    def test_recommendation(self, mock_recommendation):

        mock_recommendation.return_value = {
            "modele": "SARIMA",
            "reduction_pourcentage": 30
        }

        result = json.loads(
            executer(
                "get_recommendation",
                '{"duration_minutes": 120, "energy_kwh": 0.8}'
            )
        )

        self.assertTrue(result["succes"])

        mock_recommendation.assert_called_once_with(
            duration_minutes=120,
            energy_kwh=0.8
        )

    def test_invalid_hours(self):

        result = json.loads(
            executer(
                "get_carbon_forecast",
                '{"hours": 72}'
            )
        )

        self.assertFalse(result["succes"])

    def test_invalid_duration(self):

        result = json.loads(
            executer(
                "get_recommendation",
                '{"duration_minutes": -120, "energy_kwh": 1}'
            )
        )

        self.assertFalse(result["succes"])

    def test_invalid_energy(self):

        result = json.loads(
            executer(
                "get_recommendation",
                '{"duration_minutes": 120, "energy_kwh": -1}'
            )
        )

        self.assertFalse(result["succes"])

    def test_unknown_tool(self):

        result = json.loads(
            executer("unknown_tool", "{}")
        )

        self.assertFalse(result["succes"])

    def test_invalid_json(self):

        result = json.loads(
            executer(
                "get_carbon_forecast",
                "invalid_json"
            )
        )

        self.assertFalse(result["succes"])

    def test_missing_parameter(self):

        result = json.loads(
            executer(
                "get_carbon_forecast",
                "{}"
            )
        )

        self.assertFalse(result["succes"])

    def test_unknown_parameter(self):

        result = json.loads(
            executer(
                "get_carbon_forecast",
                '{"hours": 12, "city": "Paris"}'
            )
        )

        self.assertFalse(result["succes"])

    @patch("src.tools.get_carbon_forecast")
    def test_tool_error(self, mock_forecast):

        mock_forecast.side_effect = RuntimeError(
            "API indisponible"
        )

        with self.assertLogs(level="ERROR"):

            result = json.loads(
                executer(
                    "get_carbon_forecast",
                    '{"hours": 12}'
                )
            )

        self.assertFalse(result["succes"])


if __name__ == "__main__":
    unittest.main()
