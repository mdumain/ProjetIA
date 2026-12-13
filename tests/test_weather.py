
import unittest
import pandas as pd

from unittest.mock import patch, Mock

from src.weather import (
    get_coordinates,
    is_good_for_drying
)


class TestWeather(unittest.TestCase):

    def setUp(self):

        self.weather = pd.Series({
            "temperature": 18,
            "humidite": 60,
            "probabilite_pluie": 10,
            "precipitations": 0,
            "vitesse_vent": 15,
            "jour": 1
        })

    def test_good_weather(self):

        self.assertTrue(
            is_good_for_drying(self.weather)
        )

    def test_rain(self):

        self.weather["probabilite_pluie"] = 80

        self.assertFalse(
            is_good_for_drying(self.weather)
        )

    def test_precipitation(self):

        self.weather["precipitations"] = 2

        self.assertFalse(
            is_good_for_drying(self.weather)
        )

    def test_low_temperature(self):

        self.weather["temperature"] = 3

        self.assertFalse(
            is_good_for_drying(self.weather)
        )

    def test_high_humidity(self):

        self.weather["humidite"] = 90

        self.assertFalse(
            is_good_for_drying(self.weather)
        )

    def test_night(self):

        self.weather["jour"] = 0

        self.assertFalse(
            is_good_for_drying(self.weather)
        )

    def test_missing_data(self):

        self.weather["humidite"] = None

        self.assertIsNone(
            is_good_for_drying(self.weather)
        )

    @patch("src.weather.requests.get")
    def test_geocoding(self, mock_get):

        response = Mock()

        response.json.return_value = {
            "results": [
                {
                    "name": "Besançon",
                    "latitude": 47.24,
                    "longitude": 6.02,
                    "country": "France",
                    "admin1": "Bourgogne-Franche-Comté",
                    "timezone": "Europe/Paris"
                }
            ]
        }

        mock_get.return_value = response

        result = get_coordinates("Besançon")

        self.assertEqual(
            result["ville"],
            "Besançon"
        )

        self.assertEqual(
            result["latitude"],
            47.24
        )

    @patch("src.weather.requests.get")
    def test_unknown_city(self, mock_get):

        response = Mock()

        response.json.return_value = {}

        mock_get.return_value = response

        with self.assertRaises(ValueError):

            get_coordinates("VilleInconnue")


if __name__ == "__main__":
    unittest.main()
