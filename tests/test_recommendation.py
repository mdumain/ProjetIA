
import unittest

import pandas as pd

from src.recommendation import find_best_slot


class TestRecommendation(unittest.TestCase):

    def setUp(self):

        self.forecasts = pd.DataFrame({
            "date_heure": pd.date_range(
                start="2026-01-01 08:00:00",
                periods=8,
                freq="30min",
                tz="UTC"
            ),

            "co2_predit": [
                35, 32, 28, 25,
                22, 18, 19, 21
            ]
        })

    def test_best_slot(self):

        result = find_best_slot(
            self.forecasts,
            duration_minutes=120,
            energy_kwh=1
        )

        best = result["meilleur_creneau"]

        self.assertAlmostEqual(
            best["co2_moyen"],
            20.0
        )

        self.assertEqual(
            result["nombre_creneaux"],
            5
        )

        self.assertEqual(
            best["debut"],
            "2026-01-01T11:00:00+01:00"
        )

    def test_emissions(self):

        result = find_best_slot(
            self.forecasts,
            duration_minutes=120,
            energy_kwh=2
        )

        self.assertAlmostEqual(
            result["meilleur_creneau"]["emissions_g"],
            40
        )

    def test_reduction(self):

        result = find_best_slot(
            self.forecasts,
            duration_minutes=120,
            energy_kwh=1
        )

        self.assertAlmostEqual(
            result["co2_economise_g"],
            10
        )

        self.assertAlmostEqual(
            result["reduction_pourcentage"],
            33.33,
            places=2
        )

    def test_partial_duration(self):

        forecasts = self.forecasts.iloc[:3].copy()

        forecasts["co2_predit"] = [
            40, 10, 30
        ]

        result = find_best_slot(
            forecasts,
            duration_minutes=45,
            energy_kwh=1
        )

        self.assertAlmostEqual(
            result["meilleur_creneau"]["co2_moyen"],
            16.67,
            places=2
        )

    def test_invalid_duration(self):

        with self.assertRaises(ValueError):

            find_best_slot(
                self.forecasts,
                duration_minutes=-30
            )

    def test_duration_too_long(self):

        with self.assertRaises(ValueError):

            find_best_slot(
                self.forecasts,
                duration_minutes=500
            )

    def test_invalid_energy(self):

        with self.assertRaises(ValueError):

            find_best_slot(
                self.forecasts,
                energy_kwh=-1
            )

    def test_missing_forecast(self):

        forecasts = self.forecasts.drop(index=2)

        with self.assertRaises(ValueError):

            find_best_slot(forecasts)


if __name__ == "__main__":
    unittest.main()
