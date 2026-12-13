
import argparse
import math

import pandas as pd
import numpy as np

from .predict import get_carbon_forecast


FREQUENCY_MINUTES = 30

TIMEZONE = "Europe/Paris"


def calculate_emissions(co2_mean, energy_kwh):
    """Estime les émissions de CO2 en grammes."""

    return co2_mean * energy_kwh


def find_best_slot(
    forecasts,
    duration_minutes=120,
    energy_kwh=1.0,
    allowed_starts=None
):
    """Recherche le meilleur créneau de consommation."""

    if not isinstance(duration_minutes, int):
        raise ValueError(
            "La durée doit être exprimée en minutes entières."
        )

    if duration_minutes <= 0:
        raise ValueError(
            "La durée doit être supérieure à zéro."
        )

    if not math.isfinite(energy_kwh) or energy_kwh <= 0:
        raise ValueError(
            "La consommation doit être positive et finie."
        )

    df = forecasts.copy()

    df["date_heure"] = pd.to_datetime(
        df["date_heure"],
        utc=True
    )

    df = df.sort_values("date_heure")
    df = df.reset_index(drop=True)

    values = df["co2_predit"].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Certaines prévisions sont invalides."
        )

    if (values < 0).any():
        raise ValueError(
            "Le taux de CO2 ne peut pas être négatif."
        )

    # Vérifier la régularité des prévisions
    intervals = df["date_heure"].diff().dropna()

    if not (
        intervals == pd.Timedelta(minutes=30)
    ).all():
        raise ValueError(
            "Les prévisions doivent être espacées de 30 minutes."
        )

    # Nombre de demi-heures nécessaires
    steps = math.ceil(
        duration_minutes / FREQUENCY_MINUTES
    )

    if steps > len(df):
        raise ValueError(
            "La durée dépasse l'horizon de prévision disponible."
        )

    # Durée réellement utilisée dans chaque demi-heure
    weights = np.full(
        steps,
        FREQUENCY_MINUTES,
        dtype=float
    )

    weights[-1] = (
        duration_minutes
        - (steps - 1) * FREQUENCY_MINUTES
    )

    candidates = []

    for i in range(len(df) - steps + 1):

        window = values[i:i + steps]

        # Moyenne pondérée par la durée
        co2_mean = np.average(
            window,
            weights=weights
        )

        start = df.loc[i, "date_heure"]

        end = start + pd.Timedelta(
            minutes=duration_minutes
        )

        emissions = calculate_emissions(
            co2_mean,
            energy_kwh
        )

        candidates.append({
            "debut": start,
            "fin": end,
            "co2_moyen": float(co2_mean),
            "emissions_g": float(emissions)
        })

    candidates = pd.DataFrame(candidates)

    # Premier créneau disponible
    reference = candidates.iloc[0]

    # Recherche du minimum
    eligible = candidates

    if allowed_starts is not None:

        eligible = candidates[
            candidates["debut"].isin(allowed_starts)
        ]

        if eligible.empty:
            raise ValueError(
                "Aucun créneau ne respecte les contraintes."
            )

    best = eligible.loc[
        eligible["co2_moyen"].idxmin()
    ]

    worst = candidates.loc[
        candidates["co2_moyen"].idxmax()
    ]

    saved_co2 = (
        reference["emissions_g"]
        - best["emissions_g"]
    )

    if reference["emissions_g"] > 0:

        reduction = (
            saved_co2 / reference["emissions_g"]
        ) * 100

    else:

        reduction = 0.0

    result = {
        "modele": "SARIMA",

        "duree_minutes": duration_minutes,

        "consommation_kwh": energy_kwh,

        "nombre_creneaux": len(candidates),

        "nombre_creneaux_compatibles": len(eligible),

        "meilleur_creneau": {
            "debut": best["debut"].tz_convert(
                TIMEZONE
            ).isoformat(),

            "fin": best["fin"].tz_convert(
                TIMEZONE
            ).isoformat(),

            "co2_moyen": round(
                best["co2_moyen"], 2
            ),

            "emissions_g": round(
                best["emissions_g"], 2
            )
        },

        "premier_creneau": {
            "debut": reference["debut"].tz_convert(
                TIMEZONE
            ).isoformat(),

            "fin": reference["fin"].tz_convert(
                TIMEZONE
            ).isoformat(),

            "co2_moyen": round(
                reference["co2_moyen"], 2
            ),

            "emissions_g": round(
                reference["emissions_g"], 2
            )
        },

        "pire_creneau": {
            "debut": worst["debut"].tz_convert(
                TIMEZONE
            ).isoformat(),

            "fin": worst["fin"].tz_convert(
                TIMEZONE
            ).isoformat(),

            "co2_moyen": round(
                worst["co2_moyen"], 2
            ),

            "emissions_g": round(
                worst["emissions_g"], 2
            )
        },

        "co2_economise_g": round(saved_co2, 2),

        "reduction_pourcentage": round(
            reduction, 2
        )
    }

    return result


def get_recommendation(
    duration_minutes=120,
    energy_kwh=1.0
):
    """Génère une recommandation avec des données récentes."""

    forecasts = get_carbon_forecast()

    return find_best_slot(
        forecasts,
        duration_minutes,
        energy_kwh
    )


def display_recommendation(result):
    """Affiche la recommandation dans le terminal."""

    best = result["meilleur_creneau"]

    reference = result["premier_creneau"]

    worst = result["pire_creneau"]

    print("\n========== ECOTIME ==========")

    print(
        "Durée du cycle :",
        result["duree_minutes"],
        "minutes"
    )

    print(
        "Consommation :",
        result["consommation_kwh"],
        "kWh"
    )

    print(
        "Créneaux analysés :",
        result["nombre_creneaux"]
    )

    print("\n--- Meilleur créneau ---")

    print("Début :", best["debut"])
    print("Fin :", best["fin"])

    print(
        "CO2 moyen :",
        best["co2_moyen"],
        "g/kWh"
    )

    print(
        "Émissions estimées :",
        best["emissions_g"],
        "gCO2"
    )

    print("\n--- Premier créneau disponible ---")

    print(
        "Émissions estimées :",
        reference["emissions_g"],
        "gCO2"
    )

    print("\n--- Créneau le moins favorable ---")

    print("Début :", worst["debut"])
    print("Fin :", worst["fin"])

    print(
        "CO2 moyen :",
        worst["co2_moyen"],
        "g/kWh"
    )

    print("\n--- Économies potentielles ---")

    print(
        "CO2 économisé :",
        result["co2_economise_g"],
        "gCO2"
    )

    print(
        "Réduction :",
        result["reduction_pourcentage"],
        "%"
    )


def find_slot_with_weather(
    forecasts,
    weather,
    duration_minutes=120,
    energy_kwh=1.0,
    drying_hours=3
):
    """Recherche un créneau compatible avec la météo."""

    if type(drying_hours) is not int:
        raise ValueError(
            "La durée de séchage doit être entière."
        )

    if not 1 <= drying_hours <= 12:
        raise ValueError(
            "Le séchage doit durer entre 1 et 12 heures."
        )

    # Recommandation carbone sans contrainte
    reference = find_best_slot(
        forecasts,
        duration_minutes,
        energy_kwh
    )

    df = forecasts.copy()

    df["date_heure"] = pd.to_datetime(
        df["date_heure"],
        utc=True
    )

    df = df.sort_values("date_heure")
    df = df.reset_index(drop=True)

    # Association heure / conditions météo
    weather_by_hour = {
        pd.Timestamp(
            item["date_heure"]
        ).tz_convert("UTC"):
            item["sechage_favorable"]

        for item in weather["previsions"]
    }

    steps = math.ceil(
        duration_minutes / 30
    )

    allowed_starts = []

    for i in range(len(df) - steps + 1):

        start = df.loc[i, "date_heure"]

        # Heure de fin du lavage
        washing_end = start + pd.Timedelta(
            minutes=duration_minutes
        )

        # Heure de fin du séchage
        drying_end = washing_end + pd.Timedelta(
            hours=drying_hours
        )

        # Toutes les heures couvertes par le séchage
        drying_dates = pd.date_range(
            start=washing_end.floor("1h"),

            end=(
                drying_end
                - pd.Timedelta(nanoseconds=1)
            ).floor("1h"),

            freq="1h"
        )

        # Toutes les heures doivent être favorables
        favorable = all(
            weather_by_hour.get(date) is True
            for date in drying_dates
        )

        if favorable:
            allowed_starts.append(start)

    location = weather["localisation"]

    # Aucun créneau météo compatible
    if not allowed_starts:

        reference["nombre_creneaux_compatibles"] = 0

        reference["meteo"] = {
            "ville": location["ville"],
            "sechage_favorable": False,
            "duree_sechage_heures": drying_hours,

            "message": (
                "Aucun créneau ne respecte toutes "
                "les conditions de séchage extérieur. "
                "Le créneau retourné est uniquement "
                "optimisé selon le carbone."
            )
        }

        return reference

    # Optimisation parmi les créneaux autorisés
    result = find_best_slot(
        forecasts,
        duration_minutes,
        energy_kwh,
        allowed_starts=allowed_starts
    )

    washing_end = pd.Timestamp(
        result["meilleur_creneau"]["fin"]
    )

    drying_end = washing_end + pd.Timedelta(
        hours=drying_hours
    )

    result["meteo"] = {
        "ville": location["ville"],
        "source": "Open-Meteo",

        "sechage_favorable": True,

        "duree_sechage_heures": drying_hours,

        "debut_sechage": washing_end.isoformat(),

        "fin_sechage": drying_end.tz_convert(
            TIMEZONE
        ).isoformat(),

        "co2_minimum_sans_contrainte":
            reference["meilleur_creneau"]["co2_moyen"],

        "message": (
            "Le créneau sélectionné minimise "
            "l'intensité carbone parmi les créneaux "
            "compatibles avec le séchage extérieur."
        )
    }

    return result

def main():

    parser = argparse.ArgumentParser(
        description="EcoTime - Meilleur créneau"
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=120,
        help="Durée du cycle en minutes"
    )

    parser.add_argument(
        "--energy",
        type=float,
        default=1.0,
        help="Consommation du cycle en kWh"
    )

    args = parser.parse_args()

    result = get_recommendation(
        duration_minutes=args.duration,
        energy_kwh=args.energy
    )

    display_recommendation(result)


if __name__ == "__main__":
    main()
