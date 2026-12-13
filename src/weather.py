
import requests
import pandas as pd
import json
import argparse


GEOCODING_URL = (
    "https://geocoding-api.open-meteo.com/v1/search"
)

WEATHER_URL = (
    "https://api.open-meteo.com/v1/forecast"
)

TIMEZONE = "Europe/Paris"

WEATHER_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation_probability",
    "precipitation",
    "wind_speed_10m",
    "weather_code",
    "is_day"
]


def get_coordinates(city):
    """Recherche les coordonnées d'une ville française."""

    params = {
        "name": city,
        "count": 5,
        "language": "fr",
        "countryCode": "FR",
        "format": "json"
    }

    response = requests.get(
        GEOCODING_URL,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    results = data.get("results", [])

    if not results:
        raise ValueError(
            f"Ville introuvable : {city}"
        )

    location = results[0]

    return {
        "ville": location["name"],
        "latitude": location["latitude"],
        "longitude": location["longitude"],
        "pays": location.get("country"),
        "region": location.get("admin1"),
        "timezone": location.get(
            "timezone",
            TIMEZONE
        )
    }


def fetch_weather(latitude, longitude):
    """Récupère les prévisions météorologiques."""

    params = {
        "latitude": latitude,
        "longitude": longitude,

        "hourly": ",".join(
            WEATHER_VARIABLES
        ),

        "timezone": "UTC",

        "forecast_days": 4,

        "temperature_unit": "celsius",

        "wind_speed_unit": "kmh",

        "precipitation_unit": "mm"
    }

    response = requests.get(
        WEATHER_URL,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    if "hourly" not in data:
        raise ValueError(
            "Prévisions météo indisponibles."
        )

    return data


def prepare_weather(data, hours=48):
    """Prépare les prévisions horaires."""

    if type(hours) is not int or not 1 <= hours <= 48:
        raise ValueError(
            "La durée doit être comprise entre "
            "1 et 48 heures."
        )

    df = pd.DataFrame(data["hourly"])

    df["time"] = pd.to_datetime(
        df["time"],
        utc=True
    )

    df = df.rename(columns={
        "time": "date_heure",

        "temperature_2m":
            "temperature",

        "relative_humidity_2m":
            "humidite",

        "precipitation_probability":
            "probabilite_pluie",

        "precipitation":
            "precipitations",

        "wind_speed_10m":
            "vitesse_vent",

        "weather_code":
            "code_meteo",

        "is_day":
            "jour"
    })

    df = df.sort_values("date_heure")

    df = df.set_index("date_heure")
    df = df.asfreq("1h")

    # Open-Meteo donne les précipitations
    # de l'heure précédente.
    # On les associe au début de cette heure.
    df["probabilite_pluie"] = (
        df["probabilite_pluie"].shift(-1)
    )

    df["precipitations"] = (
        df["precipitations"].shift(-1)
    )

    # Conserver les prochaines heures
    start = pd.Timestamp.now(
        tz="UTC"
    ).floor("1h")

    end = start + pd.Timedelta(
        hours=hours
    )

    df = df[
        (df.index >= start)
        & (df.index < end)
    ].copy()

    if len(df) != hours:
        raise ValueError(
            "Nombre de prévisions météo insuffisant."
        )

    df = df.reset_index()

    # Conversion en heure française
    df["date_heure"] = (
        df["date_heure"]
        .dt.tz_convert(TIMEZONE)
    )

    return df


def is_good_for_drying(row):
    """Évalue les conditions de séchage extérieur."""

    required = [
        "temperature",
        "humidite",
        "probabilite_pluie",
        "precipitations",
        "vitesse_vent",
        "jour"
    ]

    # Ne pas considérer une donnée manquante
    # comme une condition favorable
    if row[required].isna().any():
        return None

    return bool(
        row["temperature"] >= 12
        and row["humidite"] <= 75
        and row["probabilite_pluie"] <= 20
        and row["precipitations"] == 0
        and 5 <= row["vitesse_vent"] <= 35
        and row["jour"] == 1
    )


def get_weather(city, hours=48):
    """Fonction principale utilisable par le TP7."""

    # 1. Recherche de la ville
    location = get_coordinates(city)

    # 2. Récupération des prévisions
    data = fetch_weather(
        location["latitude"],
        location["longitude"]
    )

    # 3. Préparation des données
    df = prepare_weather(
        data,
        hours
    )

    # 4. Analyse des conditions de séchage
    df["sechage_favorable"] = df.apply(
        is_good_for_drying,
        axis=1
    )

    # 5. Conversion des dates en chaînes ISO
    df["date_heure"] = (
        df["date_heure"]
        .apply(lambda date: date.isoformat())
    )

    # 6. Conversion en données compatibles JSON
    # Les valeurs manquantes deviennent null
    forecasts = json.loads(
        df.to_json(
            orient="records"
        )
    )

    return {
        "source": "Open-Meteo",

        "localisation": location,

        "generated_at":
            pd.Timestamp.now(tz="UTC").isoformat(),

        "nombre_heures": len(forecasts),

        "previsions": forecasts
    }


def display_weather(result):
    """Affiche les prévisions dans le terminal."""

    location = result["localisation"]

    print("\n========== ECOTIME METEO ==========")

    print("Ville :", location["ville"])
    print("Région :", location["region"])
    print("Pays :", location["pays"])

    print("Latitude :", location["latitude"])
    print("Longitude :", location["longitude"])

    df = pd.DataFrame(
        result["previsions"]
    )

    columns = [
        "date_heure",
        "temperature",
        "humidite",
        "probabilite_pluie",
        "vitesse_vent",
        "sechage_favorable"
    ]

    print("\n--- Prévisions météorologiques ---")

    print(
        df[columns].to_string(index=False)
    )

    favorable = df[
        df["sechage_favorable"] == True
    ]

    print("\n--- Heures favorables au séchage ---")

    if favorable.empty:

        print(
            "Aucune heure ne satisfait "
            "nos critères de séchage."
        )

    else:

        print(
            favorable[columns]
            .to_string(index=False)
        )


def main():

    parser = argparse.ArgumentParser(
        description="EcoTime - Prévisions météo"
    )

    parser.add_argument(
        "--city",
        type=str,
        default="Besançon"
    )

    parser.add_argument(
        "--hours",
        type=int,
        default=48
    )

    args = parser.parse_args()

    result = get_weather(
        args.city,
        args.hours
    )

    display_weather(result)


if __name__ == "__main__":
    main()
