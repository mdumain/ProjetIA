
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from io import StringIO
from pathlib import Path
from statsmodels.tsa.statespace.sarimax import SARIMAXResults
from functools import lru_cache


ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT_DIR / "models" / "sarima.pkl"

OUTPUT_PATH = (
    ROOT_DIR / "data" / "processed"
    / "carbon_forecast.csv"
)

RECENT_DATA_PATH = (
    ROOT_DIR / "data" / "processed"
    / "rte_co2_recent.csv"
)

API_URL = (
    "https://odre.opendatasoft.com/api/explore/v2.1/"
    "catalog/datasets/eco2mix-national-tr/exports/csv"
)

SEASONAL_PERIOD = 48

FREQUENCY = pd.Timedelta(minutes=30)

TIMEZONE = "Europe/Paris"


def fetch_recent_data(days=14):
    """Récupère les dernières mesures RTE."""

    now = pd.Timestamp.now(tz="UTC")

    start_date = (
        now - pd.Timedelta(days=days)
    ).strftime("%Y-%m-%d")

    params = {
        "select": "date_heure, taux_co2",

        "where":
            f"date_heure >= date'{start_date}'",

        "order_by": "date_heure ASC",

        "timezone": "UTC",

        "use_labels": "false",

        "delimiter": ";",

        "limit": -1
    }

    print("\n--- Récupération des données RTE ---")

    response = requests.get(
        API_URL,
        params=params,
        timeout=120
    )

    response.raise_for_status()

    df = pd.read_csv(
        StringIO(
            response.content.decode("utf-8-sig")
        ),
        sep=";"
    )

    if df.empty:
        raise ValueError(
            "Aucune donnée récente disponible."
        )

    print(f"Nombre de lignes : {len(df)}")

    return df


def prepare_recent_data(df, now):
    """Prépare la série temporelle récente."""

    df = df.copy()

    df["date_heure"] = pd.to_datetime(
        df["date_heure"],
        format="mixed",
        errors="coerce",
        utc=True
    )

    df["taux_co2"] = pd.to_numeric(
        df["taux_co2"],
        errors="coerce"
    )

    df = df.dropna(subset=["date_heure"])

    df.loc[
        df["taux_co2"] < 0,
        "taux_co2"
    ] = np.nan

    df = df.drop_duplicates()

    # Ne conserver que les demi-heures terminées
    cutoff = now.floor("30min")

    df = df[df["date_heure"] < cutoff]

    df = df.groupby(
        "date_heure"
    )["taux_co2"].mean()

    df = df.sort_index()

    series = df.resample("30min").mean()

    # Limiter l'historique aux 14 derniers jours
    series = series.loc[
        now - pd.Timedelta(days=14):
    ]

    last_valid = series.last_valid_index()

    if last_valid is None:
        raise ValueError(
            "Aucune mesure de CO2 valide."
        )

    series = series.loc[:last_valid]

    # Vérification de la fraîcheur des données
    if now - last_valid > pd.Timedelta(hours=2):

        raise ValueError(
            "Les dernières mesures RTE "
            "sont trop anciennes."
        )

    if len(series) < 144:

        raise ValueError(
            "Historique insuffisant : "
            "au moins trois jours nécessaires."
        )

    # SARIMA a besoin des 48 dernières mesures
    # pour reconstruire les prévisions
    if series.iloc[-48:].isna().any():

        raise ValueError(
            "Des mesures sont manquantes "
            "dans les dernières 24 heures."
        )

    print("\n--- Données préparées ---")

    print(f"Nombre de mesures : {len(series)}")

    print(
        "Mesures manquantes :",
        series.isna().sum()
    )

    print(
        "Dernière mesure :",
        last_valid.tz_convert(TIMEZONE)
    )

    print(
        "Dernier taux de CO2 :",
        series.iloc[-1],
        "g/kWh"
    )

    RECENT_DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    series.rename("taux_co2").to_csv(
        RECENT_DATA_PATH,
        index_label="date_heure"
    )

    return series

@lru_cache(maxsize=1)
def load_model():

    model = SARIMAXResults.load(
        str(MODEL_PATH)
    )

    return model

def load_model():
    """Charge le modèle SARIMA entraîné."""

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Le modèle SARIMA est introuvable. "
            "Exécute src/train_sarima.py."
        )

    model = SARIMAXResults.load(
        str(MODEL_PATH)
    )

    print("\nModèle SARIMA chargé.")

    return model


def update_model(model, series):
    """Actualise le modèle avec les données récentes."""

    differentiated = series.diff(
        SEASONAL_PERIOD
    )

    differentiated = differentiated.iloc[
        SEASONAL_PERIOD:
    ]

    updated_model = model.apply(
        differentiated,
        refit=False
    )

    print("Modèle actualisé.")

    return updated_model


def forecast_carbon(model, series, now):
    """Prévoit les 48 prochaines demi-heures."""

    origin = series.index[-1]

    # Première demi-heure entièrement future
    start = now.ceil("30min")

    end = start + 47 * FREQUENCY

    # Prévoir aussi les éventuels pas intermédiaires
    steps = int(
        (end - origin) / FREQUENCY
    )

    forecast = model.get_forecast(
        steps=steps
    ).predicted_mean

    history = series.copy()

    results = []

    for date, predicted_diff in forecast.items():

        previous_date = (
            date - pd.Timedelta(hours=24)
        )

        previous_value = history.loc[
            previous_date
        ]

        prediction = (
            predicted_diff + previous_value
        )

        # Empêcher les valeurs négatives
        prediction = max(
            0.0,
            float(prediction)
        )

        # Réutiliser la prédiction si nécessaire
        history.loc[date] = prediction

        results.append({
            "date_heure": date,

            "co2_predit": prediction,

            "forecast_origin": origin,

            "generated_at": now
        })

    df = pd.DataFrame(results)

    # Garder uniquement les 48 créneaux futurs
    df = df[
        df["date_heure"] >= start
    ].reset_index(drop=True)

    df["co2_predit"] = (
        df["co2_predit"].round(2)
    )

    df["modele"] = "SARIMA"

    assert len(df) == 48

    return df


def get_carbon_forecast():
    """Fonction principale utilisable par le TP7."""

    raw_data = fetch_recent_data(days=14)

    now = pd.Timestamp.now(tz="UTC")

    series = prepare_recent_data(
        raw_data,
        now
    )

    model = load_model()

    updated_model = update_model(
        model,
        series
    )

    predictions = forecast_carbon(
        updated_model,
        series,
        now
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    predictions.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        f"\nPrévisions enregistrées : {OUTPUT_PATH}"
    )

    return predictions


def display_forecast(df):
    """Affiche les prévisions."""

    local = df.copy()

    local["date_heure"] = (
        local["date_heure"]
        .dt.tz_convert(TIMEZONE)
    )

    print("\n--- Prévisions des prochaines 24h ---")

    print(
        local[
            ["date_heure", "co2_predit"]
        ].to_string(index=False)
    )

    print("\n--- Statistiques ---")

    print(
        "CO2 moyen :",
        round(local["co2_predit"].mean(), 2)
    )

    print(
        "CO2 minimum :",
        local["co2_predit"].min()
    )

    print(
        "CO2 maximum :",
        local["co2_predit"].max()
    )


def plot_forecast(df):
    """Affiche le graphique des prévisions."""

    local_time = (
        df["date_heure"]
        .dt.tz_convert(TIMEZONE)
    )

    plt.figure(figsize=(16, 6))

    plt.plot(
        local_time,
        df["co2_predit"],
        color="green",
        marker=".",
        label="Prévision SARIMA"
    )

    plt.axhline(
        df["co2_predit"].mean(),
        color="orange",
        linestyle="--",
        label="Moyenne prévue"
    )

    plt.title(
        "EcoTime - Prévision du CO2 sur 24 heures"
    )

    plt.xlabel("Date et heure française")

    plt.ylabel("CO2 (g/kWh)")

    plt.ylim(bottom=0)

    plt.grid(alpha=0.3)

    plt.xticks(rotation=45)

    plt.legend()

    plt.tight_layout()

    plt.show()


def main():

    predictions = get_carbon_forecast()

    display_forecast(predictions)

    plot_forecast(predictions)


if __name__ == "__main__":
    main()
