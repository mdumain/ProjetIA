"""Téléchargement des données et construction des variables.

- éCO2mix (RTE, plateforme ODRÉ, Licence Ouverte) : taux de CO2 en g/kWh.
  * `eco2mix-national-cons-def` : données consolidées/définitives (jusqu'à fin août 2026)
  * `eco2mix-national-tr`       : temps réel, au quart d'heure (depuis le 1er septembre 2026)
- Open-Meteo (CC BY 4.0) : météo horaire (historique ERA5 et prévisions).
"""
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ODRE = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/{}/exports/csv"

# Quelques points répartis sur la France : on moyenne la météo pour avoir un "climat national".
# Le vent et le soleil pilotent l'éolien et le solaire ; la température pilote la consommation (chauffage).
POINTS = {
    "Paris": (48.85, 2.35), "Lille": (50.63, 3.06), "Nantes": (47.22, -1.55),
    "Lyon": (45.76, 4.84), "Toulouse": (43.60, 1.44), "Marseille": (43.30, 5.37),
    "Strasbourg": (48.58, 7.75), "Brest": (48.39, -4.49),
}
VARIABLES_METEO = ["temperature_2m", "wind_speed_100m", "shortwave_radiation", "cloud_cover"]
NOMS_METEO = {"temperature_2m": "temperature", "wind_speed_100m": "vent_100m",
              "shortwave_radiation": "rayonnement", "cloud_cover": "nuages"}
HORIZON_MAX = 24  # heures

# Fichiers relus quand les API ne répondent pas (mode hors ligne)
DOSSIER_DATA = Path(__file__).parent / "data"
SECOURS = DOSSIER_DATA / "secours.csv"        # copie du dernier téléchargement réussi
HISTORIQUE = DOSSIER_DATA / "historique.csv"  # créé par entrainement.py
DELAI_DIRECT = 20  # secondes : pour l'appli, on n'attend pas plus avant de passer hors ligne


# ---------------------------------------------------------------- éCO2mix
def _telecharger_eco2mix(dataset: str, debut: str, delai: int = 300) -> pd.Series:
    params = {
        "select": "date_heure,taux_co2",
        "where": f"taux_co2 is not null and date_heure >= date'{debut}'",
        "timezone": "UTC",
    }
    r = requests.get(ODRE.format(dataset), params=params, timeout=delai)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text), sep=";")
    s = pd.Series(df["taux_co2"].values, index=pd.to_datetime(df["date_heure"], utc=True))
    return s.sort_index()


def charger_co2(debut: str = "2023-01-01") -> pd.Series:
    """Série horaire (UTC) du taux de CO2 en g/kWh, historique consolidé + temps réel."""
    defi = _telecharger_eco2mix("eco2mix-national-cons-def", debut)
    tr = _telecharger_eco2mix("eco2mix-national-tr", debut)
    s = pd.concat([defi, tr[tr.index > defi.index.max()]])
    s = s[~s.index.duplicated()].resample("1h").mean()
    return s.rename("co2")


def co2_recent(jours: int = 3) -> pd.Series:
    """Dernières observations temps réel (horaires, UTC) : sert au moment de la prévision."""
    debut = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=jours)).strftime("%Y-%m-%d")
    s = _telecharger_eco2mix("eco2mix-national-tr", debut, delai=DELAI_DIRECT)
    # On ne garde que les heures complètes (4 quarts d'heure) pour ne pas biaiser la dernière valeur.
    g = s.resample("1h")
    s = g.mean()[g.count() == 4]
    return s.rename("co2")


# ---------------------------------------------------------------- Open-Meteo
def _meteo(url: str, delai: int = 120, **params) -> pd.DataFrame:
    lat = ",".join(str(p[0]) for p in POINTS.values())
    lon = ",".join(str(p[1]) for p in POINTS.values())
    r = requests.get(url, params={"latitude": lat, "longitude": lon, "timezone": "UTC",
                                  "hourly": ",".join(VARIABLES_METEO), **params}, timeout=delai)
    r.raise_for_status()
    blocs = []
    for point in r.json():  # une réponse par point
        h = point["hourly"]
        blocs.append(pd.DataFrame({v: h[v] for v in VARIABLES_METEO},
                                  index=pd.to_datetime(h["time"], utc=True)))
    # Moyenne nationale (non pondérée) des points
    return pd.concat(blocs).groupby(level=0).mean().rename(columns=NOMS_METEO)


def meteo_historique(debut: str, fin: str) -> pd.DataFrame:
    return _meteo("https://archive-api.open-meteo.com/v1/archive", start_date=debut, end_date=fin)


def meteo_prevue(jours_passes: int = 3, jours_futurs: int = 2) -> pd.DataFrame:
    return _meteo("https://api.open-meteo.com/v1/forecast", delai=DELAI_DIRECT,
                  past_days=jours_passes, forecast_days=jours_futurs)


# ---------------------------------------------------------------- Données pour l'appli (+ secours)
def donnees_recentes() -> tuple[pd.DataFrame, bool]:
    """CO2 des 3 derniers jours + météo (passée et prévue), et un booléen « hors ligne ».

    En ligne : on télécharge, puis on garde une copie dans data/secours.csv.
    Si ODRÉ ou Open-Meteo ne répond pas (pas de Wi-Fi, API en panne, trop lente),
    on relit la dernière copie : l'appli continue de marcher avec des données plus anciennes.
    """
    try:
        co2 = co2_recent(jours=3)
        meteo = meteo_prevue(jours_passes=3, jours_futurs=3)
        df = pd.concat([co2, meteo], axis=1)
        DOSSIER_DATA.mkdir(exist_ok=True)
        df.to_csv(SECOURS)
        return df, False
    except requests.RequestException as e:  # erreur réseau, délai dépassé ou erreur HTTP
        print("API injoignable, passage en mode hors ligne :", e)
        return charger_secours(), True


def charger_secours() -> pd.DataFrame:
    """Les dernières données enregistrées : la copie de secours, sinon la fin de l'historique."""
    for fichier in (SECOURS, HISTORIQUE):
        if fichier.exists():
            df = pd.read_csv(fichier, index_col=0, parse_dates=True)
            return df.tail(24 * 7)  # une semaine suffit pour calculer les variables
    raise RuntimeError("Pas d'accès aux données en direct et aucune copie de secours : "
                       "lancez l'appli une fois avec internet (ou python entrainement.py).")


# ---------------------------------------------------------------- Variables
def variables(df: pd.DataFrame, h: int, avec_meteo: bool = True) -> pd.DataFrame:
    """Variables pour prévoir le CO2 à l'heure t = origine + h, depuis chaque origine du df.

    df : index horaire UTC, colonne `co2` (NaN dans le futur) et colonnes météo.
    Approche « directe » : un seul modèle, l'horizon h est une variable.
    Tout ce qui concerne le passé est lu à l'origine (connu au moment de prévoir),
    la météo est lue à l'heure cible (en pratique : prévision météo).
    """
    cible = df.index + pd.Timedelta(hours=h)
    local = cible.tz_convert("Europe/Paris")
    X = pd.DataFrame(index=df.index)
    X["h"] = h
    X["co2_origine"] = df["co2"]
    X["co2_origine_moins3h"] = df["co2"].shift(3)
    X["co2_veille_meme_heure"] = df["co2"].shift(24 - h)       # valeur à t - 24 h
    X["co2_moy_24h"] = df["co2"].rolling(24, min_periods=18).mean()
    X["heure"] = local.hour
    X["jour_semaine"] = local.dayofweek
    X["mois"] = local.month
    if avec_meteo:
        for c in NOMS_METEO.values():
            X[c] = df[c].shift(-h)
            X[c + "_delta"] = df[c].shift(-h) - df[c]          # évolution depuis l'origine
    X["cible_utc"] = cible
    return X


def table_apprentissage(df: pd.DataFrame, avec_meteo: bool = True, pas: int = 1) -> pd.DataFrame:
    """Empile les horizons 1..24 : une ligne = (origine, horizon) avec la cible y."""
    blocs = []
    for h in range(1, HORIZON_MAX + 1):
        X = variables(df, h, avec_meteo)
        X["y"] = df["co2"].shift(-h)
        blocs.append(X.iloc[::pas])
    return pd.concat(blocs).dropna()


COLONNES_HORS_X = ["cible_utc", "y"]
