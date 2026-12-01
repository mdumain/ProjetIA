"""Les fonctions Python que le LLM peut appeler (tool use), et leur description JSON Schema."""
from pathlib import Path

import joblib
import pandas as pd

import donnees as d

_MODELE = joblib.load(Path(__file__).parent / "modele_co2.joblib")


JOURS = ["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."]


def _fmt(t):
    """Affiche une heure de Paris en français, ex. « mer. 02/12 03h »."""
    return f"{JOURS[t.dayofweek]} {t:%d/%m %Hh}"


def _niveau(g):
    return "très bas" if g < 20 else "bas" if g < 35 else "moyen" if g < 60 else "élevé"


# ------------------------------------------------------------------ cache de 15 minutes
# Sans cache, chaque appel d'outil retéléchargeait 3 jours de CO2 et la météo de 8 villes
# (souvent 2 fois par question). On garde les données 15 min en mémoire : éCO2mix ne
# publie de toute façon qu'un point par quart d'heure.
DUREE_CACHE = pd.Timedelta(minutes=15)
_cache = {"date": None, "donnees": None, "hors_ligne": False}


def donnees_recentes() -> pd.DataFrame:
    """Les données CO2 + météo, téléchargées au plus une fois toutes les 15 minutes."""
    maintenant = pd.Timestamp.now(tz="UTC")
    if _cache["date"] is None or maintenant - _cache["date"] > DUREE_CACHE:
        _cache["donnees"], _cache["hors_ligne"] = d.donnees_recentes()
        _cache["date"] = maintenant
    return _cache["donnees"]


def hors_ligne() -> bool:
    """Vrai si les dernières données viennent de la copie de secours (API injoignable)."""
    return _cache["hors_ligne"]


def _avertir(resultat: dict, derniere_mesure) -> dict:
    """En mode hors ligne, ajoute un avertissement au résultat d'un outil, pour que le LLM le dise."""
    if hors_ligne():
        resultat["avertissement"] = ("Mode hors ligne : les données en direct sont injoignables. "
                                     "Résultat calculé avec les dernières données enregistrées "
                                     f"(dernière mesure : {_fmt(derniere_mesure)}).")
    return resultat


def prevision_co2_tableau() -> tuple[pd.DataFrame, pd.Series]:
    """Prévision horaire du CO2 pour les 24 prochaines heures (heure de Paris).

    Renvoie deux valeurs : le tableau de prévision et les mesures récentes de CO2.
    """
    df = donnees_recentes()
    co2 = df["co2"].dropna()
    origine = co2.index.max()                       # dernière heure observée
    lignes = pd.concat([d.variables(df, h).loc[[origine]] for h in range(1, d.HORIZON_MAX + 1)])
    pred = _MODELE["modele"].predict(lignes[_MODELE["colonnes"]])
    return pd.DataFrame({
        "heure": lignes["cible_utc"].dt.tz_convert("Europe/Paris").tolist(),
        "co2_prevu": pred.round(1).tolist(),
        "erreur_typique": [round(_MODELE["mae_horizon"][h], 1) for h in lignes["h"]],
    }), co2.tz_convert("Europe/Paris")


# ------------------------------------------------------------------ outils exposés au LLM
def prevision_co2(heures: int = 24) -> dict:
    heures = max(1, min(int(heures), 24))
    prev, obs = prevision_co2_tableau()
    prev = prev.head(heures)
    resultat = {
        "derniere_mesure": {"heure": _fmt(obs.index[-1]), "co2_g_kwh": round(float(obs.iloc[-1]), 1)},
        "prevision": [{"heure": _fmt(r.heure), "co2_g_kwh": r.co2_prevu,
                       "niveau": _niveau(r.co2_prevu), "erreur_typique": r.erreur_typique}
                      for r in prev.itertuples()],
    }
    return _avertir(resultat, obs.index[-1])


def meilleur_creneau(duree_heures: int, avant_heure: str | None = None) -> dict:
    """Fenêtre de `duree_heures` consécutives qui minimise le CO2 moyen prévu."""
    prev, obs = prevision_co2_tableau()
    if avant_heure:  # « avant 18h » -> on coupe la prévision à la prochaine occurrence de cette heure
        h_lim = int(avant_heure.split(":")[0].replace("h", ""))
        stop = prev.index[prev["heure"].dt.hour == h_lim]
        if len(stop):
            prev = prev.loc[: stop[0] - 1] if stop[0] > 0 else prev.iloc[:0]
    duree = max(1, int(duree_heures))
    if len(prev) < duree:
        return _avertir({"erreur": "Pas assez d'heures prévues avant cette limite."}, obs.index[-1])
    moy = prev["co2_prevu"].rolling(duree).mean()
    fin = int(moy.idxmin())
    debut = fin - duree + 1
    maintenant = prev["co2_prevu"].iloc[:duree].mean()
    resultat = {
        "debut": _fmt(prev["heure"].iloc[debut]),
        "fin": _fmt(prev["heure"].iloc[fin] + pd.Timedelta(hours=1)),
        "co2_moyen_g_kwh": round(float(moy.iloc[fin]), 1),
        "co2_si_lance_maintenant_g_kwh": round(float(maintenant), 1),
        "baisse_pourcent": round(float(100 * (1 - moy.iloc[fin] / maintenant)), 1),
        "pire_creneau_co2_g_kwh": round(float(moy.max()), 1),
    }
    return _avertir(resultat, obs.index[-1])


def meteo_france(heures: int = 24) -> dict:
    """Météo moyenne prévue sur la France (vent, soleil, température), toutes les 3 heures."""
    df = donnees_recentes()
    origine = df["co2"].dropna().index.max()       # même point de départ que la prévision de CO2
    m = df.loc[df.index > origine, list(d.NOMS_METEO.values())].dropna()
    m = m.head(max(1, min(int(heures), 48)))
    m.index = m.index.tz_convert("Europe/Paris")
    resultat = {"meteo": [{"heure": _fmt(t), "temperature_c": round(float(r.temperature), 1),
                           "vent_100m_kmh": round(float(r.vent_100m)),
                           "soleil_w_m2": round(float(r.rayonnement)),
                           "nuages_pct": round(float(r.nuages))} for t, r in m.iloc[::3].iterrows()]}
    return _avertir(resultat, origine.tz_convert("Europe/Paris"))


FONCTIONS = {"prevision_co2": prevision_co2, "meilleur_creneau": meilleur_creneau,
             "meteo_france": meteo_france}

OUTILS = [
    {"type": "function", "function": {
        "name": "prevision_co2",
        "description": "Prévision heure par heure de l'intensité carbone de l'électricité française "
                       "(g de CO2 par kWh) pour les prochaines heures, avec l'erreur typique du modèle. "
                       "À utiliser pour décrire l'évolution du CO2 ou comparer des heures précises.",
        "parameters": {"type": "object", "properties": {
            "heures": {"type": "integer", "description": "Nombre d'heures à prévoir, de 1 à 24."}},
            "required": ["heures"]}}},
    {"type": "function", "function": {
        "name": "meilleur_creneau",
        "description": "Trouve, dans les 24 prochaines heures, le créneau de N heures consécutives où "
                       "l'électricité sera la moins carbonée, et le compare à un lancement immédiat. "
                       "À utiliser pour « quand lancer ma machine / recharger ma voiture ? ».",
        "parameters": {"type": "object", "properties": {
            "duree_heures": {"type": "integer", "description": "Durée de l'appareil en heures entières, "
                             "arrondie au-dessus (lave-linge ≈ 2, lave-vaisselle ≈ 3, voiture ≈ 6)."},
            "avant_heure": {"type": "string", "description": "Optionnel : l'appareil doit avoir fini "
                            "avant cette heure, format « HH:MM » (ex. « 18:00 »)."}},
            "required": ["duree_heures"]}}},
    {"type": "function", "function": {
        "name": "meteo_france",
        "description": "Météo moyenne prévue sur la France : vent à 100 m (km/h), ensoleillement (W/m²), "
                       "température (°C), nuages (%). À utiliser pour EXPLIQUER pourquoi le CO2 monte ou "
                       "baisse (vent → éolien, soleil → solaire, froid → chauffage électrique).",
        "parameters": {"type": "object", "properties": {
            "heures": {"type": "integer", "description": "Nombre d'heures à couvrir, de 1 à 48."}},
            "required": ["heures"]}}},
]
