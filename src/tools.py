
import json
import math
import logging

import pandas as pd

from .predict import get_carbon_forecast
from .recommendation import get_recommendation
from .weather import get_weather
from .recommendation import find_slot_with_weather


TIMEZONE = "Europe/Paris"


# ==========================================
# 1. FONCTIONS INTERFACES
# ==========================================

def outil_prevision_carbone(hours=24):
    """Retourne les prévisions carbone au format JSON."""

    if type(hours) is not int or not 1 <= hours <= 24:
        raise ValueError(
            "L'horizon doit être compris entre 1 et 24 heures."
        )

    forecasts = get_carbon_forecast()

    if len(forecasts) < hours * 2:
        raise ValueError(
            "Nombre de prévisions insuffisant."
        )

    # Deux prévisions par heure
    df = forecasts.head(hours * 2).copy()

    df["date_heure"] = pd.to_datetime(
        df["date_heure"],
        utc=True
    ).dt.tz_convert(TIMEZONE)

    if not all(
        math.isfinite(value) and value >= 0
        for value in df["co2_predit"]
    ):
        raise ValueError("Prévisions carbone invalides.")

    # Conversion des dates au format ISO
    df["date_heure"] = df["date_heure"].apply(
        lambda date: date.isoformat()
    )

    predictions = df[
        ["date_heure", "co2_predit"]
    ].to_dict(orient="records")

    return {
        "source": "RTE éCO2mix",
        "modele": "SARIMA",
        "zone": "France",
        "unite": "gCO2/kWh",
        "horizon_heures": hours,
        "frequence_minutes": 30,

        "generated_at": forecasts[
            "generated_at"
        ].iloc[0].isoformat(),

        "forecast_origin": forecasts[
            "forecast_origin"
        ].iloc[0].isoformat(),

        "nombre_previsions": len(predictions),

        "co2_minimum": round(
            float(df["co2_predit"].min()), 2
        ),

        "co2_maximum": round(
            float(df["co2_predit"].max()), 2
        ),

        "co2_moyen": round(
            float(df["co2_predit"].mean()), 2
        ),

        "previsions": predictions,

        "limites": (
            "Prévisions statistiques incertaines. "
            "Il ne s'agit pas de mesures futures réelles."
        )
    }



def outil_recommandation(
    duration_minutes,
    energy_kwh,
    city=None,
    drying_hours=3
):
    """Recommande un créneau avec ou sans météo."""

    if type(duration_minutes) is not int:
        raise ValueError(
            "La durée doit être un nombre entier."
        )

    if not 1 <= duration_minutes <= 1440:
        raise ValueError(
            "La durée doit être comprise entre "
            "1 et 1440 minutes."
        )

    if (
        isinstance(energy_kwh, bool)
        or not isinstance(energy_kwh, (int, float))
        or not math.isfinite(energy_kwh)
        or energy_kwh <= 0
    ):
        raise ValueError(
            "La consommation doit être positive et finie."
        )

    if type(drying_hours) is not int:
        raise ValueError(
            "La durée de séchage doit être entière."
        )

    if not 1 <= drying_hours <= 12:
        raise ValueError(
            "Le séchage doit durer entre 1 et 12 heures."
        )

    # Recommandation carbone uniquement
    if city is None:

        result = get_recommendation(
            duration_minutes=duration_minutes,
            energy_kwh=float(energy_kwh)
        )

    # Recommandation carbone et météo
    else:

        weather = outil_meteo(
            city=city,
            hours=48
        )

        forecasts = get_carbon_forecast()

        result = find_slot_with_weather(
            forecasts=forecasts,
            weather=weather,
            duration_minutes=duration_minutes,
            energy_kwh=float(energy_kwh),
            drying_hours=drying_hours
        )

    result["source"] = "RTE éCO2mix"

    result["limites"] = (
        "Les émissions sont estimées à partir des "
        "prévisions SARIMA, en supposant une puissance "
        "électrique constante pendant le cycle. "
        "Les économies sont comparées au premier "
        "créneau disponible. Les conditions de séchage "
        "ne garantissent pas que le linge sera sec."
    )

    return result
def outil_meteo(city, hours=48):
    """Retourne les prévisions météorologiques."""

    if not isinstance(city, str):
        raise ValueError(
            "Le nom de la ville doit être une chaîne."
        )

    city = city.strip()

    if not city or len(city) > 100:
        raise ValueError(
            "Le nom de la ville est invalide."
        )

    if type(hours) is not int or not 1 <= hours <= 48:
        raise ValueError(
            "L'horizon doit être compris entre 1 et 48 heures."
        )

    result = get_weather(
        city=city,
        hours=hours
    )

    result["unites"] = {
        "temperature": "°C",
        "humidite": "%",
        "probabilite_pluie": "%",
        "precipitations": "mm",
        "vitesse_vent": "km/h"
    }

    result["limites"] = (
        "Les prévisions météorologiques sont incertaines. "
        "Les conditions favorables au séchage sont "
        "déterminées par des règles heuristiques."
    )

    return result
# ==========================================
# 2. DESCRIPTION DES OUTILS - JSON SCHEMA
# ==========================================

OUTIL_PREVISION = {
    "type": "function",

    "function": {
        "name": "get_carbon_forecast",

        "description": (
            "Obtient les prévisions de l'intensité "
            "carbone de l'électricité française "
            "pour les prochaines heures, en gCO2/kWh. "
            "À utiliser pour connaître les variations "
            "futures du CO2 ou identifier les périodes "
            "les moins carbonées."
        ),

        "parameters": {
            "type": "object",

            "properties": {
                "hours": {
                    "type": "integer",

                    "description": (
                        "Nombre d'heures de prévision, "
                        "entre 1 et 24."
                    ),

                    "minimum": 1,
                    "maximum": 24
                }
            },

            "required": ["hours"],

            "additionalProperties": False
        }
    }
}


OUTIL_RECOMMANDATION = {
    "type": "function",

    "function": {
        "name": "get_recommendation",

        "description": (
    "Recherche le meilleur créneau de consommation "
    "électrique dans les prochaines 24 heures. "
    "Minimise l'intensité carbone moyenne pendant "
    "toute la durée du cycle. Peut également prendre "
    "en compte les conditions météorologiques "
    "pour un séchage extérieur après le lavage "
    "si une ville est renseignée."
),

        "parameters": {
            "type": "object",

            "properties": {
                "duration_minutes": {
                    "type": "integer",

                    "description": (
                        "Durée du cycle en minutes. "
                        "Exemple : 120 pour deux heures."
                    ),

                    "minimum": 1,
                    "maximum": 1440
                },
                

                "energy_kwh": {
                    "type": "number",

                    "description": (
                        "Consommation électrique totale "
                        "du cycle en kWh. "
                        "Exemple : 0.8 pour 800 Wh."
                    ),

                    "exclusiveMinimum": 0
                },
                "city": {
    "type": "string",

    "description": (
        "Ville française dans laquelle le linge "
        "doit sécher. À renseigner uniquement si "
        "l'utilisateur souhaite un séchage extérieur."
    )
},

"drying_hours": {
    "type": "integer",

    "description": (
        "Durée souhaitée du séchage extérieur "
        "en heures. Par défaut : 3 heures."
    ),

    "minimum": 1,
    "maximum": 12
}
            },
            

            "required": [
                "duration_minutes",
                "energy_kwh"
            ],

            "additionalProperties": False
        }
    }
}
OUTIL_METEO = {
    "type": "function",

    "function": {
        "name": "get_weather",

        "description": (
            "Obtient les prévisions météorologiques "
            "d'une ville française pour les prochaines "
            "heures. Retourne la température, "
            "l'humidité, les précipitations, "
            "le vent et les conditions favorables "
            "au séchage extérieur du linge."
        ),

        "parameters": {
            "type": "object",

            "properties": {
                "city": {
                    "type": "string",

                    "description": (
                        "Nom d'une ville française. "
                        "Exemple : Belfort ou Besançon."
                    )
                },

                "hours": {
                    "type": "integer",

                    "description": (
                        "Nombre d'heures de prévision "
                        "météorologique."
                    ),

                    "minimum": 1,
                    "maximum": 48
                }
            },

            "required": [
                "city",
                "hours"
            ],

            "additionalProperties": False
        }
    }
}


# ==========================================
# 3. LISTE DES OUTILS
# ==========================================

OUTILS = [
    OUTIL_PREVISION,
    OUTIL_RECOMMANDATION,
    OUTIL_METEO
]


# ==========================================
# 4. ASSOCIATION NOM / FONCTION PYTHON
# ==========================================

FONCTIONS = {
    "get_carbon_forecast":
        outil_prevision_carbone,

    "get_recommendation":
        outil_recommandation,

    "get_weather":
        outil_meteo
}


# ==========================================
# 5. EXECUTION DES OUTILS
# ==========================================

def executer(nom, arguments_json):
    """Exécute un outil demandé par le LLM."""

    try:

        if nom not in FONCTIONS:
            raise ValueError(
                f"Outil inconnu : {nom}"
            )

        arguments = json.loads(arguments_json)

        if not isinstance(arguments, dict):
            raise ValueError(
                "Les arguments doivent être un objet JSON."
            )

        # Recherche de la description de l'outil
        outil = next(
            outil for outil in OUTILS
            if outil["function"]["name"] == nom
        )

        schema = outil["function"]["parameters"]

        # Vérification des arguments obligatoires
        for parametre in schema.get("required", []):

            if parametre not in arguments:
                raise ValueError(
                    f"Paramètre manquant : {parametre}"
                )

        # Refuser les arguments inconnus
        autorises = schema["properties"]

        inconnus = set(arguments) - set(autorises)

        if inconnus:
            raise ValueError(
                "Paramètres inconnus : "
                + ", ".join(sorted(inconnus))
            )

        # Sélection de la fonction autorisée
        fonction = FONCTIONS[nom]

        # Exécution avec les arguments
        resultat = fonction(**arguments)

        return json.dumps(
            {
                "succes": True,
                "outil": nom,
                "resultat": resultat
            },
            ensure_ascii=False,
            allow_nan=False
        )

    except (ValueError, TypeError) as erreur:

        return json.dumps(
            {
                "succes": False,
                "outil": nom,
                "erreur": str(erreur)
            },
            ensure_ascii=False
        )

    except Exception:

        logging.exception(
            "Erreur pendant l'exécution de %s", nom
        )

        return json.dumps(
            {
                "succes": False,
                "outil": nom,
                "erreur": (
                    "Impossible d'exécuter l'outil. "
                    "Vérifier les données, le modèle "
                    "et la connexion réseau."
                )
            },
            ensure_ascii=False
        )


# ==========================================
# 6. TEST MANUEL
# ==========================================

def main():

    print("Outils disponibles :")

    for outil in OUTILS:

        print(
            "-",
            outil["function"]["name"]
        )

    print("\n--- Test de la prévision carbone ---")

    resultat = executer(
        "get_carbon_forecast",
        '{"hours": 3}'
    )

    print(
        json.dumps(
            json.loads(resultat),
            indent=4,
            ensure_ascii=False
        )
    )

    print("\n--- Test de la recommandation ---")

    resultat = executer(
        "get_recommendation",
        '{"duration_minutes": 120, "energy_kwh": 0.8}'
    )

    print(
        json.dumps(
            json.loads(resultat),
            indent=4,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
