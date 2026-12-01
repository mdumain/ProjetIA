"""La boucle de l'agent (TP7) : le LLM appelle nos outils jusqu'à pouvoir répondre.

Le fournisseur de LLM se règle dans le fichier .env (API compatible OpenAI) :
    LLM_BASE_URL=https://api.deepseek.com
    LLM_API_KEY=...
    LLM_MODEL=deepseek-flash
N'importe quel autre fournisseur compatible (Groq, Ollama…) marche en changeant ces 3 lignes.
"""
import json
import os
import time

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

from outils import FONCTIONS, OUTILS

load_dotenv()
client = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"])
MODELE = os.environ["LLM_MODEL"]

SYSTEME = """Tu es un assistant qui aide les particuliers en France à consommer l'électricité \
au moment où elle émet le moins de CO2.
Règles :
- N'invente jamais de chiffres : utilise les outils pour la prévision de CO2 et la météo.
- Pour « quand lancer… ? », appelle meilleur_creneau avec la durée de l'appareil, puis meteo_france \
pour expliquer brièvement pourquoi ce créneau est meilleur.
- Donne le créneau (jour et heures), le CO2 prévu et le gain par rapport à maintenant, en 3 à 5 phrases.
- Rappelle que c'est une prévision : l'erreur typique est de quelques g/kWh.
- Si la question ne concerne pas l'électricité ou la consommation, dis-le poliment.
- Si un outil renvoie un « avertissement » (mode hors ligne), préviens l'utilisateur en une phrase \
que les données ne sont pas à jour.
Nous sommes le {date}."""

JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]


def date_du_jour() -> str:
    """Date et heure de Paris en français, ex. « mardi 01/12/2026, 15h23 (heure de Paris) ».

    datetime.now() donnait le jour en anglais (« Tuesday ») et l'heure du serveur.
    """
    maintenant = pd.Timestamp.now(tz="Europe/Paris")
    return f"{JOURS[maintenant.dayofweek]} {maintenant:%d/%m/%Y, %Hh%M} (heure de Paris)"


def appeler(messages, **kw):
    for essai in range(5):  # attendre et réessayer en cas d'erreur 429 (comme dans les TP)
        try:
            return client.chat.completions.create(model=MODELE, messages=messages, temperature=0, **kw)
        except RateLimitError:
            time.sleep(2 ** essai)
    raise RuntimeError("Trop de requêtes, réessayez plus tard.")


def assistant(question: str, outils=OUTILS, max_etapes: int = 6):
    """Renvoie (réponse texte, liste des appels d'outils effectués)."""
    messages = [{"role": "system", "content": SYSTEME.format(date=date_du_jour())},
                {"role": "user", "content": question}]
    trace = []
    for _ in range(max_etapes):
        message = appeler(messages, tools=outils).choices[0].message
        if not message.tool_calls:
            return message.content, trace
        messages.append({"role": "assistant", "content": message.content or "",
                         "tool_calls": [a.model_dump() for a in message.tool_calls]})
        for appel in message.tool_calls:
            nom = appel.function.name
            try:
                args = json.loads(appel.function.arguments or "{}")
                resultat = FONCTIONS[nom](**args)
            except Exception as e:  # on renvoie l'erreur au LLM au lieu de planter
                args, resultat = appel.function.arguments, {"erreur": str(e)}
            trace.append({"outil": nom, "arguments": args, "resultat": resultat})
            messages.append({"role": "tool", "tool_call_id": appel.id,
                             "content": json.dumps(resultat, ensure_ascii=False)})
    return "Je n'ai pas réussi à répondre en un nombre raisonnable d'étapes.", trace


if __name__ == "__main__":
    reponse, trace = assistant("Quand lancer ma machine à laver aujourd'hui ?")
    for t in trace:
        print("🔧", t["outil"], t["arguments"])
    print(reponse)
