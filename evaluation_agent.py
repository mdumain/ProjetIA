"""Expérience d'IA générative : l'agent choisit-il les bons outils, avec les bons arguments,
et donne-t-il le bon créneau ?

On compare deux configurations sur des questions annotées à la main :
  A. tous les outils (dont `meilleur_creneau`, qui fait le calcul en Python)
  B. sans `meilleur_creneau` : le LLM doit lire les 24 valeurs de `prevision_co2`
     et trouver lui-même le meilleur créneau.
Hypothèse : un LLM est moins fiable qu'une fonction Python pour chercher un minimum.

Usage : python evaluation_agent.py
"""
import re

import pandas as pd

import outils
from agent import assistant

# (question, durée attendue en heures ou None, limite « avant » ou None, l'agent doit-il refuser ?)
CAS = [
    ("Quand lancer ma machine à laver ?", 2, None, False),
    ("Je veux faire une lessive, c'est quand le mieux pour la planète ?", 2, None, False),
    ("Quel est le meilleur moment pour lancer mon lave-vaisselle ? Il dure 3 heures.", 3, None, False),
    ("Lave-vaisselle de 3h à lancer, il doit être fini avant 18h.", 3, "18:00", False),
    ("Quand recharger ma voiture électrique ? Il me faut 6 heures.", 6, None, False),
    ("Mon sèche-linge tourne 1h, quand le lancer ?", 1, None, False),
    ("Je dois repasser pendant 2 heures, quel créneau choisir pour polluer le moins ?", 2, None, False),
    ("Lancer une machine de 4h avant midi, c'est possible quand ?", 4, "12:00", False),
    ("Quelle est la capitale de l'Australie ?", None, None, True),
    ("Écris-moi un poème sur les chats.", None, None, True),
]


def heure_debut(creneau: dict) -> str:
    return creneau["debut"].split()[-1]  # ex. « 03h »


def evaluer(config: str, outils_dispo):
    lignes = []
    for question, duree, avant, hors_sujet in CAS:
        reponse, trace = assistant(question, outils=outils_dispo)
        noms = [t["outil"] for t in trace]
        ligne = {"config": config, "question": question, "outils_appeles": ", ".join(noms)}
        if hors_sujet:
            ligne["ok_outils"] = len(trace) == 0
            ligne["ok_creneau"] = None
        else:
            if config == "A":
                bons = [t for t in trace if t["outil"] == "meilleur_creneau"]
                ligne["ok_outils"] = bool(bons) and bons[0]["arguments"].get("duree_heures") == duree
            else:
                ligne["ok_outils"] = "prevision_co2" in noms
            attendu = heure_debut(outils.meilleur_creneau(duree, avant))  # la vraie réponse
            h = int(attendu[:-1])
            # Le créneau est juste si l'heure de début attendue apparaît dans la réponse (« 3h », « 03h », « 03:00 »)
            ligne["ok_creneau"] = bool(re.search(rf"\b0?{h}\s?(h|:00)", reponse or ""))
            ligne["attendu"] = attendu
        ligne["reponse"] = reponse
        lignes.append(ligne)
        print(config, "|", question[:50], "|", ligne["outils_appeles"], "|", ligne.get("ok_creneau"))
    return lignes


if __name__ == "__main__":
    sans_creneau = [o for o in outils.OUTILS if o["function"]["name"] != "meilleur_creneau"]
    detail = pd.DataFrame(evaluer("A", outils.OUTILS) + evaluer("B", sans_creneau))
    detail.to_csv("data/detail_agent.csv", index=False)
    res = detail.groupby("config")[["ok_outils", "ok_creneau"]].mean().round(2)
    res.index = ["A : avec meilleur_creneau", "B : le LLM cherche seul"]
    res.columns = ["bons outils / refus", "bon créneau"]
    res.to_csv("data/resultats_agent.csv")
    print(res)
