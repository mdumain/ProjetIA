"""Entraîne le modèle de prévision du CO2 et mesure l'expérience d'IA prédictive.

Expérience : sur une période de test jamais vue (découpage temporel), on compare
  - référence « persistance »      : la dernière valeur observée reste la même
  - référence « veille »           : même heure la veille
  - gradient boosting SANS météo   : historique + calendrier
  - gradient boosting AVEC météo   : + vent, soleil, température, nuages prévus
Métrique : MAE en g/kWh (erreur moyenne, dans l'unité de la cible), globale et par horizon.

Usage : python entrainement.py   (télécharge les données, ~1 min)
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

import donnees as d

DOSSIER = Path(__file__).parent
DEBUT, DEBUT_TEST = "2023-01-01", "2026-06-01"


def charger_tout() -> pd.DataFrame:
    cache = DOSSIER / "data" / "historique.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    cache.parent.mkdir(exist_ok=True)
    co2 = d.charger_co2(DEBUT)
    fin = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    meteo = d.meteo_historique(DEBUT, fin)
    df = pd.concat([co2, meteo], axis=1).loc[:fin]
    df.to_csv(cache)
    return df


def modele():
    return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05,
                                         max_leaf_nodes=63, random_state=0)


def main():
    df = charger_tout()
    print(f"Données : {df.index.min()} → {df.index.max()}, {len(df)} heures")

    resultats, par_horizon = {}, {}
    modeles = {}
    for avec_meteo in (False, True):
        T = d.table_apprentissage(df, avec_meteo, pas=2)
        app, test = T[T.cible_utc < DEBUT_TEST], T[T.index >= DEBUT_TEST]
        X_cols = [c for c in T.columns if c not in d.COLONNES_HORS_X]
        m = modele().fit(app[X_cols], app["y"])
        pred = m.predict(test[X_cols])
        nom = "GB avec météo" if avec_meteo else "GB sans météo"
        resultats[nom] = mean_absolute_error(test["y"], pred)
        par_horizon[nom] = (test["y"] - pred).abs().groupby(test["h"]).mean()
        modeles[avec_meteo] = (X_cols, T)
        if avec_meteo:  # mêmes lignes de test pour les références
            resultats["Persistance"] = mean_absolute_error(test["y"], test["co2_origine"])
            resultats["Même heure la veille"] = mean_absolute_error(test["y"], test["co2_veille_meme_heure"])
            par_horizon["Persistance"] = (test["y"] - test["co2_origine"]).abs().groupby(test["h"]).mean()
            par_horizon["Même heure la veille"] = (test["y"] - test["co2_veille_meme_heure"]).abs().groupby(test["h"]).mean()
            print(f"Apprentissage : {len(app)} lignes, test : {len(test)} lignes "
                  f"(moyenne du CO2 sur le test : {test['y'].mean():.1f} g/kWh)")

    res = pd.Series(resultats).sort_values().rename("MAE (g/kWh)")
    ph = pd.DataFrame(par_horizon)
    print("\nMAE sur la période de test (depuis", DEBUT_TEST, ")\n", res.round(2).to_string())
    print("\nMAE par horizon (h)\n", ph.loc[[1, 3, 6, 12, 18, 24]].round(2).to_string())
    res.to_csv(DOSSIER / "data" / "resultats_modele.csv")
    ph.to_csv(DOSSIER / "data" / "mae_par_horizon.csv")

    # Modèle final pour l'application : réentraîné sur toutes les données
    X_cols, T = modeles[True]
    final = modele().fit(T[X_cols], T["y"])
    # Erreur typique par horizon (sur le test) : sert d'incertitude affichée par l'agent
    joblib.dump({"modele": final, "colonnes": X_cols,
                 "mae_horizon": ph["GB avec météo"].to_dict()}, DOSSIER / "modele_co2.joblib")
    print("\nModèle enregistré : modele_co2.joblib")


if __name__ == "__main__":
    main()
