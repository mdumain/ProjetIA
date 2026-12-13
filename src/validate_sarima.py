"""Validation indépendante : SARIMA vs persistance journalière, janvier 2026.
À placer dans src/ puis lancer : python -m src.validate_sarima
"""
import argparse
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data/evaluation/rte_janvier_2026.csv"
RESULTS = ROOT / "reports/results"
API_URL = ("https://odre.opendatasoft.com/api/explore/v2.1/catalog/"
           "datasets/eco2mix-national-cons-def/exports/csv")
START = pd.Timestamp("2026-01-01", tz="UTC")
FIRST_TEST = pd.Timestamp("2026-01-15", tz="UTC")
END = pd.Timestamp("2026-02-01", tz="UTC")
FREQ = pd.Timedelta(minutes=30)
PERIOD = 48
HISTORY = 14 * PERIOD


def collect_data(refresh=False):
    if DATA_PATH.exists() and not refresh:
        return pd.read_csv(DATA_PATH)
    response = requests.get(API_URL, params={
        "select": "date_heure, taux_co2",
        "where": "date_heure >= date'2026-01-01' AND date_heure < date'2026-02-01'",
        "order_by": "date_heure ASC", "timezone": "UTC",
        "use_labels": "false", "delimiter": ";", "limit": -1,
    }, timeout=120)
    response.raise_for_status()
    df = pd.read_csv(StringIO(response.content.decode("utf-8-sig")), sep=";")
    if df.empty or not {"date_heure", "taux_co2"}.issubset(df.columns):
        raise ValueError("Export RTE vide ou colonnes inattendues.")
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    return df


def prepare_series(df):
    df = df[["date_heure", "taux_co2"]].copy()
    df["date_heure"] = pd.to_datetime(df["date_heure"], format="mixed", utc=True, errors="coerce")
    df["taux_co2"] = pd.to_numeric(df["taux_co2"], errors="coerce")
    df.loc[~np.isfinite(df["taux_co2"]) | (df["taux_co2"] < 0), "taux_co2"] = np.nan
    df = df.dropna(subset=["date_heure"]).drop_duplicates()
    series = df.groupby("date_heure")["taux_co2"].mean().sort_index().resample("30min").mean()
    return series.reindex(pd.date_range(START, END - FREQ, freq=FREQ))


def evaluate(model, series):
    # Le modèle de l'étape 7 est entraîné sur y[t] - y[t-48].
    # On ne réentraîne jamais ses paramètres sur janvier 2026.
    if tuple(model.model.seasonal_order) != (0, 0, 0, 0) or model.model.order[1] != 0:
        raise ValueError("Ce script suppose le modèle avec différenciation saisonnière MANUELLE de l'étape 7.")
    original_index = getattr(model.model.data.orig_endog, "index", None)
    if isinstance(original_index, pd.DatetimeIndex):
        if pd.to_datetime(original_index, utc=True).max() >= START:
            raise ValueError("Le modèle contient déjà des dates de 2026 : test non indépendant.")
    frames = []
    for target_start in pd.date_range(FIRST_TEST, END - pd.Timedelta(days=1), freq="D"):
        origin = target_start - FREQ
        history = series.loc[target_start - HISTORY * FREQ:origin]
        if len(history) != HISTORY or history.notna().sum() < HISTORY * 0.9:
            print(f"Jour ignoré (historique insuffisant) : {target_start.date()}")
            continue
        baseline = history.iloc[-PERIOD:].to_numpy(dtype=float)
        if not np.isfinite(baseline).all():
            print(f"Jour ignoré (veille incomplète) : {target_start.date()}")
            continue
        differentiated = history.diff(PERIOD).iloc[PERIOD:]
        state = model.apply(differentiated, refit=False)
        delta = np.asarray(state.get_forecast(steps=PERIOD).predicted_mean, dtype=float)
        predicted = np.maximum(0, baseline + delta)
        dates = pd.date_range(target_start, periods=PERIOD, freq=FREQ)
        frames.append(pd.DataFrame({
            "date_heure": dates,
            "forecast_origin": origin,
            "reel": series.reindex(dates).to_numpy(),
            "sarima": predicted,
            "persistance_journaliere": baseline,
        }))
    if not frames:
        raise ValueError("Aucune journée évaluable : vérifier les données RTE.")
    predictions = pd.concat(frames, ignore_index=True)
    cols = ["reel", "sarima", "persistance_journaliere"]
    return predictions.loc[np.isfinite(predictions[cols]).all(axis=1)].reset_index(drop=True)


def compute_metrics(predictions):
    if predictions.empty:
        raise ValueError("Aucune observation commune pour calculer les scores.")
    real = predictions["reel"].to_numpy()
    sst = np.sum((real - real.mean()) ** 2)
    rows = []
    for name in ("sarima", "persistance_journaliere"):
        error = predictions[name].to_numpy() - real
        rows.append({"modele": name, "horizon": "24h", "n_predictions": len(real),
                     "MAE": np.abs(error).mean(), "RMSE": np.sqrt(np.mean(error**2)),
                     "R2": 1 - np.sum(error**2)/sst if sst > 0 else np.nan})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Télécharger à nouveau les données RTE")
    args = parser.parse_args()
    from .predict import load_model
    model = load_model()
    series = prepare_series(collect_data(args.refresh))
    print(f"Mesures disponibles : {series.notna().sum()}/{len(series)}")
    predictions = evaluate(model, series)
    metrics = compute_metrics(predictions)
    RESULTS.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(RESULTS / "sarima_validation_2026_predictions.csv", index=False)
    metrics.to_csv(RESULTS / "sarima_validation_2026_metrics.csv", index=False)
    print(f"Observations communes : {len(predictions)}/816")
    print(metrics.to_string(index=False))
    print("Résultats sauvegardés dans reports/results/.")


if __name__ == "__main__":
    main()
