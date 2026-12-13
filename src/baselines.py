
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT_DIR / "data" / "processed" / "rte_co2_clean.csv"
)

RESULTS_DIR = ROOT_DIR / "reports" / "results"

TARGET = "taux_co2"

MODELS = [
    "persistance",
    "moyenne_historique",
    "persistance_journaliere",
    "persistance_hebdomadaire"
]


def load_data():
    """Charge la série temporelle nettoyée."""

    df = pd.read_csv(DATA_PATH)

    df["date_heure"] = pd.to_datetime(
        df["date_heure"],
        utc=True
    )

    df = df.set_index("date_heure")

    df = df.sort_index()

    df = df.asfreq("30min")

    return df


def split_data(df):
    """Sépare chronologiquement les données."""

    split_index = int(len(df) * 0.8)

    train = df.iloc[:split_index].copy()
    test = df.iloc[split_index:].copy()

    print("\n--- Séparation des données ---")
    print(f"Entraînement : {len(train)} lignes")
    print(f"Test : {len(test)} lignes")

    print(f"Fin entraînement : {train.index.max()}")
    print(f"Début test : {test.index.min()}")

    return train, test


def create_predictions(df, horizon=1, stride=1):
    """Génère les prédictions des quatre baselines."""

    split_index = int(len(df) * 0.8)

    if split_index < 336:
        raise ValueError("Historique insuffisant.")

    if not 1 <= horizon <= 48:
        raise ValueError("Horizon compris entre 1 et 48.")

    series = df[TARGET]

    historical_mean = series.iloc[:split_index].mean()

    values = series.to_numpy()

    dates = series.index

    results = []

    for origin in range(
        split_index - 1,
        len(series) - horizon,
        stride
    ):

        last_value = values[origin]

        for step in range(1, horizon + 1):

            target_index = origin + step

            results.append({
                "date_heure": dates[target_index],

                "forecast_origin": dates[origin],

                "horizon_step": step,

                "reel": values[target_index],

                "persistance": last_value,

                "moyenne_historique": historical_mean,

                "persistance_journaliere":
                    values[target_index - 48],

                "persistance_hebdomadaire":
                    values[target_index - 336]
            })

    predictions = pd.DataFrame(results)

    if predictions.empty:
        raise ValueError("Pas assez de données de test.")

    return predictions


def evaluate_model(y_true, y_pred):
    """Calcule les métriques d'évaluation."""

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    r2 = r2_score(
        y_true,
        y_pred
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


def evaluate_baselines(predictions, horizon_name):
    """Évalue tous les modèles sur les mêmes observations."""

    valid = predictions.dropna(
        subset=["reel"] + MODELS
    )

    if len(valid) < 2:
        raise ValueError("Données valides insuffisantes.")

    print(f"\nHorizon : {horizon_name}")

    print(f"Prédictions évaluées : {len(valid)}")

    print(f"Prédictions exclues : "
          f"{len(predictions) - len(valid)}")

    results = []

    for model in MODELS:

        metrics = evaluate_model(
            valid["reel"],
            valid[model]
        )

        results.append({
            "modele": model,
            "horizon": horizon_name,
            "n_predictions": len(valid),
            **metrics
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values("MAE")

    print("\n--- Résultats ---")
    print(results_df.to_string(index=False))

    return results_df


def save_results(predictions_30min,
                 predictions_24h,
                 metrics):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    predictions_30min.to_csv(
        RESULTS_DIR / "baseline_predictions_30min.csv",
        index=False
    )

    predictions_24h.to_csv(
        RESULTS_DIR / "baseline_predictions_24h.csv",
        index=False
    )

    metrics.to_csv(
        RESULTS_DIR / "baseline_metrics.csv",
        index=False
    )

    print(f"\nRésultats enregistrés dans : {RESULTS_DIR}")


def main():

    df = load_data()

    train, test = split_data(df)

    print("\nMoyenne historique :",
          train[TARGET].mean())

    # Prévision de la prochaine demi-heure
    predictions_30min = create_predictions(
        df,
        horizon=1,
        stride=1
    )

    # Prévision des prochaines 24 heures
    predictions_24h = create_predictions(
        df,
        horizon=48,
        stride=48
    )

    metrics_30min = evaluate_baselines(
        predictions_30min,
        "30min"
    )

    metrics_24h = evaluate_baselines(
        predictions_24h,
        "24h"
    )

    metrics = pd.concat(
        [metrics_30min, metrics_24h],
        ignore_index=True
    )

    save_results(
        predictions_30min,
        predictions_24h,
        metrics
    )


if __name__ == "__main__":
    main()
