
import pandas as pd
import numpy as np

from pathlib import Path
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .baselines import (
    load_data,
    split_data,
    evaluate_model,
    MODELS
)


ROOT_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "reports" / "results"

SEASONAL_PERIOD = 48

ORDER = (1, 0, 1)


def train_sarima(train):
    """Entraîne le modèle SARIMA."""

    print("\n--- Entraînement SARIMA ---")

    # Différenciation saisonnière
    differentiated = train["taux_co2"].diff(
        SEASONAL_PERIOD
    )

    differentiated = differentiated.iloc[
        SEASONAL_PERIOD:
    ]

    # SARIMA(1,0,1)(0,1,0,48)
    # La différenciation saisonnière est déjà réalisée
    model = SARIMAX(
        differentiated,
        order=ORDER,
        seasonal_order=(0, 0, 0, 0),
        trend="n"
    )

    fitted_model = model.fit(
        disp=False,
        maxiter=100
    )

    print(fitted_model.summary())

    print("\nAIC :", fitted_model.aic)
    print("BIC :", fitted_model.bic)

    print(
        "Convergence :",
        fitted_model.mle_retvals.get("converged")
    )

    return fitted_model


def predict_30min(model, df, split_index):
    """Prévisions à une demi-heure."""

    print("\n--- Prévisions à 30 minutes ---")

    series = df["taux_co2"]

    differentiated = series.diff(
        SEASONAL_PERIOD
    )

    # Mise à jour séquentielle du modèle
    # sans réentraîner ses paramètres
    updated_model = model.extend(
        differentiated.iloc[split_index:]
    )

    predicted_diff = updated_model.fittedvalues

    # Inversion de la différenciation
    previous_day = series.shift(
        SEASONAL_PERIOD
    ).iloc[split_index:]

    predictions = predicted_diff + previous_day

    predictions = predictions.clip(lower=0)

    results = pd.DataFrame({
        "date_heure": predictions.index,

        "forecast_origin":
            predictions.index - pd.Timedelta(minutes=30),

        "sarima": predictions.to_numpy()
    })

    return results


def predict_24h(model, df, split_index):
    """Prévisions par blocs de 24 heures."""

    print("\n--- Prévisions à 24 heures ---")

    series = df["taux_co2"]

    differentiated = series.diff(
        SEASONAL_PERIOD
    )

    state = model

    results = []

    for start in range(
        split_index,
        len(series) - 48 + 1,
        48
    ):

        end = start + 48

        # Prévoir les 48 prochaines différences
        forecast = state.get_forecast(
            steps=48
        ).predicted_mean

        # Valeurs réellement connues de la veille
        previous_day = series.iloc[
            start - 48:start
        ]

        # Reconstruction du taux de CO2
        predictions = (
            forecast.to_numpy()
            + previous_day.to_numpy()
        )

        predictions = np.maximum(
            predictions,
            0
        )

        dates = series.index[start:end]

        for step in range(48):

            results.append({
                "date_heure": dates[step],

                "forecast_origin":
                    series.index[start - 1],

                "sarima": predictions[step]
            })

        # Les mesures réelles ne sont révélées
        # qu'après les 24 heures de prévision
        state = state.extend(
            differentiated.iloc[start:end]
        )

    return pd.DataFrame(results)


def compare_baselines(predictions, horizon):
    """Compare SARIMA aux modèles naïfs."""

    baseline_file = (
        RESULTS_DIR
        / f"baseline_predictions_{horizon}.csv"
    )

    baselines = pd.read_csv(
        baseline_file,
        parse_dates=[
            "date_heure",
            "forecast_origin"
        ]
    )

    # Association des prédictions sur les mêmes dates
    comparison = baselines.merge(
        predictions,
        on=["date_heure", "forecast_origin"],
        how="left",
        validate="one_to_one"
    )

    models = MODELS + ["sarima"]

    # Comparaison sur les mêmes observations valides
    valid = comparison.dropna(
        subset=["reel"] + models
    )

    if len(valid) < 2:
        raise ValueError(
            "Pas assez de prédictions valides."
        )

    results = []

    for model_name in models:

        metrics = evaluate_model(
            valid["reel"],
            valid[model_name]
        )

        results.append({
            "modele": model_name,
            "horizon": horizon,
            "n_predictions": len(valid),
            **metrics
        })

    metrics_df = pd.DataFrame(results)

    metrics_df = metrics_df.sort_values("MAE")

    print(f"\n--- Résultats : {horizon} ---")

    print(metrics_df.to_string(index=False))

    print(
        f"\nPrédictions évaluées : "
        f"{len(valid)}/{len(comparison)}"
    )

    comparison.to_csv(
        RESULTS_DIR
        / f"sarima_predictions_{horizon}.csv",

        index=False
    )

    return metrics_df


def save_model(model):
    """Enregistre le modèle entraîné."""

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model.save(
        str(MODELS_DIR / "sarima.pkl")
    )

    print("\nModèle SARIMA enregistré.")


def main():

    df = load_data()

    train, test = split_data(df)

    split_index = len(train)

    model = train_sarima(train)

    save_model(model)

    predictions_30min = predict_30min(
        model,
        df,
        split_index
    )

    predictions_24h = predict_24h(
        model,
        df,
        split_index
    )

    metrics_30min = compare_baselines(
        predictions_30min,
        "30min"
    )

    metrics_24h = compare_baselines(
        predictions_24h,
        "24h"
    )

    metrics = pd.concat(
        [metrics_30min, metrics_24h],
        ignore_index=True
    )

    metrics.to_csv(
        RESULTS_DIR / "sarima_metrics.csv",
        index=False
    )

    print("\nEntraînement et évaluation terminés.")


if __name__ == "__main__":
    main()
