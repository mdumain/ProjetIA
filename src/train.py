
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from xgboost import XGBRegressor

from .baselines import (
    load_data,
    evaluate_model,
    MODELS
)

from .features import (
    LAGS,
    WINDOWS,
    add_calendar_features,
    add_cyclic_features
)


ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT_DIR / "data" / "processed"
    / "rte_co2_features.csv"
)

MODELS_DIR = ROOT_DIR / "models"

RESULTS_DIR = ROOT_DIR / "reports" / "results"

TARGET = "taux_co2"

HISTORY_SIZE = max(max(LAGS), max(WINDOWS))

FREQUENCY = pd.Timedelta(minutes=30)


def load_features():
    """Charge les variables explicatives."""

    df = pd.read_csv(DATA_PATH)

    df["date_heure"] = pd.to_datetime(
        df["date_heure"],
        utc=True
    )

    df = df.set_index("date_heure")
    df = df.sort_index()

    return df


def prepare_data(df):
    """Sépare les variables explicatives et la cible."""

    train = df[df["split"] == "train"]

    test = df[df["split"] == "test"]

    X_train = train.drop(
        columns=[TARGET, "split"]
    )

    y_train = train[TARGET]

    X_test = test.drop(
        columns=[TARGET, "split"]
    )

    y_test = test[TARGET]

    assert X_train.index.max() < X_test.index.min()

    print("\n--- Préparation des données ---")

    print("X_train :", X_train.shape)
    print("y_train :", y_train.shape)

    print("X_test :", X_test.shape)
    print("y_test :", y_test.shape)

    return X_train, X_test, y_train, y_test


def train_xgboost(X_train, y_train):
    """Entraîne le modèle XGBoost."""

    print("\n--- Entraînement XGBoost ---")

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1,
        tree_method="hist",
        random_state=42,
        n_jobs=4
    )

    model.fit(
        X_train,
        y_train
    )

    print("Entraînement terminé.")

    return model


def predict_30min(model, X_test):
    """Prévoit la prochaine demi-heure."""

    print("\n--- Prévisions à 30 minutes ---")

    predictions = model.predict(X_test)

    predictions = np.maximum(
        predictions,
        0
    )

    results = pd.DataFrame({
        "date_heure": X_test.index,

        "forecast_origin":
            X_test.index - FREQUENCY,

        "xgboost": predictions
    })

    return results


def build_next_features(history, dates, columns):
    """Construit les features des prochaines valeurs."""

    features = pd.DataFrame(
        index=pd.DatetimeIndex(dates)
    )

    # Variables calendaires
    features = add_calendar_features(features)

    # Variables cycliques
    features = add_cyclic_features(features)

    # Variables retardées
    for lag in LAGS:

        features[f"lag_{lag}"] = history[:, -lag]

    # Statistiques glissantes
    for window in WINDOWS:

        values = history[:, -window:]

        features[f"rolling_mean_{window}"] = (
            np.mean(values, axis=1)
        )

        features[f"rolling_std_{window}"] = (
            np.std(values, axis=1, ddof=1)
        )

        features[f"rolling_min_{window}"] = (
            np.min(values, axis=1)
        )

        features[f"rolling_max_{window}"] = (
            np.max(values, axis=1)
        )

    # Même ordre de colonnes qu'à l'entraînement
    return features[list(columns)]


def forecast_recursive(
    model,
    history,
    origins,
    columns,
    horizon=48
):
    """Effectue des prévisions récursives."""

    history = np.asarray(
        history,
        dtype=float
    ).copy()

    origins = pd.DatetimeIndex(origins)

    if history.shape != (
        len(origins),
        HISTORY_SIZE
    ):
        raise ValueError(
            "Dimensions de l'historique incorrectes."
        )

    results = []

    for step in range(1, horizon + 1):

        dates = origins + step * FREQUENCY

        X_next = build_next_features(
            history,
            dates,
            columns
        )

        predictions = model.predict(X_next)

        predictions = np.maximum(
            predictions,
            0
        )

        results.append(
            pd.DataFrame({
                "date_heure": dates,

                "forecast_origin": origins,

                "xgboost": predictions
            })
        )

        # Supprimer la valeur la plus ancienne
        # et ajouter la nouvelle valeur prédite
        history = np.column_stack((
            history[:, 1:],
            predictions
        ))

    return pd.concat(
        results,
        ignore_index=True
    )


def predict_24h(model, df, columns):
    """Prévoit les 24 heures suivant chaque origine."""

    print("\n--- Prévisions sur 24 heures ---")

    reference = pd.read_csv(
        RESULTS_DIR / "sarima_predictions_24h.csv"
    )

    # Réutilisation des mêmes origines que SARIMA
    origins = pd.DatetimeIndex(
        pd.to_datetime(
            reference["forecast_origin"],
            utc=True
        ).drop_duplicates()
    )

    series = df[TARGET]

    positions = series.index.get_indexer(origins)

    if np.any(positions < HISTORY_SIZE - 1):
        raise ValueError(
            "Historique insuffisant ou date introuvable."
        )

    offsets = np.arange(
        HISTORY_SIZE - 1,
        -1,
        -1
    )

    # Chaque ligne contient uniquement les
    # 336 mesures connues à l'origine considérée
    indices = (
        positions[:, None] - offsets[None, :]
    )

    history = series.to_numpy()[indices]

    print("Nombre de blocs :", len(origins))

    predictions = forecast_recursive(
        model=model,
        history=history,
        origins=origins,
        columns=columns,
        horizon=48
    )

    return predictions


def compare_models(predictions, horizon):
    """Compare XGBoost, SARIMA et les baselines."""

    reference = pd.read_csv(
        RESULTS_DIR
        / f"sarima_predictions_{horizon}.csv"
    )

    for column in [
        "date_heure",
        "forecast_origin"
    ]:

        reference[column] = pd.to_datetime(
            reference[column],
            utc=True
        )

    comparison = reference.merge(
        predictions,
        on=["date_heure", "forecast_origin"],
        how="left",
        validate="one_to_one"
    )

    models = MODELS + [
        "sarima",
        "xgboost"
    ]

    # Tous les modèles sont évalués
    # sur les mêmes observations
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

    comparison.to_csv(
        RESULTS_DIR
        / f"xgboost_predictions_{horizon}.csv",
        index=False
    )

    return metrics_df


def save_feature_importance(model, columns):
    """Enregistre l'importance des variables."""

    importance = pd.DataFrame({
        "feature": columns,

        "importance":
            model.feature_importances_
    })

    importance = importance.sort_values(
        "importance",
        ascending=False
    )

    importance.to_csv(
        RESULTS_DIR
        / "xgboost_feature_importance.csv",
        index=False
    )

    print("\n--- Variables les plus importantes ---")

    print(
        importance.head(10)
        .to_string(index=False)
    )


def save_model(model, columns):
    """Enregistre le modèle et ses features."""

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        {
            "model": model,
            "features": list(columns)
        },

        MODELS_DIR / "xgboost.joblib"
    )

    print("\nModèle XGBoost enregistré.")


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_features()

    X_train, X_test, y_train, y_test = (
        prepare_data(df)
    )

    model = train_xgboost(
        X_train,
        y_train
    )

    save_model(
        model,
        X_train.columns
    )

    save_feature_importance(
        model,
        X_train.columns
    )

    predictions_30min = predict_30min(
        model,
        X_test
    )

    # Chargement de la série temporelle régulière
    raw_data = load_data()

    predictions_24h = predict_24h(
        model,
        raw_data,
        X_train.columns
    )

    metrics_30min = compare_models(
        predictions_30min,
        "30min"
    )

    metrics_24h = compare_models(
        predictions_24h,
        "24h"
    )

    metrics = pd.concat(
        [metrics_30min, metrics_24h],
        ignore_index=True
    )

    metrics.to_csv(
        RESULTS_DIR / "xgboost_metrics.csv",
        index=False
    )

    print("\nEntraînement et évaluation terminés.")


if __name__ == "__main__":
    main()
