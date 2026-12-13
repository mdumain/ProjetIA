
import pandas as pd
import numpy as np

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT_DIR / "data" / "processed" / "rte_co2_clean.csv"
)

OUTPUT_FILE = (
    ROOT_DIR / "data" / "processed" / "rte_co2_features.csv"
)

TARGET = "taux_co2"

LAGS = [1, 2, 4, 12, 24, 48, 96, 336]

WINDOWS = [4, 12, 48, 336]


def load_data():
    """Charge les données nettoyées."""

    df = pd.read_csv(INPUT_FILE)

    df["date_heure"] = pd.to_datetime(
        df["date_heure"],
        utc=True
    )

    df = df.set_index("date_heure")

    df = df.sort_index()

    df = df.asfreq("30min")

    print(f"Données chargées : {len(df)} lignes")

    return df


def add_calendar_features(df):
    """Ajoute les variables calendaires."""

    df = df.copy()

    # Heure française pour les variables calendaires
    local_time = df.index.tz_convert("Europe/Paris")

    df["hour"] = local_time.hour
    df["minute"] = local_time.minute
    df["day_of_week"] = local_time.dayofweek
    df["day_of_month"] = local_time.day
    df["month"] = local_time.month

    df["is_weekend"] = (
        local_time.dayofweek >= 5
    ).astype(int)

    return df


def add_cyclic_features(df):
    """Encode les variables temporelles cycliques."""

    df = df.copy()

    decimal_hour = df["hour"] + df["minute"] / 60

    # Cycle journalier
    df["hour_sin"] = np.sin(
        2 * np.pi * decimal_hour / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * decimal_hour / 24
    )

    # Cycle hebdomadaire
    df["day_sin"] = np.sin(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["day_cos"] = np.cos(
        2 * np.pi * df["day_of_week"] / 7
    )

    # Cycle annuel
    df["month_sin"] = np.sin(
        2 * np.pi * (df["month"] - 1) / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * (df["month"] - 1) / 12
    )

    return df


def add_lag_features(df):
    """Ajoute les valeurs passées du taux de CO2."""

    df = df.copy()

    for lag in LAGS:

        df[f"lag_{lag}"] = df[TARGET].shift(lag)

    return df


def add_rolling_features(df):
    """Calcule les statistiques glissantes."""

    df = df.copy()

    # Utiliser uniquement les valeurs passées
    past = df[TARGET].shift(1)

    for window in WINDOWS:

        rolling = past.rolling(window=window)

        df[f"rolling_mean_{window}"] = rolling.mean()

        df[f"rolling_std_{window}"] = rolling.std()

        df[f"rolling_min_{window}"] = rolling.min()

        df[f"rolling_max_{window}"] = rolling.max()

    return df


def create_features(df):
    """Exécute toutes les transformations."""

    df = df.copy()

    # La présence de la mesure actuelle ne doit pas
    # être utilisée comme variable explicative
    df = df.drop(columns=["is_missing"], errors="ignore")

    df = add_calendar_features(df)

    df = add_cyclic_features(df)

    df = add_lag_features(df)

    df = add_rolling_features(df)

    return df


def prepare_dataset(df):
    """Prépare le jeu de données pour l'entraînement."""

    # Même séparation chronologique qu'à l'étape 4
    split_index = int(len(df) * 0.8)

    split_date = df.index[split_index]

    df = create_features(df)

    # Supprimer les premières lignes qui ne disposent
    # pas d'une semaine complète d'historique
    df = df.iloc[max(LAGS):].copy()

    # Identifier les ensembles sans mélange aléatoire
    df["split"] = np.where(
        df.index < split_date,
        "train",
        "test"
    )

    # Retirer uniquement les cibles manquantes
    # XGBoost sait gérer les features manquantes
    df = df.dropna(subset=[TARGET])

    return df


def save_data(df):
    """Sauvegarde le jeu de données final."""

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT_FILE, index=True)

    print(f"\nFichier enregistré : {OUTPUT_FILE}")


def display_statistics(df):
    """Affiche les informations du dataset."""

    print("\n--- Statistiques finales ---")

    print(f"Nombre de lignes : {len(df)}")

    print(f"Nombre de colonnes : {len(df.columns)}")

    print("\nRépartition entraînement/test :")
    print(df["split"].value_counts())

    print("\nListe des colonnes :")

    for column in df.columns:
        print(f" - {column}")

    print("\nValeurs manquantes :")
    print(df.isna().sum())

    print("\nAperçu du dataset :")
    print(df.head())


def main():

    df = load_data()

    df = prepare_dataset(df)

    display_statistics(df)

    save_data(df)


if __name__ == "__main__":
    main()
