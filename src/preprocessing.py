import pandas as pd
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT_DIR / "data" / "raw" / "rte_co2.csv"

OUTPUT_FILE = (
    ROOT_DIR / "data" / "processed" / "rte_co2_clean.csv"
)


def load_data():
    """Charge les données brutes."""

    df = pd.read_csv(INPUT_FILE)

    print("\n--- Chargement des données ---")
    print(f"Nombre de lignes : {len(df)}")

    print("\nPremières lignes :")
    print(df.head())

    print("\nInformations :")
    df.info()

    return df


def clean_data(df):
    """Nettoie et prépare la série temporelle."""

    df = df.copy()

    print("\n--- Nettoyage des données ---")

    # 1. Conversion des dates
    df["date_heure"] = pd.to_datetime(
        df["date_heure"],
        format="mixed",
        errors="coerce",
        utc=True
    )

    # Suppression des dates invalides
    df = df.dropna(subset=["date_heure"])

    # 2. Conversion du taux de CO2 en nombre
    df["taux_co2"] = pd.to_numeric(
        df["taux_co2"],
        errors="coerce"
    )

    # 3. Suppression des valeurs négatives
    invalid_values = (df["taux_co2"] < 0).sum()

    print(f"Valeurs négatives : {invalid_values}")

    df.loc[df["taux_co2"] < 0, "taux_co2"] = float("nan")

    # 4. Suppression des doublons identiques
    duplicates = df.duplicated().sum()

    print(f"Doublons identiques : {duplicates}")

    df = df.drop_duplicates()

    # 5. Tri chronologique
    df = df.sort_values("date_heure")

    # Regroupement des mesures ayant la même date
    df = df.groupby(
        "date_heure",
        as_index=False
    )["taux_co2"].mean()

    # 6. Affichage des valeurs manquantes
    print("\nValeurs manquantes avant rééchantillonnage :")
    print(df.isna().sum())

    # 7. Utilisation de la date comme index
    df = df.set_index("date_heure")

    # 8. Uniformisation à 30 minutes
    df = df.resample("30min").mean()

    if df.empty or df["taux_co2"].notna().sum() == 0:
        raise ValueError("Aucune mesure de CO2 exploitable.")

    # 9. Identification des mesures manquantes
    df["is_missing"] = df["taux_co2"].isna().astype(int)

    missing = df["taux_co2"].isna().sum()

    print(f"\nMesures manquantes restantes : {missing}")

    # 10. Retour à un index classique
    df = df.reset_index()

    return df


def save_data(df):
    """Enregistre les données nettoyées."""

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT_FILE, index=False)

    print("\n--- Sauvegarde ---")
    print(f"Fichier enregistré : {OUTPUT_FILE}")


def display_statistics(df):
    """Affiche les statistiques du jeu de données."""

    print("\n--- Statistiques finales ---")

    print(f"Nombre de lignes : {len(df)}")

    print(f"Date de début : {df['date_heure'].min()}")
    print(f"Date de fin : {df['date_heure'].max()}")

    print("\nValeurs manquantes :")
    print(df.isna().sum())

    print("\nStatistiques du CO2 :")
    print(df["taux_co2"].describe())

    print("\nPremières lignes nettoyées :")
    print(df.head(10))


def main():

    df = load_data()

    df = clean_data(df)

    display_statistics(df)

    save_data(df)


if __name__ == "__main__":
    main()