import requests
import pandas as pd
from pathlib import Path
from io import StringIO

# Adresse de l'API RTE
API_URL = (
    "https://odre.opendatasoft.com/api/explore/v2.1/"
    "catalog/datasets/eco2mix-national-cons-def/exports/csv"
)

# Période de récupération
START_DATE = "2024-01-01"
END_DATE = "2026-01-01"

# Chemin du fichier de destination
ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_FILE = ROOT_DIR / "data" / "raw" / "rte_co2.csv"


def collect_data():

    params = {
        "select": "date_heure, taux_co2",
        "where": (
            f"date_heure >= date'{START_DATE}' AND "
            f"date_heure < date'{END_DATE}'"
        ),
        "order_by": "date_heure ASC",
        "timezone": "UTC",
        "use_labels": "false",
        "delimiter": ";",
        "limit": -1
    }

    print("Récupération des données RTE...")

    response = requests.get(
        API_URL,
        params=params,
        timeout=120
    )

    response.raise_for_status()

    # Conversion du contenu CSV en DataFrame
    df = pd.read_csv(
        StringIO(response.content.decode("utf-8-sig")),
        sep=";"
    )

    if df.empty:
        raise ValueError("Aucune donnée récupérée.")

    print(f"Nombre de lignes : {len(df)}")

    # Création du dossier si nécessaire
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Sauvegarde des données
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"Fichier enregistré : {OUTPUT_FILE}")

    print("\nAperçu des données :")
    print(df.head(10))

    return df


if __name__ == "__main__":
    collect_data()