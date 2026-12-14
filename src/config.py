"""Configuration du projet : tout ce qui se règle est ici, pas dans le code du pipeline."""
from pathlib import Path

# --- Chemins (relatifs à la racine du projet) ---
RACINE = Path(__file__).resolve().parent.parent
DATA_RAW = RACINE / "data" / "raw"            # DVF brutes (hors Git)
DATA_PROCESSED = RACINE / "data" / "processed"  # jeu nettoyé (hors Git)
DATA_INCOMING = RACINE / "data" / "incoming"  # nouveaux lots (déclencheur de la phase B)
DATA_REFERENCE = RACINE / "data" / "reference"  # indices Notaires-INSEE
MODELS = RACINE / "models"                    # versions v1, v2… et metrics.json

# --- Zone et source ---
DEPARTEMENT = "77"
URL_DVF = "https://files.data.gouv.fr/geo-dvf/latest/csv"
# Fichier d'une année pour un département : {URL_DVF}/{annee}/departements/{dep}.csv.gz

TYPES_BIEN = ["Maison", "Appartement"]

# Années à charger : les 5 dernières publiées dans l'index geo-dvf.
# L'index est mis à jour deux fois par an (avril et octobre) : à vérifier si une année disparaît.
ANNEES = [2021, 2022, 2023, 2024, 2025]
