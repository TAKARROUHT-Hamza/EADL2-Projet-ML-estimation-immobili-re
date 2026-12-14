"""Pipeline d'estimation immobilière : une fonction par étape.

Le notebook (phase A) et GitHub Actions (phase B) appellent les mêmes fonctions.
Étapes : ingestion -> contrôles qualité -> prétraitement -> entraînement
         -> évaluation -> sauvegarde du modèle versionné.
"""
import pandas as pd
import requests

from src import config


# ---------------------------------------------------------------------------
# Étape 1 : ingestion
# ---------------------------------------------------------------------------

def telecharger_dvf():
    """Télécharge les fichiers DVF géolocalisés du département, un par année.

    Un fichier déjà présent dans data/raw n'est pas retéléchargé.
    Retourne la liste des chemins des fichiers.
    """
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    chemins = []
    for annee in config.ANNEES:
        chemin = config.DATA_RAW / f"dvf_{config.DEPARTEMENT}_{annee}.csv.gz"
        if not chemin.exists():
            url = f"{config.URL_DVF}/{annee}/departements/{config.DEPARTEMENT}.csv.gz"
            print(f"[ingestion] téléchargement de {url}")
            reponse = requests.get(url, timeout=120)
            reponse.raise_for_status()  # arrête le pipeline si le fichier est introuvable
            chemin.write_bytes(reponse.content)
        chemins.append(chemin)
    return chemins


def charger_dvf():
    """Charge toutes les années DVF dans un seul DataFrame (données brutes, non filtrées)."""
    chemins = telecharger_dvf()
    # Les codes (postal, commune, lots…) sont lus comme du texte pour garder les zéros de tête.
    colonnes_texte = {
        "code_postal": str, "code_commune": str, "code_departement": str,
        "adresse_numero": str, "adresse_suffixe": str, "adresse_code_voie": str,
        "ancien_code_commune": str, "numero_volume": str,
        "lot1_numero": str, "lot2_numero": str, "lot3_numero": str,
        "lot4_numero": str, "lot5_numero": str,
    }
    df = pd.concat(
        [pd.read_csv(c, dtype=colonnes_texte, parse_dates=["date_mutation"]) for c in chemins],
        ignore_index=True,
    )
    print(f"[ingestion] {len(df):,} lignes brutes, {df.shape[1]} colonnes, "
          f"du {df.date_mutation.min():%d/%m/%Y} au {df.date_mutation.max():%d/%m/%Y}")
    return df
