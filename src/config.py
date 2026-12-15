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
VILLE = "Limoges"
DEPARTEMENT = "87"              # dans les fichiers DVF : colonne « Code departement »
COMMUNE = "85"                  # dans les fichiers DVF : colonne « Code commune » (Limoges = 87085)

# Fichiers officiels « Demandes de valeurs foncières » de la DGFiP, publiés sur data.gouv.fr
# (https://www.data.gouv.fr/datasets/demandes-de-valeurs-foncieres), édition d'octobre 2026.
# Chaque fichier couvre toute la France ; le pipeline n'en garde que les lignes de Limoges.
_BASE = "https://static.data.gouv.fr/resources/demandes-de-valeurs-foncieres"
FICHIERS_DVF = {
    "2021-s2": f"{_BASE}/20261012-171609/valeursfoncieres-2021-s2.txt.zip",
    "2022": f"{_BASE}/20261012-171615/valeursfoncieres-2022.txt.zip",
    "2023": f"{_BASE}/20261012-171627/valeursfoncieres-2023.txt.zip",
    "2024": f"{_BASE}/20261012-171636/valeursfoncieres-2024.txt.zip",
    "2025": f"{_BASE}/20261012-171642/valeursfoncieres-2025.txt.zip",
    "2026-s1": f"{_BASE}/20261012-171648/valeursfoncieres-2026-s1.txt.zip",
}
# Période couverte par ces six fichiers : cinq ans, comme l'application officielle DVF
DATE_DEBUT = "2021-07-01"
DATE_FIN = "2026-06-30"

TYPES_BIEN = ["Maison", "Appartement"]

# --- Schéma d'une vente (une ligne par vente) : c'est aussi le schéma des lots de data/incoming ---
COLONNES_VENTE = ["id_mutation", "date_mutation", "valeur_fonciere", "type_local",
                  "surface_reelle_bati", "nombre_pieces_principales", "nombre_lots",
                  "adresse_nom_voie", "code_postal", "section",
                  "surface_terrain", "nb_dependances"]
COLONNES_NUMERIQUES = ["valeur_fonciere", "surface_reelle_bati", "nombre_pieces_principales",
                       "nombre_lots", "surface_terrain", "nb_dependances"]

# --- Règles de nettoyage (justifiées dans le notebook d'analyse exploratoire) ---
PRIX_MIN = 1000                 # en dessous : vente symbolique
PRIX_M2_MIN, PRIX_M2_MAX = 300, 5000
SURFACE_MIN = 9                 # m², surface minimale d'un logement
SURFACE_MAX = {"Maison": 400, "Appartement": 200}
TERRAIN_MAX_MAISON = 5000       # m² : au-delà, ce n'est plus le prix d'une maison de ville

# --- Contrôles qualité : le pipeline s'arrête si un jeu dépasse ces seuils ---
MIN_LIGNES = 100                # un lot plus petit est suspect
MAX_MANQUANTS = 0.05            # 5 % de manquants au plus par colonne critique
MAX_ABERRANTS = 0.10            # 10 % de lignes rejetées par le nettoyage au plus

# --- Actualisation des prix (indices Notaires-INSEE) ---
FICHIER_INDICES = DATA_REFERENCE / "indices_notaires_insee.csv"
TRIMESTRE_REFERENCE = "2026T2"  # tous les prix sont ramenés à ce trimestre

# --- Découpage chronologique ---
# Base v1 : ventes jusqu'au DATE_FIN_BASE. Jeu de test figé : ventes à partir de DATE_DEBUT_TEST.
# Les ventes entre les deux n'entrent dans l'entraînement que par les lots de data/incoming.
DATE_FIN_BASE = "2024-12-31"
DATE_DEBUT_TEST = "2026-01-01"

# --- Prix au m² de référence par zone ---
# Limoges est une seule commune : la zone est la section cadastrale (colonne « Section » de DVF).
MIN_VENTES_ZONE = 15            # sous ce nombre de ventes, on remonte à la zone plus large

# --- Modélisation : un modèle par type de bien ---
CIBLE = "prix_actualise"
VARIABLES = {
    "Maison": ["surface_reelle_bati", "nombre_pieces_principales", "surface_terrain",
               "nb_dependances", "prix_m2_ref"],
    "Appartement": ["surface_reelle_bati", "nombre_pieces_principales", "nombre_lots",
                    "nb_dependances", "prix_m2_ref"],
}
MOIS_VALIDATION = 6             # derniers mois de l'entraînement, pour comparer les algorithmes
# Algorithme mis en production : "lineaire", "foret" ou "boosting".
# Choisi sur la validation chronologique (notebook 02) : la forêt est la meilleure pour les maisons
# et à égalité avec le boosting pour les appartements.
ALGORITHME = "foret"
FICHIER_METRIQUES = MODELS / "metrics.json"
