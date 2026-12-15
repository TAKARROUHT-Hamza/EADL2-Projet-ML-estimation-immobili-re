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

# --- Schéma d'une vente (une ligne par vente) : c'est aussi le schéma des lots de data/incoming ---
COLONNES_VENTE = ["id_mutation", "date_mutation", "valeur_fonciere", "type_local",
                  "surface_reelle_bati", "nombre_pieces_principales", "nombre_lots",
                  "code_postal", "code_commune", "nom_commune", "longitude", "latitude",
                  "surface_terrain", "nb_dependances"]
COLONNES_NUMERIQUES = ["valeur_fonciere", "surface_reelle_bati", "nombre_pieces_principales",
                       "nombre_lots", "longitude", "latitude", "surface_terrain", "nb_dependances"]

# --- Règles de nettoyage (justifiées dans le notebook d'analyse exploratoire) ---
PRIX_MIN = 1000                 # en dessous : vente symbolique
PRIX_M2_MIN, PRIX_M2_MAX = 500, 10000
SURFACE_MIN = 9                 # m², surface minimale d'un logement
SURFACE_MAX = {"Maison": 400, "Appartement": 200}
TERRAIN_MAX_MAISON = 10000      # m² (1 ha) : au-delà, ce n'est plus le prix d'une maison

# --- Contrôles qualité : le pipeline s'arrête si un jeu dépasse ces seuils ---
MIN_LIGNES = 100                # un lot plus petit est suspect
MAX_MANQUANTS = 0.05            # 5 % de manquants au plus par colonne critique
MAX_ABERRANTS = 0.10            # 10 % de lignes rejetées par le nettoyage au plus

# --- Actualisation des prix (indices Notaires-INSEE) ---
FICHIER_INDICES = DATA_REFERENCE / "indices_notaires_insee_77.csv"
TRIMESTRE_REFERENCE = "2025T4"  # tous les prix sont ramenés à ce trimestre

# --- Découpage chronologique ---
# Base v1 : ventes jusqu'au DATE_FIN_BASE. Jeu de test figé : ventes à partir de DATE_DEBUT_TEST.
# Les ventes entre les deux n'entrent dans l'entraînement que par les lots de data/incoming.
DATE_FIN_BASE = "2024-06-30"
DATE_DEBUT_TEST = "2025-07-01"

# --- Prix au m² de référence par zone ---
MIN_VENTES_ZONE = 30            # sous ce nombre de ventes, on remonte à la zone plus large

# --- Modélisation : un modèle par type de bien ---
CIBLE = "prix_actualise"
VARIABLES = {
    "Maison": ["surface_reelle_bati", "nombre_pieces_principales", "surface_terrain",
               "nb_dependances", "longitude", "latitude", "prix_m2_ref"],
    "Appartement": ["surface_reelle_bati", "nombre_pieces_principales", "nombre_lots",
                    "nb_dependances", "longitude", "latitude", "prix_m2_ref"],
}
MOIS_VALIDATION = 6             # derniers mois de l'entraînement, pour comparer les algorithmes
# Algorithme mis en production : "lineaire", "foret" ou "boosting".
# Choisi sur la validation chronologique (notebook 02) : le boosting fait jeu égal avec la forêt
# sur les maisons et mieux sur les appartements, pour un fichier de moins de 1 Mo.
ALGORITHME = "boosting"
FICHIER_METRIQUES = MODELS / "metrics.json"
