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


# ---------------------------------------------------------------------------
# Étape 3 : prétraitement (première partie : une ligne par vente)
# ---------------------------------------------------------------------------

def regrouper_par_vente(df):
    """Passe des lignes DVF brutes à une ligne par vente d'un seul logement.

    Dans DVF, une vente (id_mutation) occupe plusieurs lignes : le logement, ses
    dépendances, chaque parcelle et chaque nature de terrain. Le prix affiché est
    celui de la vente entière, répété sur chaque ligne.
    Règle retenue : on garde les ventes qui contiennent exactement un logement
    (maison ou appartement) et aucun local commercial, car sinon on ne sait pas
    répartir le prix entre les biens.
    """
    # 1. Ventes classiques uniquement (pas de VEFA, d'échange, d'adjudication…)
    ventes = df[df["nature_mutation"] == "Vente"].drop_duplicates()

    # 2. Logements distincts : une maison sur une parcelle à deux natures de terrain
    #    apparaît sur deux lignes, on ne la compte qu'une fois.
    cle_logement = ["id_mutation", "id_parcelle", "type_local", "surface_reelle_bati",
                    "nombre_pieces_principales", "lot1_numero"]
    logements = ventes[ventes["type_local"].isin(config.TYPES_BIEN)].drop_duplicates(cle_logement)

    # 3. Ventes d'un seul logement, sans local commercial
    nb_logements = logements.groupby("id_mutation").size()
    ids_un_logement = nb_logements[nb_logements == 1].index
    ids_commerce = ventes.loc[ventes["type_local"].str.startswith("Local", na=False), "id_mutation"]
    garde = logements["id_mutation"].isin(ids_un_logement) & ~logements["id_mutation"].isin(ids_commerce)
    colonnes = ["id_mutation", "date_mutation", "valeur_fonciere", "type_local",
                "surface_reelle_bati", "nombre_pieces_principales", "nombre_lots",
                "code_postal", "code_commune", "nom_commune", "longitude", "latitude"]
    resultat = logements.loc[garde, colonnes].copy()

    # 4. Terrain total de la vente : somme des parcelles (chaque parcelle/nature comptée une fois)
    terrain = (ventes.drop_duplicates(["id_mutation", "id_parcelle", "nature_culture", "surface_terrain"])
               .groupby("id_mutation")["surface_terrain"].sum())
    resultat["surface_terrain"] = resultat["id_mutation"].map(terrain).fillna(0)

    # 5. Nombre de dépendances vendues avec le logement (garage, cave…)
    dependances = ventes[ventes["type_local"] == "Dépendance"].groupby("id_mutation").size()
    resultat["nb_dependances"] = resultat["id_mutation"].map(dependances).fillna(0).astype(int)

    print(f"[regroupement] {ventes['id_mutation'].nunique():,} ventes -> "
          f"{len(nb_logements):,} avec logement -> {len(resultat):,} ventes d'un seul logement")
    return resultat.reset_index(drop=True)
