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


# ---------------------------------------------------------------------------
# Étape 2 : contrôles qualité
# ---------------------------------------------------------------------------

def _lignes_a_rejeter(ventes):
    """Retourne, pour chaque règle de nettoyage, les lignes qu'elle rejette (masque booléen).

    Fonction partagée par les contrôles qualité (qui comptent) et le nettoyage (qui supprime) :
    les deux appliquent ainsi exactement les mêmes règles.
    """
    prix = ventes["valeur_fonciere"]
    surface = ventes["surface_reelle_bati"]
    prix_m2 = prix / surface
    maison = ventes["type_local"] == "Maison"
    surface_max = ventes["type_local"].map(config.SURFACE_MAX)
    return {
        "prix manquant ou symbolique": prix.isna() | (prix <= config.PRIX_MIN),
        "surface ou pièces invalides": (surface.isna() | (surface < config.SURFACE_MIN)
                                        | ventes["nombre_pieces_principales"].isna()
                                        | (ventes["nombre_pieces_principales"] < 1)),
        "surface trop grande": surface > surface_max,
        "prix au m² invraisemblable": (prix_m2 < config.PRIX_M2_MIN) | (prix_m2 > config.PRIX_M2_MAX),
        "coordonnées manquantes": ventes["longitude"].isna() | ventes["latitude"].isna(),
        "terrain de maison > 1 ha": maison & (ventes["surface_terrain"] > config.TERRAIN_MAX_MAISON),
    }


def controler_qualite(ventes, nom="jeu"):
    """Vérifie le schéma, les manquants et la part de valeurs aberrantes d'un jeu de ventes.

    Lève une erreur (et arrête donc le pipeline) si un contrôle échoue.
    Retourne un petit rapport (dictionnaire) conservé dans les métriques.
    """
    # 1. Schéma : toutes les colonnes attendues sont là, les colonnes numériques sont numériques
    absentes = [c for c in config.COLONNES_VENTE if c not in ventes.columns]
    if absentes:
        raise ValueError(f"[qualité] {nom} REFUSÉ : colonnes absentes {absentes}")
    erreurs = []
    non_numeriques = [c for c in config.COLONNES_NUMERIQUES
                      if not pd.api.types.is_numeric_dtype(ventes[c])]
    if non_numeriques:
        erreurs.append(f"colonnes non numériques : {non_numeriques}")
    if len(ventes) < config.MIN_LIGNES:
        erreurs.append(f"seulement {len(ventes)} lignes (minimum {config.MIN_LIGNES})")
    types_inconnus = set(ventes["type_local"].dropna()) - set(config.TYPES_BIEN)
    if types_inconnus:
        erreurs.append(f"types de bien inconnus : {types_inconnus}")
    if ventes["id_mutation"].duplicated().any():
        erreurs.append(f"{ventes['id_mutation'].duplicated().sum()} ventes en double")
    hors_zone = ~ventes["code_commune"].astype(str).str.startswith(config.DEPARTEMENT)
    if hors_zone.any():
        erreurs.append(f"{hors_zone.sum()} ventes hors du département {config.DEPARTEMENT}")

    # 2. Manquants sur les colonnes critiques
    critiques = ["valeur_fonciere", "type_local", "surface_reelle_bati",
                 "nombre_pieces_principales", "date_mutation", "longitude", "latitude"]
    manquants = ventes[critiques].isna().mean()
    for colonne, taux in manquants[manquants > config.MAX_MANQUANTS].items():
        erreurs.append(f"{taux:.1%} de manquants dans {colonne} (maximum {config.MAX_MANQUANTS:.0%})")

    # 3. Valeurs aberrantes : part des lignes que le nettoyage rejetterait
    if not non_numeriques:
        rejets = pd.DataFrame(_lignes_a_rejeter(ventes))
        taux_aberrants = rejets.any(axis=1).mean()
        if taux_aberrants > config.MAX_ABERRANTS:
            erreurs.append(f"{taux_aberrants:.1%} de lignes aberrantes (maximum {config.MAX_ABERRANTS:.0%})")
    else:
        taux_aberrants = None

    rapport = {"jeu": nom, "lignes": len(ventes),
               "manquants_max": round(float(manquants.max()), 4),
               "taux_aberrants": None if taux_aberrants is None else round(float(taux_aberrants), 4),
               "valide": not erreurs}
    if erreurs:
        raise ValueError(f"[qualité] {nom} REFUSÉ : " + " ; ".join(erreurs))
    print(f"[qualité] {nom} accepté : {len(ventes):,} lignes, manquants max "
          f"{manquants.max():.1%}, lignes aberrantes {taux_aberrants:.1%}")
    return rapport


# ---------------------------------------------------------------------------
# Étape 3 : prétraitement (suite : nettoyage, actualisation, découpage)
# ---------------------------------------------------------------------------

def nettoyer(ventes):
    """Supprime les ventes rejetées par les règles de nettoyage et affiche la perte par règle."""
    avant = len(ventes)
    for regle, masque in _lignes_a_rejeter(ventes).items():
        # Le masque est recalculé sur le jeu d'origine : on ne garde que les lignes encore présentes
        a_retirer = masque[masque].index.intersection(ventes.index)
        ventes = ventes.drop(a_retirer)
        print(f"[nettoyage] {regle:<32} -{len(a_retirer):>5,}")
    print(f"[nettoyage] {avant:,} -> {len(ventes):,} ventes ({1 - len(ventes) / avant:.1%} retirées)")
    return ventes.reset_index(drop=True)


def actualiser_prix(ventes):
    """Ajoute prix_actualise : le prix ramené au trimestre de référence avec l'indice Notaires-INSEE.

    prix_actualise = prix x indice(trimestre de référence) / indice(trimestre de la vente),
    avec un indice par type de bien (maisons et appartements n'évoluent pas pareil).
    """
    indices = pd.read_csv(config.FICHIER_INDICES).set_index("trimestre")
    trimestre = ventes["date_mutation"].dt.year.astype(str) + "T" + ventes["date_mutation"].dt.quarter.astype(str)
    inconnus = set(trimestre) - set(indices.index)
    if inconnus:
        raise ValueError(f"[actualisation] pas d'indice INSEE pour {sorted(inconnus)}")
    ventes = ventes.copy()
    coefficient = pd.Series(1.0, index=ventes.index)
    for type_bien in config.TYPES_BIEN:
        lignes = ventes["type_local"] == type_bien
        indice_vente = trimestre[lignes].map(indices[type_bien])
        coefficient[lignes] = indices.loc[config.TRIMESTRE_REFERENCE, type_bien] / indice_vente
    ventes["prix_actualise"] = (ventes["valeur_fonciere"] * coefficient).round(0)
    print(f"[actualisation] prix ramenés au {config.TRIMESTRE_REFERENCE}, "
          f"coefficient de {coefficient.min():.3f} à {coefficient.max():.3f}")
    return ventes


def decouper(ventes):
    """Découpage chronologique : entraînement (base + lots) d'un côté, jeu de test figé de l'autre.

    Le jeu de test est toujours le même (ventes à partir de DATE_DEBUT_TEST) : c'est ce qui
    permet de comparer une nouvelle version du modèle à la précédente.
    """
    test = ventes[ventes["date_mutation"] >= config.DATE_DEBUT_TEST]
    entrainement = ventes[ventes["date_mutation"] < config.DATE_DEBUT_TEST]
    print(f"[découpage] entraînement {len(entrainement):,} ventes, test {len(test):,} ventes")
    return entrainement.reset_index(drop=True), test.reset_index(drop=True)


def calculer_prix_m2_reference(entrainement):
    """Calcule le prix médian au m² par zone, sur le jeu d'entraînement uniquement.

    Trois niveaux, par type de bien : commune, code postal, département. Une zone n'est
    retenue que si elle compte au moins MIN_VENTES_ZONE ventes. Le résultat est un simple
    dictionnaire, sauvegardé avec le modèle pour que l'app applique les mêmes valeurs.
    """
    donnees = entrainement.assign(prix_m2=entrainement["prix_actualise"] / entrainement["surface_reelle_bati"])
    reference = {}
    for niveau in ["code_commune", "code_postal"]:
        zones = donnees.groupby(["type_local", niveau])["prix_m2"].agg(["median", "size"])
        zones = zones[zones["size"] >= config.MIN_VENTES_ZONE]
        reference[niveau] = zones["median"].round(0).to_dict()   # clé : (type de bien, code)
    reference["departement"] = donnees.groupby("type_local")["prix_m2"].median().round(0).to_dict()
    return reference


def ajouter_prix_m2_reference(ventes, reference):
    """Ajoute la colonne prix_m2_ref : commune si elle est connue, sinon code postal, sinon département."""
    ventes = ventes.copy()
    cle_commune = list(zip(ventes["type_local"], ventes["code_commune"]))
    cle_postal = list(zip(ventes["type_local"], ventes["code_postal"]))
    ventes["prix_m2_ref"] = (
        pd.Series(cle_commune, index=ventes.index).map(reference["code_commune"])
        .fillna(pd.Series(cle_postal, index=ventes.index).map(reference["code_postal"]))
        .fillna(ventes["type_local"].map(reference["departement"]))
    )
    return ventes
