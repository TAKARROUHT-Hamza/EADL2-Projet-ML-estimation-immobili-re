"""Pipeline d'estimation immobilière : une fonction par étape.

Le notebook (phase A) et GitHub Actions (phase B) appellent les mêmes fonctions.
Étapes : ingestion -> contrôles qualité -> prétraitement -> entraînement
         -> évaluation -> sauvegarde du modèle versionné.
"""
import json
import os
import sys
import time
import zipfile
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src import config


# ---------------------------------------------------------------------------
# Étape 1 : ingestion
# ---------------------------------------------------------------------------

def extraire_commune(archive, sortie):
    """Lit un fichier national DVF (zip contenant un .txt séparé par « | ») et n'en garde que la commune.

    Le fichier pèse plusieurs centaines de Mo : on le lit par morceaux de 200 000 lignes
    pour ne jamais le charger en entier en mémoire.
    """
    morceaux = []
    with zipfile.ZipFile(archive) as z, z.open(z.namelist()[0]) as fichier:
        for morceau in pd.read_csv(fichier, sep="|", dtype=str, chunksize=200_000):
            garde = (morceau["Code departement"] == config.DEPARTEMENT) & (morceau["Code commune"] == config.COMMUNE)
            morceaux.append(morceau[garde])
    extrait = pd.concat(morceaux, ignore_index=True)
    extrait.to_csv(sortie, index=False)
    print(f"[ingestion] {archive.name} : {len(extrait):,} lignes pour {config.VILLE}")


def telecharger_dvf():
    """Télécharge les fichiers officiels DVF et en extrait les lignes de la commune étudiée.

    Un extrait déjà présent dans data/raw n'est pas refait ; une archive déjà présente n'est pas
    retéléchargée. Retourne la liste des chemins des extraits (un CSV par fichier DVF).
    """
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    extraits = []
    for nom, url in config.FICHIERS_DVF.items():
        extrait = config.DATA_RAW / f"dvf_{config.VILLE.lower()}_{nom}.csv"
        if not extrait.exists():
            archive = config.DATA_RAW / url.split("/")[-1]
            if not archive.exists():
                print(f"[ingestion] téléchargement de {url}")
                with requests.get(url, stream=True, timeout=300) as reponse:
                    reponse.raise_for_status()  # arrête le pipeline si le fichier est introuvable
                    with open(archive, "wb") as sortie:
                        for bloc in reponse.iter_content(chunk_size=1 << 20):
                            sortie.write(bloc)
            extraire_commune(archive, extrait)
        extraits.append(extrait)
    return extraits


# Noms des colonnes DVF utilisées -> noms courts utilisés dans tout le projet
RENOMMAGE = {
    "No disposition": "numero_disposition", "Date mutation": "date_mutation",
    "Nature mutation": "nature_mutation", "Valeur fonciere": "valeur_fonciere",
    "Type de voie": "type_voie", "Voie": "voie", "Code postal": "code_postal",
    "Section": "section", "No plan": "numero_plan", "1er lot": "lot1_numero",
    "Surface Carrez du 1er lot": "lot1_surface_carrez", "Nombre de lots": "nombre_lots",
    "Type local": "type_local", "Surface reelle bati": "surface_reelle_bati",
    "Nombre pieces principales": "nombre_pieces_principales",
    "Nature culture": "nature_culture", "Surface terrain": "surface_terrain",
}


def charger_dvf():
    """Charge les lignes DVF brutes de la commune étudiée et les met en forme.

    Les fichiers officiels sont du texte : les dates sont en jj/mm/aaaa, les nombres ont une
    virgule décimale, et il n'y a ni identifiant de vente ni coordonnées. On convertit les types
    et on reconstruit trois colonnes utiles : l'identifiant de vente, la parcelle et le nom de la rue.
    """
    df = pd.concat([pd.read_csv(c, dtype=str) for c in telecharger_dvf()], ignore_index=True)
    df = df.rename(columns=RENOMMAGE)

    df["date_mutation"] = pd.to_datetime(df["date_mutation"], format="%d/%m/%Y")
    for colonne in ["valeur_fonciere", "lot1_surface_carrez", "surface_reelle_bati",
                    "nombre_pieces_principales", "nombre_lots", "surface_terrain"]:
        df[colonne] = pd.to_numeric(df[colonne].str.replace(",", "."), errors="coerce")

    # Une vente = même date, même prix, même numéro de disposition (DVF ne fournit pas d'identifiant)
    df["id_mutation"] = (df["date_mutation"].dt.strftime("%Y-%m-%d") + "_"
                         + df["valeur_fonciere"].astype(str) + "_" + df["numero_disposition"])
    df["id_parcelle"] = df["section"] + df["numero_plan"]
    df["adresse_nom_voie"] = (df["type_voie"].fillna("") + " " + df["voie"].fillna("")).str.strip()
    df["adresse_nom_voie"] = df["adresse_nom_voie"].replace("", pd.NA)

    df = df[df["date_mutation"].between(config.DATE_DEBUT, config.DATE_FIN)].reset_index(drop=True)
    print(f"[ingestion] {config.VILLE} : {len(df):,} lignes brutes, {df.shape[1]} colonnes, "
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
                "adresse_nom_voie", "code_postal", "section"]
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
        "section cadastrale manquante": ventes["section"].isna(),
        "terrain de maison trop grand": maison & (ventes["surface_terrain"] > config.TERRAIN_MAX_MAISON),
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
    hors_periode = ~ventes["date_mutation"].between(config.DATE_DEBUT, config.DATE_FIN)
    if hors_periode.any():
        erreurs.append(f"{hors_periode.sum()} ventes hors de la période {config.DATE_DEBUT} - {config.DATE_FIN}")

    # 2. Manquants sur les colonnes critiques
    critiques = ["valeur_fonciere", "type_local", "surface_reelle_bati",
                 "nombre_pieces_principales", "date_mutation", "section"]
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

    Trois niveaux : section cadastrale, code postal, ville entière. Une zone n'est retenue
    que si elle compte au moins MIN_VENTES_ZONE ventes. Le résultat est un simple dictionnaire,
    sauvegardé avec le modèle pour que l'app applique les mêmes valeurs.
    (La fonction est appelée séparément pour les maisons et pour les appartements.)
    """
    donnees = entrainement.assign(prix_m2=entrainement["prix_actualise"] / entrainement["surface_reelle_bati"])
    reference = {}
    for niveau in ["section", "code_postal"]:
        zones = donnees.groupby(niveau)["prix_m2"].agg(["median", "size"])
        zones = zones[zones["size"] >= config.MIN_VENTES_ZONE]
        reference[niveau] = zones["median"].round(0).to_dict()
    reference["ville"] = round(float(donnees["prix_m2"].median()))
    return reference


def ajouter_prix_m2_reference(ventes, reference):
    """Ajoute la colonne prix_m2_ref : section si elle est connue, sinon code postal, sinon ville."""
    ventes = ventes.copy()
    ventes["prix_m2_ref"] = (ventes["section"].map(reference["section"])
                             .fillna(ventes["code_postal"].map(reference["code_postal"]))
                             .fillna(reference["ville"]))
    return ventes


def charger_lots():
    """Charge les nouveaux lots déposés dans data/incoming (un fichier CSV par lot)."""
    lots = {}
    for chemin in sorted(config.DATA_INCOMING.glob("*.csv")):
        lots[chemin.name] = pd.read_csv(
            chemin, parse_dates=["date_mutation"],
            dtype={"code_postal": str, "section": str, "id_mutation": str})
        print(f"[ingestion] lot {chemin.name} : {len(lots[chemin.name]):,} lignes")
    return lots


def preparer_donnees():
    """Enchaîne ingestion, contrôles qualité et prétraitement. Retourne (ventes propres, rapports qualité).

    Les données d'entraînement sont la base DVF (jusqu'à DATE_FIN_BASE) plus les lots de
    data/incoming. Le jeu de test (à partir de DATE_DEBUT_TEST) vient toujours de DVF.
    """
    dvf = regrouper_par_vente(charger_dvf())
    base = dvf[dvf["date_mutation"] <= config.DATE_FIN_BASE]
    test = dvf[dvf["date_mutation"] >= config.DATE_DEBUT_TEST]
    rapports = [controler_qualite(pd.concat([base, test]), "DVF (base + test)")]

    morceaux = [base, test]
    for nom, lot in charger_lots().items():
        rapports.append(controler_qualite(lot, nom))          # un lot invalide arrête tout
        # Un lot ne doit jamais contenir de ventes de la période de test
        morceaux.append(lot[lot["date_mutation"] < config.DATE_DEBUT_TEST][config.COLONNES_VENTE])

    ventes = pd.concat(morceaux, ignore_index=True).drop_duplicates("id_mutation")
    ventes = actualiser_prix(nettoyer(ventes))
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    ventes.to_csv(config.DATA_PROCESSED / "ventes_nettoyees.csv", index=False)
    return ventes, rapports


# ---------------------------------------------------------------------------
# Étape 4 : entraînement
# ---------------------------------------------------------------------------

def creer_modele(algorithme):
    """Retourne un modèle scikit-learn non entraîné.

    Les réglages limitent la complexité (au moins 5 ventes par feuille pour la forêt, 30 pour le
    boosting) : avec quelques milliers de ventes, un modèle trop libre apprend ses données par cœur.
    """
    if algorithme == "lineaire":      # baseline
        return LinearRegression()
    if algorithme == "foret":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5,
                                     n_jobs=-1, random_state=0)
    if algorithme == "boosting":
        return HistGradientBoostingRegressor(max_iter=100, learning_rate=0.05, min_samples_leaf=30,
                                             random_state=0)
    raise ValueError(f"algorithme inconnu : {algorithme}")


def estimer(artefact, rue, surface, pieces, surface_terrain=0, nb_dependances=0, nombre_lots=0):
    """Estime le prix d'un bien décrit par l'utilisateur (fonction appelée par l'app Flask)."""
    zone = artefact["rues"][rue]
    bien = pd.DataFrame([{
        "type_local": artefact["type_bien"], "surface_reelle_bati": surface,
        "nombre_pieces_principales": pieces, "surface_terrain": surface_terrain,
        "nb_dependances": nb_dependances, "nombre_lots": nombre_lots,
        "code_postal": zone["code_postal"], "section": zone["section"]}])
    return float(predire(artefact, bien)[0])


def entrainer_un_modele(entrainement, type_bien, algorithme):
    """Entraîne le modèle d'un type de bien et retourne un « artefact » : tout ce qu'il faut pour prédire."""
    donnees = entrainement[entrainement["type_local"] == type_bien]
    reference = calculer_prix_m2_reference(donnees)
    variables = config.VARIABLES[type_bien]
    modele = creer_modele(algorithme)
    modele.fit(ajouter_prix_m2_reference(donnees, reference)[variables], donnees[config.CIBLE])
    return {"type_bien": type_bien, "algorithme": algorithme, "modele": modele,
            "variables": variables, "prix_m2_ref": reference, "nb_ventes": len(donnees)}


def predire(artefact, ventes):
    """Prédit le prix des ventes données avec un artefact (ajoute lui-même le prix au m² de référence)."""
    donnees = ajouter_prix_m2_reference(ventes, artefact["prix_m2_ref"])
    return artefact["modele"].predict(donnees[artefact["variables"]])


def table_rues(entrainement):
    """Pour chaque rue : code postal et section cadastrale les plus fréquents parmi ses ventes.

    Sert à l'app : l'utilisateur choisit une rue, on en déduit la zone du bien.
    """
    rues = entrainement.dropna(subset=["adresse_nom_voie"]).groupby("adresse_nom_voie").agg(
        code_postal=("code_postal", lambda s: s.mode().iloc[0]),
        section=("section", lambda s: s.mode().iloc[0]))
    return rues.to_dict("index")


def entrainer(entrainement, algorithme=None):
    """Entraîne un modèle par type de bien avec l'algorithme de production."""
    algorithme = algorithme or config.ALGORITHME
    artefacts = {t: entrainer_un_modele(entrainement, t, algorithme) for t in config.TYPES_BIEN}
    rues = table_rues(entrainement)
    for artefact in artefacts.values():
        artefact["rues"] = rues
    for t, a in artefacts.items():
        print(f"[entraînement] {t} : {algorithme} entraîné sur {a['nb_ventes']:,} ventes")
    return artefacts


# ---------------------------------------------------------------------------
# Étape 5 : évaluation
# ---------------------------------------------------------------------------

def mesurer(artefact, test):
    """Calcule RMSE, MAE, R² et l'erreur médiane en % d'un artefact sur le jeu de test de son type."""
    donnees = test[test["type_local"] == artefact["type_bien"]]
    reel, predit = donnees[config.CIBLE], predire(artefact, donnees)
    return {"mae": round(float(mean_absolute_error(reel, predit))),
            "rmse": round(float(root_mean_squared_error(reel, predit))),
            "r2": round(float(r2_score(reel, predit)), 3),
            "erreur_mediane_pct": round(float(np.median(np.abs(predit - reel) / reel) * 100), 1),
            "nb_ventes": len(donnees)}


def comparer_algorithmes(entrainement):
    """Compare les trois algorithmes sur une validation chronologique (phase A, notebook).

    Les MOIS_VALIDATION derniers mois de l'entraînement servent de validation :
    le jeu de test n'est pas touché pour choisir l'algorithme.
    Chaque modèle est mesuré deux fois : sur les ventes qui ont servi à l'apprendre
    (erreur d'apprentissage) et sur la validation. L'écart entre les deux mesure le surapprentissage.
    """
    limite = entrainement["date_mutation"].max() - pd.DateOffset(months=config.MOIS_VALIDATION)
    apprentissage = entrainement[entrainement["date_mutation"] <= limite]
    validation = entrainement[entrainement["date_mutation"] > limite]
    lignes = []
    for type_bien in config.TYPES_BIEN:
        for algorithme in ["lineaire", "foret", "boosting"]:
            artefact = entrainer_un_modele(apprentissage, type_bien, algorithme)
            for jeu, donnees in [("apprentissage", apprentissage), ("validation", validation)]:
                lignes.append({"type_bien": type_bien, "algorithme": algorithme, "jeu": jeu,
                               **mesurer(artefact, donnees)})
    return pd.DataFrame(lignes)


def lire_metriques():
    """Lit models/metrics.json (historique des versions et version servie par type de bien)."""
    if config.FICHIER_METRIQUES.exists():
        return json.loads(config.FICHIER_METRIQUES.read_text(encoding="utf-8"))
    return {"en_production": {}, "versions": []}


def charger_modele_en_production(type_bien):
    """Retourne (version, artefact) du modèle servi pour ce type, ou (None, None) s'il n'y en a pas."""
    version = lire_metriques()["en_production"].get(type_bien)
    if version is None:
        return None, None
    return version, joblib.load(config.MODELS / version / f"{type_bien.lower()}.joblib")


def evaluer(artefacts, entrainement, test):
    """Évalue les nouveaux modèles et décide, pour chaque type de bien, s'il remplace l'ancien.

    Référence de comparaison : le modèle en production s'il existe, sinon la baseline linéaire.
    Les deux sont mesurés sur le même jeu de test. Règle : le nouveau est promu seulement si
    sa MAE est strictement plus basse. Sinon on garde l'ancien.
    """
    resultats = {}
    for type_bien, artefact in artefacts.items():
        nouveau = mesurer(artefact, test)
        version_prod, artefact_prod = charger_modele_en_production(type_bien)
        if artefact_prod is None:
            nom_reference = "baseline linéaire"
            reference = mesurer(entrainer_un_modele(entrainement, type_bien, "lineaire"), test)
        else:
            nom_reference = version_prod
            reference = mesurer(artefact_prod, test)
        promu = nouveau["mae"] < reference["mae"]
        resultats[type_bien] = {"nouveau": nouveau, "reference": {"nom": nom_reference, **reference},
                                "promu": promu}
        print(f"[évaluation] {type_bien:<12} nouveau MAE {nouveau['mae']:,} € (R² {nouveau['r2']}) | "
              f"{nom_reference} MAE {reference['mae']:,} € -> {'PROMU' if promu else 'REFUSÉ, on garde ' + nom_reference}")
    return resultats


# ---------------------------------------------------------------------------
# Étape 6 : sauvegarde du modèle versionné
# ---------------------------------------------------------------------------

def sauvegarder(artefacts, resultats, infos):
    """Enregistre la nouvelle version : fichiers joblib des modèles promus et entrée dans metrics.json.

    Une version refusée est tout de même tracée dans metrics.json (preuve que l'évaluation décide),
    mais ses modèles ne sont pas enregistrés et la version servie ne change pas.
    """
    metriques = lire_metriques()
    version = f"v{len(metriques['versions']) + 1}"
    for type_bien, resultat in resultats.items():
        if resultat["promu"]:
            dossier = config.MODELS / version
            dossier.mkdir(parents=True, exist_ok=True)
            chemin = dossier / f"{type_bien.lower()}.joblib"
            joblib.dump(artefacts[type_bien], chemin, compress=3)
            metriques["en_production"][type_bien] = version
            print(f"[sauvegarde] {chemin.relative_to(config.RACINE)} ({chemin.stat().st_size / 1e6:.1f} Mo)")
    metriques["versions"].append({"version": version, "date": datetime.now().isoformat(timespec="seconds"),
                                  "algorithme": config.ALGORITHME, **infos, "resultats": resultats})
    config.FICHIER_METRIQUES.write_text(json.dumps(metriques, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[sauvegarde] {version} enregistrée, en production : {metriques['en_production']}")
    return version


# ---------------------------------------------------------------------------
# Pipeline complet (phase B) : python -m src.pipeline
# ---------------------------------------------------------------------------

def executer_pipeline():
    """Exécute les six étapes dans l'ordre. C'est ce que lance GitHub Actions."""
    debut = time.time()
    ventes, rapports_qualite = preparer_donnees()              # étapes 1 à 3
    entrainement, test = decouper(ventes)
    artefacts = entrainer(entrainement)                        # étape 4
    resultats = evaluer(artefacts, entrainement, test)         # étape 5
    infos = {"duree_s": round(time.time() - debut, 1),
             "ventes_entrainement": len(entrainement), "ventes_test": len(test),
             "lots": [r["jeu"] for r in rapports_qualite[1:]], "qualite": rapports_qualite}
    version = sauvegarder(artefacts, resultats, infos)         # étape 6
    promu = any(r["promu"] for r in resultats.values())
    print(f"[pipeline] terminé en {infos['duree_s']} s : {version} "
          f"{'promue, à redéployer' if promu else 'refusée, la production ne change pas'}")
    # Indique à GitHub Actions s'il faut redéployer
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as sortie:
            sortie.write(f"promu={'true' if promu else 'false'}\nversion={version}\n")
    return version, resultats


if __name__ == "__main__":
    try:
        executer_pipeline()
    except ValueError as erreur:       # contrôle qualité refusé : le pipeline s'arrête en erreur
        print(erreur)
        sys.exit(1)
