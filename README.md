# Estimation immobilière — Limoges

Projet de machine learning de bout en bout (EADL2, 3iL) : un moteur qui estime le prix de vente
d'une maison ou d'un appartement à Limoges à partir des données ouvertes DVF, avec un pipeline automatisé
(nouvelles données → réentraînement → évaluation → redéploiement).

Le sujet complet est dans `Exercice_ML_Estimation_Immobiliere.pdf` (fourni par l'école, hors dépôt).

## État d'avancement

| # | Étape | État |
|---|---|---|
| 0 | Structure du projet, dépendances | Fait |
| 1 | Ingestion des fichiers officiels DVF, filtrés sur Limoges | Fait |
| 2 | Analyse exploratoire (notebook, graphiques, matrice de corrélation, synthèse qualité) | Fait |
| 3 | Contrôles qualité et prétraitement (nettoyage, actualisation INSEE, prix au m² de référence) | Fait |
| 4 | Entraînement et évaluation (baseline linéaire, Random Forest, Gradient Boosting) | Fait |
| 5 | Sauvegarde du modèle v1 et application Flask en local | Fait |
| 6 | Workflow GitHub Actions et déploiement Render | À faire |
| 7 | Phase B : lot v2 → pipeline automatique → nouvelle version en production | À faire |
| 8 | Rapport | À faire |

## Choix du projet

- **Zone** : la commune de Limoges (département 87, commune 85 dans DVF).
- **Données** : les six fichiers officiels « Demandes de valeurs foncières » de la DGFiP, édition d'octobre 2026
  (`valeursfoncieres-2021-s2.txt` à `valeursfoncieres-2026-s1.txt`),
  <https://www.data.gouv.fr/datasets/demandes-de-valeurs-foncieres>.
  Période : 01/07/2021 au 30/06/2026, soit cinq ans.
- **Déclencheur de la phase B** : GitHub Actions, sur un push dans `data/incoming/`.
- **Déploiement** : Flask en local, puis Render.
- **Règle de promotion** : un nouveau modèle ne remplace l'ancien que s'il fait mieux sur le même jeu de test.

## Structure

```
data/raw/          fichiers DVF et extraits de Limoges — hors Git, téléchargés par le pipeline
data/processed/    jeu nettoyé — hors Git
data/incoming/     nouveaux lots de données (déclencheur de la phase B)
data/reference/    indices Notaires-INSEE
notebooks/         analyse exploratoire et modélisation (local ou Google Colab)
src/config.py      zone, fichiers, période, seuils
src/pipeline.py    une fonction par étape du pipeline
models/            versions du modèle (v1, v2…) et metrics.json
app/               application Flask
scripts/           générateur du lot v2
.github/workflows/ pipeline automatisé
rapport/           rapport, figures, preuves de la phase B
```

Toute la logique est dans `src/pipeline.py`. Les notebooks et GitHub Actions appellent les mêmes
fonctions : il n'y a pas de code dupliqué.

## Utiliser les notebooks sur Google Colab

1. Ouvrir <https://colab.research.google.com>, onglet « GitHub », et coller l'adresse du dépôt.
2. Choisir `notebooks/01_analyse_exploratoire.ipynb` ou `notebooks/02_modelisation.ipynb`.
3. Exécuter toutes les cellules. La première cellule clone le dépôt ; le notebook télécharge ensuite
   lui-même les fichiers DVF et en extrait Limoges (environ 370 Mo à télécharger).

Le dépôt doit être public pour que Colab puisse le cloner sans identifiants.

## Installation en local

Python 3.10 ou plus récent.

```bash
git clone https://github.com/TAKARROUHT-Hamza/EADL2-Projet-ML-estimation-immobili-re.git
cd EADL2-Projet-ML-estimation-immobili-re
python -m venv .venv
.venv\Scripts\activate          # Windows (source .venv/bin/activate sous Linux/macOS)
pip install -r requirements-dev.txt
```

## Obtenir les données

Les données ne sont pas dans le dépôt. Depuis la racine du projet, après l'installation :

```bash
python -c "from src.pipeline import telecharger_dvf; telecharger_dvf()"
```

Cette commande télécharge les six archives nationales depuis data.gouv.fr (de 32 à 87 Mo chacune) dans
`data/raw/`, puis en extrait les lignes de Limoges dans six petits fichiers
`dvf_limoges_2021-s2.csv` à `dvf_limoges_2026-s1.csv`. Une archive ou un extrait déjà présent n'est pas refait.

En cas de blocage réseau, les archives se téléchargent à la main depuis la page du jeu de données
(lien ci-dessus) et se déposent telles quelles dans `data/raw/`, sans les décompresser.

Les fichiers de data.gouv.fr sont remplacés deux fois par an (avril et octobre). Après une nouvelle édition,
les adresses de `src/config.py` sont à mettre à jour et les chiffres changeront.

## Utilisation

Toutes les commandes se lancent depuis la racine du projet.

### Nettoyer les données

Il n'y a pas de script de nettoyage séparé : le nettoyage est une étape du pipeline, dans
`src/pipeline.py`. Pour obtenir le jeu nettoyé sans entraîner de modèle :

```bash
python -c "from src.pipeline import preparer_donnees; preparer_donnees()"
```

Le résultat est écrit dans `data/processed/ventes_nettoyees.csv` (hors Git, une ligne par vente).
La commande enchaîne cinq fonctions, que l'on peut aussi appeler une par une :

| Fonction | Rôle |
|---|---|
| `charger_dvf` | Lit les extraits de Limoges, convertit dates et nombres, reconstruit l'identifiant de vente |
| `regrouper_par_vente` | Passe des lignes DVF à une ligne par vente d'un seul logement |
| `controler_qualite` | Vérifie le schéma, les manquants et la part de valeurs aberrantes ; arrête tout si un jeu est invalide |
| `nettoyer` | Applique les règles de nettoyage et affiche la perte par règle |
| `actualiser_prix` | Ramène les prix au 2e trimestre 2026 avec l'indice Notaires-INSEE |

Les seuils (prix au m² entre 300 et 5 000 €, surface maximale, etc.) sont dans `src/config.py`.

### Lancer le pipeline complet

```bash
python -m src.pipeline
```

Ingestion, contrôles qualité, prétraitement, entraînement, évaluation, sauvegarde : le pipeline crée une
nouvelle version dans `models/` seulement si elle fait mieux que la version en production sur le jeu de test.
L'historique et la version servie sont dans `models/metrics.json`.

### Lancer l'application

```bash
python app/app.py
```

Puis ouvrir <http://127.0.0.1:5000>. L'app propose un formulaire (type de bien, rue, surface, pièces) et
deux points d'API : `POST /api/estimer` et `GET /api/version`.

### Ouvrir les notebooks en local

```bash
jupyter notebook notebooks/
```

`01_analyse_exploratoire.ipynb` décrit les données, `02_modelisation.ipynb` compare les algorithmes
et évalue les modèles.

## Résultats

Données : 34 599 lignes DVF pour Limoges, soit 9 505 ventes d'un seul logement (6 653 appartements,
2 852 maisons) ; 9 401 après nettoyage (1,1 % retirées). Découpage chronologique : entraînement du
01/07/2021 au 31/12/2024 (6 713 ventes), test figé du 01/01/2026 au 30/06/2026 (844 ventes).
Les ventes de 2025 serviront de lot v2 pour la phase B.

Modèle v1 (Random Forest), mesuré sur le jeu de test :

| Modèle | MAE | RMSE | R² | Erreur médiane |
|---|---|---|---|---|
| Maison | 44 291 € | 60 476 € | 0,434 | 18,7 % |
| Maison, baseline linéaire | 45 583 € | 62 362 € | 0,399 | 21,2 % |
| Appartement | 19 196 € | 26 924 € | 0,655 | 18,0 % |
| Appartement, baseline linéaire | 20 769 € | 27 881 € | 0,630 | 21,4 % |

Limites connues :

- le gain sur la baseline est faible pour les maisons (2 006 ventes à l'entraînement) ;
- le modèle surestime fortement les biens les moins chers et sous-estime les plus chers, car DVF ne
  contient ni l'état du bien, ni l'étage, ni l'année de construction ;
- DVF ne fournit ni identifiant de vente ni coordonnées : la vente est reconstruite à partir de la date,
  du prix et du numéro de disposition, et la localisation s'arrête à la section cadastrale.

Le détail et l'interprétation sont dans les deux notebooks. Les graphiques sont dans `rapport/figures/`.
Les preuves de la phase B (logs, captures de l'app) sont rangées dans `rapport/preuves/`.

## Règles de travail

- Les données DVF brutes ne sont jamais commitées (`.gitignore`).
- Les versions des dépendances sont figées dans `requirements.txt` : un modèle sauvegardé doit être
  relu avec la même version de scikit-learn.
- Code et commentaires en français.
