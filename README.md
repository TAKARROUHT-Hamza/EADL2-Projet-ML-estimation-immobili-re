# Estimation immobilière — Seine-et-Marne (77)

Projet de machine learning de bout en bout (EADL2, 3iL) : un moteur qui estime le prix de vente
d'une maison ou d'un appartement à partir des données ouvertes DVF, avec un pipeline automatisé
(nouvelles données → réentraînement → évaluation → redéploiement).

Le sujet complet est dans `Exercice_ML_Estimation_Immobiliere.pdf` (fourni par l'école, hors dépôt).

## État d'avancement

| # | Étape | État |
|---|---|---|
| 0 | Structure du projet, dépendances | Fait |
| 1 | Ingestion des données DVF (2021-2025, département 77) | Fait |
| 2 | Analyse exploratoire (notebook, 6 graphiques, synthèse qualité) | Fait |
| 3 | Contrôles qualité et prétraitement (nettoyage, actualisation INSEE, prix au m² de référence) | Fait |
| 4 | Entraînement et évaluation (baseline linéaire, Random Forest, Gradient Boosting) | Fait |
| 5 | Sauvegarde du modèle v1 et application Flask en local | Fait |
| 6 | Workflow GitHub Actions et déploiement Render | À faire |
| 7 | Phase B : lot v2 → pipeline automatique → nouvelle version en production | À faire |
| 8 | Rapport | À faire |

## Choix du projet

- **Zone** : département 77. Après regroupement, 84 712 ventes d'un seul logement
  (52 099 maisons, 32 613 appartements), ce qui permet deux modèles séparés.
- **Données** : DVF géolocalisées, 5 dernières années publiées (2021 à 2025),
  <https://files.data.gouv.fr/geo-dvf/latest/csv/>.
- **Déclencheur de la phase B** : GitHub Actions, sur un push dans `data/incoming/`.
- **Déploiement** : Flask en local, puis Render.
- **Règle de promotion** : un nouveau modèle ne remplace l'ancien que s'il fait mieux sur le même jeu de test.

## Structure

```
data/raw/          DVF brutes — hors Git, téléchargées par le pipeline
data/processed/    jeu nettoyé — hors Git
data/incoming/     nouveaux lots de données (déclencheur de la phase B)
data/reference/    indices Notaires-INSEE
notebooks/         analyse exploratoire et modélisation
src/config.py      zone, années, chemins, seuils
src/pipeline.py    une fonction par étape du pipeline
models/            versions du modèle (v1, v2…) et metrics.json
app/               application Flask
scripts/           générateur du lot v2
.github/workflows/ pipeline automatisé
rapport/           rapport, figures, preuves de la phase B
```

Toute la logique est dans `src/pipeline.py`. Le notebook et GitHub Actions appellent les mêmes
fonctions : il n'y a pas de code dupliqué.

## Installation

Python 3.10 ou plus récent.

```bash
git clone https://github.com/TAKARROUHT-Hamza/EADL2-Projet-ML-estimation-immobili-re.git
cd EADL2-Projet-ML-estimation-immobili-re
python -m venv .venv
.venv\Scripts\activate          # Windows (source .venv/bin/activate sous Linux/macOS)
pip install -r requirements-dev.txt
```

## Obtenir les données

Les données ne sont pas dans le dépôt : elles se téléchargent depuis data.gouv.fr.
Depuis la racine du projet, après l'installation :

```bash
python -c "from src.pipeline import telecharger_dvf; telecharger_dvf()"
```

Cette commande place cinq fichiers dans `data/raw/` (`dvf_77_2021.csv.gz` à `dvf_77_2025.csv.gz`,
environ 10 Mo au total). Un fichier déjà présent n'est pas retéléchargé. Le notebook et le pipeline
appellent la même fonction : il n'y a rien d'autre à faire.

En cas de blocage réseau, les fichiers se récupèrent à la main à l'adresse
`https://files.data.gouv.fr/geo-dvf/latest/csv/{année}/departements/77.csv.gz`,
à enregistrer dans `data/raw/` sous le nom `dvf_77_{année}.csv.gz`, sans les décompresser.

Les fichiers de data.gouv.fr sont mis à jour deux fois par an (avril et octobre) : après une mise à
jour, les chiffres peuvent différer légèrement de ceux du README.

## Utilisation

Toutes les commandes se lancent depuis la racine du projet.

### Nettoyer les données

Il n'y a pas de script de nettoyage séparé : le nettoyage est une étape du pipeline, dans
`src/pipeline.py`. Pour obtenir le jeu nettoyé sans entraîner de modèle :

```bash
python -c "from src.pipeline import preparer_donnees; preparer_donnees()"
```

Le résultat est écrit dans `data/processed/ventes_nettoyees.csv` (hors Git, une ligne par vente).
La commande enchaîne quatre fonctions, que l'on peut aussi appeler une par une :

| Fonction | Rôle |
|---|---|
| `regrouper_par_vente` | Passe des lignes DVF à une ligne par vente d'un seul logement |
| `controler_qualite` | Vérifie le schéma, les manquants et la part de valeurs aberrantes ; arrête tout si un jeu est invalide |
| `nettoyer` | Applique les règles de nettoyage et affiche la perte par règle |
| `actualiser_prix` | Ramène les prix au 4e trimestre 2025 avec l'indice Notaires-INSEE |

Les seuils (prix au m² entre 500 et 10 000 €, surface maximale, etc.) sont dans `src/config.py`.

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

Puis ouvrir <http://127.0.0.1:5000>. L'app propose un formulaire et deux points d'API :
`POST /api/estimer` et `GET /api/version`.

### Ouvrir les notebooks

```bash
jupyter notebook notebooks/
```

`01_analyse_exploratoire.ipynb` décrit les données, `02_modelisation.ipynb` compare les algorithmes
et évalue les modèles.

## Résultats

Données après nettoyage : 82 938 ventes sur 84 712 (2,1 % retirées). Découpage chronologique :
entraînement jusqu'au 30/06/2024 (60 276 ventes), test figé du 01/07/2025 au 31/12/2025 (8 337 ventes).
Les ventes entre les deux dates serviront de lot v2 pour la phase B.

Modèle v1 (Gradient Boosting), mesuré sur le jeu de test :

| Modèle | MAE | RMSE | R² | Erreur médiane |
|---|---|---|---|---|
| Maison | 52 244 € | 83 745 € | 0,666 | 12,8 % |
| Maison, baseline linéaire | 58 335 € | 92 233 € | 0,595 | 15,1 % |
| Appartement | 24 164 € | 36 272 € | 0,754 | 10,4 % |
| Appartement, baseline linéaire | 31 264 € | 44 405 € | 0,631 | 13,7 % |

Limite connue : le modèle surestime les biens les moins chers et sous-estime les plus chers, car DVF ne
contient ni l'état du bien, ni l'étage, ni l'année de construction. Détail dans le notebook 02.

Les graphiques sont dans `rapport/figures/`. Les preuves de la phase B (logs, captures de l'app) sont rangées dans `rapport/preuves/`.

## Règles de travail

- Les données DVF brutes ne sont jamais commitées (`.gitignore`).
- Les versions des dépendances sont figées dans `requirements.txt` : un modèle sauvegardé doit être
  relu avec la même version de scikit-learn.
- Code et commentaires en français.
