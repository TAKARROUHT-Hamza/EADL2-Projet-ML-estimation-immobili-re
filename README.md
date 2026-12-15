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
| 3 | Contrôles qualité et prétraitement (nettoyage, actualisation INSEE, prix au m² de référence) | À faire |
| 4 | Entraînement et évaluation (baseline linéaire, Random Forest, Gradient Boosting) | À faire |
| 5 | Sauvegarde du modèle v1 et application Flask en local | À faire |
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
notebooks/         analyse exploratoire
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

## Utilisation (état actuel)

Charger les données et obtenir une ligne par vente :

```python
from src.pipeline import charger_dvf, regrouper_par_vente

brut = charger_dvf()                 # télécharge les 5 fichiers dans data/raw/ au premier appel
ventes = regrouper_par_vente(brut)   # 84 712 ventes d'un seul logement
```

Ouvrir l'analyse exploratoire :

```bash
jupyter notebook notebooks/01_analyse_exploratoire.ipynb
```

## Premiers résultats (analyse exploratoire)

| | Maison | Appartement |
|---|---|---|
| Ventes retenues | 52 099 | 32 613 |
| Prix médian | 285 500 € | 169 000 € |
| Surface médiane | 96 m² | 56 m² |
| Prix médian au m² | 2 988 € | 3 306 € |

La localisation pèse lourd : le prix médian au m² par commune va d'environ 1 500 € dans l'est du
département à plus de 4 000 € à l'ouest. Les graphiques sont dans `rapport/figures/`, la synthèse
complète à la fin du notebook.

## Règles de travail

- Les données DVF brutes ne sont jamais commitées (`.gitignore`).
- Les versions des dépendances sont figées dans `requirements.txt` : un modèle sauvegardé doit être
  relu avec la même version de scikit-learn.
- Code et commentaires en français.
