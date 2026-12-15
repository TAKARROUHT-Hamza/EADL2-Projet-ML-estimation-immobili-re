"""Application Flask : un formulaire et une API qui renvoient le prix estimé d'un bien.

Lancement en local :  python app/app.py   puis ouvrir http://127.0.0.1:5000
L'app ne contient aucune logique de modèle : elle charge les modèles en production
(models/metrics.json dit lesquels) et appelle la fonction estimer() du pipeline.
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))  # pour importer src/

from flask import Flask, jsonify, render_template, request

from src import config
from src.pipeline import charger_modele_en_production, estimer, lire_metriques

app = Flask(__name__)

# --- Chargé une seule fois au démarrage : un redéploiement recharge donc les nouveaux modèles ---
METRIQUES = lire_metriques()
MODELES = {}
for type_bien in config.TYPES_BIEN:
    version, artefact = charger_modele_en_production(type_bien)
    entree = next(v for v in METRIQUES["versions"] if v["version"] == version)
    MODELES[type_bien] = {"version": version, "artefact": artefact, "date": entree["date"][:10],
                          "mesures": entree["resultats"][type_bien]["nouveau"]}

# Rues proposées dans le formulaire : celles où au moins une vente a eu lieu (elles donnent la position du bien)
_rues = MODELES["Maison"]["artefact"]["rues"]
RUES = sorted(_rues)


def lire_bien(source):
    """Lit et valide la description d'un bien (formulaire ou JSON). Lève ValueError si elle est invalide."""
    type_bien = source.get("type_bien")
    if type_bien not in config.TYPES_BIEN:
        raise ValueError("Le type de bien doit être Maison ou Appartement.")
    rue = str(source.get("rue", "")).strip().upper()
    if rue not in _rues:
        raise ValueError(f"Rue inconnue : choisissez une rue de {config.VILLE} dans la liste proposée.")
    try:
        surface = float(source.get("surface"))
        pieces = int(source.get("pieces"))
        terrain = float(source.get("surface_terrain") or 0)
        dependances = int(source.get("nb_dependances") or 0)
    except (TypeError, ValueError):
        raise ValueError("La surface, les pièces, le terrain et les dépendances doivent être des nombres.")
    surface_max = config.SURFACE_MAX[type_bien]
    if not config.SURFACE_MIN <= surface <= surface_max:
        raise ValueError(f"La surface doit être comprise entre {config.SURFACE_MIN} et {surface_max} m².")
    if not 1 <= pieces <= 15:
        raise ValueError("Le nombre de pièces doit être compris entre 1 et 15.")
    if not 0 <= terrain <= config.TERRAIN_MAX_MAISON or not 0 <= dependances <= 10:
        raise ValueError(f"Le terrain doit faire au plus {config.TERRAIN_MAX_MAISON} m² "
                         "et les dépendances être au plus 10.")
    return {"type_bien": type_bien, "rue": rue, "surface": surface, "pieces": pieces,
            "surface_terrain": terrain if type_bien == "Maison" else 0, "nb_dependances": dependances,
            # en copropriété, l'appartement et chaque dépendance (cave, parking) sont des lots distincts
            "nombre_lots": 1 + dependances if type_bien == "Appartement" else 0}


def calculer(bien):
    """Estime le prix et l'accompagne d'une fourchette (erreur médiane du modèle sur le jeu de test)."""
    modele = MODELES[bien["type_bien"]]
    prix = estimer(modele["artefact"], bien["rue"], bien["surface"], bien["pieces"],
                   bien["surface_terrain"], bien["nb_dependances"], bien["nombre_lots"])
    marge = modele["mesures"]["erreur_mediane_pct"] / 100
    return {"prix_estime": round(prix), "fourchette_basse": round(prix * (1 - marge)),
            "fourchette_haute": round(prix * (1 + marge)),
            "prix_m2": round(prix / bien["surface"]),
            "rue": bien["rue"], "ville": config.VILLE,
            "version_modele": modele["version"], "erreur_mediane_pct": modele["mesures"]["erreur_mediane_pct"],
            "trimestre_reference": config.TRIMESTRE_REFERENCE}


@app.route("/", methods=["GET", "POST"])
def accueil():
    resultat, erreur = None, None
    if request.method == "POST":
        try:
            resultat = calculer(lire_bien(request.form))
        except ValueError as e:
            erreur = str(e)
    return render_template("index.html", rues=RUES, modeles=MODELES, saisie=request.form, ville=config.VILLE,
                           resultat=resultat, erreur=erreur, reference=config.TRIMESTRE_REFERENCE,
                           terrain_max=config.TERRAIN_MAX_MAISON)


@app.route("/api/estimer", methods=["POST"])
def api_estimer():
    """API JSON. Exemple de corps : {"type_bien": "Maison", "rue": "AV GEORGES DUMAS", "surface": 100, "pieces": 5}"""
    try:
        return jsonify(calculer(lire_bien(request.get_json(force=True, silent=True) or {})))
    except ValueError as e:
        return jsonify({"erreur": str(e)}), 400


@app.route("/api/version")
def api_version():
    """Version du modèle servie pour chaque type de bien, avec ses métriques."""
    return jsonify({t: {"version": m["version"], "date": m["date"], **m["mesures"]}
                    for t, m in MODELES.items()})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
