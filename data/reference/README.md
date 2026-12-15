# Indices Notaires-INSEE des prix des logements anciens

Fichier `indices_notaires_insee.csv` : séries brutes, base 100 en moyenne annuelle 2015.
Elles servent à ramener tous les prix de vente au même trimestre.

| Colonne | Série INSEE utilisée | Identifiant |
|---|---|---|
| Maison | Province - Maisons | 010567074 |
| Appartement | Province : agglomérations de plus de 10 000 habitants - Villes centres - Appartements | 010567070 |

L'INSEE ne publie pas d'indice pour Limoges ni pour la Nouvelle-Aquitaine. Les indices de province sont
donc une approximation : ils donnent la tendance générale des prix hors Île-de-France, pas celle de Limoges.

Source : `https://www.insee.fr/fr/statistiques/serie/<identifiant>`, parution du 24/11/2026,
valeurs relevées le 15/12/2026. La valeur du 3e trimestre 2026 est provisoire.
