# Module ML — Prédiction de prix

Modèle de machine learning qui prédit le prix d'un produit e-commerce à partir
de ses caractéristiques (catégorie, marque, spécifications techniques).

## Objectif

À partir des 2255 produits scrapés (6 catégories : smartphones, PC portables,
électroménager, casques/écouteurs, climatisation, bureautique), prédire le prix
d'un produit à partir de ses caractéristiques structurées — sans avoir besoin
de connaître son prix réel à l'avance.

## Rôle de chaque fichier

### `config.py`
Centralise tous les réglages : chemins des fichiers, seuils de détection des
features, paramètres de validation croisée. Rien n'est codé en dur ailleurs —
si je veux changer un seuil, je le change à un seul endroit.

### `prepare_features.py`
Transforme `products.csv` (données brutes scrapées) en un tableau de features
numériques exploitable par un modèle ML. C'est l'étape la plus critique :
- **Extraction automatique des specs numériques** : scanne toutes les colonnes
  `spec_*` du CSV et détecte automatiquement lesquelles contiennent des
  grandeurs numériques (`"8 Go"` → `8.0`) vs du texte catégoriel
  (`"Android"`, `"Windows 11"`), vs des références produit à ignorer
  (`"i5-13420H"` — contient des chiffres mais ne représente aucune grandeur).
- **Encodage one-hot** : transforme les variables textuelles (`brand`,
  `category_label`, et les specs catégorielles détectées) en colonnes
  binaires, format que les modèles ML peuvent exploiter.
- **Gestion des valeurs manquantes** : une spec absente (ex: pas de RAM pour
  un frigo) est codée `-1`, un signal explicite de "non applicable" plutôt
  qu'une fausse valeur par défaut.

Génère `data/features.csv` : 2255 lignes × ~346 colonnes.

### `train_price_model.py`
Première version : **un seul modèle global** entraîné sur toutes les
catégories mélangées. Compare RandomForest et XGBoost, garde le meilleur,
affiche les features les plus importantes et le détail du MAE par catégorie.
Gardé dans le projet à titre de comparaison (montre l'apport de la version
suivante).

### `train_price_models_by_category.py`
Version améliorée : **un modèle séparé par catégorie**, chacun spécialisé sur
sa propre dynamique de prix. Utilise la validation croisée (5 plis) plutôt
qu'un simple split train/test — plus fiable, notamment sur les catégories à
petit effectif (climatisation : 73 produits). Entraîne aussi sur le
**logarithme du prix** (`log1p`) plutôt que le prix brut, pour limiter
l'influence disproportionnée des produits très chers sur l'erreur moyenne
(technique standard pour des distributions de prix asymétriques).

### `predict_price.py`
Utilise les modèles entraînés pour prédire le prix d'un nouveau produit
hypothétique, en sélectionnant automatiquement le modèle de la bonne
catégorie.

## Démarche / méthodologie

1. **Feature engineering** : extraction automatique de valeurs numériques et
   catégorielles depuis du texte brut scrapé (pas de dataset propre pré-formaté)
2. **Baseline puis amélioration** : d'abord un modèle global simple, puis
   comparaison avec des modèles spécialisés par catégorie — measurer l'apport
   réel de la complexité ajoutée plutôt que la présumer
3. **Validation croisée** plutôt qu'un split unique : un split unique sur un
   petit échantillon (ex: 9 produits de test pour climatisation) peut donner
   un résultat trompeur par pur hasard ; la CV donne une estimation robuste
4. **Diagnostic par catégorie** : le MAE global masque de grosses disparités
   entre catégories aux dynamiques de prix différentes — indispensable de
   décomposer avant de conclure
5. **Test contrôlé du log-transform** : avant de l'adopter, mesuré son impact
   réel sur un jeu de données simulé (-28% de MAE), pas supposé que "c'est
   une bonne pratique donc ça marche forcément"

## Bibliothèques utilisées

- **scikit-learn** : RandomForestRegressor, validation croisée, métriques
  (MAE, RMSE, R²), `TransformedTargetRegressor` pour le log-transform
- **XGBoost** : gradient boosting, généralement performant sur données tabulaires
- **joblib** : sauvegarde/chargement des modèles entraînés
- **pandas** : manipulation des données, encodage one-hot

## Résultats (validation croisée, avec log-transform)

| Catégorie | n | MAE | Erreur relative | Modèle retenu |
|---|---|---|---|---|
| Ordinateurs portables | 480 | 303 DT | **13.6%** | XGBoost |
| Électroménager | 480 | 302 DT | 35.0% | RandomForest |
| Climatisation | 73 | 1264 DT | 38.5% | RandomForest |
| Bureautique | 480 | 2.5 DT | 50.5%* | XGBoost |
| Smartphones | 309 | 940 DT | 59.0% | RandomForest |
| Casques/écouteurs | 433 | 126 DT | 73.3% | RandomForest |

\* Erreur relative élevée mais MAE négligeable en valeur absolue (prix moyen
~5 DT sur cette catégorie) — pas un problème pratique.

## Interprétation des résultats

**Ordinateurs portables (13.6%) — le meilleur résultat, et ce n'est pas un
hasard.** Les spécifications disponibles (RAM, disque, processeur, carte
graphique) sont exactement les facteurs qui déterminent réellement le prix
d'un PC portable. Le modèle a de quoi bien apprendre.

**Électroménager et climatisation (35-38%) — corrects.** Le volume, la
puissance, l'efficacité énergétique donnent un vrai signal, mais avec plus de
bruit (marque, gamme de finition) que pour l'informatique.

**Smartphones (59%) et casques (73%) — limités par les données disponibles,
pas par le modèle.** Le prix d'un smartphone dépend énormément de facteurs
qu'on ne capture pas dans les specs scrapées : statut flagship, génération de
puce, qualité perçue de la marque, réputation du modèle. Un Samsung Galaxy A07
(smartphone) et un Galaxy S25 Ultra ont des RAM similaires mais un prix qui
varie du simple au x10 — l'information qui explique cet écart (le tiering de
gamme) n'existe pas comme champ structuré sur le site, seulement "en filigrane"
dans le nom du produit.

**Conclusion clé** : les limites de performance ici viennent de la richesse
des données disponibles, pas d'un choix de modèle sous-optimal. Une piste
d'amélioration identifiée mais non implémentée : extraire la génération/gamme
du modèle depuis le texte du nom produit (ex: détecter "S25", "A16", "Ultra"
comme indicateurs de tier).

## Comment relancer le pipeline

```bash
cd ml
python prepare_features.py
python train_price_model.py                 # modèle global (référence)
python train_price_models_by_category.py    # modèles par catégorie (retenu)
python predict_price.py                     # exemple de prédiction
```
