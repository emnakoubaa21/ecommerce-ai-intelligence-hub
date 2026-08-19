# Module Scraping — Collecte de données e-commerce

Scraper qui collecte des données produits réelles sur Tunisianet.com.tn
(smartphones, PC portables, électroménager, casques/écouteurs, climatisation,
bureautique) pour alimenter les modules RAG et ML du projet.

## Objectif

Constituer un dataset de produits e-commerce réels et propres (prix,
caractéristiques techniques, promotions, disponibilité) — sans données
synthétiques ni dataset Kaggle pré-formaté, pour que les résultats de
modélisation reflètent un vrai cas d'usage.

## Rôle de chaque fichier

### `config.py`
Centralise la cible du scraping (liste des catégories avec leurs URLs), le
rythme des requêtes, et les chemins de sortie. Séparer la config du code
permet de changer de catégorie ou de site sans toucher à la logique.

### `scraper.py`
Le cœur du scraping, organisé en fonctions à responsabilité unique :
- **`fetch()`** : récupère une page avec retries automatiques (backoff
  progressif) et un limiteur de débit global thread-safe
- **`clean_price()`** : nettoie un prix texte (`"169,000 DT"`) en float,
  robuste à tous les types d'espaces Unicode (normale, insécable, fine
  insécable) — approche : ne garder que chiffres et virgule, jeter le reste
- **`scrape_listing_page()`** : extrait les produits visibles sur une page
  catégorie (nom, prix, prix barré, réduction, marque, disponibilité,
  description courte), avec dédupliction par `data-id-product`
- **`scrape_product_page()`** : va chercher la description longue, le
  tableau de caractéristiques techniques, les avis, et sert de filet de
  sécurité si le prix a été raté sur le listing
- **`run()`** : orchestre l'ensemble — parcourt les catégories et pages,
  paralléliser les requêtes de fiches produit, écrit le résultat en JSONL
- **`debug_page()` / `debug_product_page()`** : outils de diagnostic qui
  testent plusieurs sélecteurs CSS candidats sur une vraie page du site,
  utilisés une seule fois pour calibrer les sélecteurs (pas en production)

### `to_csv.py`
Aplati la structure JSON imbriquée (`specs` en dictionnaire, `reviews` en
liste) en un tableau CSV exploitable par pandas — une colonne par
caractéristique technique rencontrée (`spec_RAM`, `spec_Volume`...).

## Démarche / méthodologie

1. **Vérification légale avant de scraper** : robots.txt de Tunisianet.com.tn
   vérifié — pages catégorie/produit non bloquées pour les robots génériques
2. **Calibration itérative des sélecteurs CSS** : plutôt que deviner à
   l'aveugle, outil de diagnostic dédié qui teste plusieurs sélecteurs
   candidats sur le vrai HTML du site et affiche lesquels matchent
3. **Un vrai bug de données découvert et corrigé** : le thème PrestaShop du
   site génère chaque produit deux fois dans le HTML (vue grille + vue liste
   cachée) — repéré parce que certains prix ressortaient à `NaN`, corrigé par
   dédupliction sur l'attribut `data-id-product`, persistée sur toute une
   catégorie (pas juste une page, car certains sites répètent la dernière
   page réelle au-delà de la pagination disponible)
4. **Parsing numérique robuste** : le format tunisien utilise la virgule
   comme séparateur décimal (`169,000 DT` = 169 dinars, pas 169 000) — piège
   classique si on suppose le format anglo-saxon
5. **Garantie zéro donnée manquante sur le prix** : fallback sur la fiche
   produit si le listing échoue, puis exclusion propre et loggée des rares
   cas où aucun prix n'est trouvé nulle part (plutôt que de laisser un `NaN`
   silencieux)
6. **Parallélisation respectueuse** : requêtes en parallèle (jusqu'à 5
   simultanées) mais avec un limiteur de débit global thread-safe qui
   garantit un rythme total constant, peu importe le nombre de threads —
   accélère le scraping sans changer la charge réelle envoyée au serveur

## Bibliothèques utilisées

- **requests** : appels HTTP
- **beautifulsoup4** (+ **lxml** comme moteur de parsing) : parsing du HTML en arbre navigable
- **pandas** : conversion finale en CSV structuré

## Résultats

| Métrique | Valeur |
|---|---|
| Produits collectés | 2255 |
| Catégories | 6 (smartphones, PC portables, électroménager, casques, climatisation, bureautique) |
| Prix manquants | 0 |
| Doublons (même URL) | 0 |
| Produits en promotion détectée | 393 |

## Interprétation des résultats

Le dataset final est propre par construction, pas par chance : chaque anomalie
rencontrée (doublons, prix `NaN`, mauvais format numérique) a été diagnostiquée
avec un vrai outil de debug avant d'être corrigée, plutôt que rafistolée à
l'aveugle. La répartition inégale entre catégories (480 pour
electromenager/bureautique/PC portables vs 73 pour climatisation) reflète
la taille réelle du catalogue de chaque catégorie sur le site, pas une
limite du scraper — la pagination s'arrête naturellement dès qu'il n'y a
plus de nouveaux produits.

## Comment relancer le scraping

```bash
cd scraper
python scraper.py
python to_csv.py
```

Pour diagnostiquer un souci de sélecteur CSS sur une nouvelle catégorie ou
un site différent :
```bash
python scraper.py --debug-url "URL_CATEGORIE"
python scraper.py --debug-product-url "URL_PRODUIT"
```
