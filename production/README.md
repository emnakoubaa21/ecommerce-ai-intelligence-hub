# Module Production — API, conteneurisation, monitoring

Expose le pipeline RAG et le modèle de prédiction de prix via une API REST,
conteneurisée avec Docker, avec un monitoring temps réel (Prometheus/Grafana).
Dernier maillon du projet : transforme les modules précédents (scripts
indépendants) en un service déployable.

## Objectif

Passer d'un ensemble de scripts qu'on exécute manuellement à un **service**
qu'une application front-end (ou un autre système) peut appeler à tout
moment, avec une visibilité sur sa santé et ses performances en production.

## Rôle de chaque fichier

### `app/main.py`
Point d'entrée FastAPI : déclare les endpoints (`/chat`, `/predict-price`,
`/health`, `/metrics`), charge les modèles une seule fois au démarrage
(pas à chaque requête), et instrumente chaque appel avec des métriques
Prometheus (nombre de requêtes, temps de réponse).

### `app/schemas.py`
Modèles Pydantic définissant la structure attendue des requêtes/réponses.
FastAPI les utilise pour valider automatiquement les entrées (une requête
mal formée est rejetée avec un code 422 avant même d'exécuter le code métier)
et pour générer la documentation interactive (`/docs`).

### `app/rag_service.py`
Encapsule le pipeline RAG (même logique que `rag/query.py`) en service
réutilisable : charge l'index FAISS et le modèle d'embedding une fois au
démarrage, expose une méthode `ask()` appelée à chaque requête `/chat`.

### `app/ml_service.py`
Encapsule les modèles de prédiction de prix par catégorie (mêmes modèles
qu'entraînés dans `ml/train_price_models_by_category.py`), avec la même
logique d'extraction de features que `ml/prepare_features.py`.

### `Dockerfile`
Recette de construction de l'image : installe les dépendances, copie le code
et les artefacts déjà générés par `rag/` et `ml/` (index FAISS, modèles —
**pas régénérés** à chaque déploiement, seulement quand les données changent).

### `docker-compose.yml`
Orchestre 3 conteneurs ensemble : l'API, Prometheus (collecte des métriques),
Grafana (visualisation). Un seul `docker compose up` démarre tout le système.

### `prometheus.yml`
Indique à Prometheus où récupérer les métriques (l'endpoint `/metrics` de
l'API), toutes les 15 secondes.

### `grafana/provisioning/`
Configure automatiquement Grafana pour qu'il connaisse déjà Prometheus comme
source de données au démarrage — pas de configuration manuelle nécessaire.

## Démarche / méthodologie

### 1. Séparation service / API
Le RAG et le ML sont encapsulés dans des classes de service (`RAGService`,
`MLService`) indépendantes de FastAPI — ces classes pourraient être réutilisées
telles quelles dans un autre contexte (CLI, job batch), sans dépendre du
framework web. FastAPI ne fait que les exposer via HTTP.

### 2. Chargement unique au démarrage, pas par requête
Charger un modèle d'embedding ou un index FAISS prend plusieurs secondes —
inacceptable si refait à chaque appel. Les services sont chargés une seule
fois via l'évènement `startup` de FastAPI, puis réutilisés pour toutes les
requêtes suivantes (pattern singleton).

### 3. Imports paresseux pour les dépendances lourdes
Les bibliothèques volumineuses (`sentence-transformers`, `faiss`, `joblib`)
sont importées à l'intérieur des méthodes qui les utilisent, pas en haut des
fichiers — permet de tester la structure de l'API sans avoir besoin
d'installer ces dépendances lourdes, et accélère le démarrage des parties du
code qui n'en ont pas besoin.

### 4. Validation automatique des entrées
Chaque endpoint déclare précisément le format attendu (types, longueurs
min/max) via Pydantic — testé explicitement avec une question vide, rejetée
avec un code 422 avant d'atteindre le code métier.

### 5. Observabilité dès la conception
Deux endpoints dédiés au monitoring (`/health`, `/metrics`) et une
instrumentation systématique (compteur de requêtes par statut, histogramme de
temps de réponse) sur chaque endpoint métier — pas ajoutés après coup.

## Bibliothèques utilisées

- **FastAPI** : framework web, validation automatique, documentation
  interactive générée
- **Uvicorn** : serveur ASGI qui fait tourner l'application
- **Pydantic** : validation et sérialisation des données
- **prometheus-client** : expose les métriques au format que Prometheus
  sait collecter
- **Docker / Docker Compose** : conteneurisation et orchestration multi-services
- **Prometheus** : collecte et stockage des métriques dans le temps
- **Grafana** : visualisation des métriques en tableaux de bord

## Endpoints disponibles

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | Vérifie que l'API et ses modèles sont prêts |
| GET | `/metrics` | Métriques au format Prometheus |
| POST | `/chat` | Question en langage naturel → réponse RAG avec sources |
| POST | `/predict-price` | Caractéristiques produit → prix prédit |
| GET | `/docs` | Documentation interactive (Swagger UI), générée automatiquement |

## Tests effectués

L'API a été testée avec des services simulés (mocks), sans dépendre des
vraies données ni d'une clé API — validé : réponse correcte sur `/health`,
`/chat`, `/predict-price` ; rejet automatique (422) d'une question vide ;
présence effective des métriques sur `/metrics`. La construction Docker
elle-même n'a pas pu être testée dans l'environnement de développement
(pas de Docker disponible) — à valider en conditions réelles.

## Comment lancer

### Sans Docker (développement local)

```bash
cd production
pip install -r requirements.txt
export MISTRAL_API_KEY=ta_cle_ici
uvicorn app.main:app --reload
```
Puis va sur `http://localhost:8000/docs` pour tester l'API interactivement.

### Avec Docker Compose (recommandé, environnement complet)

```bash
cd production
cp .env.example .env
# édite .env et mets ta vraie clé MISTRAL_API_KEY
docker compose up --build
```

- API : `http://localhost:8000/docs`
- Prometheus : `http://localhost:9090`
- Grafana : `http://localhost:3000` (identifiants par défaut : `admin` / `admin`,
  mot de passe à changer au premier login)

**Prérequis** : que `rag/data/` (index FAISS) et `ml/data/price_models_by_category.pkl`
existent déjà (générés par les modules précédents) avant de construire l'image.
