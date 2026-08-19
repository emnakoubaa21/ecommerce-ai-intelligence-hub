# E-commerce AI Intelligence Hub

Pipeline IA end-to-end appliqué à l'e-commerce, construit sur des données
réelles scrapées (pas de dataset Kaggle pré-formaté) : de la collecte de
données jusqu'à une API de production monitorée.

## Vue d'ensemble

```
Scraping (2255 produits réels)
        ↓
RAG + FAISS (assistant produit avec recherche sémantique + Mistral API)
        ↓
ML (prédiction de prix par catégorie, XGBoost/RandomForest)
        ↓
Fine-tuning QLoRA (spécialisation de Mistral-7B via Unsloth)
        ↓
API FastAPI conteneurisée + monitoring Prometheus/Grafana
```

## Modules

| Module | Description | Documentation |
|---|---|---|
| [`scraper/`](scraper/) | Collecte de 2255 produits réels (Tunisianet.com.tn), 6 catégories | [README](scraper/README.md) |
| [`rag/`](rag/) | Assistant produit : embeddings multilingues, index FAISS, génération Mistral | [README](rag/README.md) |
| [`ml/`](ml/) | Prédiction de prix par catégorie (XGBoost/RandomForest), feature engineering automatisé | [README](ml/README.md) |
| [`finetune/`](finetune/) | Dataset Q&A généré avec filtre anti-hallucination, fine-tuning QLoRA de Mistral-7B | [README](finetune/README.md) |
| [`production/`](production/) | API FastAPI, Docker Compose, monitoring Prometheus/Grafana | [README](production/README.md) |

## Résultats clés

- **2255 produits** collectés et nettoyés (0 doublon, 0 prix manquant)
- **Recherche sémantique fonctionnelle** : retrouve des produits pertinents sans correspondance exacte de mots-clés
- **Modèle de prédiction de prix** : 13.6% d'erreur relative sur les PC portables (catégorie où les specs disponibles expliquent bien le prix)
- **5736 paires Q&A** générées et validées automatiquement (filtre anti-hallucination à deux niveaux)
- **Mistral-7B fine-tuné** via QLoRA sur GPU gratuit (Kaggle), loss stable de 1.01 à 0.52
- **API testée en conditions réelles** : RAG, prédiction de prix, et monitoring Grafana validés avec du vrai trafic

## Stack technique

**Scraping** : `requests`, `BeautifulSoup`
**RAG** : `sentence-transformers`, `faiss-cpu`, API Mistral
**ML** : `scikit-learn`, `xgboost`, `pandas`
**Fine-tuning** : `unsloth`, `peft`, `trl`, `transformers`, `bitsandbytes`, QLoRA sur Kaggle (GPU T4)
**Production** : `FastAPI`, `Docker`, `Prometheus`, `Grafana`

## Point important : le modèle fine-tuné

L'adaptateur LoRA entraîné (~164 Mo) n'est **pas inclus** dans ce dépôt (au-delà
de la limite de 100 Mo de GitHub, et pas nécessaire pour évaluer le code).
Il est entièrement **reproductible** en important le notebook
[`finetune/kaggle_notebook/finetune_mistral_qlora.ipynb`](finetune/kaggle_notebook/finetune_mistral_qlora.ipynb)
sur Kaggle (GPU T4 gratuit) et en suivant les instructions du
[README du module finetune](finetune/README.md).

## Comment explorer ce projet

Chaque module a son propre README détaillé, expliquant :
- Le rôle de chaque fichier
- La démarche et les choix méthodologiques (y compris les bugs rencontrés et corrigés)
- Les résultats obtenus, interprétés honnêtement (limites incluses)
- Comment relancer chaque étape

Commence par [`scraper/README.md`](scraper/README.md) pour suivre le pipeline
dans l'ordre, ou va directement au module qui t'intéresse.
