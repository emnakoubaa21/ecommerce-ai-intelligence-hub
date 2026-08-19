# Image de base légère avec Python pré-installé
FROM python:3.11-slim

WORKDIR /app

# Installer les dépendances système nécessaires à faiss/sentence-transformers
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copie et installation des dépendances Python EN PREMIER, séparément du code
# applicatif -- Docker met en cache cette étape tant que requirements.txt ne
# change pas, donc les reconstructions suivantes (juste après avoir modifié le
# code) sont beaucoup plus rapides.
# Un seul requirements.txt centralisé à la racine du projet, pour tous les modules.
COPY requirements.txt .

# IMPORTANT : installe torch en version CPU-only AVANT le reste. Sans ça,
# pip installe par défaut la version avec support GPU/CUDA (500+ Mo, avec
# des dépendances nvidia-* totalement inutiles ici puisqu'on tourne sur CPU
# dans ce conteneur) -- source de lenteurs et timeouts de téléchargement.
RUN pip install --no-cache-dir --default-timeout=120 torch --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir --default-timeout=120 -r requirements.txt

# Code applicatif
COPY production/app ./app

# Artefacts des autres modules (générés en amont par rag/ et ml/, pas
# reconstruits ici -- l'entraînement/l'indexation ne se refont pas à chaque
# déploiement, seulement quand les données changent)
COPY rag/data ./rag/data
COPY ml/data/price_models_by_category.pkl ./ml/data/price_models_by_category.pkl

# Variables d'environnement pointant vers ces artefacts DANS l'image
ENV RAG_DATA_DIR=/app/rag/data
ENV ML_MODEL_PATH=/app/ml/data/price_models_by_category.pkl

# MISTRAL_API_KEY n'est PAS mise ici (jamais de secret dans une image Docker)
# -- elle est injectée au lancement via docker-compose.yml ou --env-file

EXPOSE 8000

# --host 0.0.0.0 est indispensable : sans ça, le serveur n'écoute que les
# connexions internes au conteneur, invisible depuis l'extérieur.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]