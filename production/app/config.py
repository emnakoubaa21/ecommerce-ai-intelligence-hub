"""Configuration de l'API — chemins vers les artefacts des autres modules."""
import os

# Chemins vers les artefacts générés par les modules rag/ et ml/.
# En Docker, ces fichiers sont copiés dans l'image (voir Dockerfile) ;
# en local, ils pointent vers les dossiers relatifs du projet.
RAG_DATA_DIR = os.getenv("RAG_DATA_DIR", "../rag/data")
FAISS_INDEX_PATH = f"{RAG_DATA_DIR}/index.faiss"
FAISS_IDS_PATH = f"{RAG_DATA_DIR}/index_ids.json"
DOCUMENTS_PATH = f"{RAG_DATA_DIR}/documents.jsonl"

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
GENERATION_MODEL = "mistral-small-latest"
MAX_TOKENS = 1000

ML_MODEL_PATH = os.getenv("ML_MODEL_PATH", "../ml/data/price_models_by_category.pkl")
