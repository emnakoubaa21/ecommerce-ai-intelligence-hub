"""Configuration du pipeline RAG (préparation, indexation, requêtes)."""

# --- Sources ---
# Le scraping a été lancé depuis le dossier scraper/, donc les données sont
# dans scraper/data/, pas à la racine du projet.
PRODUCTS_CSV_PATH = "../scraper/data/processed/products.csv"

# --- Documents préparés (texte prêt à indexer) ---
# Le RAG garde ses propres fichiers dans rag/data/ (auto-suffisant)
DOCUMENTS_PATH = "data/documents.jsonl"

# --- Modèle d'embedding ---
# Multilingue (couvre le français) et léger — tourne bien sur CPU, pas besoin de GPU.
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# --- Index FAISS ---
FAISS_INDEX_PATH = "data/index.faiss"
FAISS_IDS_PATH = "data/index_ids.json"  # mapping position FAISS -> doc_id

# --- Recherche ---
TOP_K = 5  # nombre de produits à retrouver pour chaque question

# --- Génération (LLM) ---
# Nécessite la variable d'environnement MISTRAL_API_KEY définie sur ta machine
# (clé gratuite sur https://console.mistral.ai).
GENERATION_MODEL = "mistral-small-latest"  # rapide et largement suffisant pour ce cas d'usage
MAX_TOKENS = 1000