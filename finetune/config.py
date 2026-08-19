"""Configuration pour la génération du dataset Q&A de fine-tuning."""

# --- Source ---
PRODUCTS_CSV_PATH = "../scraper/data/processed/products.csv"

# --- Sortie ---
RAW_QA_PATH = "data/qa_dataset_raw.jsonl"
TRAIN_PATH = "data/qa_dataset_train.jsonl"
VAL_PATH = "data/qa_dataset_val.jsonl"

# --- Génération (Mistral API, tier gratuit) ---
GENERATION_MODEL = "mistral-small-latest"
QUESTIONS_PER_PRODUCT = 3   # nombre de paires Q&A générées par produit
MAX_REQUESTS_PER_SECOND = 1  # respecte le tier gratuit (~1 req/s)
MAX_RETRIES = 3

# Limite optionnelle pour tester sur un sous-ensemble avant de lancer sur les
# 2255 produits en entier (None = tous les produits)
LIMIT_PRODUCTS = None

# --- Split train/validation ---
VAL_RATIO = 0.1  # 10% des exemples mis de côté, jamais vus à l'entraînement
RANDOM_STATE = 42

# --- Prompt système utilisé dans le dataset final (et donc appris par le modèle) ---
SYSTEM_PROMPT = "Tu es un assistant e-commerce. Réponds aux questions des clients de façon claire et précise, en te basant uniquement sur les informations du produit."
