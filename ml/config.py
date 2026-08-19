"""Configuration pour la prédiction de prix (ML)."""

# --- Source ---
PRODUCTS_CSV_PATH = "../scraper/data/processed/products.csv"

# --- Sortie ---
FEATURES_CSV_PATH = "data/features.csv"
MODEL_PATH = "data/price_model.pkl"
METRICS_PATH = "data/metrics.json"

# --- Colonne cible ---
TARGET_COLUMN = "price_tnd"

# --- Specs à extraire en valeurs numériques (texte -> nombre) ---
# Détection AUTOMATIQUE : toute colonne spec_* dont au moins ce pourcentage
# de valeurs non-vides contient un nombre est traitée comme numérique.
NUMERIC_DETECTION_THRESHOLD = 0.7

# --- Specs catégorielles (texte, peu de valeurs différentes) ---
# Toute colonne spec_* non-numérique avec au plus ce nombre de valeurs
# uniques est encodée en one-hot (ex: "Système d'exploitation": Android/iOS).
# Au-delà, la colonne est ignorée (trop de valeurs uniques pour généraliser,
# ex: des références produit spécifiques comme "i5-13420H").
CATEGORICAL_SPEC_MAX_CARDINALITY = 20

# --- Colonnes catégorielles à encoder ---
CATEGORICAL_COLUMNS = ["category_label", "brand"]

# --- Split train/test ---
TEST_SIZE = 0.2
RANDOM_STATE = 42  # fixe la graine aléatoire -> résultats reproductibles

# --- Modèles par catégorie ---
PER_CATEGORY_MODEL_PATH = "data/price_models_by_category.pkl"
PER_CATEGORY_METRICS_PATH = "data/metrics_by_category.json"
MIN_SAMPLES_PER_CATEGORY = 15  # en dessous, pas assez de données pour un modèle fiable
CV_FOLDS = 5  # nombre de plis pour la validation croisée