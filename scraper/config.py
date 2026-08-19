"""
Configuration du scraper e-commerce.
Modifie les valeurs ici pour changer la cible, le rythme, ou les chemins de sortie.
"""

# --- Cible ---
# Une ou plusieurs catégories à scraper. Le scraper détecte automatiquement
# la pagination (?page=2, ?page=3, ...) pour chacune.
# Chaque entrée a un "label" (utile pour analyser/filtrer les données ensuite)
# et une "url" de départ (page 1 de la catégorie).
CATEGORIES = [
    {"label": "smartphones", "url": "https://www.tunisianet.com.tn/596-smartphone-tunisie"},
    {"label": "ordinateurs_portables", "url": "https://www.tunisianet.com.tn/301-pc-portable-tunisie"},
    {"label": "electromenager", "url": "https://www.tunisianet.com.tn/521-electromenager-tunisie"},
    {"label": "casques_ecouteurs", "url": "https://www.tunisianet.com.tn/338-casque-ecouteurs"},
    {"label": "climatisation", "url": "https://www.tunisianet.com.tn/457-climatiseur-tunisie-chaud-froid"},
    {"label": "bureautique", "url": "https://www.tunisianet.com.tn/450-fourniture-bureautique-tunisie"},
    # Ajoute d'autres catégories ici si besoin.
]

# Nombre max de pages de listing à parcourir PAR catégorie (None = tout parcourir)
MAX_PAGES = 20

# --- Politesse / éthique du scraping ---
# Le robots.txt de tunisianet.com.tn n'interdit pas les pages produits/catégories
# pour les robots génériques (vérifié le 2026-08-07). On reste quand même prudent :
MAX_WORKERS = 5              # nombre de requêtes en parallèle (fiches produit)
MAX_REQUESTS_PER_SECOND = 3  # débit global maximum, TOUS threads confondus
MAX_RETRIES = 3               # nombre de tentatives en cas d'erreur réseau
TIMEOUT_SECONDS = 15

# Identifie clairement le bot (bonne pratique, recommandé même quand ce n'est
# pas strictement exigé par le robots.txt)
USER_AGENT = (
    "EcommerceAIProjectBot/0.1 (usage academique/portfolio; "
    "contact: TON_EMAIL@example.com)"
)

# --- Sortie ---
RAW_JSON_PATH = "data/raw/products_raw.jsonl"   # un produit par ligne (JSON Lines)
PROCESSED_CSV_PATH = "data/processed/products.csv"

# --- Scraping des pages produit (specs détaillées) ---
SCRAPE_PRODUCT_DETAILS = True   # False = on s'arrête à la page de listing (plus rapide)