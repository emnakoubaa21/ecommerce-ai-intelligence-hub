"""
Scraper e-commerce (Tunisianet, catégorie Smartphone par défaut).

Usage:
    python scraper.py                 # scrape selon config.py
    python scraper.py --debug-url URL # affiche le HTML brut d'UNE page pour
                                       # t'aider à vérifier/adapter les sélecteurs CSS

Deux étapes :
1. scrape_listing_page()  -> pour chaque page de catégorie, récupère la liste
   des produits (nom, prix, lien, dispo, marque) directement visibles sur la page.
2. scrape_product_page()  -> pour chaque produit, va sur sa fiche détaillée pour
   récupérer la description complète, les caractéristiques techniques (tableau
   specs) et les avis clients si disponibles.

IMPORTANT : les sélecteurs CSS ci-dessous sont basés sur la structure classique
d'un thème PrestaShop. Si le site a un thème personnalisé, certains sélecteurs
peuvent ne rien retourner. Utilise `--debug-url` sur UN produit pour inspecter
le HTML réel et ajuster les sélecteurs marqués # ADAPTER SI BESOIN.
"""

import argparse
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": config.USER_AGENT})

# Limiteur de débit GLOBAL et thread-safe : garantit qu'on ne dépasse jamais
# MAX_REQUESTS_PER_SECOND requêtes/seconde, peu importe combien de threads
# tournent en parallèle. C'est ce qui remplace l'ancienne pause fixe par
# requête (time.sleep(REQUEST_DELAY_SECONDS)), tout en permettant la
# parallélisation en toute sécurité pour le serveur distant.
_rate_lock = threading.Lock()
_last_request_time = [0.0]
_min_interval = 1.0 / config.MAX_REQUESTS_PER_SECOND


def _wait_for_rate_limit():
    with _rate_lock:
        now = time.monotonic()
        elapsed = now - _last_request_time[0]
        if elapsed < _min_interval:
            time.sleep(_min_interval - elapsed)
        _last_request_time[0] = time.monotonic()


def fetch(url: str) -> BeautifulSoup | None:
    """Récupère une page avec retries + limiteur de débit global, retourne un objet BeautifulSoup."""
    for attempt in range(1, config.MAX_RETRIES + 1):
        try:
            _wait_for_rate_limit()
            resp = SESSION.get(url, timeout=config.TIMEOUT_SECONDS)
            resp.raise_for_status()
            return BeautifulSoup(resp.text, "html.parser")
        except requests.RequestException as e:
            log.warning(f"Tentative {attempt}/{config.MAX_RETRIES} échouée pour {url}: {e}")
            time.sleep(_min_interval * attempt)
    log.error(f"Abandon pour {url} après {config.MAX_RETRIES} tentatives.")
    return None


def clean_price(text: str) -> float | None:
    """'169,000 DT' -> 169.0 (float).
    Format tunisien/français : la virgule est le séparateur DÉCIMAL (ex: 169,000
    = cent soixante-neuf dinars, les 3 décimales sont les millimes).
    Approche robuste : au lieu d'essayer de deviner tous les types d'espaces
    possibles (normal, insécable \\xa0, fine insécable \\u202f...), on jette
    TOUT ce qui n'est pas un chiffre ou une virgule. Résultat identique quel
    que soit le caractère d'espacement utilisé par le site.
    """
    if not text:
        return None
    digits_and_comma = re.sub(r"[^\d,]", "", text)
    if not digits_and_comma:
        return None
    num = digits_and_comma.replace(",", ".", 1)  # seule la 1ère virgule = décimale
    num = num.replace(",", "")  # une éventuelle 2e virgule serait un résidu, on l'ignore
    try:
        return float(num)
    except ValueError:
        return None


def scrape_listing_page(soup: BeautifulSoup, base_url: str, seen_ids: set) -> list[dict]:
    """Extrait les produits visibles sur une page de listing/catégorie.
    seen_ids est un set PARTAGÉ entre tous les appels pour une même catégorie
    (persiste à travers les pages) — nécessaire car certains sites répètent la
    dernière page réelle quand on demande une page au-delà de la pagination
    disponible, ce qui créerait sinon des doublons entre pages."""
    products = []

    cards = soup.select("article.product-miniature, div.product-miniature")

    for card in cards:
        product_id = card.get("data-id-product")
        if product_id and product_id in seen_ids:
            continue
        if product_id:
            seen_ids.add(product_id)

        name_tag = card.select_one("h3.product-title a, h2.product-title a, .product-title a")
        price_tag = card.select_one(".price, span.price")
        regular_price_tag = card.select_one(".regular-price, span.regular-price")
        ref_tag = card.select_one(".product-reference, [id^='product-reference']")
        brand_tag = card.select_one("img.manufacturer-logo")
        availability_tag = card.select_one("span.in-stock, span.out-of-stock, .product-availability")
        short_desc_tag = card.select_one("div.descrip, [id^='product-description-short']")

        if not name_tag:
            continue

        name = name_tag.get_text(strip=True)
        product_url = urljoin(base_url, name_tag.get("href", ""))
        price = clean_price(price_tag.get_text(strip=True)) if price_tag else None
        regular_price = clean_price(regular_price_tag.get_text(strip=True)) if regular_price_tag else None
        reference = ref_tag.get_text(strip=True) if ref_tag else None
        brand = (brand_tag.get("alt") or brand_tag.get("title") or "").strip() if brand_tag else None
        availability = availability_tag.get_text(strip=True) if availability_tag else None
        short_description = short_desc_tag.get_text(" ", strip=True) if short_desc_tag else None

        # Réduction : uniquement si un prix barré existe ET qu'il est bien
        # supérieur au prix actuel (sécurité contre une éventuelle inversion)
        discount_percent = None
        if regular_price and price and regular_price > price:
            discount_percent = round((1 - price / regular_price) * 100, 1)

        products.append({
            "name": name,
            "url": product_url,
            "price_tnd": price,
            "regular_price_tnd": regular_price,
            "discount_percent": discount_percent,
            "reference": reference,
            "brand": brand,
            "availability": availability,
            "short_description": short_description,
        })

    return products


def scrape_product_page(url: str) -> dict:
    """Va sur la fiche produit détaillée pour récupérer description + specs + avis."""
    soup = fetch(url)
    if soup is None:
        return {}

    # Description longue (souvent vide pour les produits d'entrée de gamme —
    # dans ce cas on garde None, et scrape_listing_page fournit déjà une
    # description courte en fallback)
    desc_tag = soup.select_one("#description, .product-description")
    description = desc_tag.get_text(" ", strip=True) if desc_tag else None
    description = description or None  # "" -> None si le tag existe mais est vide

    # Tableau de caractéristiques techniques : structure réelle = <dl class="data-sheet">
    # avec des paires <dt>Nom de la carac</dt><dd>Valeur</dd>, PAS un <table>
    specs = {}
    specs_container = soup.select_one("dl.data-sheet, .data-sheet, .product-features")
    if specs_container:
        keys = specs_container.select("dt")
        values = specs_container.select("dd")
        for key_tag, val_tag in zip(keys, values):
            key = key_tag.get_text(strip=True)
            val = val_tag.get_text(strip=True)
            if key:
                specs[key] = val

    # ADAPTER SI BESOIN : avis clients (si le module d'avis est activé sur le site)
    reviews = []
    for rev in soup.select(".comment, .review-item"):
        rating_tag = rev.select_one(".star-content, .rating")
        text_tag = rev.select_one(".comment-content, .review-content, p")
        reviews.append({
            "rating": rating_tag.get_text(strip=True) if rating_tag else None,
            "text": text_tag.get_text(strip=True) if text_tag else None,
        })

    # Prix en fallback : si le prix n'a pas pu être extrait depuis la page listing
    # (rare, mais peut arriver), on retente ici sur la fiche produit détaillée —
    # même sélecteur, car ce thème PrestaShop l'utilise aussi sur cette page.
    price_tag = soup.select_one(".price, span.price")
    detail_price = clean_price(price_tag.get_text(strip=True)) if price_tag else None

    return {
        "description": description,
        "specs": specs,
        "reviews": reviews,
        "detail_price_tnd": detail_price,
    }


def run():
    Path(config.RAW_JSON_PATH).parent.mkdir(parents=True, exist_ok=True)

    total_count = 0
    n_dropped = 0

    with open(config.RAW_JSON_PATH, "w", encoding="utf-8") as out_f:
        for cat in config.CATEGORIES:
            label, url = cat["label"], cat["url"]
            log.info(f"=== Catégorie: {label} ===")
            page = 1
            seen_ids = set()  # persiste pour toute la catégorie, à travers les pages

            while True:
                if config.MAX_PAGES and page > config.MAX_PAGES:
                    break

                page_url = url if page == 1 else f"{url}?page={page}"
                log.info(f"Scraping page {page}: {page_url}")
                soup = fetch(page_url)
                if soup is None:
                    break

                products = scrape_listing_page(soup, page_url, seen_ids)
                if not products:
                    log.info("Aucun produit NOUVEAU trouvé sur cette page — fin de la pagination "
                             "(dernière page atteinte, ou le site répète la dernière page réelle).")
                    break

                for p in products:
                    p["category_label"] = label

                if config.SCRAPE_PRODUCT_DETAILS:
                    # Fiches produit récupérées EN PARALLÈLE (jusqu'à MAX_WORKERS
                    # simultanément), le débit global reste contrôlé par le rate
                    # limiter dans fetch() — pas de risque de surcharger le site.
                    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as executor:
                        future_to_product = {
                            executor.submit(scrape_product_page, p["url"]): p
                            for p in products
                        }
                        for future in as_completed(future_to_product):
                            p = future_to_product[future]
                            log.info(f"  -> fiche produit: {p['name']}")
                            details = future.result()
                            if p.get("price_tnd") is None and details.get("detail_price_tnd") is not None:
                                p["price_tnd"] = details["detail_price_tnd"]
                            details.pop("detail_price_tnd", None)
                            p.update(details)

                # L'écriture dans le fichier reste ici, dans le thread principal,
                # APRÈS que tous les threads aient fini — évite tout risque
                # d'écriture concurrente corrompue sur le même fichier.
                for p in products:

                    # Garantit zéro produit sans prix dans le dataset final : on
                    # exclut plutôt que de laisser un NaN incohérent.
                    if p.get("price_tnd") is None:
                        n_dropped += 1
                        log.warning(f"  -> produit ignoré (aucun prix trouvé, ni listing ni fiche): {p['name']}")
                        continue

                    out_f.write(json.dumps(p, ensure_ascii=False) + "\n")
                    total_count += 1

                page += 1

    log.info(f"Terminé. {total_count} produits collectés sur {len(config.CATEGORIES)} catégories -> {config.RAW_JSON_PATH}")
    if n_dropped:
        log.info(f"({n_dropped} produits ignorés car aucun prix n'a pu être trouvé, ni sur le listing ni sur la fiche détaillée)")


CANDIDATE_CARD_SELECTORS = [
    "article.product-miniature",
    "div.product-miniature",
    ".js-product-miniature",
    ".product-miniature",
    "li.product",
    "div.product",
    ".ajax_block_product",
    ".product-container",
    "[data-id-product]",
]


def debug_page(url: str):
    """Diagnostique une page : teste plusieurs sélecteurs candidats pour trouver
    lequel matche vraiment les fiches produit sur CE site, et sauvegarde le HTML
    complet dans un fichier pour inspection manuelle (le terminal tronque trop)."""
    resp = SESSION.get(url, timeout=config.TIMEOUT_SECONDS)
    resp.raise_for_status()
    html = resp.text
    soup = BeautifulSoup(html, "html.parser")

    # 1. Sauvegarde le HTML complet — ouvrable dans un navigateur ou un éditeur,
    #    avec Ctrl+F pour chercher "product", "price", etc.
    debug_path = Path("debug_page.html")
    debug_path.write_text(html, encoding="utf-8")
    print(f"HTML complet sauvegardé dans : {debug_path.resolve()}")
    print(f"   -> ouvre-le dans ton navigateur ou VS Code pour l'inspecter.\n")

    # 2. Teste chaque sélecteur candidat et compte les correspondances
    print("=== Test des sélecteurs candidats pour les fiches produit ===")
    best_selector = None
    for sel in CANDIDATE_CARD_SELECTORS:
        matches = soup.select(sel)
        marker = " <-- des résultats !" if matches else ""
        print(f"  {sel:35s} -> {len(matches)} élément(s){marker}")
        if matches and best_selector is None:
            best_selector = sel

    # 3. Si un sélecteur a matché, cherche dans CETTE fiche les éléments
    #    pertinents (prix, dispo, marque, référence) au lieu de dumper tout
    #    le HTML brut (souvent trop long pour être lisible dans le terminal)
    if best_selector:
        card = soup.select(best_selector)[0]
        print(f"\n=== Analyse d'une fiche produit trouvée avec '{best_selector}' ===")

        for keyword in ["price", "avail", "brand", "manufacturer", "reference", "stock"]:
            print(f"\n-- éléments dont la classe contient '{keyword}' --")
            found_any = False
            for tag in card.find_all(class_=True):
                classes = tag.get("class", [])
                if any(keyword in c.lower() for c in classes):
                    text = tag.get_text(strip=True)[:80]
                    print(f"  <{tag.name} class=\"{' '.join(classes)}\"> -> \"{text}\"")
                    found_any = True
            if not found_any:
                print("  (rien trouvé)")
    else:
        # 4. Sinon, liste toutes les classes CSS contenant "product" trouvées
        #    sur la page entière, pour t'aider à repérer le bon nom
        print("\nAucun sélecteur candidat n'a matché. Voici les classes CSS")
        print("contenant 'product' trouvées sur la page (pour repérer la bonne) :")
        classes = set()
        for tag in soup.find_all(class_=True):
            for cls in tag.get("class", []):
                if "product" in cls.lower():
                    classes.add(cls)
        for c in sorted(classes):
            print(f"  .{c}")


CANDIDATE_DESC_SELECTORS = [
    "#description", ".product-description", "#idTab1", ".product-information",
    "#description_full", "div.rte", ".product-tab-content",
]
CANDIDATE_SPEC_TABLE_SELECTORS = [
    "table.data-sheet", ".product-features", "#product-details",
    ".data-sheet", "table.table-data-sheet", "dl.data-sheet",
]
CANDIDATE_REVIEW_SELECTORS = [
    ".comment", ".review-item", "#idTab2", ".product-comments",
    ".comments-list", "[data-comment-id]",
]


def debug_product_page(url: str):
    """Comme debug_page(), mais pour UNE fiche produit : teste les sélecteurs
    candidats pour description / tableau de specs / avis clients."""
    resp = SESSION.get(url, timeout=config.TIMEOUT_SECONDS)
    resp.raise_for_status()
    html = resp.text
    soup = BeautifulSoup(html, "html.parser")

    debug_path = Path("debug_product_page.html")
    debug_path.write_text(html, encoding="utf-8")
    print(f"HTML complet sauvegardé dans : {debug_path.resolve()}\n")

    print("=== Sélecteurs candidats pour la DESCRIPTION ===")
    for sel in CANDIDATE_DESC_SELECTORS:
        el = soup.select_one(sel)
        if el:
            preview = el.get_text(" ", strip=True)[:100]
            print(f"  {sel:30s} -> TROUVÉ : \"{preview}\"")
        else:
            print(f"  {sel:30s} -> (rien)")

    print("\n=== Sélecteurs candidats pour le TABLEAU DE SPECS ===")
    for sel in CANDIDATE_SPEC_TABLE_SELECTORS:
        el = soup.select_one(sel)
        if el:
            rows = el.select("tr") or el.select("dt, dd")
            print(f"  {sel:30s} -> TROUVÉ, {len(rows)} lignes à l'intérieur")
        else:
            print(f"  {sel:30s} -> (rien)")

    print("\n=== Sélecteurs candidats pour les AVIS ===")
    for sel in CANDIDATE_REVIEW_SELECTORS:
        matches = soup.select(sel)
        print(f"  {sel:30s} -> {len(matches)} élément(s)")

    print("\n=== Classes CSS pertinentes trouvées sur la page (pour repérer les bonnes) ===")
    keywords = ["descri", "spec", "feature", "carac", "avis", "comment", "review", "tab"]
    classes = set()
    for tag in soup.find_all(class_=True):
        for cls in tag.get("class", []):
            if any(k in cls.lower() for k in keywords):
                classes.add(cls)
    for c in sorted(classes):
        print(f"  .{c}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug-url", help="Diagnostique une page CATÉGORIE pour trouver les bons sélecteurs CSS")
    parser.add_argument("--debug-product-url", help="Diagnostique une page PRODUIT pour trouver description/specs/avis")
    args = parser.parse_args()

    if args.debug_url:
        debug_page(args.debug_url)
    elif args.debug_product_url:
        debug_product_page(args.debug_product_url)
    else:
        run()