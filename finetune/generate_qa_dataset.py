"""
Génère un dataset de paires question/réponse variées et naturelles pour le
fine-tuning, en utilisant l'API Mistral pour la génération — mais ancré
strictement sur les VRAIES données de chaque produit (prix, specs,
description), pour que le modèle apprenne des faits corrects.

Usage: python generate_qa_dataset.py
"""
import json
import logging
import os
import random
import re
import threading
import time
from pathlib import Path

import pandas as pd
from mistralai.client import Mistral

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# --- Limiteur de débit global, même principe que dans le scraper ---
_rate_lock = threading.Lock()
_last_call_time = [0.0]
_min_interval = 1.0 / config.MAX_REQUESTS_PER_SECOND


def _wait_for_rate_limit():
    with _rate_lock:
        now = time.monotonic()
        elapsed = now - _last_call_time[0]
        if elapsed < _min_interval:
            time.sleep(_min_interval - elapsed)
        _last_call_time[0] = time.monotonic()


def clean_spec_value(value: str) -> str:
    """Retire les mentions marketing ambiguës type 'Extensible jusqu'à 4Go' qui
    accompagnent souvent la RAM sur les smartphones d'entrée de gamme — cette
    formulation est trompeuse (elle ne parle PAS d'extension de stockage, mais
    d'une technique marketing d'utilisation du stockage comme RAM virtuelle) et
    fait régulièrement confondre RAM et stockage lors de la génération. On ne
    garde que la valeur de base, sans ambiguïté."""
    if not isinstance(value, str):
        return value
    return re.sub(r"\s*extensible.*$", "", value, flags=re.IGNORECASE).strip()


def build_product_context(row: pd.Series) -> str:
    """Résume les vraies infos du produit, pour ancrer la génération sur des faits."""
    parts = [f"Nom : {row['name']}"]
    if pd.notna(row.get("brand")):
        parts.append(f"Marque : {row['brand']}")
    if pd.notna(row.get("category_label")):
        parts.append(f"Catégorie : {row['category_label']}")
    parts.append(f"Prix : {row['price_tnd']} DT")
    if pd.notna(row.get("discount_percent")):
        parts.append(f"En promotion : -{row['discount_percent']}% (prix initial {row['regular_price_tnd']} DT)")
    if pd.notna(row.get("availability")):
        parts.append(f"Disponibilité : {row['availability']}")
    desc = row.get("description") if pd.notna(row.get("description")) else row.get("short_description")
    if pd.notna(desc):
        parts.append(f"Description : {desc}")
    for col in row.index:
        if col.startswith("spec_") and pd.notna(row[col]):
            parts.append(f"{col.replace('spec_', '')} : {clean_spec_value(str(row[col]))}")
    return "\n".join(parts)


GENERATION_PROMPT_TEMPLATE = """Voici les informations réelles d'un produit e-commerce :

{context}

Génère exactement {n} paires question/réponse NATURELLES et VARIÉES qu'un client \
pourrait poser sur ce produit (prix, disponibilité, caractéristiques, comparaison, \
conseil d'achat...). Varie le style et la formulation entre les questions.

RÈGLES STRICTES :
- Les réponses doivent utiliser UNIQUEMENT les informations fournies ci-dessus, \
sans jamais inventer un chiffre, une caractéristique ou un fait absent.
- Attention à ne PAS confondre des caractéristiques différentes même si elles se \
ressemblent : la RAM (mémoire vive, pour la fluidité) et le stockage/mémoire \
interne (pour les fichiers/photos/apps) sont deux choses DIFFÉRENTES — ne dis \
jamais que l'une peut être "étendue grâce à" l'autre, ce sont des composants \
distincts. Si une caractéristique n'est pas clairement donnée, ne réponds pas \
dessus plutôt que de deviner.
- NE GÉNÈRE AUCUNE question sur une fonctionnalité qui n'est PAS explicitement \
listée dans les informations ci-dessus (ex : carte microSD, résistance à l'eau, \
recharge sans fil, etc.) — même si cette fonctionnalité est courante sur ce \
type de produit en général. Un smartphone similaire pourrait avoir une carte SD, \
mais si ce n'est pas mentionné ICI, n'en parle simplement pas. Préfère générer \
une question sur une caractéristique réellement listée plutôt que de risquer \
d'inventer.
- Réponds UNIQUEMENT avec un tableau JSON valide, sans texte avant ou après, \
au format : [{{"question": "...", "answer": "..."}}, ...]
"""


RISKY_FEATURE_KEYWORDS = [
    "carte sd", "microsd", "micro sd", "étanche", "résistant à l'eau", "waterproof",
    "ip68", "ip67", "ip54", "sans fil", "wifi", "bluetooth", "nfc",
    "empreinte digitale", "reconnaissance faciale", "gps", "usb-c", "type-c",
    "jack", "double sim", "zoom optique", "stabilisation", "charge rapide",
    "fast charge", "recharge sans fil",
]


def validate_qa_pair(answer: str, context: str) -> tuple[bool, str]:
    """Vérifie MÉCANIQUEMENT (pas juste par confiance dans le prompt) que la
    réponse générée est bien ancrée dans le contexte fourni. Retourne
    (valide, raison_du_rejet_si_invalide)."""
    context_lower = context.lower()
    answer_lower = answer.lower()

    # 1. Mots-clés de fonctionnalités souvent hallucinées par les LLM sur les
    # smartphones : si mentionnés dans la réponse mais absents du contexte,
    # c'est très probablement une invention.
    for kw in RISKY_FEATURE_KEYWORDS:
        if kw in answer_lower and kw not in context_lower:
            return False, f"mentionne '{kw}' absent du contexte"

    # 2. Ancrage numérique : tout nombre cité dans la réponse doit apparaître
    # quelque part dans le contexte source (prix, specs...). Un nombre inventé
    # (mauvais prix, mauvaise capacité...) est une hallucination classique.
    answer_numbers = set(re.findall(r"\d+[.,]?\d*", answer))
    context_numbers = set(re.findall(r"\d+[.,]?\d*", context))
    ungrounded = answer_numbers - context_numbers
    if ungrounded:
        return False, f"nombre(s) non présents dans le contexte : {ungrounded}"

    return True, ""


def generate_qa_for_product(client: Mistral, row: pd.Series) -> list[dict]:
    context = build_product_context(row)
    prompt = GENERATION_PROMPT_TEMPLATE.format(context=context, n=config.QUESTIONS_PER_PRODUCT)

    for attempt in range(1, config.MAX_RETRIES + 1):
        try:
            _wait_for_rate_limit()
            response = client.chat.complete(
                model=config.GENERATION_MODEL,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.choices[0].message.content.strip()

            # Nettoyage défensif : parfois le modèle ajoute ```json ... ``` autour
            if text.startswith("```"):
                text = text.strip("`")
                text = text.replace("json\n", "", 1) if text.startswith("json\n") else text

            qa_pairs = json.loads(text)
            if isinstance(qa_pairs, dict) and "pairs" in qa_pairs:
                qa_pairs = qa_pairs["pairs"]  # au cas où le modèle enveloppe dans un objet

            valid_pairs = [
                p for p in qa_pairs
                if isinstance(p, dict) and "question" in p and "answer" in p
            ]

            # Filtre de vérification mécanique : rejette toute paire dont la
            # réponse contient un fait non ancré dans le contexte, même si le
            # JSON est bien formé — le format correct ne garantit pas le contenu.
            checked_pairs = []
            for p in valid_pairs:
                is_valid, reason = validate_qa_pair(p["answer"], context)
                if is_valid:
                    checked_pairs.append(p)
                else:
                    log.warning(f"  -> paire rejetée pour '{row['name']}' ({reason}) : "
                                f"\"{p['answer'][:80]}...\"")

            if checked_pairs:
                return checked_pairs

        except (json.JSONDecodeError, KeyError, IndexError, AttributeError) as e:
            log.warning(f"Tentative {attempt}/{config.MAX_RETRIES} — réponse mal formée pour "
                        f"'{row['name']}': {e}")
        except Exception as e:
            log.warning(f"Tentative {attempt}/{config.MAX_RETRIES} — erreur API pour "
                        f"'{row['name']}': {e}")
            time.sleep(2 * attempt)

    log.error(f"Abandon pour '{row['name']}' après {config.MAX_RETRIES} tentatives.")
    return []


def main():
    df = pd.read_csv(config.PRODUCTS_CSV_PATH)
    if config.LIMIT_PRODUCTS:
        df = df.head(config.LIMIT_PRODUCTS)
    log.info(f"{len(df)} produits chargés depuis {config.PRODUCTS_CSV_PATH}")

    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])

    total_pairs = 0
    Path(config.RAW_QA_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(config.RAW_QA_PATH, "w", encoding="utf-8") as out_f:
        for i, (_, row) in enumerate(df.iterrows(), start=1):
            log.info(f"[{i}/{len(df)}] Génération pour : {row['name']}")
            qa_pairs = generate_qa_for_product(client, row)

            for pair in qa_pairs:
                example = {
                    "messages": [
                        {"role": "system", "content": config.SYSTEM_PROMPT},
                        {"role": "user", "content": pair["question"]},
                        {"role": "assistant", "content": pair["answer"]},
                    ],
                    "product_name": row["name"],  # gardé pour audit, retiré avant l'entraînement
                }
                out_f.write(json.dumps(example, ensure_ascii=False) + "\n")
                total_pairs += 1

    log.info(f"Terminé. {total_pairs} paires Q&A générées -> {config.RAW_QA_PATH}")


if __name__ == "__main__":
    main()