"""
Convertit data/raw/products_raw.jsonl en un CSV propre et aplati,
prêt pour l'analyse ML/DL ou l'indexation FAISS.

Usage: python to_csv.py
"""
import json
from pathlib import Path

import pandas as pd

import config


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def flatten(row: dict) -> dict:
    flat = {
        "name": row.get("name"),
        "url": row.get("url"),
        "category_label": row.get("category_label"),
        "price_tnd": row.get("price_tnd"),
        "regular_price_tnd": row.get("regular_price_tnd"),
        "discount_percent": row.get("discount_percent"),
        "reference": row.get("reference"),
        "brand": row.get("brand"),
        "availability": row.get("availability"),
        "short_description": row.get("short_description"),
        "description": row.get("description"),
        "n_reviews": len(row.get("reviews", []) or []),
    }
    # Aplatit les specs (ex: "RAM", "Stockage", "Écran") en colonnes séparées
    for key, val in (row.get("specs") or {}).items():
        flat[f"spec_{key}"] = val
    return flat


def main():
    rows = load_jsonl(config.RAW_JSON_PATH)
    flat_rows = [flatten(r) for r in rows]
    df = pd.DataFrame(flat_rows)
    Path(config.PROCESSED_CSV_PATH).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.PROCESSED_CSV_PATH, index=False, encoding="utf-8")
    print(f"{len(df)} produits -> {config.PROCESSED_CSV_PATH}")


if __name__ == "__main__":
    main()