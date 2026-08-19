"""
Transforme data/processed/products.csv en documents texte prêts à indexer.

Chaque produit devient UN document texte cohérent (nom + catégorie + marque +
prix + description + specs disponibles), avec des métadonnées associées
(pour pouvoir retrouver le produit d'origine après la recherche).

Usage: python prepare_documents.py
"""
import json
from pathlib import Path

import pandas as pd

import config


def build_document_text(row: pd.Series) -> str:
    """Construit un texte cohérent et lisible à partir d'une ligne produit.
    C'est CE texte qui sera transformé en embedding et indexé dans FAISS —
    il doit contenir toute l'information utile à la recherche, en langage
    naturel (pas juste une liste de champs bruts)."""
    parts = []

    parts.append(row["name"])

    if pd.notna(row.get("category_label")):
        parts.append(f"Catégorie : {row['category_label'].replace('_', ' ')}")

    if pd.notna(row.get("brand")):
        parts.append(f"Marque : {row['brand']}")

    if pd.notna(row.get("price_tnd")):
        if pd.notna(row.get("discount_percent")) and pd.notna(row.get("regular_price_tnd")):
            parts.append(
                f"Prix : {row['price_tnd']} DT (en promotion, -{row['discount_percent']}% "
                f"par rapport au prix initial de {row['regular_price_tnd']} DT)"
            )
        else:
            parts.append(f"Prix : {row['price_tnd']} DT")

    if pd.notna(row.get("availability")):
        parts.append(f"Disponibilité : {row['availability']}")

    # Description : on préfère la longue si elle existe, sinon la courte
    desc = row.get("description") if pd.notna(row.get("description")) else row.get("short_description")
    if pd.notna(desc):
        parts.append(f"Description : {desc}")

    # Toutes les colonnes spec_* non vides, remises en phrases lisibles
    spec_parts = []
    for col in row.index:
        if col.startswith("spec_") and pd.notna(row[col]):
            spec_name = col.replace("spec_", "").replace("_", " ")
            spec_parts.append(f"{spec_name} : {row[col]}")
    if spec_parts:
        parts.append("Caractéristiques techniques : " + " | ".join(spec_parts))

    return "\n".join(parts)


def main():
    df = pd.read_csv(config.PRODUCTS_CSV_PATH)

    Path(config.DOCUMENTS_PATH).parent.mkdir(parents=True, exist_ok=True)

    n_written = 0
    with open(config.DOCUMENTS_PATH, "w", encoding="utf-8") as out_f:
        for idx, row in df.iterrows():
            doc = {
                "doc_id": idx,                       # identifiant unique = numéro de ligne
                "text": build_document_text(row),     # le texte qui sera indexé
                "metadata": {                         # infos gardées pour l'affichage final
                    "name": row.get("name"),
                    "url": row.get("url"),
                    "category_label": row.get("category_label"),
                    "brand": row.get("brand"),
                    "price_tnd": row.get("price_tnd"),
                    "availability": row.get("availability"),
                },
            }
            out_f.write(json.dumps(doc, ensure_ascii=False, default=str) + "\n")
            n_written += 1

    print(f"{n_written} documents préparés -> {config.DOCUMENTS_PATH}")
    print("\n--- Exemple de document généré (le premier) ---")
    print(build_document_text(df.iloc[0]))


if __name__ == "__main__":
    main()