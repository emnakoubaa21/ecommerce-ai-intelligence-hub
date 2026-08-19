"""
Audit du dataset Q&A généré : vérifie des statistiques de qualité objectives
sur data/qa_dataset_raw.jsonl (déjà filtré pendant la génération), et affiche
un échantillon aléatoire pour une relecture humaine rapide.

Usage: python audit_dataset.py
"""
import json
import random

import config


def load_dataset(path: str) -> list[dict]:
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def main():
    examples = load_dataset(config.RAW_QA_PATH)
    print(f"=== Statistiques générales ===")
    print(f"Total d'exemples : {len(examples)}")

    products = set(ex["product_name"] for ex in examples)
    print(f"Produits distincts couverts : {len(products)}")
    print(f"Moyenne de questions par produit : {len(examples) / len(products):.1f}")

    # --- Doublons exacts de paires question/réponse ---
    seen = set()
    duplicates = 0
    for ex in examples:
        key = (ex["messages"][1]["content"], ex["messages"][2]["content"])
        if key in seen:
            duplicates += 1
        seen.add(key)
    print(f"\nPaires Q&R exactement dupliquées : {duplicates}")

    # --- Réponses suspicieusement courtes (souvent signe de réponse vide/coupée) ---
    short_answers = [ex for ex in examples if len(ex["messages"][2]["content"]) < 15]
    print(f"Réponses très courtes (<15 caractères) : {len(short_answers)}")
    if short_answers:
        print("  Exemples :")
        for ex in short_answers[:5]:
            print(f"    - \"{ex['messages'][2]['content']}\" (produit: {ex['product_name']})")

    # --- Longueur moyenne ---
    avg_q_len = sum(len(ex["messages"][1]["content"]) for ex in examples) / len(examples)
    avg_a_len = sum(len(ex["messages"][2]["content"]) for ex in examples) / len(examples)
    print(f"\nLongueur moyenne question : {avg_q_len:.0f} caractères")
    print(f"Longueur moyenne réponse  : {avg_a_len:.0f} caractères")

    # --- Diversité des questions (proportion de questions uniques) ---
    unique_questions = len(set(ex["messages"][1]["content"] for ex in examples))
    print(f"\nQuestions uniques (texte exact) : {unique_questions}/{len(examples)} "
          f"({100 * unique_questions / len(examples):.1f}%)")

    # --- Échantillon aléatoire pour relecture humaine ---
    print(f"\n=== Échantillon aléatoire de 15 exemples (pour relecture manuelle) ===")
    random.seed(42)
    sample = random.sample(examples, min(15, len(examples)))
    for ex in sample:
        print(f"\nProduit : {ex['product_name']}")
        print(f"  Q: {ex['messages'][1]['content']}")
        print(f"  R: {ex['messages'][2]['content']}")


if __name__ == "__main__":
    main()
