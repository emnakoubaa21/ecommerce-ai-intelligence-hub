"""
Divise le dataset Q&A en train/validation, et nettoie les champs internes
(product_name) qui ne doivent pas être vus par le script d'entraînement.

Usage: python split_dataset.py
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
    print(f"{len(examples)} exemples chargés depuis {config.RAW_QA_PATH}")

    # On retire "product_name" (gardé jusqu'ici uniquement pour l'audit) —
    # le format d'entraînement attend uniquement la clé "messages".
    clean_examples = [{"messages": ex["messages"]} for ex in examples]

    random.seed(config.RANDOM_STATE)
    random.shuffle(clean_examples)

    n_val = int(len(clean_examples) * config.VAL_RATIO)
    val_examples = clean_examples[:n_val]
    train_examples = clean_examples[n_val:]

    with open(config.TRAIN_PATH, "w", encoding="utf-8") as f:
        for ex in train_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    with open(config.VAL_PATH, "w", encoding="utf-8") as f:
        for ex in val_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"Train : {len(train_examples)} exemples -> {config.TRAIN_PATH}")
    print(f"Validation : {len(val_examples)} exemples -> {config.VAL_PATH}")


if __name__ == "__main__":
    main()
