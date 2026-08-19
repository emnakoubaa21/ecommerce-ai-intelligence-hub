"""
Construit l'index FAISS à partir de data/rag/documents.jsonl.

Étapes :
1. Charge tous les documents texte préparés par prepare_documents.py
2. Les transforme en vecteurs (embeddings) avec un modèle multilingue
3. Construit un index FAISS pour la recherche par similarité
4. Sauvegarde l'index + la correspondance position -> doc_id sur disque

Usage: python build_index.py

Note : le premier lancement télécharge le modèle d'embedding (~470 Mo) depuis
HuggingFace — nécessite une connexion internet la première fois seulement,
il est ensuite mis en cache localement.
"""
import json

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import config


def load_documents(path: str) -> list[dict]:
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs


def main():
    print(f"Chargement des documents depuis {config.DOCUMENTS_PATH} ...")
    docs = load_documents(config.DOCUMENTS_PATH)
    texts = [d["text"] for d in docs]
    doc_ids = [d["doc_id"] for d in docs]
    print(f"{len(docs)} documents chargés.")

    print(f"Chargement du modèle d'embedding '{config.EMBEDDING_MODEL_NAME}' ...")
    print("(peut prendre 1-2 minutes au premier lancement, le temps de télécharger le modèle)")
    model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)

    print("Calcul des embeddings (peut prendre quelques minutes selon ton CPU)...")
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        normalize_embeddings=True,  # essentiel : permet d'utiliser la similarité cosinus via un produit scalaire
        batch_size=32,
    )
    embeddings = np.asarray(embeddings, dtype="float32")

    dimension = embeddings.shape[1]
    print(f"Embeddings calculés : {embeddings.shape[0]} vecteurs de dimension {dimension}")

    # IndexFlatIP = recherche exacte par produit scalaire (Inner Product).
    # Combiné à des embeddings normalisés, produit scalaire = similarité cosinus.
    # "Flat" = pas d'approximation, exact mais O(n) par recherche — largement
    # suffisant jusqu'à plusieurs dizaines de milliers de documents.
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    print(f"Index FAISS construit : {index.ntotal} vecteurs indexés.")

    faiss.write_index(index, config.FAISS_INDEX_PATH)
    with open(config.FAISS_IDS_PATH, "w", encoding="utf-8") as f:
        json.dump(doc_ids, f)

    print(f"Index sauvegardé -> {config.FAISS_INDEX_PATH}")
    print(f"Mapping des ids sauvegardé -> {config.FAISS_IDS_PATH}")


if __name__ == "__main__":
    main()
