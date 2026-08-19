"""
Pose une question en langage naturel, récupère les produits les plus pertinents
via FAISS, puis génère une réponse avec l'API Mistral qui s'appuie sur ces produits.

Prérequis : la variable d'environnement MISTRAL_API_KEY doit être définie.
(Clé gratuite sur https://console.mistral.ai)
Windows (PowerShell) :  $env:MISTRAL_API_KEY = "ta-cle-ici"
Mac/Linux            :  export MISTRAL_API_KEY="ta-cle-ici"

Usage:
    python query.py "Quel est le smartphone Samsung le moins cher ?"
"""
import json
import sys

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import config


def load_documents_by_id(path: str) -> dict:
    """Charge tous les documents et les indexe par doc_id pour un accès rapide."""
    docs_by_id = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                doc = json.loads(line)
                docs_by_id[doc["doc_id"]] = doc
    return docs_by_id


def search(question: str, model: SentenceTransformer, index, doc_ids: list, top_k: int) -> list[dict]:
    """Embedde la question et retrouve les top_k documents les plus similaires."""
    query_embedding = model.encode([question], normalize_embeddings=True)
    query_embedding = np.asarray(query_embedding, dtype="float32")

    scores, indices = index.search(query_embedding, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:  # FAISS retourne -1 si moins de top_k résultats existent
            continue
        results.append({"doc_id": doc_ids[idx], "score": float(score)})
    return results


def build_context(results: list[dict], docs_by_id: dict) -> str:
    """Assemble le texte des documents retrouvés en un contexte pour le LLM."""
    blocks = []
    for i, r in enumerate(results, start=1):
        doc = docs_by_id[r["doc_id"]]
        blocks.append(f"[Produit {i}] (score de pertinence: {r['score']:.2f})\n{doc['text']}\nURL: {doc['metadata']['url']}")
    return "\n\n".join(blocks)


def generate_answer(question: str, context: str) -> str:
    """Appelle l'API Mistral pour générer une réponse basée sur le contexte retrouvé."""
    import os

    from mistralai.client import Mistral

    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Variable d'environnement MISTRAL_API_KEY manquante. "
            "Récupère une clé gratuite sur https://console.mistral.ai puis définis-la."
        )

    client = Mistral(api_key=api_key)

    system_prompt = (
        "Tu es un assistant e-commerce. Réponds à la question du client en te basant "
        "UNIQUEMENT sur les produits fournis ci-dessous. Si aucun produit ne correspond "
        "vraiment à la demande, dis-le clairement plutôt que d'inventer. Cite le nom "
        "exact des produits que tu recommandes, et leur prix."
    )

    response = client.chat.complete(
        model=config.GENERATION_MODEL,
        max_tokens=config.MAX_TOKENS,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Produits disponibles :\n\n{context}\n\nQuestion du client : {question}"},
        ],
    )
    return response.choices[0].message.content


def main():
    if len(sys.argv) < 2:
        print('Usage: python query.py "ta question ici"')
        sys.exit(1)

    question = sys.argv[1]

    print("Chargement de l'index et des documents...")
    index = faiss.read_index(config.FAISS_INDEX_PATH)
    with open(config.FAISS_IDS_PATH, encoding="utf-8") as f:
        doc_ids = json.load(f)
    docs_by_id = load_documents_by_id(config.DOCUMENTS_PATH)

    print(f"Chargement du modèle d'embedding '{config.EMBEDDING_MODEL_NAME}' ...")
    model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)

    print(f"\nRecherche pour : \"{question}\"")
    results = search(question, model, index, doc_ids, config.TOP_K)

    print(f"\n=== {len(results)} produits retrouvés ===")
    for r in results:
        doc = docs_by_id[r["doc_id"]]
        print(f"  [{r['score']:.2f}] {doc['metadata']['name']} — {doc['metadata']['price_tnd']} DT")

    context = build_context(results, docs_by_id)

    print("\n=== Génération de la réponse (API Mistral) ===")
    answer = generate_answer(question, context)
    print(f"\n{answer}")


if __name__ == "__main__":
    main()
