"""
Service RAG pour l'API — même logique que rag/query.py, mais restructurée
en classe pour charger le modèle d'embedding et l'index FAISS UNE SEULE FOIS
au démarrage de l'application, plutôt qu'à chaque requête (ce qui serait
beaucoup trop lent : recharger un modèle d'embedding prend plusieurs
secondes, inacceptable pour une API qui doit répondre en temps réel).
"""
import json
import logging
import os

from app import config

log = logging.getLogger(__name__)


class RAGService:
    def __init__(self):
        self.model = None  # sera un SentenceTransformer, importé paresseusement dans load()
        self.index = None
        self.doc_ids: list = []
        self.docs_by_id: dict = {}
        self.ready = False

    def load(self):
        """Charge le modèle d'embedding, l'index FAISS et les documents.
        Appelé une fois au démarrage de l'API (voir main.py, évènement startup).
        Les imports lourds (faiss, sentence_transformers) sont faits ICI plutôt
        qu'en haut du fichier, pour que le reste du module reste importable
        sans ces dépendances (utile pour les tests, par exemple)."""
        import faiss
        from sentence_transformers import SentenceTransformer

        log.info("Chargement du service RAG...")

        self.index = faiss.read_index(config.FAISS_INDEX_PATH)

        with open(config.FAISS_IDS_PATH, encoding="utf-8") as f:
            self.doc_ids = json.load(f)

        self.docs_by_id = {}
        with open(config.DOCUMENTS_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    doc = json.loads(line)
                    self.docs_by_id[doc["doc_id"]] = doc

        self.model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)

        self.ready = True
        log.info(f"Service RAG prêt : {len(self.doc_ids)} documents indexés.")

    def search(self, question: str, top_k: int) -> list[dict]:
        import numpy as np

        if not self.ready:
            raise RuntimeError("Le service RAG n'est pas encore prêt.")

        query_embedding = self.model.encode([question], normalize_embeddings=True)
        query_embedding = np.asarray(query_embedding, dtype="float32")

        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            doc_id = self.doc_ids[idx]
            doc = self.docs_by_id.get(doc_id)
            if doc:
                results.append({"doc": doc, "score": float(score)})
        return results

    def build_context(self, results: list[dict]) -> str:
        blocks = []
        for i, r in enumerate(results, start=1):
            doc = r["doc"]
            blocks.append(f"[Produit {i}] (score: {r['score']:.2f})\n{doc['text']}\nURL: {doc['metadata']['url']}")
        return "\n\n".join(blocks)

    def generate_answer(self, question: str, context: str) -> str:
        from mistralai.client import Mistral

        api_key = os.getenv("MISTRAL_API_KEY")
        if not api_key:
            raise RuntimeError("MISTRAL_API_KEY manquante dans les variables d'environnement.")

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

    def ask(self, question: str, top_k: int) -> dict:
        results = self.search(question, top_k)
        context = self.build_context(results)
        answer = self.generate_answer(question, context)

        sources = [
            {
                "name": r["doc"]["metadata"]["name"],
                "url": r["doc"]["metadata"]["url"],
                "price_tnd": r["doc"]["metadata"].get("price_tnd"),
                "category_label": r["doc"]["metadata"].get("category_label"),
                "brand": r["doc"]["metadata"].get("brand"),
                "score": r["score"],
            }
            for r in results
        ]

        return {"question": question, "answer": answer, "sources": sources}


# Instance UNIQUE partagée par toute l'application (pattern singleton simple)
rag_service = RAGService()
