"""
API FastAPI exposant le pipeline RAG (chat produit) et le modèle de
prédiction de prix, avec des métriques Prometheus pour le monitoring.

Lancer en local : uvicorn app.main:app --reload
Documentation interactive une fois lancé : http://localhost:8000/docs
"""
import logging
import time

from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

from app.ml_service import ml_service
from app.rag_service import rag_service
from app.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    PricePredictionRequest,
    PricePredictionResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

app = FastAPI(
    title="E-commerce AI Intelligence Hub — API",
    description="Assistant produit (RAG) et prédiction de prix (ML), construits sur un catalogue e-commerce réel.",
    version="1.0.0",
)

# --- Métriques Prometheus ---
# Counter : total cumulé, ne fait qu'augmenter (nombre de requêtes, erreurs...)
# Histogram : distribution de valeurs (temps de réponse), permet de calculer
# des percentiles (p50, p95, p99) dans Grafana, pas juste une moyenne qui
# cache les cas lents.
REQUEST_COUNT = Counter(
    "api_requests_total", "Nombre total de requêtes reçues", ["endpoint", "status"]
)
REQUEST_LATENCY = Histogram(
    "api_request_duration_seconds", "Temps de réponse des requêtes", ["endpoint"]
)


@app.on_event("startup")
def load_services():
    """Charge les modèles UNE SEULE FOIS au démarrage du serveur, pas à
    chaque requête -- sinon chaque appel prendrait plusieurs secondes."""
    log.info("Démarrage de l'API — chargement des services...")
    try:
        rag_service.load()
    except Exception as e:
        log.error(f"Échec du chargement du service RAG : {e}")

    try:
        ml_service.load()
    except Exception as e:
        log.error(f"Échec du chargement du service ML : {e}")

    log.info("API prête.")


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health():
    """Vérifie que l'API et ses modèles sont bien chargés -- utilisé par
    Docker/Kubernetes pour savoir si le service est prêt à recevoir du trafic."""
    return HealthResponse(
        status="ok" if (rag_service.ready and ml_service.ready) else "degraded",
        rag_ready=rag_service.ready,
        ml_ready=ml_service.ready,
    )


@app.get("/metrics", tags=["Monitoring"])
def metrics():
    """Endpoint scrapé par Prometheus (voir prometheus.yml) pour collecter
    les métriques exposées ci-dessus (compteurs, histogrammes)."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/chat", response_model=ChatResponse, tags=["RAG"])
def chat(request: ChatRequest):
    """Pose une question en langage naturel sur le catalogue produit.
    Retourne une réponse générée par Mistral, ancrée sur les produits
    retrouvés par recherche sémantique (FAISS)."""
    endpoint = "/chat"
    start = time.monotonic()
    status = "success"

    try:
        if not rag_service.ready:
            raise HTTPException(status_code=503, detail="Le service RAG n'est pas encore prêt.")

        result = rag_service.ask(request.question, request.top_k)
        return ChatResponse(**result)

    except HTTPException:
        status = "error"
        raise
    except Exception as e:
        status = "error"
        log.error(f"Erreur sur /chat : {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        REQUEST_COUNT.labels(endpoint=endpoint, status=status).inc()
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(time.monotonic() - start)


@app.post("/predict-price", response_model=PricePredictionResponse, tags=["ML"])
def predict_price(request: PricePredictionRequest):
    """Prédit le prix d'un produit hypothétique à partir de sa catégorie,
    marque, et caractéristiques techniques."""
    endpoint = "/predict-price"
    start = time.monotonic()
    status = "success"

    try:
        if not ml_service.ready:
            raise HTTPException(status_code=503, detail="Le service ML n'est pas encore prêt.")

        result = ml_service.predict(
            category_label=request.category_label,
            brand=request.brand,
            specs=request.specs,
            discount_percent=request.discount_percent,
        )
        return PricePredictionResponse(**result)

    except ValueError as e:
        status = "error"
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        status = "error"
        raise
    except Exception as e:
        status = "error"
        log.error(f"Erreur sur /predict-price : {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        REQUEST_COUNT.labels(endpoint=endpoint, status=status).inc()
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(time.monotonic() - start)
