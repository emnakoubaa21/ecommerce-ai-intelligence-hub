"""
Schémas Pydantic : définissent la structure attendue des requêtes/réponses
de l'API. FastAPI les utilise pour valider automatiquement les données
entrantes (rejette une requête mal formée avant même d'exécuter le code),
et pour générer la documentation interactive (/docs).
"""
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="Question du client en langage naturel")
    top_k: int = Field(default=5, ge=1, le=20, description="Nombre de produits à retrouver pour répondre")


class ProductResult(BaseModel):
    name: str
    url: str
    price_tnd: float | None
    category_label: str | None
    brand: str | None
    score: float = Field(..., description="Score de similarité sémantique (0 à 1)")


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list[ProductResult] = Field(..., description="Produits utilisés pour générer la réponse")


class PricePredictionRequest(BaseModel):
    category_label: str = Field(..., description="Catégorie du produit (ex: 'smartphones', 'ordinateurs_portables')")
    brand: str | None = Field(default=None, description="Marque du produit")
    specs: dict[str, str] = Field(
        default_factory=dict,
        description="Caractéristiques techniques, ex: {'spec_RAM': '8 Go', 'spec_Mémoire': '128 Go'}",
    )
    discount_percent: float | None = Field(default=None, description="Pourcentage de réduction si applicable")


class PricePredictionResponse(BaseModel):
    predicted_price_tnd: float
    category_used: str
    model_name: str = Field(..., description="Modèle ML utilisé pour cette catégorie (RandomForest/XGBoost)")


class HealthResponse(BaseModel):
    status: str
    rag_ready: bool
    ml_ready: bool
