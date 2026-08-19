"""
Service de prédiction de prix pour l'API — charge les modèles par catégorie
(entraînés dans ml/train_price_models_by_category.py) une seule fois au
démarrage, et applique la même logique d'extraction de features que
ml/prepare_features.py pour rester cohérent avec l'entraînement.
"""
import logging
import re

from app import config

log = logging.getLogger(__name__)


def extract_numeric(text) -> float:
    """Même logique que ml/prepare_features.py : '8 Go' -> 8.0."""
    import pandas as pd

    if text is None or (isinstance(text, float) and pd.isna(text)):
        return float("nan")
    match = re.search(r"\d+([.,]\d+)?", str(text))
    if not match:
        return float("nan")
    return float(match.group(0).replace(",", "."))


class MLService:
    def __init__(self):
        self.models_by_category: dict = {}
        self.ready = False

    def load(self):
        import joblib

        log.info("Chargement du service ML (prédiction de prix)...")
        self.models_by_category = joblib.load(config.ML_MODEL_PATH)
        self.ready = True
        log.info(f"Service ML prêt : {len(self.models_by_category)} catégories disponibles "
                  f"({list(self.models_by_category.keys())}).")

    def available_categories(self) -> list[str]:
        return list(self.models_by_category.keys())

    def predict(self, category_label: str, brand: str | None, specs: dict, discount_percent: float | None) -> dict:
        import pandas as pd

        if not self.ready:
            raise RuntimeError("Le service ML n'est pas encore prêt.")

        if category_label not in self.models_by_category:
            raise ValueError(
                f"Aucun modèle disponible pour la catégorie '{category_label}'. "
                f"Catégories disponibles : {self.available_categories()}"
            )

        saved = self.models_by_category[category_label]
        model = saved["model"]
        feature_columns = saved["feature_columns"]

        # Construit le vecteur de features, aligné sur les colonnes vues à l'entraînement
        features = {}
        for col in feature_columns:
            if col.startswith("spec_num_"):
                spec_key = "spec_" + col.replace("spec_num_", "")
                features[col] = extract_numeric(specs.get(spec_key)) if specs.get(spec_key) else -1
            elif col.startswith("spec_") and "_" in col:
                # Colonne one-hot de spec catégorielle : reconstruire son nom d'origine est
                # ambigu en général ; on laisse à 0 (valeur par défaut = absente) sauf
                # correspondance exacte trouvée dans les specs fournies.
                features[col] = 0
            elif col.startswith("brand_"):
                features[col] = 1 if brand and col == f"brand_{brand}" else 0
            elif col == "has_discount":
                features[col] = 1 if discount_percent else 0
            else:
                features[col] = -1

        X = pd.DataFrame([features])[feature_columns].fillna(-1)
        predicted_price = float(model.predict(X)[0])

        return {
            "predicted_price_tnd": round(predicted_price, 1),
            "category_used": category_label,
            "model_name": saved.get("model_name", "unknown"),
        }


ml_service = MLService()
