"""
Utilise le modèle entraîné pour prédire le prix d'un produit hypothétique.

Usage: modifie le dictionnaire `new_product` en bas du fichier, puis :
    python predict_price.py
"""
import joblib
import pandas as pd

import config
from prepare_features import build_features


def predict(new_product: dict) -> float:
    """new_product : dict avec les mêmes colonnes que products.csv
    (category_label, brand, spec_RAM, etc.) — pas besoin de tout remplir,
    les colonnes manquantes seront traitées comme "non applicable".
    Utilise le modèle SPÉCIALISÉ de la catégorie du produit (plus précis
    qu'un modèle global unique, voir train_price_models_by_category.py)."""
    models_by_category = joblib.load(config.PER_CATEGORY_MODEL_PATH)

    category = new_product.get("category_label")
    if category not in models_by_category:
        raise ValueError(
            f"Aucun modèle entraîné pour la catégorie '{category}'. "
            f"Catégories disponibles : {list(models_by_category.keys())}"
        )

    saved = models_by_category[category]
    model = saved["model"]
    feature_columns = saved["feature_columns"]

    df = pd.DataFrame([{**new_product, "price_tnd": 0}])
    features = build_features(df).drop(columns=["price_tnd"])
    # On retire aussi les colonnes category_label_* : le modèle par catégorie
    # ne les a jamais vues à l'entraînement (redondant, une seule catégorie).
    features = features.drop(columns=[c for c in features.columns if c.startswith("category_label_")])

    features = features.reindex(columns=feature_columns, fill_value=0)

    predicted_price = model.predict(features)[0]
    return float(predicted_price)


if __name__ == "__main__":
    # Exemple : modifie ces valeurs pour tester d'autres produits
    new_product = {
        "category_label": "smartphones",
        "brand": "Samsung",
        "spec_RAM": "8 Go",
        "spec_Mémoire": "128 Go",
        "discount_percent": None,
    }

    price = predict(new_product)
    print(f"Produit : {new_product}")
    print(f"\nPrix prédit : {price:.1f} DT")