"""
Entraîne UN MODÈLE SÉPARÉ PAR CATÉGORIE (plutôt qu'un seul modèle global) —
chaque catégorie a une dynamique de prix différente (les specs qui comptent
pour un smartphone n'ont rien à voir avec celles d'un climatiseur), donc un
modèle spécialisé par catégorie généralise mieux qu'un modèle unique généraliste.

Utilise la VALIDATION CROISÉE (cross-validation) plutôt qu'un simple split
train/test : plus fiable quand une catégorie a peu de données (ex: climatisation
avec ~45 produits), car un seul split aléatoire pourrait tomber sur un
échantillon de test non représentatif par pur hasard.

Usage: python train_price_models_by_category.py
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from xgboost import XGBRegressor

import config


def get_category_names(df: pd.DataFrame) -> list[str]:
    """Retrouve les noms de catégories à partir des colonnes one-hot category_label_*."""
    return [c.replace("category_label_", "") for c in df.columns if c.startswith("category_label_")]


def train_one_category(df_category: pd.DataFrame, category_name: str) -> dict | None:
    n = len(df_category)
    if n < config.MIN_SAMPLES_PER_CATEGORY:
        print(f"  [{category_name}] Ignoré : seulement {n} produits (minimum {config.MIN_SAMPLES_PER_CATEGORY})")
        return None

    # On retire TOUTES les colonnes category_label_* : puisqu'on entraîne un
    # modèle par catégorie, cette info est redondante (constante) ici.
    category_cols = [c for c in df_category.columns if c.startswith("category_label_")]
    X = df_category.drop(columns=["price_tnd"] + category_cols)
    y = df_category["price_tnd"]

    cv_folds = min(config.CV_FOLDS, n // 3)  # évite des plis trop petits sur les catégories réduites
    cv_folds = max(cv_folds, 2)

    candidates = {
        "RandomForest": TransformedTargetRegressor(
            regressor=RandomForestRegressor(n_estimators=200, random_state=config.RANDOM_STATE, n_jobs=-1),
            func=np.log1p, inverse_func=np.expm1,
            # log1p(x) = log(1+x) : gère proprement le cas x=0, contrairement à log(x) seul
        ),
        "XGBoost": TransformedTargetRegressor(
            regressor=XGBRegressor(n_estimators=200, max_depth=5, learning_rate=0.05,
                                     random_state=config.RANDOM_STATE, n_jobs=-1),
            func=np.log1p, inverse_func=np.expm1,
        ),
    }

    best_name, best_model, best_mae = None, None, float("inf")
    for name, model in candidates.items():
        # scoring négatif car cross_val_score maximise par convention -> on prend l'opposé
        scores = cross_val_score(model, X, y, cv=cv_folds, scoring="neg_mean_absolute_error")
        mae = -scores.mean()
        if mae < best_mae:
            best_name, best_model, best_mae = name, model, mae

    # Une fois le meilleur algorithme choisi par validation croisée, on
    # réentraîne sur TOUTES les données de la catégorie (pas juste un split)
    # pour le modèle final sauvegardé — on a déjà mesuré sa fiabilité via la CV.
    best_model.fit(X, y)

    mean_price = y.mean()
    pct_error = (best_mae / mean_price) * 100 if mean_price else float("nan")
    print(f"  [{category_name}] n={n:4d}  meilleur={best_name:12s}  "
          f"MAE(CV)={best_mae:7.1f} DT  erreur relative={pct_error:.1f}%")

    return {
        "model": best_model,
        "model_name": best_name,
        "feature_columns": list(X.columns),
        "mae_cv": best_mae,
        "n_samples": n,
        "mean_price": float(mean_price),
        "pct_error": pct_error,
    }


def main():
    df = pd.read_csv(config.FEATURES_CSV_PATH)
    print(f"{len(df)} lignes chargées depuis {config.FEATURES_CSV_PATH}\n")

    categories = get_category_names(df)
    print(f"Catégories détectées : {categories}\n")
    print("=== Entraînement par catégorie (validation croisée) ===")

    models_by_category = {}
    metrics_by_category = {}

    for cat in categories:
        col = f"category_label_{cat}"
        df_category = df[df[col] == True].reset_index(drop=True)
        result = train_one_category(df_category, cat)
        if result is not None:
            models_by_category[cat] = {
                "model": result["model"],
                "feature_columns": result["feature_columns"],
                "model_name": result["model_name"],
            }
            metrics_by_category[cat] = {
                "mae_cv": result["mae_cv"],
                "n_samples": result["n_samples"],
                "mean_price": result["mean_price"],
                "pct_error": result["pct_error"],
                "model_name": result["model_name"],
            }

    joblib.dump(models_by_category, config.PER_CATEGORY_MODEL_PATH)
    print(f"\nModèles sauvegardés -> {config.PER_CATEGORY_MODEL_PATH}")

    with open(config.PER_CATEGORY_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_by_category, f, indent=2, ensure_ascii=False)
    print(f"Métriques sauvegardées -> {config.PER_CATEGORY_METRICS_PATH}")

    print("\n=== Résumé : erreur relative par catégorie ===")
    for cat, m in sorted(metrics_by_category.items(), key=lambda x: x[1]["pct_error"]):
        print(f"  {cat:25s} {m['pct_error']:5.1f}%  ({m['model_name']})")


if __name__ == "__main__":
    main()