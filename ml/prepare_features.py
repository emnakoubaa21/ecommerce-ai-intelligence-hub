"""
Transforme data/processed/products.csv en un dataset de features numériques
exploitable par un modèle ML (extraction de valeurs numériques depuis les specs
textuelles, encodage des variables catégorielles).

Usage: python prepare_features.py
"""
import re
from pathlib import Path

import pandas as pd

import config


def extract_numeric(text) -> float:
    """'8 Go' -> 8.0, '512 Go SSD' -> 512.0, '350 L' -> 350.0.
    Prend le PREMIER nombre trouvé dans le texte. Retourne NaN si rien trouvé
    ou si la valeur est absente (produit d'une catégorie où cette spec n'existe pas)."""
    if pd.isna(text):
        return float("nan")
    match = re.search(r"\d+([.,]\d+)?", str(text))
    if not match:
        return float("nan")
    return float(match.group(0).replace(",", "."))


def classify_spec_columns(df: pd.DataFrame) -> tuple[list, list]:
    """Analyse chaque colonne spec_* et décide si elle est numérique,
    catégorielle (peu de valeurs uniques), ou à ignorer (trop éparpillée).
    Retourne (colonnes_numeriques, colonnes_categorielles)."""
    numeric_cols, categorical_cols = [], []

    # Mots-clés signalant une référence/identifiant produit (ex: "Réf processeur"
    # contient bien des chiffres comme "13420H", mais ce ne sont PAS des
    # grandeurs numériques exploitables — juste du bruit si on les extrait.
    reference_keywords = ["réf", "ref", "reference", "référence"]

    for col in df.columns:
        if not col.startswith("spec_"):
            continue

        col_lower = col.lower()
        if any(kw in col_lower for kw in reference_keywords):
            continue  # toujours ignorée, numérique comme catégorielle

        non_null = df[col].dropna()
        if len(non_null) == 0:
            continue

        parsed = non_null.apply(extract_numeric)
        numeric_ratio = parsed.notna().mean()

        if numeric_ratio >= config.NUMERIC_DETECTION_THRESHOLD:
            numeric_cols.append(col)
        else:
            n_unique = non_null.nunique()
            if n_unique <= config.CATEGORICAL_SPEC_MAX_CARDINALITY:
                categorical_cols.append(col)
            # sinon : trop de valeurs uniques (ex: références produit), on ignore

    return numeric_cols, categorical_cols


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame(index=df.index)

    # --- Cible ---
    features["price_tnd"] = df[config.TARGET_COLUMN]

    # --- Specs numériques détectées automatiquement ---
    # Valeur manquante -1 = "cette caractéristique ne s'applique pas à ce
    # produit" (ex: un frigo n'a pas de RAM) — un modèle d'arbres de décision
    # peut apprendre à traiter -1 comme un signal à part entière.
    numeric_spec_cols, categorical_spec_cols = classify_spec_columns(df)
    for col in numeric_spec_cols:
        feature_name = col.replace("spec_", "spec_num_")
        features[feature_name] = df[col].apply(extract_numeric).fillna(-1)

    # --- Specs catégorielles détectées automatiquement (encodage one-hot) ---
    for col in categorical_spec_cols:
        dummies = pd.get_dummies(df[col].fillna("non_applicable"), prefix=col)
        features = pd.concat([features, dummies], axis=1)

    # --- Variables catégorielles encodées en one-hot ---
    # pd.get_dummies transforme "category_label" (ex: "smartphones") en
    # plusieurs colonnes binaires (ex: "category_label_smartphones" = 0 ou 1)
    # -> un modèle ML ne peut pas travailler directement avec du texte.
    for col in config.CATEGORICAL_COLUMNS:
        if col in df.columns:
            dummies = pd.get_dummies(df[col].fillna("inconnu"), prefix=col)
            features = pd.concat([features, dummies], axis=1)

    # --- Feature simple mais utile : le produit est-il en promotion ? ---
    features["has_discount"] = df["discount_percent"].notna().astype(int)

    return features


def main():
    df = pd.read_csv(config.PRODUCTS_CSV_PATH)
    print(f"{len(df)} produits chargés depuis {config.PRODUCTS_CSV_PATH}")

    numeric_cols, categorical_cols = classify_spec_columns(df)
    print(f"\n{len(numeric_cols)} specs détectées comme NUMÉRIQUES : {numeric_cols}")
    print(f"{len(categorical_cols)} specs détectées comme CATÉGORIELLES (one-hot) : {categorical_cols}")

    features = build_features(df)

    Path(config.FEATURES_CSV_PATH).parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(config.FEATURES_CSV_PATH, index=False)

    print(f"\n{features.shape[0]} lignes, {features.shape[1]} colonnes -> {config.FEATURES_CSV_PATH}")
    print(f"(trop nombreuses pour tout afficher ; ouvre {config.FEATURES_CSV_PATH} pour le détail complet)")


if __name__ == "__main__":
    main()