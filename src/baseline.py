"""Phase 3 — Baseline ML COMPASS : TF-IDF + régression logistique.

Ce script sert aux trois cibles (`type`, `queue`, `priority`) : rien n'est
spécifique à une cible. Il réutilise `load_split`, `TARGETS` et `LABEL_CLASSES`
de `src/tokenize_data.py` et `set_seed` de `src/seed.py`, sans modifier ces
fichiers. Le réglage se fait uniquement sur la validation ; `test.csv` n'est
jamais chargé ici.

Sorties :
    results/baseline/baseline_search_<target>.csv : toutes les combinaisons triées par Macro-F1 de val
    results/baseline/val_baseline_<target>.csv    : id, y_true, y_pred, confidence
    models/baseline_<target>.joblib               : meilleur pipeline complet (fit sur train seul)

Le dossier de sortie `results/baseline/` est créé automatiquement (parents inclus).

Exemples :
    python src/baseline.py --target queue
    python src/baseline.py --target type --seed 42 --data-dir data
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

try:  # exécution directe : python src/baseline.py
    from seed import set_seed
    from tokenize_data import LABEL_CLASSES, TARGETS, load_split
except ImportError:  # exécution en module : python -m src.baseline
    from src.seed import set_seed
    from src.tokenize_data import LABEL_CLASSES, TARGETS, load_split

# --- Chemins relatifs à la racine du projet ---
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
BASELINE_DIR = RESULTS_DIR / "baseline"  # sous-dossier dédié à la baseline ML
MODELS_DIR = ROOT / "models"

SEED = 42

# --- Grille de réglage (choix effectué sur val uniquement) ---
C_VALUES = (0.1, 0.3, 1, 3, 10, 30, 100)
NGRAM_RANGES = ((1, 1), (1, 2))
MAX_FEATURES = (None, 20000)
CLASS_WEIGHTS = (None, "balanced")
MIN_DF_VALUES = (2, 5, 10)  # fréquence minimale de document pour le TF-IDF


def build_pipeline(C: float, ngram_range: tuple, max_features, class_weight, min_df) -> Pipeline:
    """Construit le pipeline TF-IDF -> régression logistique.

    Le `TfidfVectorizer` est appris sur train uniquement (via `fit` du pipeline).
    """
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    min_df=min_df,
                    sublinear_tf=True,
                    ngram_range=ngram_range,
                    max_features=max_features,
                ),
            ),
            ("clf", LogisticRegression(C=C, max_iter=2000, class_weight=class_weight)),
        ]
    )


def grid_search(X_train, y_train, X_val, y_val) -> tuple[pd.DataFrame, dict]:
    """Évalue toute la grille ; renvoie le tableau de résultats et le meilleur modèle.

    Pour chaque combinaison : Macro-F1 sur train et sur val (repérer le
    surapprentissage) et accuracy sur val. Critère de choix : Macro-F1 de val.
    """
    rows: list[dict] = []
    best: dict = {"f1_macro_val": -1.0}

    for C, ngram_range, max_features, class_weight, min_df in product(
        C_VALUES, NGRAM_RANGES, MAX_FEATURES, CLASS_WEIGHTS, MIN_DF_VALUES
    ):
        pipe = build_pipeline(C, ngram_range, max_features, class_weight, min_df)
        pipe.fit(X_train, y_train)

        f1_train = f1_score(y_train, pipe.predict(X_train), average="macro", zero_division=0)
        y_pred = pipe.predict(X_val)
        f1_val = f1_score(y_val, y_pred, average="macro", zero_division=0)
        acc_val = accuracy_score(y_val, y_pred)

        rows.append(
            {
                "C": C,
                "ngram_range": str(ngram_range),
                "max_features": max_features,
                "class_weight": class_weight,
                "min_df": min_df,
                "f1_macro_train": round(f1_train, 4),
                "f1_macro_val": round(f1_val, 4),
                "accuracy_val": round(acc_val, 4),
            }
        )
        if f1_val > best["f1_macro_val"]:
            best = {
                "f1_macro_val": f1_val,
                "C": C,
                "ngram_range": ngram_range,
                "max_features": max_features,
                "class_weight": class_weight,
                "min_df": min_df,
                "pipeline": pipe,
            }

    search = pd.DataFrame(rows).sort_values("f1_macro_val", ascending=False).reset_index(drop=True)
    return search, best


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Baseline TF-IDF + régression logistique pour COMPASS."
    )
    parser.add_argument("--target", required=True, choices=TARGETS, help="Cible à modéliser.")
    parser.add_argument("--seed", type=int, default=SEED, help="Graine aléatoire (défaut : 42).")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Dossier des CSV préparés.")
    args = parser.parse_args()

    set_seed(args.seed)
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    train = load_split("train", data_dir=args.data_dir)
    val = load_split("val", data_dir=args.data_dir)  # test.csv n'est jamais chargé
    X_train, y_train = train["text"], train[args.target]
    X_val, y_val = val["text"], val[args.target]

    print(f"Cible : {args.target} | train = {len(train)} tickets | val = {len(val)} tickets")
    print(f"Grille : {len(C_VALUES) * len(NGRAM_RANGES) * len(MAX_FEATURES) * len(CLASS_WEIGHTS) * len(MIN_DF_VALUES)} combinaisons")

    search, best = grid_search(X_train, y_train, X_val, y_val)
    search_path = BASELINE_DIR / f"baseline_search_{args.target}.csv"
    search.to_csv(search_path, index=False, encoding="utf-8")

    # Prédictions du meilleur modèle (fit sur train seul) sur val.
    pipe = best["pipeline"]
    y_pred = pipe.predict(X_val)
    confidence = pipe.predict_proba(X_val).max(axis=1)

    out = pd.DataFrame(
        {
            "id": val["id"].to_numpy(),
            "y_true": y_val.to_numpy(),
            "y_pred": y_pred,
            "confidence": np.round(confidence, 4),
        }
    )
    out_path = BASELINE_DIR / f"val_baseline_{args.target}.csv"
    out.to_csv(out_path, index=False, encoding="utf-8")

    model_path = MODELS_DIR / f"baseline_{args.target}.joblib"
    joblib.dump(pipe, model_path)

    top = search.iloc[0]
    print("\n=== Meilleurs réglages (choisis sur val) ===")
    print(
        f"  C={best['C']} | ngram_range={best['ngram_range']} | "
        f"max_features={best['max_features']} | class_weight={best['class_weight']} | min_df={best['min_df']}"
    )
    print(f"  Macro-F1 train = {top['f1_macro_train']:.4f} | Macro-F1 val = {top['f1_macro_val']:.4f} "
          f"(train > val => surapprentissage)")

    print("\n=== Performance sur val ===")
    print(f"  accuracy        : {accuracy_score(y_val, y_pred):.4f}")
    print(f"  precision macro : {precision_score(y_val, y_pred, average='macro', zero_division=0):.4f}")
    print(f"  recall macro    : {recall_score(y_val, y_pred, average='macro', zero_division=0):.4f}")
    print(f"  f1 macro        : {f1_score(y_val, y_pred, average='macro', zero_division=0):.4f}")

    print("\n=== F1 par classe (val) ===")
    print(classification_report(y_val, y_pred, labels=list(LABEL_CLASSES[args.target]), zero_division=0))

    print("Fichiers écrits :")
    print(f"  {search_path}")
    print(f"  {out_path}")
    print(f"  {model_path}")


if __name__ == "__main__":
    main()
