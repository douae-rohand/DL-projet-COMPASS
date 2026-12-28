"""Phase 3 — Évaluation standard des prédictions COMPASS.

Ce module fournit la brique d'évaluation commune aux trois cibles (`type`,
`queue`, `priority`) et à tous les modèles (baseline Machine Learning, DistilBERT
mono-tâche ou multi-tâches). Il ne dépend d'aucun modèle : il lit un fichier de
prédictions au format décrit dans `docs/formats.md` (colonnes `id`, `y_true`,
`y_pred`, `confidence`) et calcule :

- l'Accuracy ;
- la Précision (moyenne macro) ;
- le Rappel (moyenne macro) ;
- le **Macro-F1** (métrique principale, justifiée par le déséquilibre des classes) ;
- la matrice de confusion.

Il peut aussi être appelé directement sur deux tableaux de labels (`y_true`,
`y_pred`) pendant l'entraînement, sans passer par un fichier.

Le module s'importe sans effet de bord : rien ne s'exécute tant qu'aucune
fonction n'est appelée. Vérification en ligne de commande :
    python src/evaluate.py --self-test
    python src/evaluate.py --results results/val_distilbert_priority.csv --target priority
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

try:  # exécution directe : python src/evaluate.py
    from duplicates import TARGETS
except ImportError:  # exécution en module : python -m src.evaluate
    from src.duplicates import TARGETS

# --- Chemins relatifs à la racine du projet ---
ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

# Colonnes attendues dans un fichier de prédictions (docs/formats.md, section B).
REQUIRED_COLUMNS = ("id", "y_true", "y_pred", "confidence")

# Ordre déterministe des classes par cible (aligné avec docs/formats.md).
# Défini localement pour que l'évaluation ne dépende ni de PyTorch ni des
# Transformers (contrairement à src/tokenize_data.py).
LABEL_CLASSES: dict[str, tuple[str, ...]] = {
    "type": ("Change", "Incident", "Problem", "Request"),
    "queue": (
        "Billing and Payments",
        "Customer Service",
        "General Inquiry",
        "Human Resources",
        "IT Support",
        "Product Support",
        "Returns and Exchanges",
        "Sales and Pre-Sales",
        "Service Outages and Maintenance",
        "Technical Support",
    ),
    "priority": ("low", "medium", "high"),
}


def load_results(path: Path | str) -> pd.DataFrame:
    """Charge un fichier de prédictions et valide ses colonnes."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Fichier de résultats introuvable : {path}")

    df = pd.read_csv(path, encoding="utf-8")
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"{path} : colonnes manquantes : {missing}. Attendu : {REQUIRED_COLUMNS}."
        )
    if df.empty:
        raise ValueError(f"{path} est vide.")
    if df["y_true"].isna().any() or df["y_pred"].isna().any():
        raise ValueError(f"{path} contient des valeurs manquantes dans 'y_true' / 'y_pred'.")
    return df


def _resolve_labels(y_true: Sequence, y_pred: Sequence, target: str | None) -> list[str]:
    """Ordre des classes : ordre fixe de la cible, sinon union triée des labels vus."""
    if target is not None:
        if target not in LABEL_CLASSES:
            raise ValueError(f"Cible inconnue : {target!r}. Choix : {tuple(LABEL_CLASSES)}.")
        return list(LABEL_CLASSES[target])
    return sorted({str(v) for v in y_true} | {str(v) for v in y_pred})


def compute_metrics(
    y_true: Sequence,
    y_pred: Sequence,
    labels: Sequence[str] | None = None,
) -> dict[str, float]:
    """Calcule Accuracy, Précision macro, Rappel macro et Macro-F1."""
    metric_kwargs: dict = {"average": "macro", "zero_division": 0}
    if labels is not None:
        metric_kwargs["labels"] = list(labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, **metric_kwargs)),
        "recall_macro": float(recall_score(y_true, y_pred, **metric_kwargs)),
        "f1_macro": float(f1_score(y_true, y_pred, **metric_kwargs)),
    }


def confusion_matrix_df(
    y_true: Sequence,
    y_pred: Sequence,
    labels: Sequence[str],
) -> pd.DataFrame:
    """Matrice de confusion : lignes = vraie classe, colonnes = classe prédite."""
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    return pd.DataFrame(
        cm,
        index=pd.Index(list(labels), name="y_true"),
        columns=pd.Index(list(labels), name="y_pred"),
    )


def per_class_report(
    y_true: Sequence,
    y_pred: Sequence,
    labels: Sequence[str],
) -> pd.DataFrame:
    """Précision / Rappel / F1 / support pour chaque classe."""
    rapport = classification_report(
        y_true, y_pred, labels=list(labels), output_dict=True, zero_division=0
    )
    lignes = {label: rapport[label] for label in labels if label in rapport}
    return pd.DataFrame(lignes).transpose()


def evaluate(
    y_true: Sequence,
    y_pred: Sequence,
    labels: Sequence[str] | None = None,
    target: str | None = None,
) -> dict:
    """Regroupe métriques, matrice de confusion et rapport par classe."""
    if labels is None:
        labels = _resolve_labels(y_true, y_pred, target)
    labels = list(labels)
    return {
        "n": len(y_true),
        "labels": labels,
        "metrics": compute_metrics(y_true, y_pred, labels=labels),
        "confusion_matrix": confusion_matrix_df(y_true, y_pred, labels),
        "per_class": per_class_report(y_true, y_pred, labels),
    }


def evaluate_results(path: Path | str, target: str | None = None) -> dict:
    """Charge un fichier de prédictions puis l'évalue."""
    df = load_results(path)
    return evaluate(df["y_true"].tolist(), df["y_pred"].tolist(), target=target)


def print_report(result: dict, title: str = "Évaluation") -> None:
    """Affiche métriques, matrice de confusion et détail par classe."""
    metr = result["metrics"]
    print(f"\n=== {title} (n={result['n']}) ===")
    print(f"  Accuracy        : {metr['accuracy']:.4f}")
    print(f"  Précision macro : {metr['precision_macro']:.4f}")
    print(f"  Rappel macro    : {metr['recall_macro']:.4f}")
    print(f"  Macro-F1        : {metr['f1_macro']:.4f}")

    print("\n  Matrice de confusion (lignes = vrai, colonnes = prédit) :")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(result["confusion_matrix"].to_string())

    print("\n  Détail par classe :")
    print(result["per_class"].round(4).to_string())


def _self_test() -> None:
    """Vérifie la logique sur des prédictions synthétiques (aucun modèle requis)."""
    rng = np.random.default_rng(42)
    labels = list(LABEL_CLASSES["priority"])

    y_true = rng.choice(labels, size=300, p=[0.2, 0.4, 0.4])
    y_pred = y_true.copy()
    erreurs = rng.random(len(y_pred)) < 0.25  # ~25 % de prédictions fausses
    y_pred[erreurs] = rng.choice(labels, size=int(erreurs.sum()))

    result = evaluate(y_true.tolist(), y_pred.tolist(), labels=labels)
    print_report(result, title="Auto-test sur prédictions synthétiques (priority)")

    # Contrôles de cohérence minimaux.
    assert 0.0 <= result["metrics"]["accuracy"] <= 1.0
    assert int(result["confusion_matrix"].to_numpy().sum()) == len(y_true)
    parfait = evaluate(labels, labels, labels=labels)
    assert parfait["metrics"]["f1_macro"] == 1.0

    print("\nAuto-test src/evaluate.py réussi.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Évaluation standard des prédictions COMPASS "
            "(Accuracy, Précision, Rappel, Macro-F1, matrice de confusion)."
        )
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=None,
        help="Fichier de prédictions (id, y_true, y_pred, confidence).",
    )
    parser.add_argument(
        "--target",
        choices=tuple(TARGETS),
        default=None,
        help="Cible évaluée (fixe l'ordre des classes).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Vérifie la logique sur des prédictions synthétiques.",
    )
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return
    if args.results is None:
        parser.error("préciser --results <fichier.csv> ou --self-test.")

    result = evaluate_results(args.results, target=args.target)
    titre = f"{args.results.name} — cible '{args.target}'" if args.target else args.results.name
    print_report(result, title=titre)


if __name__ == "__main__":
    main()
