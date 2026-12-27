"""Phase 2 — Préparation des données COMPASS : nettoyage et découpage sans fuite.

Ce script :
1. lit le CSV Kaggle d'origine et attribue à chaque ticket son numéro de ligne ;
2. ne garde que les tickets anglais (language == "en") ;
3. nettoie et concatène subject + body dans une colonne `text` ;
4. regroupe les doublons / quasi-doublons via `assign_duplicate_groups` ;
5. découpe en train / val / test avec un découpage groupé et stratifié, de façon
   à ce qu'un groupe de doublons reste toujours dans une seule partition ;
6. écrit `data/train.csv`, `data/val.csv`, `data/test.csv`.

Aucune écriture n'a lieu dans le CSV source. Ce module s'exécute via :
    python src/prepare_data.py
"""

from __future__ import annotations

import math
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

try:  # exécution directe : python src/prepare_data.py
    from duplicates import assign_duplicate_groups, normalize
    from seed import set_seed
except ImportError:  # exécution en module : python -m src.prepare_data
    from src.duplicates import assign_duplicate_groups, normalize
    from src.seed import set_seed

# --- Chemins relatifs à la racine du projet ---
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SOURCE_CSV = DATA_DIR / "aa_dataset-tickets-multi-lang-5-2-50-version.csv"

# --- Paramètres ---
SEED = 42
THRESHOLD = 0.90  # seuil de quasi-duplication (ne pas modifier ici)
N_SPLITS = 20     # nombre de blocs du découpage groupé stratifié
TEST_FOLDS = (0, 1, 2)   # 3 blocs -> test  (~15%)
VAL_FOLDS = (3, 4, 5)    # 3 blocs -> val   (~15%)
GROUP_ALERT_SIZE = 500   # alerte si un groupe de doublons dépasse cette taille

COLUMNS = ["id", "text", "type", "queue", "priority", "version"]

EXPECTED = {
    "type": {"Incident", "Request", "Problem", "Change"},
    "queue": {
        "Technical Support", "Product Support", "Customer Service", "IT Support",
        "Billing and Payments", "Returns and Exchanges",
        "Service Outages and Maintenance", "Sales and Pre-Sales",
        "Human Resources", "General Inquiry",
    },
    "priority": {"low", "medium", "high"},
}

_WHITESPACE = re.compile(r"\s+")


def _as_text(value) -> str:
    """Convertit une valeur en chaîne ; None / NaN deviennent une chaîne vide."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def clean_text(subject, body) -> str:
    """Nettoie et concatène `subject` + " " + `body` en un seul texte.

    - valeur manquante -> chaîne vide ;
    - "\n" écrit en toutes lettres (antislash + n) -> espace ;
    - vrais retours à la ligne / tabulations / espaces multiples -> un espace ;
    - pas de mise en minuscules, pas de suppression de la ponctuation.
    """
    text = f"{_as_text(subject)} {_as_text(body)}"
    text = text.replace("\\n", " ")     # "\n" littéral (antislash + n)
    text = _WHITESPACE.sub(" ", text)   # \n, \t, \r réels et espaces multiples
    return text.strip()


def load_english() -> pd.DataFrame:
    """Charge le CSV source et renvoie les tickets anglais nettoyés."""
    if not SOURCE_CSV.exists():
        raise FileNotFoundError(f"CSV source introuvable : {SOURCE_CSV}")

    df = pd.read_csv(SOURCE_CSV)
    df["id"] = df.index  # id = numéro de ligne d'origine, AVANT filtrage

    en = df[df["language"] == "en"].copy()
    en["text"] = [clean_text(s, b) for s, b in zip(en["subject"], en["body"])]
    return en.reset_index(drop=True)


def add_duplicate_groups(en: pd.DataFrame, threshold: float = THRESHOLD) -> pd.DataFrame:
    """Ajoute la colonne `dup_group` calculée sur TOUS les tickets anglais."""
    en = en.copy()
    en["dup_group"] = assign_duplicate_groups(en, threshold=threshold).to_numpy()
    return en


def _fold_assignment(en: pd.DataFrame) -> np.ndarray:
    """Numéro de bloc (0..N_SPLITS-1) par ticket, via un découpage groupé stratifié."""
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    fold = np.full(len(en), -1, dtype=int)
    y = en["queue"].to_numpy()
    groups = en["dup_group"].to_numpy()
    for k, (_, test_idx) in enumerate(sgkf.split(np.zeros(len(en)), y, groups)):
        fold[test_idx] = k
    if (fold < 0).any():
        raise RuntimeError("Certains tickets n'ont reçu aucun bloc de découpage.")
    return fold


def build_splits(en: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Découpe les tickets anglais en train / val / test sans fuite."""
    en = en.copy()
    en["fold"] = _fold_assignment(en)
    en["_norm"] = en["text"].map(normalize)  # pour vérifier l'absence de fuite

    test = en[en["fold"].isin(TEST_FOLDS)].copy()
    val = en[en["fold"].isin(VAL_FOLDS)].copy()
    train = en[~en["fold"].isin(TEST_FOLDS + VAL_FOLDS)].copy()
    return {"train": train, "val": val, "test": test}


def verify(splits: dict[str, pd.DataFrame], n_english: int) -> None:
    """Vérifie les invariants ; lève une erreur dès qu'un invariant casse."""
    total = sum(len(d) for d in splits.values())
    if total != n_english:
        raise ValueError(f"Total des partitions ({total}) != tickets anglais ({n_english}).")

    # Aucun id / texte normalisé / dup_group ne doit apparaître dans deux partitions.
    for col in ("id", "_norm", "dup_group"):
        valeur_partition = {name: set(d[col]) for name, d in splits.items()}
        for a, b in combinations(valeur_partition, 2):
            communes = valeur_partition[a] & valeur_partition[b]
            if communes:
                exemples = list(communes)[:5]
                raise ValueError(
                    f"Fuite sur '{col}' entre '{a}' et '{b}' : "
                    f"{len(communes)} valeur(s) commune(s), ex. {exemples}."
                )

    # Les 4 types, 10 queues et 3 priorities doivent être présents dans chaque partition.
    for name, d in splits.items():
        for target, expected in EXPECTED.items():
            manquantes = expected - set(d[target].unique())
            if manquantes:
                raise ValueError(
                    f"Partition '{name}' : classes manquantes pour '{target}' : {sorted(manquantes)}."
                )


def report(en: pd.DataFrame, splits: dict[str, pd.DataFrame]) -> None:
    """Affiche tailles, répartition des classes, nombre de groupes et plus grands groupes."""
    print("\n=== Tailles des partitions ===")
    for name, d in splits.items():
        print(f"  {name:5s} : {len(d):6d} tickets ({100 * len(d) / len(en):.1f} %)")

    print("\n=== Répartition des classes par partition (%) ===")
    for target in ("type", "queue", "priority"):
        print(f"\n  [{target}]")
        for name, d in splits.items():
            part = d[target].value_counts(normalize=True).mul(100).round(1)
            rendu = ", ".join(f"{cls}={pct}" for cls, pct in part.items())
            print(f"    {name:5s} : {rendu}")

    sizes = en["dup_group"].value_counts()
    print(f"\n=== Groupes de doublons ===")
    print(f"  Nombre de groupes : {en['dup_group'].nunique()}")
    print("  5 plus grands groupes (taille) :")
    for gid, size in sizes.head(5).items():
        print(f"    groupe {gid} : {size} tickets")

    grands = sizes[sizes > GROUP_ALERT_SIZE]
    if len(grands):
        print(f"\n  ALERTE : {len(grands)} groupe(s) dépassent {GROUP_ALERT_SIZE} tickets "
              f"(seuil NON modifié, décision à valider) :")
        for gid, size in grands.head(5).items():
            exemples = en.loc[en["dup_group"] == gid, "text"].head(3).tolist()
            print(f"    groupe {gid} : {size} tickets, ex. {exemples}")


def save_splits(splits: dict[str, pd.DataFrame]) -> None:
    """Écrit train/val/test en UTF-8 avec exactement les colonnes attendues."""
    for name, d in splits.items():
        out = d[COLUMNS].copy()
        out.to_csv(DATA_DIR / f"{name}.csv", index=False, encoding="utf-8")


def main() -> None:
    set_seed(SEED)

    en = load_english()
    print(f"Tickets anglais : {len(en)}")

    en = add_duplicate_groups(en)
    splits = build_splits(en)
    verify(splits, len(en))

    report(en, splits)
    save_splits(splits)
    print("\nFichiers écrits : data/train.csv, data/val.csv, data/test.csv")


if __name__ == "__main__":
    main()
