"""Détection des doublons et quasi-doublons des tickets COMPASS.

Membre 3 (Ameziane Oumaima) — Phase 1.

Ce module regroupe les fonctions réutilisables de détection de doublons :

- `normalize` : normalise un texte pour pouvoir comparer deux tickets ;
- `find_exact_duplicates` : tickets strictement identiques (après normalisation) ;
- `find_near_duplicates` : tickets quasi identiques (similarité au-dessus d'un seuil) ;
- `assign_duplicate_groups` : numéro de groupe par ticket, utilisé pour le découpage
  sans fuite de la Phase 2 (les quasi-doublons restent dans une seule partition) ;
- `overlap` : recouvrement entre deux jeux de données (Kaggle vs Hugging Face).

Le module s'importe sans effet de bord : rien ne s'exécute tant qu'aucune
fonction n'est appelée. Il est utilisable par `notebooks/01_choix_dataset.ipynb`
(Membre 1) et par la préparation des données (Phase 2).
"""

from __future__ import annotations

import math
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as l2_normalize

# Colonne de texte attendue par COMPASS, et les trois cibles du projet.
TEXT_COL = "text"
TARGETS = ["type", "queue", "priority"]

# Tout ce qui n'est ni lettre ni chiffre devient un espace.
# En mode Unicode, \W conserve les lettres accentuées (ä, ö, ü, ß, é, ...).
_NON_WORD = re.compile(r"[\W\d_]+", flags=re.UNICODE)
_WHITESPACE = re.compile(r"\s+")


def normalize(text) -> str:
    """Normalise un texte pour comparer deux tickets.

    Passe en minuscules, supprime les chiffres, la ponctuation et les espaces
    multiples. Sert de clé de comparaison : « Bonjour ! » et « bonjour »
    deviennent identiques. Renvoie une chaîne vide pour None / NaN.
    """
    if text is None:
        return ""
    if isinstance(text, float) and math.isnan(text):
        return ""
    s = str(text).lower().replace("\\n", " ")
    s = _NON_WORD.sub(" ", s)
    return _WHITESPACE.sub(" ", s).strip()


def ensure_text_column(df, text_col=TEXT_COL, subject_col="subject", body_col="body"):
    """Garantit la présence de la colonne de texte (subject + body).

    Si la colonne `text` existe déjà, la DataFrame est renvoyée telle quelle.
    Sinon, elle est construite à partir de `subject` et `body` sans modifier
    l'objet d'entrée (renvoie une copie via `assign`).
    """
    if text_col in df.columns:
        return df

    has_subject = subject_col in df.columns
    has_body = body_col in df.columns
    if not (has_subject or has_body):
        raise KeyError(
            f"Colonne '{text_col}' absente et impossible à construire : "
            f"il faut '{subject_col}' et/ou '{body_col}'."
        )

    empty = pd.Series("", index=df.index)
    subject = df[subject_col].fillna("").astype(str) if has_subject else empty
    body = df[body_col].fillna("").astype(str) if has_body else empty
    text = (subject + " " + body).str.replace(_WHITESPACE, " ", regex=True).str.strip()
    return df.assign(**{text_col: text})


def _normalized_keys(df, text_col):
    """Série des textes normalisés, alignée sur l'index de `df`."""
    return df[text_col].map(normalize)


class _UnionFind:
    """Structure union-find : regroupe des positions reliées entre elles."""

    def __init__(self, n: int):
        self._parent = list(range(n))
        self._rank = [0] * n

    def find(self, x: int) -> int:
        parent = self._parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1


def _cosine_pairs(keys, threshold, batch_size=1000):
    """Paires (i, j, similarité) dont la similarité cosinus est >= threshold.

    Les textes sont transformés en 5-grammes de caractères (analyzer="char_wb"),
    ce qui reste robuste aux petites différences de ponctuation ou de mise en forme.
    Le calcul se fait par blocs pour limiter la mémoire sur les gros volumes.
    """
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(5, 5), min_df=2)
    matrix = l2_normalize(vectorizer.fit_transform(keys))
    n = matrix.shape[0]

    pairs = []
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        block = (matrix[start:stop] @ matrix.T).tocoo()
        keep = block.data >= threshold
        for row, col, sim in zip(block.row[keep], block.col[keep], block.data[keep]):
            i = start + int(row)
            if i < col:
                pairs.append((i, int(col), float(sim)))
    return pairs


def find_exact_duplicates(df, text_col=TEXT_COL, normalize_text=True):
    """Retourne les tickets en double (identiques après normalisation par défaut).

    Le résultat contient les lignes dupliquées, avec deux colonnes d'aide :
    `cle_normalisee` (la clé de comparaison) et `nb_copies` (taille du groupe).
    """
    df = ensure_text_column(df, text_col)
    keys = _normalized_keys(df, text_col) if normalize_text else df[text_col].astype(str)
    counts = keys.value_counts()
    duplicate_keys = counts[counts > 1].index

    if len(duplicate_keys) == 0:
        return df.iloc[0:0].assign(
            cle_normalisee=pd.Series(dtype="object"),
            nb_copies=pd.Series(dtype="int64"),
        )

    mask = keys.isin(duplicate_keys)
    out = df.loc[mask].copy()
    out["cle_normalisee"] = keys[mask]
    out["nb_copies"] = out["cle_normalisee"].map(counts)
    return out.sort_values("cle_normalisee")


def find_near_duplicates(df, threshold=0.90, text_col=TEXT_COL, batch_size=1000):
    """Retourne les paires de tickets quasi identiques (similarité >= threshold).

    Colonnes : `i`, `j` (positions), `similarity`, et les `id` si la colonne existe.
    """
    df = ensure_text_column(df, text_col).reset_index(drop=True)
    keys = _normalized_keys(df, text_col).tolist()
    pairs = _cosine_pairs(keys, threshold, batch_size)

    if not pairs:
        return pd.DataFrame(columns=["i", "j", "similarity"])

    result = pd.DataFrame(pairs, columns=["i", "j", "similarity"])
    if "id" in df.columns:
        result["id_i"] = df.loc[result["i"], "id"].to_numpy()
        result["id_j"] = df.loc[result["j"], "id"].to_numpy()
    return result.sort_values("similarity", ascending=False).reset_index(drop=True)


def assign_duplicate_groups(df, threshold=0.90, text_col=TEXT_COL, batch_size=1000):
    """Associe à chaque ticket un numéro de groupe (`dup_group`).

    Deux tickets ont le même numéro s'ils sont identiques après normalisation ou
    quasi identiques (similarité >= threshold). Sert au découpage groupé de la
    Phase 2 : il suffit de garder un groupe entier dans la même partition
    (entraînement / validation / test), sans jamais le découper.

    Renvoie une `pandas.Series` indexée comme `df`.
    """
    df_reset = ensure_text_column(df, text_col).reset_index(drop=True)
    keys = _normalized_keys(df_reset, text_col).tolist()
    n = len(df_reset)
    uf = _UnionFind(n)

    # 1) doublons exacts : même clé normalisée.
    positions = {}
    for i, key in enumerate(keys):
        positions.setdefault(key, []).append(i)
    for group in positions.values():
        first = group[0]
        for other in group[1:]:
            uf.union(first, other)

    # 2) quasi-doublons : similarité au-dessus du seuil.
    for i, j, _ in _cosine_pairs(keys, threshold, batch_size):
        uf.union(i, j)

    # Renumérotation des groupes de 0 à g-1.
    roots = [uf.find(i) for i in range(n)]
    mapping = {root: gid for gid, root in enumerate(dict.fromkeys(roots))}
    group_ids = [mapping[r] for r in roots]
    return pd.Series(group_ids, index=df.index, name="dup_group", dtype="int64")


def overlap(df_a, df_b, text_col=TEXT_COL, labels=None):
    """Compare deux jeux de données sur le texte normalisé.

    Renvoie un dictionnaire : effectifs, nombre de textes communs, part de chaque
    jeu retrouvée dans l'autre, et (si les cibles sont présentes) l'accord des
    labels sur les textes communs.
    """
    labels = labels if labels is not None else TARGETS
    a = ensure_text_column(df_a, text_col).reset_index(drop=True)
    b = ensure_text_column(df_b, text_col).reset_index(drop=True)
    a_keys = _normalized_keys(a, text_col)
    b_keys = _normalized_keys(b, text_col)

    a_set, b_set = set(a_keys), set(b_keys)
    common_mask = a_keys.isin(b_set)

    report = {
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "n_uniques_a": int(a_keys.nunique()),
        "n_uniques_b": int(b_keys.nunique()),
        "n_communs": int(common_mask.sum()),
        "part_a_dans_b": round(float(common_mask.mean()), 4) if len(a) else 0.0,
        "part_b_dans_a": round(float(b_keys.isin(a_set).mean()), 4) if len(b) else 0.0,
    }

    agreement = {}
    if common_mask.any():
        left = a.loc[common_mask].copy()
        left["_cle"] = a_keys[common_mask].to_numpy()
        right = b.copy()
        right["_cle"] = b_keys.to_numpy()
        right = right.drop_duplicates("_cle")
        merged = left.merge(right, on="_cle", how="left", suffixes=("_a", "_b"))
        for target in labels:
            col_a, col_b = f"{target}_a", f"{target}_b"
            if col_a in merged.columns and col_b in merged.columns:
                valid = merged[col_a].notna() & merged[col_b].notna()
                if valid.any():
                    same = merged.loc[valid, col_a].astype(str) == merged.loc[valid, col_b].astype(str)
                    agreement[target] = round(float(same.mean()), 4)
    report["accord_labels"] = agreement
    return report


def _demo():
    """Test manuel rapide : `python src/duplicates.py`."""
    from pathlib import Path

    path = None
    for folder in (Path("data"), Path("..") / "data"):
        found = sorted(folder.glob("*tickets-multi-lang*.csv"))
        if found:
            path = found[0]
            break
    if path is None:
        print("CSV Kaggle introuvable dans data/. Place-le puis relance.")
        return

    df = pd.read_csv(path)
    print(f"Fichier : {path} ({len(df)} lignes)")

    en = df[df["language"] == "en"].reset_index(drop=True)
    print(f"Tickets anglais : {len(en)}")

    dups = find_exact_duplicates(en)
    n_groupes = dups["cle_normalisee"].nunique() if len(dups) else 0
    print(f"Doublons exacts (après normalisation) : {len(dups)} lignes ({n_groupes} groupes)")

    sample = en.sample(min(3000, len(en)), random_state=42).reset_index(drop=True)
    pairs = find_near_duplicates(sample, threshold=0.90)
    print(f"Quasi-doublons sur un échantillon de {len(sample)} tickets : {len(pairs)} paires")

    groups = assign_duplicate_groups(sample, threshold=0.90)
    n_multi = int((groups.value_counts() > 1).sum())
    print(f"Groupes de doublons sur l'échantillon : {groups.nunique()} (dont {n_multi} de plus d'un ticket)")


if __name__ == "__main__":
    _demo()
