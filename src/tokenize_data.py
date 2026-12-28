"""Phase 2 — Tokenisation DistilBERT réutilisable pour COMPASS (Membre 2).

Ce module centralise la tokenisation, l'encodage des labels et la construction
des objets PyTorch (`Dataset`, collator, `DataLoader`) à partir des partitions
figées `data/train.csv`, `data/val.csv` et `data/test.csv`.

Choix de `DEFAULT_MAX_LENGTH = 128` (issu de l'analyse Phase 1 sur l'anglais,
`notebooks/02_longueurs.ipynb`, tokens spéciaux [CLS] et [SEP] inclus) :
- 98,12 % des tickets anglais tiennent intégralement dans 128 tokens ;
- 99,62 % des tokens sont conservés (seuls 1,88 % sont légèrement tronqués) ;
- coût d'attention 4x plus faible que 256 (en base O(L^2)).
`max_length` reste entièrement paramétrable (ex. 192 ou 256) afin de tester
son impact sur le Macro-F1 en validation (Phase 4 et Phase 5).

Le module s'importe sans effet de bord : rien ne s'exécute tant qu'aucune
fonction n'est appelée. Vérification en ligne de commande :
    python src/tokenize_data.py
    python src/tokenize_data.py --max-length 256 --padding dynamic
"""

from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedTokenizerBase,
)

try:  # exécution directe : python src/tokenize_data.py
    from seed import set_seed
except ImportError:  # exécution en module : python -m src.tokenize_data
    from src.seed import set_seed

# --- Chemins et constantes partagés ---
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

MODEL_NAME = "distilbert-base-uncased"
DEFAULT_MAX_LENGTH = 128
MAX_DISTILBERT_LENGTH = 512
SEED = 42

REQUIRED_COLUMNS = ("id", "text", "type", "queue", "priority", "version")
VALID_SPLITS = ("train", "val", "test")
TARGETS = ("type", "queue", "priority")

# Ordre déterministe des classes (aligné avec docs/formats.md et src/prepare_data.py)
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

LABEL2ID: dict[str, dict[str, int]] = {
    target: {label: idx for idx, label in enumerate(classes)}
    for target, classes in LABEL_CLASSES.items()
}
ID2LABEL: dict[str, dict[int, str]] = {
    target: {idx: label for idx, label in enumerate(classes)}
    for target, classes in LABEL_CLASSES.items()
}

_ALLOWED_TOKENIZER_CLASSES = {
    "DistilBertTokenizerFast",
    "DistilBertTokenizer",
    "BertTokenizerFast",
    "BertTokenizer",
}


def _to_clean_str(value: Any) -> str:
    """Convertit une entrée en chaîne ; None / NaN deviennent une chaîne vide."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, float) and math.isnan(value):
        return ""
    if pd.isna(value):
        return ""
    return str(value)


def load_tokenizer(
    model_name: str = MODEL_NAME,
    use_fast: bool = True,
    verify_distilbert: bool = True,
) -> PreTrainedTokenizerBase:
    """Charge le tokenizer Hugging Face (compatible transformers 4.x et 5.x).

    Si le Hub Hugging Face est inaccessible, bascule automatiquement sur le cache
    local (`local_files_only=True`).
    """
    used_local_only = False
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=use_fast)
    except Exception as online_exc:
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, use_fast=use_fast, local_files_only=True
            )
            used_local_only = True
        except Exception as local_exc:
            raise RuntimeError(
                f"Impossible de charger le tokenizer '{model_name}' "
                f"(en ligne : {online_exc} ; cache local : {local_exc})."
            ) from local_exc

    if verify_distilbert and "distilbert" in model_name.lower():
        if not isinstance(tokenizer, PreTrainedTokenizerBase):
            raise TypeError(
                f"Tokenizer inattendu : {type(tokenizer).__name__}."
            )
        if type(tokenizer).__name__ not in _ALLOWED_TOKENIZER_CLASSES:
            raise TypeError(
                f"Classe tokenizer inattendue pour DistilBERT : {type(tokenizer).__name__}."
            )
        try:
            cfg = AutoConfig.from_pretrained(model_name, local_files_only=used_local_only)
            model_type = getattr(cfg, "model_type", None)
            if model_type != "distilbert":
                raise ValueError(
                    f"config.model_type inattendu : {model_type!r} (attendu : 'distilbert')."
                )
        except ValueError:
            raise
        except Exception as cfg_exc:
            warnings.warn(
                f"Vérification AutoConfig ignorée ({cfg_exc}).",
                RuntimeWarning,
            )
        if tokenizer.cls_token != "[CLS]" or tokenizer.sep_token != "[SEP]":
            raise ValueError(
                f"Tokens spéciaux DistilBERT inattendus : "
                f"CLS={tokenizer.cls_token!r}, SEP={tokenizer.sep_token!r}."
            )

    return tokenizer


def validate_max_length(
    max_length: int,
    tokenizer: PreTrainedTokenizerBase | None = None,
) -> int:
    """Vérifie que `max_length` est un entier valide dans les limites du modèle."""
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise TypeError(f"max_length doit être un entier, reçu : {type(max_length).__name__}.")
    limit = MAX_DISTILBERT_LENGTH
    if tokenizer is not None:
        tok_max = getattr(tokenizer, "model_max_length", MAX_DISTILBERT_LENGTH)
        if isinstance(tok_max, int) and 0 < tok_max <= 4096:
            limit = min(limit, tok_max)
    if max_length < 2 or max_length > limit:
        raise ValueError(
            f"max_length invalide : {max_length}. Attendu : entre 2 et {limit}."
        )
    return max_length


def load_split(
    split: str,
    data_dir: Path | str = DATA_DIR,
) -> pd.DataFrame:
    """Charge `train.csv`, `val.csv` ou `test.csv` et valide schéma et labels."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Partition inconnue : {split!r}. Choix : {VALID_SPLITS}.")

    csv_path = Path(data_dir) / f"{split}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Partition introuvable : {csv_path}. "
            "Exécutez d'abord : python src/prepare_data.py"
        )

    df = pd.read_csv(csv_path, encoding="utf-8")
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} : colonnes manquantes : {missing}.")

    if df.empty:
        raise ValueError(f"{csv_path} est vide.")

    if df["text"].isna().any():
        raise ValueError(f"{csv_path} contient des valeurs manquantes dans 'text'.")

    for target in TARGETS:
        unknown = set(df[target].astype(str).unique()) - set(LABEL_CLASSES[target])
        if unknown:
            raise ValueError(
                f"{csv_path} : labels inconnus pour '{target}' : {sorted(unknown)}."
            )

    return df


def tokenize_texts(
    texts: str | Sequence[Any],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = DEFAULT_MAX_LENGTH,
    padding: bool | str = "max_length",
    truncation: bool = True,
    return_tensors: str | None = None,
):
    """Tokenise un texte ou une liste de textes pour DistilBERT.

    - Ajoute toujours `[CLS]` et `[SEP]` (`add_special_tokens=True`).
    - N'émet pas `token_type_ids` (non utilisé par DistilBERT).
    - `padding="max_length"` : complétion fixe à `max_length`.
    - `padding=False` : sans complétion (utile pour le padding dynamique par batch).
    - `padding=True` / `"longest"` : complétion au texte le plus long du lot.
    """
    validate_max_length(max_length, tokenizer)

    if isinstance(texts, str):
        clean_texts = [_to_clean_str(texts)]
    else:
        clean_texts = [_to_clean_str(t) for t in texts]

    return tokenizer(
        clean_texts,
        add_special_tokens=True,
        truncation=truncation,
        max_length=max_length if truncation else None,
        padding=padding,
        return_attention_mask=True,
        return_token_type_ids=False,
        return_tensors=return_tensors,
    )


def encode_labels(values: Sequence[Any], target: str) -> np.ndarray:
    """Encode des labels textuels en identifiants entiers (`int64`)."""
    if target not in LABEL2ID:
        raise ValueError(f"Cible inconnue : {target!r}. Choix : {TARGETS}.")
    mapping = LABEL2ID[target]
    encoded = np.empty(len(values), dtype=np.int64)
    for i, val in enumerate(values):
        key = _to_clean_str(val)
        if key not in mapping:
            raise ValueError(
                f"Label inconnu pour '{target}' à l'index {i} : {val!r}. "
                f"Attendus : {LABEL_CLASSES[target]}."
            )
        encoded[i] = mapping[key]
    return encoded


def decode_labels(ids: Sequence[int], target: str) -> list[str]:
    """Convertit des identifiants entiers en labels textuels."""
    if target not in ID2LABEL:
        raise ValueError(f"Cible inconnue : {target!r}. Choix : {TARGETS}.")
    mapping = ID2LABEL[target]
    decoded: list[str] = []
    for raw_id in ids:
        idx = int(raw_id)
        if idx not in mapping:
            raise ValueError(
                f"ID de classe invalide pour '{target}' : {idx}. "
                f"Attendus : 0..{len(mapping) - 1}."
            )
        decoded.append(mapping[idx])
    return decoded


def measure_token_lengths(
    texts: Sequence[Any],
    tokenizer: PreTrainedTokenizerBase,
    batch_size: int = 512,
) -> np.ndarray:
    """Mesure le nombre réel de tokens DistilBERT sans troncature ni padding."""
    clean_texts = [_to_clean_str(t) for t in texts]
    lengths = np.empty(len(clean_texts), dtype=np.int64)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Token indices sequence length is longer than the specified maximum sequence length.*",
        )
        for start in range(0, len(clean_texts), batch_size):
            end = min(start + batch_size, len(clean_texts))
            enc = tokenizer(
                clean_texts[start:end],
                add_special_tokens=True,
                truncation=False,
                padding=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )
            lengths[start:end] = np.fromiter(
                (len(ids) for ids in enc["input_ids"]),
                dtype=np.int64,
                count=end - start,
            )
    return lengths


class CompassDataset(Dataset):
    """Dataset PyTorch prêt pour DistilBERT mono-tâche ou multi-tâches.

    - Si `target` vaut `"type"`, `"queue"` ou `"priority"` :
      `item["labels"]` est un tenseur scalaire `torch.long`.
    - Si `target` vaut `None` (mode multi-tâches) :
      `item["labels"]` est un dictionnaire `{cible: tenseur scalaire torch.long}`.
    - Si `has_labels=False` (inférence seule) : `item` ne contient pas `"labels"`.
    - Si `include_id=True` : `item["id"]` conserve l'identifiant original du ticket.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: PreTrainedTokenizerBase,
        target: str | None = "type",
        max_length: int = DEFAULT_MAX_LENGTH,
        padding: bool | str = "max_length",
        include_id: bool = False,
        has_labels: bool = True,
    ) -> None:
        if "text" not in df.columns:
            raise KeyError("La colonne 'text' est absente du DataFrame.")
        if target is not None and target not in TARGETS:
            raise ValueError(f"Cible inconnue : {target!r}. Choix : {TARGETS} ou None (multi-tâches).")
        if include_id and "id" not in df.columns:
            raise KeyError("La colonne 'id' est requise quand include_id=True.")

        self.target = target
        self.max_length = validate_max_length(max_length, tokenizer)
        self.padding = padding
        self.include_id = include_id
        self.has_labels = has_labels

        # Tokenisation unique en amont (plus rapide qu'à chaque __getitem__).
        encodings = tokenize_texts(
            df["text"].tolist(),
            tokenizer=tokenizer,
            max_length=self.max_length,
            padding=padding,
            truncation=True,
            return_tensors=None,
        )
        self.input_ids: list[list[int]] = encodings["input_ids"]
        self.attention_mask: list[list[int]] = encodings["attention_mask"]
        self.ids: np.ndarray | None = (
            df["id"].to_numpy(dtype=np.int64) if include_id else None
        )

        self.labels: np.ndarray | None = None
        self.multitask_labels: dict[str, np.ndarray] | None = None
        if has_labels:
            if target is not None:
                self.labels = encode_labels(df[target].tolist(), target)
            else:
                self.multitask_labels = {
                    t: encode_labels(df[t].tolist(), t) for t in TARGETS
                }

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }
        if self.padding == "max_length":
            item["input_ids"] = torch.tensor(item["input_ids"], dtype=torch.long)
            item["attention_mask"] = torch.tensor(item["attention_mask"], dtype=torch.long)

        if self.include_id and self.ids is not None:
            item["id"] = int(self.ids[idx])

        if self.has_labels:
            if self.target is not None and self.labels is not None:
                item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
            elif self.multitask_labels is not None:
                item["labels"] = {
                    t: torch.tensor(self.multitask_labels[t][idx], dtype=torch.long)
                    for t in TARGETS
                }
        return item


class CompassCollator:
    """Collator compatible mono-tâche, multi-tâches, padding dynamique et suivi d'`id`."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        pad_to_multiple_of: int | None = None,
    ) -> None:
        self._hf_collator = DataCollatorWithPadding(
            tokenizer=tokenizer,
            padding=True,
            pad_to_multiple_of=pad_to_multiple_of,
            return_tensors="pt",
        )

    def __call__(self, features: list[Mapping[str, Any]]) -> dict[str, Any]:
        text_features = [
            {
                "input_ids": f["input_ids"],
                "attention_mask": f["attention_mask"],
            }
            for f in features
        ]
        batch: dict[str, Any] = dict(self._hf_collator(text_features))

        if "id" in features[0]:
            batch["id"] = torch.tensor([int(f["id"]) for f in features], dtype=torch.long)

        if "labels" in features[0]:
            first_label = features[0]["labels"]
            if isinstance(first_label, dict):
                batch["labels"] = {
                    t: torch.stack([f["labels"][t] for f in features]).to(torch.long)
                    for t in first_label
                }
            else:
                batch["labels"] = torch.stack([f["labels"] for f in features]).to(torch.long)

        return batch


def build_collator(
    tokenizer: PreTrainedTokenizerBase,
    pad_to_multiple_of: int | None = None,
) -> CompassCollator:
    """Construit le collator dynamique partagé par l'entraînement et l'évaluation."""
    return CompassCollator(tokenizer=tokenizer, pad_to_multiple_of=pad_to_multiple_of)


def build_dataloader(
    split: str,
    tokenizer: PreTrainedTokenizerBase,
    target: str | None = "type",
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = 32,
    shuffle: bool | None = None,
    padding: bool | str = "max_length",
    include_id: bool = False,
    data_dir: Path | str = DATA_DIR,
    num_workers: int = 0,
    seed: int = SEED,
    pad_to_multiple_of: int | None = None,
) -> DataLoader:
    """Crée un `DataLoader` PyTorch prêt à l'emploi pour `train`, `val` ou `test`.

    Par défaut : `shuffle=True` uniquement pour `train`, `False` pour `val`/`test`.
    Accepte `padding="max_length"` (fixe) ou `padding=False` (dynamique par batch).
    """
    df = load_split(split, data_dir=data_dir)
    dataset = CompassDataset(
        df=df,
        tokenizer=tokenizer,
        target=target,
        max_length=max_length,
        padding=padding,
        include_id=include_id,
        has_labels=True,
    )

    if shuffle is None:
        shuffle = split == "train"

    generator = torch.Generator()
    generator.manual_seed(seed)

    collate_fn = (
        build_collator(tokenizer, pad_to_multiple_of=pad_to_multiple_of)
        if padding is False or include_id or target is None
        else None
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        generator=generator if shuffle else None,
        pin_memory=torch.cuda.is_available(),
    )


def _summarize_lengths(name: str, lengths: np.ndarray, max_length: int) -> None:
    """Affiche un résumé concis des longueurs réelles en tokens DistilBERT."""
    pct_over = float((lengths > max_length).mean() * 100.0)
    pct_over_256 = float((lengths > 256).mean() * 100.0)
    print(
        f"  {name:5s} (n={len(lengths):5d}) : "
        f"moy={lengths.mean():.2f}, méd={np.median(lengths):.1f}, "
        f"P95={np.percentile(lengths, 95):.1f}, max={lengths.max()}, "
        f">{max_length}: {int((lengths > max_length).sum())} ({pct_over:.2f} %), "
        f">256: {int((lengths > 256).sum())} ({pct_over_256:.2f} %)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Vérification de la tokenisation DistilBERT sur les partitions COMPASS."
    )
    parser.add_argument("--model-name", default=MODEL_NAME, help="Modèle Hugging Face.")
    parser.add_argument(
        "--max-length", type=int, default=DEFAULT_MAX_LENGTH, help="Longueur maximale en tokens."
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Taille de lot de test.")
    parser.add_argument(
        "--padding",
        choices=("max_length", "dynamic"),
        default="max_length",
        help="Stratégie de padding pour le test de DataLoader.",
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Dossier des CSV préparés.")
    args = parser.parse_args()

    set_seed(SEED)
    tokenizer = load_tokenizer(args.model_name)
    max_length = validate_max_length(args.max_length, tokenizer)
    padding_arg: bool | str = False if args.padding == "dynamic" else "max_length"

    print("=== Tokenizer chargé ===")
    print(f"  Modèle   : {tokenizer.name_or_path} ({type(tokenizer).__name__}, is_fast={tokenizer.is_fast})")
    print(f"  Vocab    : {tokenizer.vocab_size:,} | max_length={max_length} | padding={args.padding}")
    print(f"  Spéciaux : CLS={tokenizer.cls_token!r} ({tokenizer.cls_token_id}), "
          f"SEP={tokenizer.sep_token!r} ({tokenizer.sep_token_id}), "
          f"PAD={tokenizer.pad_token!r} ({tokenizer.pad_token_id})")

    print("\n=== Longueurs réelles en tokens (train & val, sans troncature) ===")
    for split in ("train", "val"):
        df_split = load_split(split, data_dir=args.data_dir)
        lengths = measure_token_lengths(df_split["text"].tolist(), tokenizer)
        _summarize_lengths(split, lengths, max_length=max_length)

    # Contrôle d'intégrité seul sur test.csv (pas de choix d'hyperparamètre sur test)
    df_test = load_split("test", data_dir=args.data_dir)
    print(f"\n  test.csv validé (schéma et labels uniquement) : {df_test.shape}")

    print("\n=== Test DataLoader mono-tâche (cible='type') ===")
    train_loader = build_dataloader(
        "train",
        tokenizer=tokenizer,
        target="type",
        max_length=max_length,
        batch_size=args.batch_size,
        padding=padding_arg,
        include_id=True,
        data_dir=args.data_dir,
    )
    batch = next(iter(train_loader))
    print(f"  input_ids      : {tuple(batch['input_ids'].shape)} {batch['input_ids'].dtype}")
    print(f"  attention_mask : {tuple(batch['attention_mask'].shape)} {batch['attention_mask'].dtype}")
    print(f"  labels         : {tuple(batch['labels'].shape)} {batch['labels'].dtype}")
    print(f"  id             : {tuple(batch['id'].shape)} {batch['id'].dtype}")

    print("\n=== Test DataLoader multi-tâches (target=None) ===")
    val_loader = build_dataloader(
        "val",
        tokenizer=tokenizer,
        target=None,
        max_length=max_length,
        batch_size=args.batch_size,
        padding=padding_arg,
        include_id=True,
        data_dir=args.data_dir,
    )
    mbatch = next(iter(val_loader))
    label_shapes = {k: tuple(v.shape) for k, v in mbatch["labels"].items()}
    print(f"  input_ids      : {tuple(mbatch['input_ids'].shape)}")
    print(f"  attention_mask : {tuple(mbatch['attention_mask'].shape)}")
    print(f"  labels (dict)  : {label_shapes}")

    print("\nValidation src/tokenize_data.py réussie.")


if __name__ == "__main__":
    main()
