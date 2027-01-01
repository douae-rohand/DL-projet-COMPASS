"""Phase 7 — Module d'inférence COMPASS (`predict(subject, body)`, Membre 2).

Implémente le contrat défini dans `docs/formats.md` (§ C) :
    predict(subject, body) -> dict

Retourne pour chacune des trois cibles (`type`, `queue`, `priority`) la classe
prédite et sa probabilité (confiance entre 0 et 1) :
    {
        "type": {"label": "Incident", "confidence": 0.9412},
        "queue": {"label": "Technical Support", "confidence": 0.7235},
        "priority": {"label": "high", "confidence": 0.8104},
    }

Charge automatiquement soit :
- le checkpoint multi-tâches (`models/distilbert_multitask.pt`), si présent ;
- soit les trois checkpoints séparés (`models/distilbert_{type,queue,priority}.pt`).

Aucune fausse prédiction n'est générée si les poids `.pt` sont absents : une
`FileNotFoundError` explicite est levée.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.prepare_data import clean_text
from src.tokenize_data import (
    DEFAULT_MAX_LENGTH,
    LABEL_CLASSES,
    MODEL_NAME,
    TARGETS,
    load_tokenizer,
    tokenize_texts,
)
from src.train import DistilBertClassifier
from src.train_multitask import MultiTaskDistilBERT

MODELS_DIR = ROOT / "models"
DEFAULT_MULTITASK_CKPT = MODELS_DIR / "distilbert_multitask.pt"


def _default_separate_ckpts(models_dir: Path = MODELS_DIR) -> dict[str, Path]:
    return {t: models_dir / f"distilbert_{t}.pt" for t in TARGETS}


class CompassPredictor:
    """Prédicteur PyTorch prêt pour l'application Streamlit (`app/app.py`)."""

    def __init__(
        self,
        models_dir: Path | str = MODELS_DIR,
        mode: str = "auto",
        device: str = "auto",
        multitask_ckpt: Path | str | None = None,
        separate_ckpts: dict[str, Path | str] | None = None,
        pretrained_backbone: bool = False,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.device = self._resolve_device(device)

        mt_path = Path(multitask_ckpt) if multitask_ckpt is not None else self.models_dir / "distilbert_multitask.pt"
        sep_paths = (
            {t: Path(p) for t, p in separate_ckpts.items()}
            if separate_ckpts is not None
            else _default_separate_ckpts(self.models_dir)
        )

        if mode == "auto":
            if mt_path.is_file():
                resolved_mode = "multitask"
            elif all(sep_paths[t].is_file() for t in TARGETS):
                resolved_mode = "separate"
            else:
                missing_sep = [str(sep_paths[t]) for t in TARGETS if not sep_paths[t].is_file()]
                raise FileNotFoundError(
                    "Aucun jeu de poids DistilBERT trouvé dans 'models/'.\n"
                    f"  - Multi-tâches attendu : {mt_path}\n"
                    f"  - Séparés manquants    : {missing_sep}\n"
                    "Entraînez d'abord les modèles (Colab/Kaggle GPU) via src/train.py "
                    "ou src/train_multitask.py, ou placez les fichiers .pt dans models/."
                )
        else:
            resolved_mode = mode

        self.mode = resolved_mode
        self.model_name = MODEL_NAME
        self.max_length = DEFAULT_MAX_LENGTH
        self.label_classes: dict[str, list[str]] = {t: list(LABEL_CLASSES[t]) for t in TARGETS}
        self._multitask_model: MultiTaskDistilBERT | None = None
        self._separate_models: dict[str, DistilBertClassifier] = {}
        self._per_target_max_length: dict[str, int] = {}

        if self.mode == "multitask":
            if not mt_path.is_file():
                raise FileNotFoundError(f"Checkpoint multi-tâches introuvable : {mt_path}")
            ckpt = torch.load(mt_path, map_location=self.device, weights_only=False)
            self.model_name = ckpt.get("model_name", MODEL_NAME)
            self.max_length = int(ckpt.get("max_length", DEFAULT_MAX_LENGTH))
            self.label_classes = {
                t: list(ckpt["label_classes"][t]) for t in TARGETS
            }
            num_labels_map = {t: len(self.label_classes[t]) for t in TARGETS}
            model = MultiTaskDistilBERT(
                model_name=self.model_name,
                num_labels_map=num_labels_map,
                dropout=float(ckpt.get("dropout", 0.2)),
                pretrained=pretrained_backbone,
            )
            model.load_state_dict(ckpt["state_dict"])
            model.to(self.device).eval()
            self._multitask_model = model
        elif self.mode == "separate":
            for t in TARGETS:
                p = sep_paths[t]
                if not p.is_file():
                    raise FileNotFoundError(f"Checkpoint manquant pour '{t}' : {p}")
                ckpt = torch.load(p, map_location=self.device, weights_only=False)
                model_name = ckpt.get("model_name", MODEL_NAME)
                self.model_name = model_name
                classes = list(ckpt.get("label_classes", LABEL_CLASSES[t]))
                self.label_classes[t] = classes
                self._per_target_max_length[t] = int(ckpt.get("max_length", DEFAULT_MAX_LENGTH))
                model = DistilBertClassifier(
                    model_name=model_name,
                    num_labels=len(classes),
                    dropout=float(ckpt.get("dropout", 0.2)),
                    pretrained=pretrained_backbone,
                )
                model.load_state_dict(ckpt["state_dict"])
                model.to(self.device).eval()
                self._separate_models[t] = model
        else:
            raise ValueError(f"Mode invalide : {mode!r}. Choix : 'auto', 'multitask', 'separate'.")

        self.tokenizer = load_tokenizer(self.model_name)

    @staticmethod
    def _resolve_device(device_arg: str) -> torch.device:
        if device_arg == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device_arg)

    @torch.no_grad()
    def predict(self, subject: str | None, body: str | None) -> dict[str, dict[str, Any]]:
        """Prédit `type`, `queue` et `priority` (+ confiance) à partir d'un ticket."""
        text = clean_text(subject, body)
        if not text:
            raise ValueError("Le ticket est vide : renseignez au moins `subject` ou `body`.")

        results: dict[str, dict[str, Any]] = {}
        if self.mode == "multitask":
            assert self._multitask_model is not None
            enc = tokenize_texts(
                text,
                tokenizer=self.tokenizer,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)
            logits_map = self._multitask_model(input_ids=input_ids, attention_mask=attention_mask)
            for t in TARGETS:
                probs = torch.softmax(logits_map[t][0].float(), dim=-1)
                conf, idx = torch.max(probs, dim=-1)
                results[t] = {
                    "label": self.label_classes[t][int(idx.item())],
                    "confidence": round(float(conf.item()), 6),
                }
        else:
            for t in TARGETS:
                enc = tokenize_texts(
                    text,
                    tokenizer=self.tokenizer,
                    max_length=self._per_target_max_length[t],
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].to(self.device)
                attention_mask = enc["attention_mask"].to(self.device)
                logits = self._separate_models[t](input_ids=input_ids, attention_mask=attention_mask)
                probs = torch.softmax(logits[0].float(), dim=-1)
                conf, idx = torch.max(probs, dim=-1)
                results[t] = {
                    "label": self.label_classes[t][int(idx.item())],
                    "confidence": round(float(conf.item()), 6),
                }

        return results


_CACHED_PREDICTOR: CompassPredictor | None = None


def get_predictor(
    models_dir: Path | str | None = None,
    mode: str = "auto",
) -> CompassPredictor:
    """Charge une seule fois le prédicteur en mémoire (cache pour Streamlit)."""
    global _CACHED_PREDICTOR
    if _CACHED_PREDICTOR is None:
        resolved_dir = Path(models_dir or os.environ.get("COMPASS_MODELS_DIR", MODELS_DIR))
        resolved_mode = os.environ.get("COMPASS_MODEL_MODE", mode)
        _CACHED_PREDICTOR = CompassPredictor(models_dir=resolved_dir, mode=resolved_mode)
    return _CACHED_PREDICTOR


def reset_predictor_cache() -> None:
    """Réinitialise le cache du prédicteur (utile pour les tests automatisés)."""
    global _CACHED_PREDICTOR
    _CACHED_PREDICTOR = None


def predict(subject: str | None, body: str | None) -> dict[str, dict[str, Any]]:
    """Fonction d'inférence publique conforme à `docs/formats.md` (§ C)."""
    return get_predictor().predict(subject, body)
