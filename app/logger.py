"""Phase 7 — Journalisation JSONL des requêtes d'inférence COMPASS (sans données texte)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.prepare_data import clean_text
from src.tokenize_data import TARGETS

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_PATH = ROOT / "logs" / "requests.jsonl"


def log_request(
    subject: str | None,
    body: str | None,
    result: dict[str, dict[str, Any]] | None = None,
    error: str | Exception | None = None,
    log_path: Path | str = DEFAULT_LOG_PATH,
) -> bool:
    """Ajoute une ligne JSON dans `logs/requests.jsonl` sans jamais écrire le texte du ticket.

    Champs enregistrés :
    - `timestamp` (UTC ISO 8601)
    - `text_length` (longueur du texte nettoyé)
    - `predictions` (3 classes prédites et confiances associées)
    - `error` (message d'erreur éventuel)

    Une erreur d'écriture est interceptée silencieusement pour ne jamais bloquer l'application.
    """
    try:
        cleaned = clean_text(subject, body)
        predictions: dict[str, dict[str, Any]] | None = None
        if result is not None:
            predictions = {
                target: {
                    "label": result[target]["label"],
                    "confidence": float(result[target]["confidence"]),
                }
                for target in TARGETS
                if target in result
            }

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "text_length": len(cleaned),
            "predictions": predictions,
            "error": str(error) if error is not None else None,
        }

        target_path = Path(log_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with target_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return True
    except Exception:
        return False
