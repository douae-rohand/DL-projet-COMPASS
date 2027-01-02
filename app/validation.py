"""Phase 7 — Validation et nettoyage des entrées utilisateur pour l'application COMPASS."""

from __future__ import annotations

import unicodedata
from typing import Any

MAX_INPUT_LENGTH = 5000
_ALLOWED_CONTROL_CHARS = {"\n", "\r", "\t"}


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _strip_control_chars(text: str) -> tuple[str, bool]:
    """Supprime les caractères de contrôle Unicode (catégorie Cc) hors retours/tabulations."""
    cleaned_chars: list[str] = []
    removed = False
    for ch in text:
        if ch in _ALLOWED_CONTROL_CHARS or unicodedata.category(ch) != "Cc":
            cleaned_chars.append(ch)
        else:
            removed = True
    return "".join(cleaned_chars).strip(), removed


def validate_input(
    subject: str | None,
    body: str | None,
    max_length: int = MAX_INPUT_LENGTH,
) -> tuple[str, str, list[str]]:
    """Valide et normalise `subject` et `body`.

    - Accepte `None`.
    - Supprime les caractères de contrôle.
    - Lève `ValueError` si les deux champs sont vides après nettoyage.
    - Tronque chaque champ au-delà de `max_length` (5000 par défaut) avec avertissement.

    Retourne `(subject_clean, body_clean, warnings)`.
    """
    warnings: list[str] = []

    clean_subject, subj_ctrl_removed = _strip_control_chars(_to_text(subject))
    clean_body, body_ctrl_removed = _strip_control_chars(_to_text(body))

    if subj_ctrl_removed or body_ctrl_removed:
        warnings.append("Des caractères de contrôle ont été supprimés de l'entrée.")

    if not clean_subject and not clean_body:
        raise ValueError("Le ticket est vide : renseignez au moins `subject` ou `body`.")

    if len(clean_subject) > max_length:
        clean_subject = clean_subject[:max_length]
        warnings.append(
            f"Le sujet dépassait {max_length} caractères et a été tronqué."
        )

    if len(clean_body) > max_length:
        clean_body = clean_body[:max_length]
        warnings.append(
            f"Le corps du ticket dépassait {max_length} caractères et a été tronqué."
        )

    return clean_subject, clean_body, warnings
