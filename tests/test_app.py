"""Tests unitaires Phase 7 pour validation, journalisation et inférence COMPASS."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.logger import log_request
from app.validation import MAX_INPUT_LENGTH, validate_input
from src.tokenize_data import LABEL_CLASSES, TARGETS

MODELS_DIR = ROOT / "models"


def _has_trained_models() -> bool:
    multitask = MODELS_DIR / "distilbert_multitask.pt"
    separate = [MODELS_DIR / f"distilbert_{t}.pt" for t in TARGETS]
    return multitask.is_file() or all(p.is_file() for p in separate)


def _exemple_prediction(subject: str | None, body: str | None) -> dict[str, dict[str, Any]]:
    """Retourne un exemple de prédiction conforme au contrat docs/formats.md (§ C)."""
    validate_input(subject, body)
    return {
        "type": {"label": LABEL_CLASSES["type"][1], "confidence": 0.9123},
        "queue": {"label": LABEL_CLASSES["queue"][9], "confidence": 0.7845},
        "priority": {"label": LABEL_CLASSES["priority"][2], "confidence": 0.8512},
    }


def _assert_prediction_format(result: dict[str, dict[str, Any]]) -> None:
    assert set(result.keys()) == set(TARGETS)
    for target in TARGETS:
        pred = result[target]
        assert "label" in pred and "confidence" in pred
        assert pred["label"] in LABEL_CLASSES[target]
        assert isinstance(pred["confidence"], float)
        assert 0.0 <= pred["confidence"] <= 1.0


def test_validate_input_valid_and_none() -> None:
    subj, body, warnings = validate_input("VPN issue", "Cannot connect to VPN.")
    assert subj == "VPN issue"
    assert body == "Cannot connect to VPN."
    assert warnings == []

    subj2, body2, warnings2 = validate_input(None, "Only body provided")
    assert subj2 == ""
    assert body2 == "Only body provided"
    assert warnings2 == []

    subj3, body3, warnings3 = validate_input("Only subject provided", None)
    assert subj3 == "Only subject provided"
    assert body3 == ""
    assert warnings3 == []


@pytest.mark.parametrize(
    "subject,body",
    [
        ("", ""),
        (None, None),
        ("   \t\n ", "  \r\n "),
        ("\x00\x01\x07\x1b", "\x7f"),
    ],
)
def test_validate_input_empty_raises(subject: str | None, body: str | None) -> None:
    with pytest.raises(ValueError):
        validate_input(subject, body)


def test_validate_input_truncates_over_5000_with_warning() -> None:
    long_subject = "S" * (MAX_INPUT_LENGTH + 250)
    long_body = "B" * (MAX_INPUT_LENGTH + 1000)

    subj, body, warnings = validate_input(long_subject, long_body)
    assert len(subj) == MAX_INPUT_LENGTH
    assert len(body) == MAX_INPUT_LENGTH
    assert len(warnings) == 2


def test_validate_input_removes_control_characters() -> None:
    raw_subject = "Urgent\x00\x07: server\x1b down\x7f"
    raw_body = "Error\x02 code 500\x08 on login.\nPlease check."

    subj, body, warnings = validate_input(raw_subject, raw_body)
    assert "\x00" not in subj and "\x07" not in subj and "\x1b" not in subj and "\x7f" not in subj
    assert "\x02" not in body and "\x08" not in body
    assert subj == "Urgent: server down"
    assert "Error code 500 on login.\nPlease check." == body
    assert len(warnings) == 1


def test_log_request_writes_jsonl_without_ticket_text(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "requests.jsonl"
    secret_subject = "SECRET_SUBJECT_TOKEN_XYZ"
    secret_body = "SECRET_BODY_TOKEN_ABC_12345"

    pred = _exemple_prediction(secret_subject, secret_body)
    ok = log_request(secret_subject, secret_body, result=pred, log_path=log_file)
    assert ok is True
    assert log_file.is_file()

    raw_content = log_file.read_text(encoding="utf-8")
    assert secret_subject not in raw_content
    assert secret_body not in raw_content

    lines = raw_content.strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])

    assert "timestamp" in record and isinstance(record["timestamp"], str)
    assert record["text_length"] == len(f"{secret_subject} {secret_body}")
    assert record["error"] is None
    assert set(record["predictions"].keys()) == set(TARGETS)
    for target in TARGETS:
        assert record["predictions"][target]["label"] == pred[target]["label"]
        assert record["predictions"][target]["confidence"] == pred[target]["confidence"]


def test_log_request_logs_error_and_never_raises_on_write_failure(tmp_path: Path) -> None:
    # Cas 1 : journalisation d'une erreur métier
    log_file = tmp_path / "requests.jsonl"
    ok = log_request("Test", "Body", result=None, error="ValueError: empty", log_path=log_file)
    assert ok is True
    record = json.loads(log_file.read_text(encoding="utf-8").strip())
    assert record["predictions"] is None
    assert record["error"] == "ValueError: empty"

    # Cas 2 : erreur d'écriture (cible = un répertoire existant) ne doit pas bloquer l'app
    bad_path = tmp_path / "existing_dir"
    bad_path.mkdir()
    ok_fail = log_request("Test", "Body", result=None, error=None, log_path=bad_path)
    assert ok_fail is False


@pytest.mark.skipif(
    not _has_trained_models(),
    reason="Aucun poids DistilBERT (.pt) présent dans models/.",
)
def test_real_predict_format() -> None:
    from app.inference import predict

    result = predict("Cannot login", "My password reset link is expired.")
    _assert_prediction_format(result)
