import pytest
from fastapi import HTTPException

from api.language_detection import get_detected_language


def test_detect_language_returns_expected_payload(monkeypatch):
    monkeypatch.setattr("api.language_detection.detect_language", lambda text: "en")

    payload = get_detected_language(text="Hello world")

    assert payload == {"text": "Hello world", "language": "en"}


def test_detect_language_rejects_empty_text():
    with pytest.raises(HTTPException) as exc_info:
      get_detected_language(text="   ")

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "text cannot be empty"