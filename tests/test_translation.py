from core import translation
from core.translation import translate_text


def test_translate_fallback_when_dependency_missing(monkeypatch):
    monkeypatch.setattr(translation, "GoogleTranslator", None)

    assert translate_text("hello", "am") == "hello"


def test_translate_fallback_when_provider_raises(monkeypatch):
    class FailingTranslator:
        def __init__(self, source, target):
            self.source = source
            self.target = target

        def translate(self, text):
            raise RuntimeError("network down")

    monkeypatch.setattr(translation, "GoogleTranslator", FailingTranslator)

    assert translate_text("hello", "am") == "hello"
