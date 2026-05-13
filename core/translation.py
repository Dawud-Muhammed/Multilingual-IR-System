import logging

try:
    from deep_translator import GoogleTranslator
except ImportError:  # pragma: no cover - optional dependency fallback
    GoogleTranslator = None


logger = logging.getLogger(__name__)


def translate_text(text: str, dest_language: str) -> str:
    if not text:
        return ""

    if GoogleTranslator is None:
        logger.warning("deep-translator is unavailable; returning the original text")
        return text

    try:
        translator = GoogleTranslator(source="auto", target=dest_language)
        result = translator.translate(text)
        return str(result)
    except Exception as exc:  # pragma: no cover - network-dependent fallback
        logger.exception("Translation failed: %s", exc)
        return text
