import logging

try:
    from googletrans import Translator
except ImportError:  # pragma: no cover - optional dependency fallback
    Translator = None


logger = logging.getLogger(__name__)
_translator = Translator() if Translator is not None else None


def translate_text(text: str, dest_language: str) -> str:
    if not text:
        return ""

    if _translator is None:
        logger.warning("googletrans is unavailable; returning the original text")
        return text

    try:
        result = _translator.translate(text, dest=dest_language)
        return result.text
    except Exception as exc:  # pragma: no cover - network-dependent fallback
        logger.exception("Translation failed: %s", exc)
        return text
