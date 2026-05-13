import logging
import re

from langdetect import LangDetectException, detect


logger = logging.getLogger(__name__)
ETHIOPIC_RE = re.compile(r"[\u1200-\u137F]")


def detect_language(text: str) -> str:
    if not text or not text.strip():
        return "unknown"

    if ETHIOPIC_RE.search(text):
        return "am"

    try:
        detected = detect(text)
        if detected.startswith("am"):
            return "am"
        if detected.startswith("en"):
            return "en"
        return detected
    except LangDetectException:
        logger.warning("Language detection failed for input text")
        return "unknown"
