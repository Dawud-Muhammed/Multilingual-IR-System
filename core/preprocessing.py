import re
import unicodedata
from functools import lru_cache
from typing import List

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


AMHARIC_STOPWORDS = {
    "አለ",
    "አሉ",
    "ነበር",
    "ነበሩ",
    "ነው",
    "ናቸው",
    "ነች",
    "ነኝ",
    "ነህ",
    "ነሽ",
    "ይህ",
    "ይች",
    "ያ",
    "ያለ",
    "ያሉ",
    "እኔ",
    "አንተ",
    "አንቺ",
    "እሱ",
    "እሷ",
    "እኛ",
    "እናንተ",
    "እነሱ",
    "እና",
    "ወይም",
    "ግን",
    "ምክንያቱም",
    "ስለዚህ",
    "ከዚህ",
    "እንደ",
    "እንዲ",
    "እዚህ",
    "እዚያ",
    "የ",
    "ለ",
    "በ",
    "ከ",
    "ወደ",
    "ላይ",
    "ውስጥ",
    "ስለ",
    "ብቻ",
    "ሁሉ",
    "በጣም",
    "እጅግ",
    "ብዙ",
    "አንድ",
    "ሁለት",
    "ሶስት",
    "አሁን",
    "ቀድሞ",
    "ኋላ",
    "ዛሬ",
    "ትናንት",
    "ነገ",
    "ማን",
    "ምን",
    "የት",
    "መቼ",
    "እንዴት",
    "ለምን",
}

stemmer = PorterStemmer()
LATIN_UPPER_RE = re.compile(r"[A-Z]")
TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[\u1200-\u137F]+")
GENERIC_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
AMHARIC_SUFFIXES = (
    "ዎችን",
    "ዎች",
    "ኦች",
    "ኛው",
    "ኞች",
    "ችን",
    "ች",
    "ኛ",
    "ው",
    "ን",
    "ም",
)


def _ensure_nltk_resources() -> None:
    try:
        stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)


@lru_cache(maxsize=2)
def _english_stopwords() -> set[str]:
    _ensure_nltk_resources()
    return set(stopwords.words("english"))


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFC", str(text))
    normalized = normalized.replace("\u200c", "").replace("\u200d", "")
    return re.sub(r"\s+", " ", normalized.strip())


def _lowercase_latin_only(text: str) -> str:
    return LATIN_UPPER_RE.sub(lambda match: match.group(0).lower(), text)


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text)


def preprocess_text(text: str, language: str) -> List[str]:
    normalized = normalize_text(text)

    lang = (language or "").lower()
    if lang == "en":
        tokens = tokenize(_lowercase_latin_only(normalized))
    elif lang == "am":
        tokens = re.findall(r"[\u1200-\u137F]+", normalized)
    else:
        tokens = GENERIC_TOKEN_RE.findall(_lowercase_latin_only(normalized))

    if lang == "en":
        stop_words = _english_stopwords()
        return [stemmer.stem(token) for token in tokens if token not in stop_words]

    if lang == "am":
        filtered = [token for token in tokens if token not in AMHARIC_STOPWORDS]
        return [stemmed for stemmed in (_simple_amharic_stem(token) for token in filtered) if stemmed]

    return tokens


def _simple_amharic_stem(token: str) -> str:
    stemmed = token
    for suffix in AMHARIC_SUFFIXES:
        # Allow deterministic stacked stripping while protecting very short stems.
        while stemmed.endswith(suffix) and len(stemmed) > len(suffix) + 2:
            stemmed = stemmed[: -len(suffix)]
    return stemmed
