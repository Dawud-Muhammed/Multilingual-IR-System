import re
from functools import lru_cache
from typing import List

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


AMHARIC_STOPWORDS = {
    "እና",
    "ነው",
    "እንደ",
    "የ",
    "በ",
    "ለ",
    "ከ",
    "ስለ",
    "ላይ",
    "ይህ",
    "ያ",
}

stemmer = PorterStemmer()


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
    return re.sub(r"\s+", " ", text.strip().lower())


def tokenize(text: str) -> List[str]:
    return re.findall(r"[\w\u1200-\u137F]+", text.lower())


def preprocess_text(text: str, language: str) -> List[str]:
    normalized = normalize_text(text)
    tokens = tokenize(normalized)

    if language == "en":
        stop_words = _english_stopwords()
        return [stemmer.stem(token) for token in tokens if token not in stop_words]

    if language == "am":
        filtered = [token for token in tokens if token not in AMHARIC_STOPWORDS]
        return [_simple_amharic_stem(token) for token in filtered]

    return tokens


def _simple_amharic_stem(token: str) -> str:
    for suffix in ("ዎች", "ኛ", "ች", "ው", "ን", "ም"):
        if token.endswith(suffix) and len(token) > len(suffix) + 1:
            return token[: -len(suffix)]
    return token
