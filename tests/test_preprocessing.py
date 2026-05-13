import unicodedata

from core.preprocessing import preprocess_text


def test_preprocess_english_removes_stopwords_and_stems():
    tokens = preprocess_text("The running fox jumps quickly", "en")
    assert "the" not in tokens
    assert "run" in tokens


def test_preprocess_amharic_returns_tokens():
    tokens = preprocess_text("አማርኛ ጽሑፍ ምሳሌ", "am")
    assert tokens


def test_preprocess_amharic_unicode_normalization_equivalence():
    text_nfc = "አማርኛ ጽሑፍ"
    text_nfd = unicodedata.normalize("NFD", text_nfc)

    assert preprocess_text(text_nfc, "am") == preprocess_text(text_nfd, "am")


def test_preprocess_amharic_expanded_stopwords_removed():
    tokens = preprocess_text("እኔ እና እሱ በ ቤት ነው", "am")

    assert "እኔ" not in tokens
    assert "እና" not in tokens
    assert "በ" not in tokens
    assert "ነው" not in tokens
    assert "ቤት" in tokens


def test_preprocess_amharic_stacked_suffix_stripping():
    tokens = preprocess_text("ተማሪዎችን", "am")

    assert tokens == ["ተማሪ"]
