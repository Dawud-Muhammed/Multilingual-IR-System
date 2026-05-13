from core.preprocessing import preprocess_text


def test_preprocess_english_removes_stopwords_and_stems():
    tokens = preprocess_text("The running fox jumps quickly", "en")
    assert "the" not in tokens
    assert "run" in tokens


def test_preprocess_amharic_returns_tokens():
    tokens = preprocess_text("አማርኛ ጽሑፍ ምሳሌ", "am")
    assert tokens
