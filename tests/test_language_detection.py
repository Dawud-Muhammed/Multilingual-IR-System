from core.language_detection import detect_language


def test_detect_english():
    assert detect_language("This is an English sentence.") == "en"


def test_detect_amharic():
    assert detect_language("ይህ የአማርኛ ጽሑፍ ነው") == "am"
