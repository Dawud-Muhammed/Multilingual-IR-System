from core.indexing import IRCore


def test_ircore_build_index_and_rank(monkeypatch):
    core = IRCore(db_config={"database": "multilingual_ir_test"}, create_schema=False)
    monkeypatch.setattr("core.indexing.translate_text", lambda text, dest_language: text)

    documents = [
        {"id": 1, "title": "English doc", "content": "Search engines rank documents", "language": "en", "source": "demo"},
        {"id": 2, "title": "Amharic doc", "content": "ፍለጋ ሰርች ሰነዶች", "language": "am", "source": "demo"},
    ]

    core.build_index(documents)
    results = core.compute_bm25("search documents")

    assert results
    assert results[0]["id"] == 1
    assert results[0]["score"] >= results[-1]["score"]


def test_ircore_preprocess_amharic_preserves_ethiopic():
    core = IRCore(db_config={"database": "multilingual_ir_test"}, create_schema=False)
    tokens = core.preprocess("ይህ የአማርኛ ጽሑፍ ነው", "am")

    assert tokens
    assert all(any("\u1200" <= char <= "\u137f" for char in token) for token in tokens)
