from types import SimpleNamespace

from api.search import search


class DummyQuery:
    def __init__(self, docs):
        self._docs = docs

    def all(self):
        return self._docs


class DummyDB:
    def __init__(self, docs):
        self._docs = docs

    def query(self, _model):
        return DummyQuery(self._docs)


def test_search_semantic_mode_returns_ui_compatible_shape(monkeypatch):
    docs = [
        SimpleNamespace(id=1, title="Doc A", content="Alpha content", language="en", source="unit"),
        SimpleNamespace(id=2, title="Doc B", content="Beta content", language="en", source="unit"),
    ]

    class FakeSearcher:
        def __init__(self, model_name, min_similarity):
            self.model_name = model_name
            self.min_similarity = min_similarity

        def encode_documents(self, semantic_docs):
            assert len(semantic_docs) == 2

        def semantic_search(self, query, top_k, min_similarity=None):
            assert query == "alpha"
            return [{"id": 1, "score": 0.91, "doc": {"id": 1}}]

    monkeypatch.setattr("api.search.SemanticSearcher", FakeSearcher)

    payload = search(
        q="alpha",
        ranking="semantic",
        top_k=5,
        min_similarity=0.2,
        db=DummyDB(docs),
    )

    assert payload["ranking"] == "semantic"
    assert len(payload["results"]) == 1
    result = payload["results"][0]
    assert result["id"] == 1
    assert result["title"] == "Doc A"
    assert "snippet" in result
    assert "content" in result
