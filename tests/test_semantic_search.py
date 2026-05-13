import sys
import types

import numpy as np

from core.semantic_search import SemanticSearcher


class FakeSentenceTransformer:
    instances = []

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.encode_calls = 0
        FakeSentenceTransformer.instances.append(self)

    def encode(self, texts, convert_to_numpy=True, show_progress_bar=False):
        self.encode_calls += 1
        vectors = []
        for text in texts:
            value = str(text)
            if "apple" in value:
                vectors.append([1.0, 0.0])
            elif "banana" in value:
                vectors.append([0.2, 0.98])
            elif "__neg__" in value:
                vectors.append([-1.0, 0.0])
            elif "kiwi" in value:
                vectors.append([0.9, 0.1])
            else:
                vectors.append([0.0, 1.0])
        return np.array(vectors, dtype=np.float32)


def _install_fake_sentence_transformers(monkeypatch):
    SemanticSearcher._models = {}
    FakeSentenceTransformer.instances = []
    module = types.SimpleNamespace(SentenceTransformer=FakeSentenceTransformer)
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


def test_semantic_threshold_filters_low_and_negative_scores(monkeypatch, tmp_path):
    _install_fake_sentence_transformers(monkeypatch)
    searcher = SemanticSearcher(model_name="m1", min_similarity=0.3, cache_dir=str(tmp_path))
    searcher.encode_documents(
        [
            {"id": 1, "text": "apple fruit"},
            {"id": 2, "text": "banana fruit"},
            {"id": 3, "text": "__neg__ doc"},
        ]
    )

    results = searcher.semantic_search("apple", top_k=10)

    assert [row["id"] for row in results] == [1]
    assert results[0]["score"] > 0.9


def test_model_cache_isolated_by_model_name(monkeypatch, tmp_path):
    _install_fake_sentence_transformers(monkeypatch)

    searcher_a = SemanticSearcher(model_name="model-a", cache_dir=str(tmp_path))
    searcher_b = SemanticSearcher(model_name="model-b", cache_dir=str(tmp_path))

    assert searcher_a.model is not searcher_b.model
    assert set(SemanticSearcher._models.keys()) == {"model-a", "model-b"}


def test_incremental_embedding_updates_append_without_losing_existing(monkeypatch, tmp_path):
    _install_fake_sentence_transformers(monkeypatch)

    searcher = SemanticSearcher(model_name="m2", cache_dir=str(tmp_path))
    searcher.encode_documents([{"id": 1, "text": "apple"}])
    initial_ids = list(searcher.ids)
    initial_embedding = searcher.embeddings.copy()

    searcher.encode_documents([{"id": 2, "text": "banana"}], incremental=True)

    assert initial_ids == [1]
    assert searcher.ids == [1, 2]
    assert np.allclose(searcher.embeddings[0], initial_embedding[0])


def test_embedding_persistence_reloads_when_compatible(monkeypatch, tmp_path):
    _install_fake_sentence_transformers(monkeypatch)

    docs = [{"id": 1, "text": "apple"}, {"id": 2, "text": "banana"}]
    searcher_1 = SemanticSearcher(model_name="m3", cache_dir=str(tmp_path))
    model_1 = searcher_1.model
    searcher_1.encode_documents(docs)
    first_calls = model_1.encode_calls

    searcher_2 = SemanticSearcher(model_name="m3", cache_dir=str(tmp_path))
    model_2 = searcher_2.model
    searcher_2.encode_documents(docs)

    assert model_2 is model_1
    assert model_2.encode_calls == first_calls
    assert searcher_2.ids == [1, 2]


def test_embedding_cache_invalidated_when_documents_change(monkeypatch, tmp_path):
    _install_fake_sentence_transformers(monkeypatch)

    docs = [{"id": 1, "text": "apple"}]
    changed_docs = [{"id": 1, "text": "kiwi"}]

    searcher_1 = SemanticSearcher(model_name="m4", cache_dir=str(tmp_path))
    model = searcher_1.model
    searcher_1.encode_documents(docs)
    calls_before = model.encode_calls

    searcher_2 = SemanticSearcher(model_name="m4", cache_dir=str(tmp_path))
    searcher_2.encode_documents(changed_docs)

    assert model.encode_calls > calls_before
