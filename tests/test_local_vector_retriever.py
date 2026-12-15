"""Tests for PolyShield's local vector retriever."""

import numpy as np
import pytest

from polyshield.retrieval.local_vector_retriever import (
    LocalVectorRetriever,
)


class FakeEmbedder:
    """Deterministic embedding model for retrieval tests."""

    model_name = "polyshield-test-embedder"
    dimension = 3

    @staticmethod
    def _vector(text):
        lowered = text.lower()

        if "cat" in lowered:
            return [1.0, 0.0, 0.0]

        if "dog" in lowered:
            return [0.0, 1.0, 0.0]

        return [0.0, 0.0, 1.0]

    def encode_passages(self, texts):
        return np.asarray(
            [self._vector(text) for text in texts],
            dtype=np.float32,
        )

    def encode_queries(self, texts):
        return np.asarray(
            [self._vector(text) for text in texts],
            dtype=np.float32,
        )


@pytest.fixture
def retriever():
    return LocalVectorRetriever(embedder=FakeEmbedder())


def test_add_chunks_creates_vector_index(retriever):
    added = retriever.add_chunks(
        [
            {
                "text": "Information about cats.",
                "source_id": "doc-1",
                "language": "en",
            },
            {
                "text": "Information about dogs.",
                "source_id": "doc-2",
                "language": "en",
            },
        ]
    )

    assert added == 2
    assert retriever.size == 2
    assert retriever.vectors.shape == (2, 3)


def test_search_ranks_relevant_chunk_first(retriever):
    retriever.add_chunks(
        [
            {
                "text": "Information about dogs.",
                "source_id": "dog-doc",
                "language": "en",
            },
            {
                "text": "Information about cats.",
                "source_id": "cat-doc",
                "language": "en",
            },
        ]
    )

    results = retriever.search("Tell me about cats.", top_k=2)

    assert len(results) == 2
    assert results[0]["source_id"] == "cat-doc"
    assert results[0]["score"] == pytest.approx(1.0)


def test_results_match_secure_rag_contract(retriever):
    retriever.add_chunks(
        [
            {
                "text": "A test document about cats.",
                "source_id": "doc-3",
                "language": "en",
            }
        ]
    )

    results = retriever.search("cats", top_k=1)

    assert len(results) == 1
    assert isinstance(results[0]["text"], str)
    assert results[0]["source_id"] == "doc-3"
    assert results[0]["language"] == "en"


def test_duplicate_chunks_are_not_indexed_twice(retriever):
    chunk = {
        "text": "Information about cats.",
        "source_id": "doc-1",
        "chunk_id": 0,
        "start": 0,
        "end": 25,
        "language": "en",
    }

    assert retriever.add_chunks([chunk]) == 1
    assert retriever.add_chunks([chunk]) == 0
    assert retriever.size == 1


def test_empty_index_returns_no_results(retriever):
    assert retriever.search("anything") == []


def test_invalid_search_arguments_are_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.search("", top_k=3)

    with pytest.raises(ValueError):
        retriever.search("cats", top_k=0)


def test_vectors_can_be_saved_and_loaded(
    retriever,
    tmp_path,
):
    retriever.add_chunks(
        [
            {
                "text": "Information about cats.",
                "source_id": "cat-doc",
                "language": "en",
                "start": 0,
                "end": 25,
            },
            {
                "text": "Information about dogs.",
                "source_id": "dog-doc",
                "language": "en",
                "start": 0,
                "end": 25,
            },
        ]
    )

    retriever.save(tmp_path)

    restored = LocalVectorRetriever(embedder=FakeEmbedder())
    restored.load(tmp_path)

    assert restored.size == 2

    result = restored.search("cats", top_k=1)

    assert len(result) == 1
    assert result[0]["source_id"] == "cat-doc"


def test_load_rejects_missing_vectors(tmp_path):
    retriever = LocalVectorRetriever(embedder=FakeEmbedder())

    with pytest.raises(FileNotFoundError):
        retriever.load(tmp_path)


def test_add_chunks_rejects_empty_text(retriever):
    with pytest.raises(ValueError):
        retriever.add_chunks([{"text": "   "}])


def test_search_preserves_original_offsets(retriever):
    retriever.add_chunks(
        [
            {
                "text": "A passage about cats.",
                "source_id": "document-1",
                "start": 120,
                "end": 141,
                "language": "en",
            }
        ]
    )

    result = retriever.search("cats", top_k=1)[0]

    assert result["start"] == 120
    assert result["end"] == 141
    assert result["source_id"] == "document-1"
