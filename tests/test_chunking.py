from polyshield.ingestion.chunking import chunk_text


def test_empty_text():
    assert chunk_text("") == []


def test_chunks_cover_text_and_overlap():
    text = "abcdefghijklmnopqrstuvwxyz"
    chunks = chunk_text(text, chunk_size=10, overlap=2)
    assert chunks[0] == text[:10]
    assert chunks[1].startswith(chunks[0][-2:])
    assert "".join([chunks[0], *[chunk[2:] for chunk in chunks[1:]]]) == text


def test_invalid_overlap():
    import pytest

    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=3, overlap=3)
