import pytest

from polyshield.ingestion.chunking import (
    sentence_aware_chunk_text_with_offsets,
)


def test_empty_text_returns_no_chunks():
    assert sentence_aware_chunk_text_with_offsets("") == []


def test_single_sentence_stays_intact():
    text = "This is a complete sentence."
    chunks = sentence_aware_chunk_text_with_offsets(
        text,
        chunk_size=100,
        sentence_overlap=0,
    )

    assert len(chunks) == 1
    assert chunks[0].text == text
    assert chunks[0].start == 0
    assert chunks[0].end == len(text)


def test_multiple_sentences_are_grouped_under_size_limit():
    text = "First sentence. Second sentence. Third sentence."
    chunks = sentence_aware_chunk_text_with_offsets(
        text,
        chunk_size=34,
        sentence_overlap=0,
    )

    assert len(chunks) >= 2
    assert all(len(chunk.text) <= 34 for chunk in chunks)


def test_hindi_danda_is_recognized_as_sentence_boundary():
    text = "यह पहला वाक्य है। यह दूसरा वाक्य है।"
    chunks = sentence_aware_chunk_text_with_offsets(
        text,
        chunk_size=100,
        sentence_overlap=0,
    )

    assert len(chunks) == 1
    assert chunks[0].text == text


def test_arabic_question_mark_is_recognized():
    text = "هل هذا اختبار؟ نعم، هذا اختبار."
    chunks = sentence_aware_chunk_text_with_offsets(
        text,
        chunk_size=100,
        sentence_overlap=0,
    )

    assert len(chunks) == 1
    assert chunks[0].text == text


def test_original_text_and_offsets_are_preserved():
    text = "First sentence. Second sentence. Third sentence."
    chunks = sentence_aware_chunk_text_with_offsets(
        text,
        chunk_size=20,
        sentence_overlap=0,
    )

    for chunk in chunks:
        assert chunk.text == text[chunk.start : chunk.end]


def test_sentence_overlap_repeats_previous_sentence():
    text = "First sentence. Second sentence. Third sentence."
    chunks = sentence_aware_chunk_text_with_offsets(
        text,
        chunk_size=33,
        sentence_overlap=1,
    )

    assert len(chunks) >= 2
    assert chunks[0].text == "First sentence. Second sentence. "
    assert chunks[1].text.startswith("Second sentence.")


def test_long_sentence_uses_character_fallback():
    text = "A" * 80 + "."
    chunks = sentence_aware_chunk_text_with_offsets(
        text,
        chunk_size=25,
        sentence_overlap=0,
    )

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 25 for chunk in chunks)


def test_chunk_ids_are_sequential():
    text = "One. Two. Three. Four."
    chunks = sentence_aware_chunk_text_with_offsets(
        text,
        chunk_size=10,
        sentence_overlap=0,
    )

    assert [chunk.chunk_id for chunk in chunks] == list(range(len(chunks)))


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_invalid_chunk_size_is_rejected(chunk_size):
    with pytest.raises(ValueError):
        sentence_aware_chunk_text_with_offsets(
            "Some text.",
            chunk_size=chunk_size,
        )


def test_negative_sentence_overlap_is_rejected():
    with pytest.raises(ValueError):
        sentence_aware_chunk_text_with_offsets(
            "Some text.",
            sentence_overlap=-1,
        )


def test_non_string_input_is_rejected():
    with pytest.raises(TypeError):
        sentence_aware_chunk_text_with_offsets(None)
