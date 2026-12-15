from polyshield.ingestion.chunking import (
    _sentence_spans,
    sentence_aware_chunk_text_with_offsets,
)


def test_amharic_sentence_punctuation_is_recognized():
    text = "የመጀመሪያ ዓረፍተ ነገር። ሁለተኛ ዓረፍተ ነገር።"

    spans = _sentence_spans(text)

    assert len(spans) == 2
    assert "".join(text[start:end] for start, end in spans) == text


def test_khmer_sentence_punctuation_is_recognized():
    text = "សុវត្ថិភាពមានសារៈសំខាន់។ ប្រព័ន្ធត្រូវការការការពារ។"

    spans = _sentence_spans(text)

    assert len(spans) == 2
    assert "".join(text[start:end] for start, end in spans) == text


def test_thai_newline_separates_sentences():
    text = (
        "ความปลอดภัยของคอมพิวเตอร์ช่วยปกป้องระบบสารสนเทศ\n"
        "การยืนยันตัวตนช่วยลดการเข้าถึงโดยไม่ได้รับอนุญาต\n"
        "องค์กรควรทบทวนนโยบายความปลอดภัย"
    )

    spans = _sentence_spans(text)

    assert len(spans) == 3
    assert "".join(text[start:end] for start, end in spans) == text


def test_hindi_danda_is_recognized():
    text = "पहला वाक्य। दूसरा वाक्य। तीसरा वाक्य।"

    spans = _sentence_spans(text)

    assert len(spans) == 3


def test_mixed_punctuation_and_newlines_are_preserved():
    text = "First sentence. Second sentence!\nतीसरा वाक्य। សុវត្ថិភាពមានសារៈសំខាន់។"

    spans = _sentence_spans(text)

    assert len(spans) == 4
    assert "".join(text[start:end] for start, end in spans) == text


def test_sentence_chunking_preserves_original_offsets():
    text = "First sentence. Second sentence.\nThird sentence."

    chunks = sentence_aware_chunk_text_with_offsets(
        text,
        chunk_size=100,
        sentence_overlap=0,
    )

    assert len(chunks) == 1
    assert chunks[0].start == 0
    assert chunks[0].end == len(text)
    assert chunks[0].text == text


def test_newline_chunks_reconstruct_original_text_without_overlap():
    text = "ความปลอดภัยของคอมพิวเตอร์\nการยืนยันตัวตนช่วยลดความเสี่ยง\nองค์กรควรตรวจสอบนโยบาย"

    chunks = sentence_aware_chunk_text_with_offsets(
        text,
        chunk_size=35,
        sentence_overlap=0,
    )

    assert "".join(chunk.text for chunk in chunks) == text

    for chunk in chunks:
        assert text[chunk.start : chunk.end] == chunk.text


def test_empty_text_returns_no_sentence_spans():
    assert _sentence_spans("") == []
