import pytest

from scripts.wikipedia_extractor_v2 import extract_article
from scripts.wikipedia_structured_adapter import extract_structured_article

HTML = """
<html>
<body>
<div class="mw-parser-output">

<div class="thumb tmulti tright">
    <div class="thumbinner">
        <div class="thumbcaption">
            Gallery caption describing the subject.
        </div>
    </div>
</div>

<p>Lead paragraph about the subject.</p>

<table class="infobox">
<tr><th>Name</th><td>Example subject</td></tr>
</table>

<h2><span class="mw-headline">Overview</span></h2>

<p>This is the main overview paragraph.</p>

<div class="rellink" role="note">
    See also:
    <a href="./Related_subject">Related subject</a>
</div>

<ul>
<li>First important item.</li>
<li>Second important item.</li>
</ul>

<table class="wikitable">
<tr>
    <td>
        <h3>Embedded table label</h3>
        Table value
    </td>
</tr>
</table>

<h3>Details</h3>
<p>Additional details appear here.</p>

<h2>References</h2>
<ol class="references">
<li>Reference one.</li>
<li>Reference two.</li>
</ol>

<h2>Bibliography</h2>
<ul>
<li>Book one.</li>
</ul>

<h2>See also</h2>
<ul>
<li>Related subject.</li>
</ul>

<h2>External links</h2>
<ul>
<li>External resource.</li>
</ul>

<div class="ambox">
This is a maintenance notice.
</div>

</div>
</body>
</html>
"""


@pytest.fixture
def document():
    return extract_structured_article(
        raw_html=HTML,
        document_id="wiki-en-example",
        language_code="en",
    )


def test_structured_document_has_expected_identity(document):
    assert document.document_id == "wiki-en-example"
    assert document.language_code == "en"
    assert document.source.extractor_version == "2.3"


def test_canonical_text_preserves_main_content(document):
    text = document.canonical_text

    assert "Lead paragraph about the subject." in text
    assert "This is the main overview paragraph." in text
    assert "First important item." in text
    assert "Additional details appear here." in text


def test_infobox_is_extracted_as_a_table_block(document):
    infoboxes = [block for block in document.blocks if block.block_type == "infobox"]

    assert len(infoboxes) == 1
    assert "Example subject" in infoboxes[0].text


def test_every_block_matches_its_canonical_offsets(document):
    for block in document.blocks:
        assert document.canonical_text[block.start : block.end] == block.text


def test_heading_offsets_match_canonical_text(document):
    for section in document.sections:
        if section.heading is None:
            assert section.heading_start is None
            assert section.heading_end is None
            continue

        assert (
            document.canonical_text[section.heading_start : section.heading_end] == section.heading
        )


def test_nested_sections_have_parent_relationships(document):
    details = next(section for section in document.sections if section.heading == "Details")

    overview = next(section for section in document.sections if section.heading == "Overview")

    assert details.parent_section_id == overview.section_id
    assert details.start >= overview.start
    assert details.end <= overview.end


@pytest.mark.parametrize(
    ("heading", "expected"),
    [
        ("References", "references"),
        ("Bibliography", "bibliography"),
        ("See also", "related_topics"),
        ("External links", "external_links"),
    ],
)
def test_section_categories_are_assigned(
    document,
    heading,
    expected,
):
    section = next(section for section in document.sections if section.heading == heading)

    assert section.category == expected


def test_supporting_material_gets_distinct_block_types(document):
    types = {block.block_type for block in document.blocks}

    assert "reference" in types
    assert "bibliography_entry" in types
    assert "external_link" in types


def test_annotations_are_separate_from_canonical_text(document):
    assert len(document.annotations) == 1

    annotation = document.annotations[0]

    assert annotation.category == "ambox"
    assert "maintenance notice" in annotation.text.lower()
    assert "maintenance notice" not in document.canonical_text.lower()


def test_gallery_caption_is_preserved_as_image_caption(document):
    gallery_blocks = [
        block for block in document.blocks if block.metadata.get("semantic_role") == "image_gallery"
    ]

    assert len(gallery_blocks) == 1
    assert gallery_blocks[0].block_type == "image_caption"
    assert "Gallery caption" in gallery_blocks[0].text


def test_cross_reference_is_preserved(document):
    cross_references = [
        block
        for block in document.blocks
        if block.metadata.get("semantic_role") == "cross_reference"
    ]

    assert len(cross_references) == 1
    assert cross_references[0].block_type == "other"
    assert "Related subject" in cross_references[0].text


def test_heading_inside_table_does_not_create_document_section(document):
    headings = [section.heading for section in document.sections if section.heading is not None]

    assert "Embedded table label" not in headings


def test_table_heading_text_is_preserved_inside_table_block(document):
    tables = [block for block in document.blocks if block.block_type == "table"]

    assert len(tables) == 1
    assert "Embedded table label" in tables[0].text
    assert "Table value" in tables[0].text


def test_legacy_extractor_remains_compatible():
    result = extract_article(HTML)

    assert "text" in result
    assert "annotations" in result
    assert result["extractor_version"] == "2.3"
    assert "Lead paragraph" in result["text"]


def test_empty_html_is_rejected():
    with pytest.raises(ValueError):
        extract_structured_article(
            raw_html="",
            document_id="empty",
            language_code="en",
        )
