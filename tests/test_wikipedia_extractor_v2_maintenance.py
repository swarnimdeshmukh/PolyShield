from __future__ import annotations

from scripts.wikipedia_extractor_v2 import extract_article

GERMAN_MAINTENANCE_HTML = """
<div class="mw-parser-output">
    <h2>Einleitung</h2>
    <p>Dies ist ein Beispiel für einen regulären Artikeltext.</p>

    <div class="hintergrundfarbe1 rahmenfarbe1
                navigation-not-searchable noprint Vorlage_Uberarbeiten">
        <div>
            Dieser Artikel oder Abschnitt bedarf einer grundsätzlichen
            Überarbeitung. Näheres sollte auf der Diskussionsseite
            angegeben sein. Bitte hilf mit, ihn zu verbessern,
            und entferne anschließend diese Markierung.
        </div>
    </div>

    <h2>Hintergrund</h2>
    <p>Dieser Abschnitt enthält weitere sachliche Informationen.</p>
</div>
"""


def test_german_maintenance_template_is_collected():
    result = extract_article(GERMAN_MAINTENANCE_HTML)

    assert any(
        annotation["category"] == "maintenance_template" for annotation in result["annotations"]
    )


def test_german_maintenance_template_is_not_in_article_body():
    result = extract_article(GERMAN_MAINTENANCE_HTML)

    assert "grundsätzlichen Überarbeitung" not in result["text"]
    assert "entferne anschließend diese Markierung" not in result["text"]


def test_german_maintenance_template_is_collected_only_once():
    result = extract_article(GERMAN_MAINTENANCE_HTML)

    maintenance_annotations = [
        annotation
        for annotation in result["annotations"]
        if annotation["category"] == "maintenance_template"
    ]

    assert len(maintenance_annotations) == 1


def test_normal_article_content_is_preserved():
    result = extract_article(GERMAN_MAINTENANCE_HTML)

    assert "regulären Artikeltext" in result["text"]
    assert "sachliche Informationen" in result["text"]


def test_existing_annotation_collection_still_works():
    html = """
    <div class="mw-parser-output">
        <div class="hatnote">
            Dies ist ein Disambiguierungshinweis.
        </div>
        <p>Dies ist normaler Artikeltext.</p>
    </div>
    """

    result = extract_article(html)

    assert any(annotation["category"] == "hatnote" for annotation in result["annotations"])

    assert "Disambiguierungshinweis" not in result["text"]
    assert "normaler Artikeltext" in result["text"]
