"""Document extraction with provenance, language analysis and chunk metadata."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import fitz
from pydantic import BaseModel, ConfigDict, Field

from polyshield.ingestion.chunking import analyze_text_chunks
from polyshield.ingestion.docx_loader import extract_docx as _extract_docx
from polyshield.language import DocumentLanguageAnalyzer

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}

DEFAULT_CHUNK_SIZE = 1600
DEFAULT_CHUNK_OVERLAP = 200


class DocumentChunkAnalysis(BaseModel):
    """Language and script analysis for one source-text chunk."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: int
    start: int
    end: int
    text: str

    language_code: str = "unknown"
    language_confidence: float = 0.0
    language_is_confident: bool = False
    language_status: str = "unavailable"

    primary_script: str = "Unknown"
    detected_scripts: list[str] = Field(default_factory=list)
    script_character_counts: dict[str, int] = Field(default_factory=dict)
    mixed_script: bool = False

    alphabetic_character_count: int = 0
    analysis_status: str = "not_run"


class DocumentExtraction(BaseModel):
    """Extracted document content, provenance and analysis metadata."""

    model_config = ConfigDict(extra="forbid")

    # File provenance
    source_path: str
    file_name: str
    file_extension: str
    sha256: str

    # Original extracted content
    text: str
    page_texts: list[str] = Field(default_factory=list)
    page_count: int

    # Extraction statistics
    character_count: int
    word_count: int

    extraction_status: Literal["success", "empty", "partial"]
    warnings: list[str] = Field(default_factory=list)

    # Document-level language analysis
    language_code: str = "unknown"
    language_confidence: float = 0.0
    language_is_confident: bool = False
    language_status: str = "unavailable"

    # Document-level script analysis
    primary_script: str = "Unknown"
    detected_scripts: list[str] = Field(default_factory=list)
    script_character_counts: dict[str, int] = Field(default_factory=dict)
    total_script_characters: int = 0
    mixed_script: bool = False

    alphabetic_character_count: int = 0
    language_analysis_status: str = "not_run"
    analysis_warnings: list[str] = Field(default_factory=list)

    # Chunk-level analysis
    chunks: list[DocumentChunkAnalysis] = Field(default_factory=list)
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    chunk_analysis_status: str = "not_run"


def _fingerprint(content: bytes) -> str:
    """Return the SHA-256 fingerprint of the original file bytes."""
    return hashlib.sha256(content).hexdigest()


def _extract_text_file(
    content: bytes,
) -> tuple[str, list[str], list[str]]:
    """Decode a UTF-8 text or Markdown document."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            "Text file is not valid UTF-8. Convert it to UTF-8 before ingestion."
        ) from exc

    return text, [text], []


def _extract_pdf(
    path: Path,
) -> tuple[str, list[str], list[str]]:
    """Extract PDF text while preserving individual pages."""
    page_texts: list[str] = []
    warnings: list[str] = []

    try:
        with fitz.open(path) as document:
            if document.is_encrypted:
                raise ValueError(f"Encrypted PDF cannot be processed without a password: {path}")

            if document.page_count == 0:
                warnings.append("PDF contains no pages.")

            for page_number, page in enumerate(document, start=1):
                page_text = page.get_text("text").strip()
                page_texts.append(page_text)

                if not page_text:
                    warnings.append(
                        f"Page {page_number} contains no extractable text. "
                        "It may be scanned or image-only."
                    )

    except (fitz.FileDataError, fitz.EmptyFileError) as exc:
        raise ValueError(f"Unable to read PDF: {path}") from exc

    text = "\n\n".join(
        f"[Page {index}]\n{page_text}"
        for index, page_text in enumerate(page_texts, start=1)
        if page_text
    )

    return text, page_texts, warnings


def _empty_language_metadata() -> dict:
    """Return default language metadata when analysis cannot run."""
    return {
        "language_code": "unknown",
        "language_confidence": 0.0,
        "language_is_confident": False,
        "language_status": "unavailable",
        "primary_script": "Unknown",
        "detected_scripts": [],
        "script_character_counts": {},
        "total_script_characters": 0,
        "mixed_script": False,
        "alphabetic_character_count": 0,
        "language_analysis_status": "not_run",
        "analysis_warnings": [],
    }


def _analyze_document_and_chunks(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[dict, list[DocumentChunkAnalysis], str]:
    """Analyze the document and chunks with one shared analyzer."""

    if not text:
        metadata = _empty_language_metadata()
        metadata["language_analysis_status"] = "no_alphabetic_content"
        return metadata, [], "not_applicable"

    analyzer = DocumentLanguageAnalyzer()

    try:
        document_result = analyzer.analyze(text)

        metadata = {
            "language_code": document_result.language.language,
            "language_confidence": document_result.language.confidence,
            "language_is_confident": document_result.language.is_confident,
            "language_status": document_result.language.status,
            "primary_script": document_result.script.primary_script,
            "detected_scripts": list(document_result.script.scripts),
            "script_character_counts": (document_result.script.character_counts),
            "total_script_characters": (document_result.script.total_script_characters),
            "mixed_script": document_result.script.mixed_script,
            "alphabetic_character_count": (document_result.alphabetic_character_count),
            "language_analysis_status": (document_result.analysis_status),
            "analysis_warnings": [],
        }

    except (
        FileNotFoundError,
        ImportError,
        RuntimeError,
        OSError,
    ) as exc:
        metadata = _empty_language_metadata()
        metadata["language_analysis_status"] = "analysis_error"
        metadata["alphabetic_character_count"] = sum(character.isalpha() for character in text)
        metadata["analysis_warnings"].append(f"Document language analysis failed: {exc}")
        return metadata, [], "unavailable"

    try:
        analyzed_chunks = analyze_text_chunks(
            text,
            chunk_size=chunk_size,
            overlap=chunk_overlap,
            analyzer=analyzer,
        )

        chunk_records = [
            DocumentChunkAnalysis(
                chunk_id=item.chunk.chunk_id,
                start=item.chunk.start,
                end=item.chunk.end,
                text=item.chunk.text,
                language_code=item.language_code,
                language_confidence=item.language_confidence,
                language_is_confident=item.language_is_confident,
                language_status=item.language_status,
                primary_script=item.primary_script,
                detected_scripts=list(item.detected_scripts),
                script_character_counts=item.script_character_counts,
                mixed_script=item.mixed_script,
                alphabetic_character_count=(item.alphabetic_character_count),
                analysis_status=item.analysis_status,
            )
            for item in analyzed_chunks
        ]

        return metadata, chunk_records, "success"

    except (
        FileNotFoundError,
        ImportError,
        RuntimeError,
        OSError,
        ValueError,
    ) as exc:
        metadata["analysis_warnings"].append(f"Chunk-level language analysis failed: {exc}")
        return metadata, [], "failed"


def extract_document(
    path: str | Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> DocumentExtraction:
    """
    Extract a PDF, DOCX, TXT or Markdown file and analyze its text.

    DOCX page_count represents one logical document section. Physical
    pagination is renderer-dependent and is not inferred here.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")

    source = Path(path).expanduser()

    if not source.exists():
        raise FileNotFoundError(f"Document does not exist: {source}")

    if not source.is_file():
        raise ValueError(f"Expected a file, received a directory: {source}")

    extension = source.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{extension}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    original_bytes = source.read_bytes()
    fingerprint = _fingerprint(original_bytes)

    if extension in {".txt", ".md"}:
        text, page_texts, warnings = _extract_text_file(original_bytes)
        page_count = 1

    elif extension == ".docx":
        text, page_texts, warnings = _extract_docx(original_bytes)
        page_count = 1

    else:
        text, page_texts, warnings = _extract_pdf(source)
        page_count = len(page_texts)

    cleaned_text = text.strip()

    if not cleaned_text:
        status = "empty"
        warnings.append("Document contains no extractable text.")

    elif warnings:
        status = "partial"

    else:
        status = "success"

    language_metadata, chunk_records, chunk_status = _analyze_document_and_chunks(
        cleaned_text,
        chunk_size,
        chunk_overlap,
    )

    return DocumentExtraction(
        source_path=str(source.resolve()),
        file_name=source.name,
        file_extension=extension,
        sha256=fingerprint,
        text=cleaned_text,
        page_texts=page_texts,
        page_count=page_count,
        character_count=len(cleaned_text),
        word_count=len(cleaned_text.split()),
        extraction_status=status,
        warnings=warnings,
        chunks=chunk_records,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunk_analysis_status=chunk_status,
        **language_metadata,
    )


def load_text(path: str | Path) -> str:
    """Backward-compatible text loading interface."""
    return extract_document(path).text
