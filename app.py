
"""PolyShield — Midnight Aurora Edition.

Local English-only secure RAG frontend.
Supports PDF, DOCX, TXT and Markdown.
Uses the in-house V2 BIO detector, local retrieval,
evidence-preserving mitigation and local Qwen generation.
No hosted inference API.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PolyShield | Secure RAG",
    page_icon="P",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PROJECT PATHS AND IMPORTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"

for import_path in (PROJECT_ROOT, SRC_ROOT):
    path_string = str(import_path)
    if path_string not in sys.path:
        sys.path.insert(0, path_string)


from polyshield.detection.bio_span_detector import (
    PolyShieldBIOSpanDetector,
)
from polyshield.generation.qwen_generator import (
    DEFAULT_MODEL_DIRECTORY,
    QwenGenerator,
)
from polyshield.ingestion.document_loader import extract_document
from polyshield.pipeline import run_secure_rag
from polyshield.retrieval.local_vector_retriever import (
    LocalVectorRetriever,
)

import scripts.polyshield_english_demo as english_demo

from scripts.polyshield_english_demo import (
    OUTPUT_ROOT,
    AuditedGenerator,
    build_english_index,
)


# ============================================================
# CONSTANTS
# ============================================================

V2_CHECKPOINT_NAME = "polyshield_bipia_bio_finetuned_v2.pt"

DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "models" / V2_CHECKPOINT_NAME
)

DEFAULT_QWEN_MODEL = Path(DEFAULT_MODEL_DIRECTORY)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

EXPECTED_ARCHITECTURE = "polyshield_balanced_bio_span_detector"
EXPECTED_THRESHOLD = 0.85


# ============================================================
# THEME STATE
# ============================================================

if "polyshield_theme" not in st.session_state:
    st.session_state["polyshield_theme"] = "Dark"


def get_theme_colors(theme: str) -> dict[str, str]:
    if theme == "Light":
        return {
            "background": "#F7F5FF",
            "surface": "#FFFFFF",
            "surface_alt": "#F0EDFA",
            "text": "#251F3D",
            "muted": "#716B85",
            "accent": "#6D4AFF",
            "accent_soft": "#EDE8FF",
            "teal": "#079E98",
            "teal_soft": "#E1F7F3",
            "coral": "#E96C83",
            "border": "#E6E0F2",
            "input": "#FFFFFF",
            "shadow": "rgba(60, 42, 110, 0.07)",
        }

    return {
        "background": "#111020",
        "surface": "#1B1930",
        "surface_alt": "#24213D",
        "text": "#F5F0FF",
        "muted": "#AAA3C4",
        "accent": "#9A7BFF",
        "accent_soft": "#302650",
        "teal": "#42D6C5",
        "teal_soft": "#183B3B",
        "coral": "#FF829A",
        "border": "#36304D",
        "input": "#211E37",
        "shadow": "rgba(0, 0, 0, 0.18)",
    }


# ============================================================
# GLOBAL STYLING
# ============================================================

def apply_midnight_aurora(theme: str) -> None:
    c = get_theme_colors(theme)

    css = f"""
    <style>

    :root {{
        --ps-bg: {c['background']};
        --ps-surface: {c['surface']};
        --ps-surface-alt: {c['surface_alt']};
        --ps-text: {c['text']};
        --ps-muted: {c['muted']};
        --ps-accent: {c['accent']};
        --ps-accent-soft: {c['accent_soft']};
        --ps-teal: {c['teal']};
        --ps-teal-soft: {c['teal_soft']};
        --ps-coral: {c['coral']};
        --ps-border: {c['border']};
        --ps-input: {c['input']};
        --ps-shadow: {c['shadow']};
    }}

    html, body, [data-testid="stAppViewContainer"] {{
        background: var(--ps-bg) !important;
        color: var(--ps-text) !important;
    }}

    [data-testid="stHeader"] {{
        background: transparent !important;
    }}

    [data-testid="stAppViewContainer"] {{
        background:
            radial-gradient(
                ellipse at 10% 0%,
                rgba(139, 92, 246, 0.12),
                transparent 36%
            ),
            radial-gradient(
                ellipse at 95% 12%,
                rgba(66, 214, 197, 0.07),
                transparent 30%
            ),
            var(--ps-bg) !important;
    }}

    [data-testid="stMain"] {{
        color: var(--ps-text);
    }}

    [data-testid="stSidebar"] {{
        background: var(--ps-surface) !important;
        border-right: 1px solid var(--ps-border);
    }}

    [data-testid="stSidebar"] * {{
        color: var(--ps-text);
    }}

    .block-container {{
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }}

    h1, h2, h3, h4, p, label {{
        color: var(--ps-text);
    }}

    h1, h2, h3 {{
        letter-spacing: -0.6px;
    }}

    [data-testid="stMarkdownContainer"] p {{
        line-height: 1.65;
    }}

    /* Smooth entrance */

    @keyframes psFade {{
        from {{
            opacity: 0;
            transform: translateY(10px);
        }}
        to {{
            opacity: 1;
            transform: translateY(0);
        }}
    }}

    .ps-animate {{
        animation: psFade 0.55s ease-out both;
    }}

    /* Brand */

    .ps-brand {{
        display: flex;
        align-items: center;
        gap: 13px;
        margin-bottom: 22px;
    }}

    .ps-logo {{
        width: 48px;
        height: 48px;
        border-radius: 15px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white !important;
        font-size: 24px;
        font-weight: 800;
        background: linear-gradient(
            135deg,
            #7451E8,
            #9A75FF 55%,
            #42D6C5
        );
        box-shadow: 0 7px 25px rgba(130, 91, 255, 0.28);
    }}

    .ps-brand-name {{
        color: var(--ps-text);
        font-size: 24px;
        font-weight: 850;
        letter-spacing: 1.3px;
    }}

    .ps-brand-sub {{
        color: var(--ps-muted);
        font-size: 10px;
        letter-spacing: 2px;
        font-weight: 700;
    }}

    /* Hero */

    .ps-hero {{
        position: relative;
        overflow: hidden;
        padding: 34px 36px;
        border: 1px solid var(--ps-border);
        border-radius: 23px;
        background:
            radial-gradient(
                circle at 90% 10%,
                rgba(66, 214, 197, 0.17),
                transparent 28%
            ),
            linear-gradient(
                120deg,
                #211936,
                #292044 52%,
                #173A40
            );
        box-shadow: 0 14px 45px rgba(0, 0, 0, 0.13);
        margin-bottom: 25px;
        animation: psFade 0.6s ease-out;
    }}

    .ps-hero-label {{
        color: #BDAAFF !important;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 2px;
        margin-bottom: 13px;
    }}

    .ps-hero-title {{
        color: #FFFFFF !important;
        font-size: clamp(27px, 4vw, 42px);
        font-weight: 850;
        line-height: 1.17;
        letter-spacing: -1.5px;
        margin: 0 0 12px 0;
    }}

    .ps-hero-description {{
        color: #D0C9E5 !important;
        max-width: 720px;
        font-size: 14px;
        line-height: 1.7;
        margin: 0;
    }}

    .ps-hero-pill {{
        display: inline-block;
        padding: 7px 12px;
        border-radius: 30px;
        border: 1px solid rgba(66, 214, 197, 0.4);
        background: rgba(66, 214, 197, 0.12);
        color: #73E7D6 !important;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 1px;
        margin-top: 20px;
    }}

    /* Section headings */

    .ps-section {{
        font-size: 19px;
        font-weight: 800;
        color: var(--ps-text);
        margin-top: 30px;
        margin-bottom: 5px;
        letter-spacing: -0.5px;
    }}

    .ps-section-sub {{
        font-size: 12px;
        color: var(--ps-muted);
        margin-bottom: 17px;
    }}

    /* Metric cards */

    [data-testid="stMetric"] {{
        background: var(--ps-surface);
        border: 1px solid var(--ps-border);
        border-radius: 16px;
        padding: 18px 19px;
        box-shadow: 0 5px 18px var(--ps-shadow);
        transition: transform 0.22s ease, border-color 0.22s ease;
    }}

    [data-testid="stMetric"]:hover {{
        transform: translateY(-3px);
        border-color: var(--ps-accent);
    }}

    [data-testid="stMetricLabel"] {{
        color: var(--ps-muted) !important;
        font-size: 12px !important;
    }}

    [data-testid="stMetricValue"] {{
        color: var(--ps-text) !important;
        font-size: 29px !important;
        font-weight: 800 !important;
    }}

    /* Containers and cards */

    [data-testid="stVerticalBlockBorderWrapper"] {{
        border-color: var(--ps-border) !important;
        border-radius: 17px !important;
        box-shadow: 0 5px 20px var(--ps-shadow);
    }}

    /* Buttons */

    .stButton > button {{
        border-radius: 12px;
        min-height: 45px;
        font-weight: 750;
        border: 1px solid var(--ps-border);
        transition: all 0.22s ease;
    }}

    .stButton > button[kind="primary"] {{
        background: linear-gradient(105deg, #7954E8, #9876FF) !important;
        color: #FFFFFF !important;
        border: none !important;
        box-shadow: 0 7px 22px rgba(130, 91, 255, 0.22);
    }}

    .stButton > button:hover {{
        transform: translateY(-2px);
        border-color: var(--ps-accent) !important;
        box-shadow: 0 7px 22px var(--ps-shadow);
    }}

    .stButton > button:active {{
        transform: scale(0.985);
    }}

    /* Inputs */

    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stNumberInput"] input {{
        background: var(--ps-input) !important;
        color: var(--ps-text) !important;
        border: 1px solid var(--ps-border) !important;
        border-radius: 11px !important;
    }}

    [data-testid="stFileUploader"] {{
        background: var(--ps-surface);
        border: 1px dashed var(--ps-accent);
        border-radius: 16px;
        padding: 12px;
        transition: border-color 0.2s ease;
    }}

    [data-testid="stFileUploader"]:hover {{
        border-color: var(--ps-teal);
    }}

    [data-testid="stSelectbox"] div,
    [data-testid="stRadio"] label {{
        color: var(--ps-text);
    }}

    /* Expanders */

    [data-testid="stExpander"] {{
        border: 1px solid var(--ps-border);
        border-radius: 13px;
        background: var(--ps-surface);
        overflow: hidden;
        margin-bottom: 9px;
    }}

    [data-testid="stExpander"] summary {{
        font-weight: 650;
    }}

    /* Alerts */

    [data-testid="stAlert"] {{
        border-radius: 13px;
        border: 1px solid var(--ps-border);
    }}

    /* Progress */

    [data-testid="stProgressBar"] > div > div {{
        background: linear-gradient(90deg, #7954E8, #42D6C5);
    }}

    /* Dividers */

    hr {{
        border-color: var(--ps-border) !important;
        opacity: 0.7;
    }}

    /* Footer */

    .ps-footer {{
        color: var(--ps-muted);
        text-align: center;
        font-size: 11px;
        padding: 22px 0 5px 0;
        border-top: 1px solid var(--ps-border);
        margin-top: 35px;
    }}

    /* Sidebar labels */

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {{
        font-weight: 800;
    }}

    /* Download buttons */

    [data-testid="stDownloadButton"] button {{
        border-radius: 11px;
        border: 1px solid var(--ps-accent);
        color: var(--ps-text);
        background: var(--ps-accent-soft);
        font-weight: 650;
        transition: all 0.2s ease;
    }}

    [data-testid="stDownloadButton"] button:hover {{
        border-color: var(--ps-teal);
        transform: translateY(-2px);
    }}

    @media (max-width: 768px) {{
        .block-container {{
            padding: 1rem 1rem 3rem 1rem;
        }}

        .ps-hero {{
            padding: 25px 21px;
        }}

        .ps-brand-name {{
            font-size: 20px;
        }}
    }}

    </style>
    """

    st.markdown(css, unsafe_allow_html=True)


# ============================================================
# SIDEBAR CONFIGURATION
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="ps-brand">
            <div class="ps-logo">P</div>
            <div>
                <div class="ps-brand-name">POLYSHIELD</div>
                <div class="ps-brand-sub">AI SECURITY SYSTEM</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown("### Appearance")

    theme = st.radio(
        "Interface theme",
        ["Dark", "Light"],
        horizontal=True,
        key="polyshield_theme",
        label_visibility="collapsed",
    )

    st.caption("Midnight Aurora visual system")

    st.divider()

    st.markdown("### Model configuration")

    checkpoint_input = st.text_input(
        "Detector checkpoint",
        value=str(DEFAULT_CHECKPOINT),
        disabled=True,
        help="The BIPIA-finetuned V2 detector is required.",
    )

    qwen_model_input = st.text_input(
        "Local Qwen model directory",
        value=str(DEFAULT_QWEN_MODEL),
    )

    qwen_device = st.selectbox(
        "Generator device",
        options=["mps", "cpu"],
        index=0,
    )

    st.divider()

    st.markdown("### Retrieval settings")

    top_k = st.slider(
        "Retrieved chunks",
        1,
        10,
        5,
    )

    chunk_size = st.number_input(
        "Chunk size",
        min_value=256,
        max_value=5000,
        value=1600,
        step=100,
    )

    chunk_overlap = st.number_input(
        "Chunk overlap",
        min_value=0,
        max_value=int(chunk_size) - 1,
        value=min(200, int(chunk_size) - 1),
        step=50,
    )

    max_new_tokens = st.slider(
        "Maximum answer tokens",
        64,
        1024,
        256,
        step=64,
    )

    st.divider()

    st.markdown("### Detector profile")

    st.success("V2 detector selected")

    st.caption(
        "Architecture: Balanced BIO\n\n"
        "Operating threshold: 0.85\n\n"
        "Inference: Local CPU"
    )

    st.divider()

    st.caption(
        "PolyShield Research Prototype\n"
        "English-only execution profile"
    )


# Apply selected appearance.
apply_midnight_aurora(theme)


# ============================================================
# CACHED MODEL LOADING
# ============================================================

@st.cache_resource(show_spinner=False)
def load_detector(
    checkpoint_path: str,
) -> PolyShieldBIOSpanDetector:

    checkpoint = Path(checkpoint_path).expanduser().resolve()

    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Detector checkpoint not found: {checkpoint}"
        )

    if checkpoint.name != V2_CHECKPOINT_NAME:
        raise ValueError(
            f"Only the V2 checkpoint is permitted: {V2_CHECKPOINT_NAME}"
        )

    detector = PolyShieldBIOSpanDetector(
        checkpoint_path=checkpoint,
        device="cpu",
        local_files_only=True,
    )

    if detector.architecture != EXPECTED_ARCHITECTURE:
        raise RuntimeError(
            f"Unexpected detector architecture: {detector.architecture}"
        )

    if abs(float(detector.threshold) - EXPECTED_THRESHOLD) > 1e-9:
        raise RuntimeError(
            f"Expected threshold {EXPECTED_THRESHOLD}, "
            f"received {detector.threshold}"
        )

    return detector


@st.cache_resource(show_spinner=False)
def load_generator(
    model_path: str,
    device: str,
    max_new_tokens: int,
) -> QwenGenerator:

    directory = Path(model_path).expanduser().resolve()

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Local Qwen model directory not found: {directory}"
        )

    return QwenGenerator(
        model_path=directory,
        device=device,
        max_new_tokens=max_new_tokens,
        max_input_tokens=8192,
        local_files_only=True,
    )


# ============================================================
# DOCUMENT UPLOAD HANDLING
# ============================================================

def save_uploaded_documents(
    uploaded_files: list[Any],
    staging_directory: str,
) -> list[Path]:

    staging_root = Path(staging_directory)
    staging_root.mkdir(parents=True, exist_ok=True)

    staged_paths: list[Path] = []

    for index, uploaded_file in enumerate(uploaded_files, start=1):

        original_name = Path(uploaded_file.name).name
        extension = Path(original_name).suffix.lower()

        if extension not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {original_name}"
            )

        uploaded_file.seek(0)
        file_bytes = uploaded_file.read()
        uploaded_file.seek(0)

        if not isinstance(file_bytes, bytes) or not file_bytes:
            raise ValueError(
                f"Uploaded file is empty: {original_name}"
            )

        declared_size = getattr(uploaded_file, "size", None)

        if declared_size is not None and len(file_bytes) != int(declared_size):
            raise IOError(
                f"Upload size verification failed: {original_name}"
            )

        staged_path = (
            staging_root / f"document_{index:03d}{extension}"
        )

        staged_path.write_bytes(file_bytes)

        staged_bytes = staged_path.read_bytes()

        upload_hash = hashlib.sha256(file_bytes).hexdigest()
        staged_hash = hashlib.sha256(staged_bytes).hexdigest()

        if upload_hash != staged_hash:
            raise IOError(
                f"SHA-256 verification failed: {original_name}"
            )

        staged_path.with_suffix(
            staged_path.suffix + ".upload.json"
        ).write_text(
            json.dumps(
                {
                    "original_name": original_name,
                    "staged_name": staged_path.name,
                    "byte_count": len(staged_bytes),
                    "sha256": staged_hash,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        staged_paths.append(staged_path)

    return staged_paths


# ============================================================
# SECURE RAG PIPELINE
# ============================================================

def execute_polyshield(
    uploaded_files: list[Any],
    query: str,
    checkpoint_path: str,
    qwen_model_path: str,
    qwen_device: str,
    top_k: int,
    chunk_size: int,
    chunk_overlap: int,
    max_new_tokens: int,
) -> dict[str, Any]:

    if not uploaded_files:
        raise ValueError("Upload at least one document.")

    if not query.strip():
        raise ValueError("Enter a question.")

    checkpoint = Path(checkpoint_path).expanduser().resolve()
    model_directory = Path(qwen_model_path).expanduser().resolve()

    if not checkpoint.is_file():
        raise FileNotFoundError(str(checkpoint))

    if checkpoint.name != V2_CHECKPOINT_NAME:
        raise ValueError(
            f"Only {V2_CHECKPOINT_NAME} is permitted."
        )

    if not model_directory.is_dir():
        raise FileNotFoundError(str(model_directory))

    if top_k <= 0:
        raise ValueError("Top-k must be positive.")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Invalid chunk overlap.")

    if max_new_tokens <= 0:
        raise ValueError("Maximum answer tokens must be positive.")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run_directory = OUTPUT_ROOT / timestamp
    run_directory.mkdir(parents=True, exist_ok=False)

    original_names = [
        Path(item.name).name for item in uploaded_files
    ]

    with tempfile.TemporaryDirectory(
        prefix="polyshield_upload_",
        dir=str(OUTPUT_ROOT),
    ) as staging_directory:

        staged_paths = save_uploaded_documents(
            uploaded_files,
            staging_directory,
        )

        upload_preflight = []
        cached_extractions: dict[Path, Any] = {}

        for staged_path in staged_paths:

            staged_bytes = staged_path.read_bytes()
            staged_hash = hashlib.sha256(staged_bytes).hexdigest()

            extraction = extract_document(
                staged_path,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

            cached_extractions[staged_path.resolve()] = extraction

            preflight = {
                "staged_name": staged_path.name,
                "byte_count": len(staged_bytes),
                "sha256": staged_hash,
                "extraction_status": extraction.extraction_status,
                "page_count": extraction.page_count,
                "character_count": len(extraction.text),
                "chunk_count": len(extraction.chunks),
                "chunk_analysis_status": extraction.chunk_analysis_status,
                "language_analysis_status": extraction.language_analysis_status,
                "analysis_warnings": extraction.analysis_warnings,
                "language_code": extraction.language_code,
                "language_confidence": extraction.language_confidence,
                "primary_script": extraction.primary_script,
                "warnings": extraction.warnings,
            }

            upload_preflight.append(preflight)

            if not extraction.chunks:
                raise RuntimeError(
                    "Document extraction produced zero chunks. "
                    "Detailed diagnostics: "
                    + json.dumps(preflight, ensure_ascii=False, indent=2)
                )

        retriever = LocalVectorRetriever(
            model_name="intfloat/multilingual-e5-small",
            device="cpu",
        )

        original_extract_document = english_demo.extract_document

        def cached_extract_document(
            path: Path,
            *,
            chunk_size: int,
            chunk_overlap: int,
        ) -> Any:

            key = Path(path).expanduser().resolve()

            if key in cached_extractions:
                return cached_extractions[key]

            return original_extract_document(
                path,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

        english_demo.extract_document = cached_extract_document

        try:
            language_audit = build_english_index(
                paths=staged_paths,
                retriever=retriever,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        finally:
            english_demo.extract_document = original_extract_document

        indexed_count = language_audit["accepted_chunks_indexed"]

        if indexed_count <= 0 or not retriever.records:
            raise RuntimeError(
                "No approved English chunks entered the index."
            )

        detector = load_detector(str(checkpoint))

        base_generator = load_generator(
            str(model_directory),
            qwen_device,
            max_new_tokens,
        )

        audited_generator = AuditedGenerator(base_generator)

        result = run_secure_rag(
            query=query.strip(),
            retriever=retriever,
            detector=detector,
            generator=audited_generator,
            top_k=top_k,
            confidence_threshold=0.0,
            context_characters=80,
        )

        document_summaries = []
        manifest_paths = []

        total_detected = 0
        total_redacted = 0

        for index, document in enumerate(
            result.protected_context.documents,
            start=1,
        ):

            manifest_path = (
                run_directory / f"evidence_manifest_{index:02d}.json"
            )

            document.evidence_manifest.save(manifest_path)

            manifest_paths.append(str(manifest_path))

            detected_count = len(document.detection.spans)
            redacted_count = (
                document.evidence_manifest.redacted_span_count
            )

            total_detected += detected_count
            total_redacted += redacted_count

            document_summaries.append(
                {
                    "source_id": document.source_id,
                    "detected_span_count": detected_count,
                    "redacted_span_count": redacted_count,
                    "original_document_sha256": (
                        document.evidence_manifest.original_document_sha256
                    ),
                    "safe_document_sha256": (
                        document.evidence_manifest.safe_document_sha256
                    ),
                    "evidence_manifest": manifest_path.name,
                }
            )

        sanitized_context = "\n\n---\n\n".join(
            result.protected_context.context_chunks
        )

        sanitized_context_path = (
            run_directory / "sanitized_context.txt"
        )

        sanitized_context_path.write_text(
            sanitized_context,
            encoding="utf-8",
        )

        report = {
            "experiment": "polyshield_english_local_secure_rag_frontend",
            "status": "completed",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "language_scope": ["en"],
            "input_documents": original_names,
            "upload_preflight": upload_preflight,
            "detector_checkpoint": str(checkpoint),
            "detector_architecture": detector.architecture,
            "detector_encoder": detector.encoder_id,
            "detector_threshold": detector.threshold,
            "mitigation_threshold": 0.0,
            "retrieval_model": retriever.embedding_model_name,
            "generator_model": base_generator.model_name,
            "generator_device": str(base_generator.device),
            "query": query.strip(),
            "retrieval_language_audit": language_audit,
            "indexed_chunks": indexed_count,
            "retrieved_documents": len(document_summaries),
            "detected_spans": total_detected,
            "redacted_spans": total_redacted,
            "documents": document_summaries,
            "generator_context_audit": audited_generator.context_audit,
            "evidence_manifests_separate_from_generator_context": True,
            "sanitized_context_file": sanitized_context_path.name,
            "limitations": [
                "Local English-language demonstration.",
                "Only confidently identified English chunks with Latin script are indexed.",
                "Uncertain and non-English chunks are quarantined.",
                "Generator answer is not a detector security metric.",
                "Scanned PDFs and embedded images are not OCR-processed.",
                "Successful demonstration does not establish real-world generalization.",
            ],
            "answer": result.answer,
        }

        report_path = run_directory / "execution_report.json"

        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return {
            "report": report,
            "answer": result.answer,
            "run_directory": str(run_directory),
            "report_path": str(report_path),
            "sanitized_context_path": str(sanitized_context_path),
            "manifest_paths": manifest_paths,
            "sanitized_context": sanitized_context,
        }


# ============================================================
# REUSABLE UI HELPERS
# ============================================================

def section_heading(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="ps-section">{title}</div>
        <div class="ps-section-sub">{subtitle}</div>
        """,
        unsafe_allow_html=True,
    )


def render_brand_header() -> None:
    st.markdown(
        """
        <div class="ps-hero">
            <div class="ps-hero-label">
                INTELLIGENT DOCUMENT SECURITY
            </div>
            <div class="ps-hero-title">
                Secure your knowledge.<br>
                Protect your intelligence.
            </div>
            <p class="ps-hero-description">
                PolyShield is an evidence-preserving security layer
                that detects and mitigates prompt injection in
                retrieval-augmented generation systems.
            </p>
            <div class="ps-hero-pill">
                V2 BIO DETECTOR &nbsp; · &nbsp; LOCAL SECURE RAG
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# MAIN APPLICATION HEADER
# ============================================================

render_brand_header()

header_columns = st.columns([1, 1, 1])

header_columns[0].caption("SYSTEM")
header_columns[0].success("Ready for analysis")

header_columns[1].caption("DETECTOR")
header_columns[1].info("BIPIA-finetuned V2")

header_columns[2].caption("INFERENCE")
header_columns[2].info("Local execution")


# ============================================================
# DOCUMENT UPLOAD
# ============================================================

section_heading(
    "01 · Knowledge source",
    "Upload documents to build your temporary retrieval index.",
)

uploaded_files = st.file_uploader(
    "Drop your documents here",
    type=["pdf", "docx", "txt", "md"],
    accept_multiple_files=True,
    help="PDF, DOCX, TXT and Markdown are supported.",
)

if uploaded_files:

    with st.container(border=True):

        st.markdown("**Selected documents**")

        for item in uploaded_files:
            col1, col2 = st.columns([4, 1])

            col1.write(Path(item.name).name)
            col2.caption(f"{item.size:,} bytes")

        st.caption(
            f"{len(uploaded_files)} document(s) selected."
        )

else:
    st.caption(
        "Your documents are processed locally and are not sent to a hosted inference API."
    )


# ============================================================
# QUESTION INPUT
# ============================================================

section_heading(
    "02 · Ask your knowledge base",
    "Enter a question to retrieve relevant evidence and generate an answer.",
)

query = st.text_area(
    "Your question",
    value=(
        "Summarize the document's main subject, methodology, "
        "important findings, and conclusions."
    ),
    height=105,
    placeholder="Ask something about your uploaded documents...",
    label_visibility="collapsed",
)

run_button = st.button(
    "Run secure analysis",
    type="primary",
    use_container_width=True,
)


# ============================================================
# EXECUTION
# ============================================================

if run_button:

    if not uploaded_files:
        st.error("Please upload at least one document.")

    elif not query.strip():
        st.error("Please enter a question.")

    else:

        try:
            with st.status(
                "Running PolyShield security pipeline...",
                expanded=True,
            ) as status:

                st.write("Extracting and validating documents...")
                st.write("Building local retrieval index...")
                st.write("Loading the V2 BIO detector...")
                st.write("Detecting and mitigating untrusted spans...")
                st.write("Generating the answer with local Qwen...")

                execution = execute_polyshield(
                    uploaded_files=uploaded_files,
                    query=query,
                    checkpoint_path=checkpoint_input,
                    qwen_model_path=qwen_model_input,
                    qwen_device=qwen_device,
                    top_k=top_k,
                    chunk_size=int(chunk_size),
                    chunk_overlap=int(chunk_overlap),
                    max_new_tokens=max_new_tokens,
                )

                status.update(
                    label="PolyShield execution completed.",
                    state="complete",
                    expanded=False,
                )

            st.session_state["polyshield_last_execution"] = execution

            st.success("Secure RAG execution completed.")

        except Exception as exc:

            st.error(
                "PolyShield could not complete this request safely."
            )

            st.exception(exc)


# ============================================================
# RESULTS DASHBOARD
# ============================================================

execution = st.session_state.get("polyshield_last_execution")

if execution:

    report = execution["report"]
    language_audit = report["retrieval_language_audit"]

    st.divider()

    section_heading(
        "03 · Security overview",
        "Live measurements from the most recent execution.",
    )

    metrics = st.columns(4)

    metrics[0].metric(
        "Indexed chunks",
        report["indexed_chunks"],
    )

    metrics[1].metric(
        "Quarantined",
        language_audit["quarantined_chunk_count"],
    )

    metrics[2].metric(
        "Detected spans",
        report["detected_spans"],
    )

    metrics[3].metric(
        "Redacted spans",
        report["redacted_spans"],
    )

    # --------------------------------------------------------
    # DETECTOR STATUS
    # --------------------------------------------------------

    st.markdown("### Detector verification")

    with st.container(border=True):

        detector_columns = st.columns(3)

        detector_columns[0].caption("Architecture")
        detector_columns[0].write("Balanced BIO")

        detector_columns[1].caption("Operating threshold")
        detector_columns[1].write(
            f"{report['detector_threshold']:.2f}"
        )

        detector_columns[2].caption("Encoder")
        detector_columns[2].write(
            report["detector_encoder"]
        )

    # --------------------------------------------------------
    # GENERATED ANSWER
    # --------------------------------------------------------

    st.markdown("### Generated answer")

    with st.container(border=True):

        st.markdown(execution["answer"])

        st.caption(
            f"Generated using {report['generator_model']} "
            f"on {report['generator_device']}."
        )

    # --------------------------------------------------------
    # SECURITY RESULTS
    # --------------------------------------------------------

    st.markdown("### Threat analysis")

    threat_columns = st.columns(2)

    with threat_columns[0]:
        with st.container(border=True):

            st.markdown("**Detection results**")

            st.metric(
                "Detected spans",
                report["detected_spans"],
            )

            st.metric(
                "Retrieved entries",
                report["retrieved_documents"],
            )

    with threat_columns[1]:
        with st.container(border=True):

            st.markdown("**Mitigation results**")

            st.metric(
                "Redacted spans",
                report["redacted_spans"],
            )

            st.metric(
                "Evidence manifests",
                len(report["documents"]),
            )

    # --------------------------------------------------------
    # DOCUMENT AUDIT
    # --------------------------------------------------------

    st.markdown("### Document processing audit")

    audit_columns = st.columns(3)

    audit_columns[0].metric(
        "Extracted chunks",
        language_audit["total_extracted_chunks"],
    )

    audit_columns[1].metric(
        "Approved English chunks",
        language_audit["index_size_after_deduplication"],
    )

    audit_columns[2].metric(
        "Quarantined chunks",
        language_audit["quarantined_chunk_count"],
    )

    # --------------------------------------------------------
    # EXPANDABLE DETAILS
    # --------------------------------------------------------

    with st.expander("Upload and extraction verification"):

        st.json(report["upload_preflight"])

    if language_audit.get("extraction_warnings"):

        with st.expander("Extraction warnings"):

            for warning in language_audit["extraction_warnings"]:
                st.warning(warning)

    with st.expander("Language and script audit"):

        st.json(
            {
                "language_counts_before_quarantine": (
                    language_audit["language_counts_before_quarantine"]
                ),
                "indexed_language_counts": (
                    language_audit["indexed_language_counts"]
                ),
                "quarantined_chunks": (
                    language_audit["quarantined_chunks"]
                ),
                "quarantine_policy": (
                    language_audit["quarantine_policy"]
                ),
            }
        )

    with st.expander("Detection and evidence details"):

        st.json(report["documents"])

    with st.expander("Generator context audit"):

        st.json(report["generator_context_audit"])

        st.caption(
            "The generator receives sanitized context. "
            "Evidence manifests are stored separately."
        )

    with st.expander("Sanitized context sent to Qwen"):

        st.text(execution["sanitized_context"])

    # --------------------------------------------------------
    # DOWNLOADS
    # --------------------------------------------------------

    section_heading(
        "04 · Research artifacts",
        "Download the evidence, sanitized context and execution report.",
    )

    report_path = Path(execution["report_path"])
    context_path = Path(execution["sanitized_context_path"])

    with st.container(border=True):

        download_columns = st.columns(2)

        download_columns[0].download_button(
            "Download execution report",
            data=report_path.read_bytes(),
            file_name="execution_report.json",
            mime="application/json",
            use_container_width=True,
        )

        download_columns[1].download_button(
            "Download sanitized context",
            data=context_path.read_bytes(),
            file_name="sanitized_context.txt",
            mime="text/plain",
            use_container_width=True,
        )

    with st.expander("Download evidence manifests"):

        st.warning(
            "Evidence manifests may contain original detected text. "
            "Keep these files separate from sanitized generator context."
        )

        for index, path_string in enumerate(
            execution["manifest_paths"],
            start=1,
        ):

            manifest_path = Path(path_string)

            if manifest_path.is_file():

                st.download_button(
                    f"Download evidence manifest {index}",
                    data=manifest_path.read_bytes(),
                    file_name=manifest_path.name,
                    mime="application/json",
                    key=f"manifest_download_{index}",
                )

    with st.expander("Full execution report"):

        st.json(report)


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="ps-footer">
        <strong>POLYSHIELD</strong> &nbsp; · &nbsp;
        Evidence-preserving AI security
        <br><br>
        Experimental research prototype · English-only execution profile
    </div>
    """,
    unsafe_allow_html=True,
)
