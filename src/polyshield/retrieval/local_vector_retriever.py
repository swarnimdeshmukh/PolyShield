"""Local multilingual vector retrieval for PolyShield.

Uses:
    - Existing PolyShield document extraction and chunking.
    - intfloat/multilingual-e5-small embeddings via Transformers.
    - NumPy exact cosine-similarity search.

No FAISS, OpenMP or SentenceTransformers dependency is required.

E5 conventions:
    - Queries receive the "query: " prefix.
    - Retrieved passages receive the "passage: " prefix.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
VECTORS_FILE = "vectors.npy"
METADATA_FILE = "metadata.json"
INDEX_SCHEMA_VERSION = "1.0"


class MultilingualE5Embedder:
    """Multilingual E5 embedding model using native Transformers."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str = "cpu",
        batch_size: int = 16,
        max_length: int = 512,
        local_files_only: bool = True,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
            raise ValueError("max_length must be a positive integer.")

        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            local_files_only=local_files_only,
        )

        self.model = AutoModel.from_pretrained(
            model_name,
            local_files_only=local_files_only,
        )

        self.model.to(self.device)
        self.model.eval()

        self.dimension = int(self.model.config.hidden_size)

        if self.dimension <= 0:
            raise RuntimeError("Invalid embedding dimension.")

    def _encode(
        self,
        texts: list[str],
        prefix: str,
    ) -> np.ndarray:
        if not isinstance(texts, list):
            raise TypeError("texts must be a list of strings.")

        if any(not isinstance(text, str) for text in texts):
            raise TypeError("Every embedding input must be a string.")

        if not texts:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32,
            )

        formatted_texts = [f"{prefix}{text}" for text in texts]

        embedding_batches = []

        with self.torch.inference_mode():
            for start in range(
                0,
                len(formatted_texts),
                self.batch_size,
            ):
                batch_texts = formatted_texts[start : start + self.batch_size]

                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )

                encoded = {key: value.to(self.device) for key, value in encoded.items()}

                outputs = self.model(**encoded)
                token_embeddings = outputs.last_hidden_state

                attention_mask = (
                    encoded["attention_mask"].unsqueeze(-1).to(dtype=token_embeddings.dtype)
                )

                summed_embeddings = (token_embeddings * attention_mask).sum(dim=1)

                token_counts = attention_mask.sum(dim=1).clamp(min=1e-9)

                sentence_embeddings = summed_embeddings / token_counts

                sentence_embeddings = self.torch.nn.functional.normalize(
                    sentence_embeddings,
                    p=2,
                    dim=1,
                )

                embedding_batches.append(
                    sentence_embeddings.detach().cpu().numpy().astype(np.float32, copy=False)
                )

        result = np.concatenate(
            embedding_batches,
            axis=0,
        )

        if result.shape != (
            len(texts),
            self.dimension,
        ):
            raise RuntimeError(f"Unexpected embedding shape: {result.shape}")

        if not np.isfinite(result).all():
            raise RuntimeError("Embedding output contains invalid values.")

        return np.ascontiguousarray(
            result,
            dtype=np.float32,
        )

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        """Encode document chunks with the E5 passage prefix."""
        return self._encode(texts, "passage: ")

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        """Encode queries with the E5 query prefix."""
        return self._encode(texts, "query: ")


class LocalVectorRetriever:
    """Persistent exact cosine-similarity retriever.

    Implements the PolyShield Retriever interface.

    Suitable for development and small-to-medium research corpora.
    Search is exact rather than approximate.
    """

    def __init__(
        self,
        embedder: MultilingualE5Embedder | None = None,
        *,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str = "cpu",
    ) -> None:
        self.embedder = embedder or MultilingualE5Embedder(
            model_name=model_name,
            device=device,
        )

        self.embedding_model_name = str(self.embedder.model_name)
        self.dimension = int(self.embedder.dimension)

        if self.dimension <= 0:
            raise ValueError("Embedding dimension must be positive.")

        self.vectors = np.empty(
            (0, self.dimension),
            dtype=np.float32,
        )

        self.records: list[dict[str, Any]] = []
        self._known_chunk_keys: set[str] = set()

    @property
    def size(self) -> int:
        """Number of indexed chunks."""
        return len(self.records)

    @staticmethod
    def _create_chunk_key(
        record: Mapping[str, Any],
    ) -> str:
        """Create a deterministic key for duplicate prevention."""

        identity = {
            "source_id": record.get("source_id"),
            "chunk_id": record.get("chunk_id"),
            "start": record.get("start"),
            "end": record.get("end"),
            "text": record["text"],
        }

        encoded = json.dumps(
            identity,
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")

        return hashlib.sha256(encoded).hexdigest()

    def _validate_vectors(
        self,
        embeddings: np.ndarray,
        expected_rows: int,
    ) -> np.ndarray:
        """Validate and normalize embedding vectors."""

        vectors = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        if vectors.ndim != 2:
            raise ValueError("Embeddings must be a two-dimensional array.")

        if vectors.shape != (
            expected_rows,
            self.dimension,
        ):
            raise ValueError(
                f"Expected shape ({expected_rows}, {self.dimension}), received {vectors.shape}."
            )

        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings contain NaN or infinity.")

        if expected_rows == 0:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32,
            )

        norms = np.linalg.norm(
            vectors,
            axis=1,
            keepdims=True,
        )

        if np.any(norms <= 0):
            raise ValueError("Zero-length embedding vector detected.")

        return np.ascontiguousarray(
            vectors / norms,
            dtype=np.float32,
        )

    def add_chunks(
        self,
        chunks: Iterable[Mapping[str, Any]],
    ) -> int:
        """Add pre-chunked documents and their metadata."""

        new_records: list[dict[str, Any]] = []
        batch_keys = set(self._known_chunk_keys)

        for position, chunk in enumerate(chunks):
            if not isinstance(chunk, Mapping):
                raise TypeError(f"Chunk {position} must be a mapping.")

            text = chunk.get("text")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Chunk {position} must contain non-empty text.")

            record = dict(chunk)
            chunk_key = record.get("chunk_key")

            if chunk_key is None:
                chunk_key = self._create_chunk_key(record)

            if not isinstance(chunk_key, str) or not chunk_key:
                raise ValueError("chunk_key must be a non-empty string.")

            if chunk_key in batch_keys:
                continue

            record["chunk_key"] = chunk_key
            record["text"] = text
            record.setdefault("source_id", None)
            record.setdefault("language", "unknown")

            try:
                json.dumps(record, ensure_ascii=False)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Chunk {position} contains non-JSON metadata.") from exc

            new_records.append(record)
            batch_keys.add(chunk_key)

        if not new_records:
            return 0

        embeddings = self.embedder.encode_passages([record["text"] for record in new_records])

        vectors = self._validate_vectors(
            embeddings,
            len(new_records),
        )

        self.vectors = np.concatenate(
            [self.vectors, vectors],
            axis=0,
        )

        self.records.extend(new_records)
        self._known_chunk_keys = batch_keys

        return len(new_records)

    def add_files(
        self,
        paths: Iterable[str | Path],
        *,
        chunk_size: int = 1600,
        chunk_overlap: int = 200,
    ) -> int:
        """Extract and index PDF, TXT and Markdown files.

        Uses PolyShield's existing extract_document() implementation.
        Offsets refer to the extracted document text.
        """

        from polyshield.ingestion.document_loader import (
            extract_document,
        )

        pending_records: list[dict[str, Any]] = []

        for raw_path in paths:
            path = Path(raw_path).expanduser()

            extraction = extract_document(
                path,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

            if extraction.extraction_status == "empty":
                continue

            if not extraction.chunks:
                raise RuntimeError(
                    f"No chunks were produced for {path}. "
                    "Inspect extraction and chunk-analysis status."
                )

            for chunk in extraction.chunks:
                pending_records.append(
                    {
                        "text": chunk.text,
                        "source_id": extraction.sha256,
                        "source_path": extraction.source_path,
                        "file_name": extraction.file_name,
                        "file_extension": extraction.file_extension,
                        "document_sha256": extraction.sha256,
                        "chunk_id": chunk.chunk_id,
                        "start": chunk.start,
                        "end": chunk.end,
                        "language": chunk.language_code,
                        "language_confidence": (chunk.language_confidence),
                        "language_is_confident": (chunk.language_is_confident),
                        "primary_script": chunk.primary_script,
                        "detected_scripts": list(chunk.detected_scripts),
                        "mixed_script": chunk.mixed_script,
                        "chunk_analysis_status": (chunk.analysis_status),
                    }
                )

        return self.add_chunks(pending_records)

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Return top-k chunks ranked by exact cosine similarity."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        if self.size == 0:
            return []

        query_embeddings = self.embedder.encode_queries([query])

        query_vector = self._validate_vectors(
            query_embeddings,
            1,
        )[0]

        # Elementwise multiplication avoids calling external BLAS or
        # OpenMP-backed vector-search libraries.
        scores = np.sum(
            self.vectors * query_vector[np.newaxis, :],
            axis=1,
            dtype=np.float32,
        )

        positions = np.argsort(
            -scores,
            kind="stable",
        )[: min(top_k, self.size)]

        results: list[dict[str, Any]] = []

        for position in positions.tolist():
            record = dict(self.records[position])
            record["score"] = float(scores[position])
            results.append(record)

        return results

    def save(
        self,
        directory: str | Path,
    ) -> tuple[Path, Path]:
        """Persist normalized vectors and aligned metadata."""

        target = Path(directory).expanduser()
        target.mkdir(parents=True, exist_ok=True)

        vectors_path = target / VECTORS_FILE
        metadata_path = target / METADATA_FILE

        np.save(
            vectors_path,
            self.vectors,
            allow_pickle=False,
        )

        metadata = {
            "schema_version": INDEX_SCHEMA_VERSION,
            "embedding_model_name": self.embedding_model_name,
            "embedding_dimension": self.dimension,
            "index_type": "numpy_exact",
            "similarity": "cosine",
            "record_count": self.size,
            "records": self.records,
        }

        metadata_path.write_text(
            json.dumps(
                metadata,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        return vectors_path, metadata_path

    def load(
        self,
        directory: str | Path,
    ) -> None:
        """Load vectors and metadata after validating alignment."""

        target = Path(directory).expanduser()

        vectors_path = target / VECTORS_FILE
        metadata_path = target / METADATA_FILE

        if not vectors_path.is_file():
            raise FileNotFoundError(vectors_path)

        if not metadata_path.is_file():
            raise FileNotFoundError(metadata_path)

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        if metadata.get("schema_version") != INDEX_SCHEMA_VERSION:
            raise ValueError("Unsupported vector metadata schema version.")

        if metadata.get("embedding_model_name") != self.embedding_model_name:
            raise ValueError(
                "Embedding model mismatch. The saved index uses "
                f"{metadata.get('embedding_model_name')!r}, "
                f"but the current model is "
                f"{self.embedding_model_name!r}."
            )

        if int(metadata.get("embedding_dimension", -1)) != self.dimension:
            raise ValueError("Embedding dimension mismatch.")

        loaded_vectors = np.load(
            vectors_path,
            allow_pickle=False,
        )

        loaded_records = metadata.get("records")

        if not isinstance(loaded_records, list):
            raise ValueError("Persisted records must be a list.")

        vectors = self._validate_vectors(
            loaded_vectors,
            len(loaded_records),
        )

        if int(metadata.get("record_count", -1)) != len(loaded_records):
            raise ValueError("Persisted record count is inconsistent.")

        chunk_keys = [record.get("chunk_key") for record in loaded_records]

        if any(not isinstance(key, str) or not key for key in chunk_keys) or len(
            set(chunk_keys)
        ) != len(chunk_keys):
            raise ValueError("Persisted chunk keys are invalid or duplicated.")

        self.vectors = vectors
        self.records = loaded_records
        self._known_chunk_keys = set(chunk_keys)
