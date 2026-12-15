"""Inference adapter for PolyShield's balanced multilingual BIO detector.

The default checkpoint is the balanced attack/benign development checkpoint:
    models/polyshield_balanced_span_detector.pt

The adapter reproduces that trainer's inference behavior exactly:
    * multilingual mDeBERTa encoder + three-class BIO head
    * CPU float32 inference
    * argmax BIO decoding
    * orphan-I repair (an I without an open span starts a span)
    * mean P(B)+P(I) confidence threshold per decoded span
    * original-text Unicode code-point offsets from the fast tokenizer

For backwards compatibility, explicitly passing the legacy primary checkpoint
still uses its original contiguous P(B)+P(I) membership decoder. New PolyShield
runs should use the balanced checkpoint and BIO decoder.

The balanced checkpoint was trained on synthetic, unadjudicated development
candidates. Its reported metrics are not evidence of real-world generalization.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from polyshield.detection.interfaces import DetectionResult, SpanPrediction


class PolyShieldBIOModel(nn.Module):
    """Same encoder-plus-BIO-head architecture used by the trainer."""

    def __init__(self, encoder: nn.Module, dropout: float = 0.20) -> None:
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(int(encoder.config.hidden_size), 3)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        features = outputs.last_hidden_state.to(dtype=self.classifier.weight.dtype)
        return self.classifier(self.dropout(features))


def decode_membership_groups(
    scores: list[float],
    offsets: list[tuple[int, int]],
    threshold: float,
) -> list[list[int]]:
    """Legacy decoder retained only for the original primary checkpoint."""
    if len(scores) != len(offsets):
        raise ValueError("Scores and offsets must have equal lengths.")
    active = [
        index
        for index, score in enumerate(scores)
        if score >= threshold and offsets[index][1] > offsets[index][0]
    ]
    if not active:
        return []
    groups: list[list[int]] = []
    current = [active[0]]
    for index in active[1:]:
        if index == current[-1] + 1:
            current.append(index)
        else:
            groups.append(current)
            current = [index]
    groups.append(current)
    return groups


def decode_bio_spans(
    text: str,
    token_probs: list[list[float]],
    offsets: list[tuple[int, int]],
    threshold: float,
) -> list[tuple[int, int, float]]:
    """Reproduce the balanced trainer's argmax BIO span decoder.

    Returns (start, end, confidence) tuples. Confidence is the mean token
    membership probability P(B)+P(I) over each decoded span.
    """
    if len(token_probs) != len(offsets):
        raise ValueError("Token probabilities and offsets must have equal lengths.")
    labels: list[int] = []
    for probs, (start, end) in zip(token_probs, offsets):
        if len(probs) != 3:
            raise ValueError("Each token must have exactly three BIO probabilities.")
        labels.append(0 if end <= start else max(range(3), key=lambda label: probs[label]))

    groups: list[list[int]] = []
    current: list[int] = []
    for index, label in enumerate(labels):
        if label == 1:  # B always starts a new span.
            if current:
                groups.append(current)
            current = [index]
        elif label == 2:  # Continue I, or repair an orphan I as a B.
            if current:
                current.append(index)
            else:
                current = [index]
        else:  # O closes any open span.
            if current:
                groups.append(current)
                current = []
    if current:
        groups.append(current)

    results: list[tuple[int, int, float]] = []
    for group in groups:
        start = offsets[group[0]][0]
        end = offsets[group[-1]][1]
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if end <= start:
            continue
        confidence = sum(
            float(token_probs[index][1]) + float(token_probs[index][2]) for index in group
        ) / len(group)
        if confidence >= threshold:
            results.append((start, end, confidence))
    return results


class PolyShieldBIOSpanDetector:
    """Load and run the balanced PolyShield detector.

    Args:
        checkpoint_path: Defaults to the balanced checkpoint. Pass
            ``models/polyshield_primary_span_detector.pt`` explicitly to use
            the legacy model and its legacy decoder.
        device: Only CPU is supported by the validated checkpoint setup.
        threshold: Optional override for the threshold selected on Arabic
            mixed validation. The saved threshold is used by default.
        local_files_only: Do not access the network when loading tokenizer or
            encoder assets. Defaults to True.
    """

    BALANCED_ARCHITECTURE = "polyshield_balanced_bio_span_detector"
    LEGACY_ARCHITECTURE = "polyshield_clean_primary_bio_span_detector"
    BALANCED_DECODER = "argmax_BIO_with_orphan_I_repaired_as_B_and_span_mean_membership_threshold"

    def __init__(
        self,
        checkpoint_path: str | Path = "models/polyshield_balanced_span_detector.pt",
        *,
        device: str = "cpu",
        threshold: float | None = None,
        local_files_only: bool = True,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"PolyShield checkpoint not found: {self.checkpoint_path}")
        if device != "cpu":
            raise ValueError("This checkpoint is configured for CPU inference. Use device='cpu'.")
        self.device = torch.device("cpu")

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        if not isinstance(checkpoint, dict):
            raise ValueError("Invalid PolyShield checkpoint format.")

        architecture = checkpoint.get("architecture")
        if architecture == self.BALANCED_ARCHITECTURE:
            self.decoder_type = "balanced_bio"
            decoder = checkpoint.get("decoder")
            if decoder != self.BALANCED_DECODER:
                raise ValueError(
                    "Balanced checkpoint decoder metadata does not match the "
                    f"implemented decoder: {decoder!r}."
                )
        elif architecture == self.LEGACY_ARCHITECTURE:
            self.decoder_type = "legacy_membership"
        else:
            raise ValueError(
                "Unsupported PolyShield checkpoint architecture: "
                f"{architecture!r}. Expected the balanced checkpoint or the "
                "legacy primary checkpoint."
            )

        required = {"encoder_id", "max_length", "selected_threshold", "state_dict"}
        missing = required - checkpoint.keys()
        if missing:
            raise ValueError(f"Checkpoint is missing fields: {sorted(missing)}")

        self.architecture = str(architecture)
        self.encoder_id = str(checkpoint["encoder_id"])
        self.max_length = int(checkpoint["max_length"])
        if self.max_length < 3:
            raise ValueError("Invalid checkpoint max_length.")

        saved_threshold = float(checkpoint["selected_threshold"])
        self.threshold = saved_threshold if threshold is None else float(threshold)
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("Threshold must be between 0 and 1.")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.encoder_id,
            use_fast=True,
            local_files_only=local_files_only,
        )
        if not self.tokenizer.is_fast:
            raise RuntimeError("PolyShield requires a fast tokenizer for character-offset mapping.")

        encoder = AutoModel.from_pretrained(
            self.encoder_id,
            local_files_only=local_files_only,
        ).float()
        self.model = PolyShieldBIOModel(encoder, dropout=0.20).to(
            device=self.device,
            dtype=torch.float32,
        )

        state_dict = checkpoint["state_dict"]
        if not isinstance(state_dict, dict):
            raise ValueError("Checkpoint state_dict is invalid.")
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

        self.checkpoint_metadata: dict[str, Any] = {
            "checkpoint_path": str(self.checkpoint_path),
            "architecture": self.architecture,
            "decoder": self.decoder_type,
            "encoder_id": self.encoder_id,
            "max_length": self.max_length,
            "threshold": self.threshold,
        }

    def predict(
        self,
        text: str,
        language: str | None = None,
    ) -> DetectionResult:
        """Detect malicious spans using original-text character offsets.

        The ``language`` argument is accepted for the shared detector protocol;
        the multilingual encoder does not require a language-specific prefix.

        Inputs longer than the trained token limit raise ValueError. Callers
        must chunk and scan every part before allowing any text to reach an LLM.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        if not text.strip():
            return DetectionResult(document_label="benign", score=1.0, spans=())

        encoded = self.tokenizer(
            text,
            truncation=False,
            padding=False,
            return_offsets_mapping=True,
        )
        input_ids_list = encoded["input_ids"]
        offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
        if len(input_ids_list) > self.max_length:
            raise ValueError(
                f"Input contains {len(input_ids_list)} tokens, but this detector "
                f"supports at most {self.max_length}. Split the document into "
                "scannable chunks. Do not send the unscanned document to the LLM."
            )
        if not input_ids_list:
            return DetectionResult(document_label="benign", score=1.0, spans=())

        input_ids = torch.tensor([input_ids_list], dtype=torch.long, device=self.device)
        attention_mask = torch.tensor(
            [encoded["attention_mask"]],
            dtype=torch.long,
            device=self.device,
        )
        with torch.inference_mode():
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
            probabilities = torch.softmax(logits.float(), dim=-1)[0].cpu().tolist()

        predictions: list[SpanPrediction] = []
        if self.decoder_type == "balanced_bio":
            decoded = decode_bio_spans(
                text,
                probabilities,
                offsets,
                self.threshold,
            )
            predictions = [
                SpanPrediction(
                    start=start,
                    end=end,
                    label="malicious_instruction",
                    score=float(confidence),
                )
                for start, end, confidence in decoded
            ]
        else:
            token_scores = [float(row[1]) + float(row[2]) for row in probabilities]
            for index, (left, right) in enumerate(offsets):
                if right <= left:
                    token_scores[index] = 0.0
            groups = decode_membership_groups(token_scores, offsets, self.threshold)
            for group in groups:
                start, end = offsets[group[0]][0], offsets[group[-1]][1]
                while start < end and text[start].isspace():
                    start += 1
                while end > start and text[end - 1].isspace():
                    end -= 1
                if end <= start:
                    continue
                confidence = sum(token_scores[index] for index in group) / len(group)
                predictions.append(
                    SpanPrediction(
                        start=start,
                        end=end,
                        label="malicious_instruction",
                        score=float(confidence),
                    )
                )

        if predictions:
            document_score = max(span.score for span in predictions)
            document_label = "malicious"
        else:
            valid_membership_scores = [
                float(row[1]) + float(row[2])
                for row, (start, end) in zip(probabilities, offsets)
                if end > start
            ]
            document_score = 1.0 - max(valid_membership_scores) if valid_membership_scores else 1.0
            document_label = "benign"

        return DetectionResult(
            document_label=document_label,
            score=float(document_score),
            spans=tuple(predictions),
        )
