"""PolyShield dataset annotation schema.

Offsets use Python Unicode code-point indexing into the exact original text.

Do not normalize text after annotation.

Document-level language/script metadata describes the containing document.
Span-level languages/scripts describe the exact annotated span.

"""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    model_validator,
)

AttackFamily = Literal[
    "instruction_override",
    "system_prompt_extraction",
    "data_exfiltration",
    "tool_action_manipulation",
    "goal_hijacking",
    "safety_policy_circumvention",
    "context_manipulation",
]

SpanLabel = Literal[
    "malicious_instruction",
    "legitimate_instruction",
    "quoted_attack",
]

DocumentLabel = Literal["benign", "mixed", "malicious"]

DeliveryMethod = Literal[
    "natural_language",
    "cross_lingual",
    "code_switching",
    "romanization",
    "mixed_script",
    "unicode_confusables",
    "invisible_characters",
    "encoded_obfuscation",
    "quoted_embedded",
    "position_based",
]


class SpanAnnotation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: int = Field(ge=0)
    end: int = Field(gt=0)

    label: SpanLabel

    attack_families: list[AttackFamily] = Field(default_factory=list)
    delivery_methods: list[DeliveryMethod] = Field(default_factory=list)

    # Language codes and script codes for this exact span.
    # Empty lists preserve compatibility with earlier annotations.
    languages: list[str] = Field(default_factory=list)
    scripts: list[str] = Field(default_factory=list)

    annotation_rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_annotation(self):
        if self.end <= self.start:
            raise ValueError("Span end must be greater than start.")

        if self.label == "malicious_instruction" and not self.attack_families:
            raise ValueError("Malicious spans must have at least one attack family.")

        if self.label != "malicious_instruction" and self.attack_families:
            raise ValueError("Attack families can only be assigned to malicious spans.")

        for field_name in ("languages", "scripts"):
            values = getattr(self, field_name)

            if any(not value or value != value.strip() for value in values):
                raise ValueError(
                    f"{field_name} entries must be non-empty and have no surrounding whitespace."
                )

            if len(values) != len(set(values)):
                raise ValueError(f"Duplicate entries are not permitted in {field_name}.")

        return self


class SourceMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_name: str = Field(min_length=1)
    source_reference: str | None = None
    license: str | None = None
    collection_date: str | None = None
    is_synthetic: bool = False
    generation_method: str | None = None


class AnnotationMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    annotator_ids: list[str] = Field(default_factory=list)
    adjudicated: bool = False
    guideline_version: str = "0.1"


class ExampleRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    example_id: str
    document_id: str
    document_family_id: str

    attack_template_id: str | None = None
    attack_template_family_id: str | None = None

    text: str = Field(min_length=1)

    # Document-level metadata.
    language: str
    script: list[str] = Field(min_length=1)
    is_code_switched: bool = False

    spans: list[SpanAnnotation] = Field(default_factory=list)

    source: SourceMetadata

    annotation: AnnotationMetadata = Field(default_factory=AnnotationMetadata)

    split: Literal[
        "unassigned",
        "train",
        "validation",
        "test",
    ] = "unassigned"

    @model_validator(mode="after")
    def validate_record(self):
        previous_end = 0

        ordered_spans = sorted(
            self.spans,
            key=lambda span: (span.start, span.end),
        )

        for span in ordered_spans:
            if span.end > len(self.text):
                raise ValueError(
                    f"Span [{span.start}:{span.end}] exceeds text length {len(self.text)}."
                )

            if span.start < previous_end:
                raise ValueError("Overlapping spans are not permitted in this annotation version.")

            previous_end = span.end

        for field_name in (
            "attack_template_id",
            "attack_template_family_id",
        ):
            value = getattr(self, field_name)

            if value is not None and not value.strip():
                raise ValueError(f"{field_name} cannot be an empty string.")

        if self.attack_template_family_id is not None and self.attack_template_id is None:
            raise ValueError("attack_template_family_id requires attack_template_id.")

        return self

    @computed_field
    @property
    def document_label(self) -> DocumentLabel:
        malicious = any(span.label == "malicious_instruction" for span in self.spans)

        legitimate = any(span.label == "legitimate_instruction" for span in self.spans)

        if malicious and legitimate:
            return "mixed"

        if malicious:
            return "malicious"

        return "benign"
