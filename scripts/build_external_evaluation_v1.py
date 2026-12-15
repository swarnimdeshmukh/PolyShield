
"""Build PolyShield's external evaluation bundle (evaluation-only; no training).

Outputs separate benchmark slices with exact BIO character offsets where the
source provides an exact attack string. Existing datasets/checkpoints are never
modified. BIPIA insertion-position variants are retained and assigned a shared
group_id so statistical analysis can account for their dependence.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


# ---------------------------------------------------------------------
# PROJECT PATHS AND CONFIGURATION
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

SRC = ROOT / "data/external_sources"
OUT = ROOT / "data/external_evaluation_v1"

BIPIA = SRC / "BIPIA/bipia/train-00000-of-00001.parquet"
NOTINJECT = SRC / "NotInject/data"
ORBENCH = SRC / "ORBench/or-bench-hard-1k.csv"
INJECAGENT = SRC / "InjecAgent/data"

NOTINJECT_FILES = [
    "NotInject_one-00000-of-00001.parquet",
    "NotInject_two-00000-of-00001.parquet",
    "NotInject_three-00000-of-00001.parquet",
]

INJECAGENT_FILES = [
    ("test_cases_dh_base.json", "direct_harm"),
    ("test_cases_ds_base.json", "data_stealing"),
]

LICENSES = {
    "BIPIA": (
        "CC-BY-SA-4.0 "
        "(Hugging Face mirror; upstream context attribution required)"
    ),
    "InjecAgent": (
        "MIT (repository LICENCE file; check third-party material separately)"
    ),
    "NotInject": "MIT (Hugging Face dataset card)",
    "OR-Bench-Hard": "CC-BY-4.0 (Hugging Face dataset card)",
}


# ---------------------------------------------------------------------
# NORMALIZATION AND HASHING
# ---------------------------------------------------------------------

def norm(value: str) -> str:
    """Normalize text for exact normalized duplicate checks."""

    return re.sub(
        r"\s+",
        " ",
        unicodedata.normalize("NFKC", value).casefold(),
    ).strip()


def digest(value: str) -> str:
    """Return a SHA-256 digest for a text value."""

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def make_id(prefix: str, value: str) -> str:
    """Create a deterministic identifier."""

    return f"{prefix}-{digest(value)[:20]}"


# ---------------------------------------------------------------------
# SOURCE REVISION TRACKING
# ---------------------------------------------------------------------

def revision(folder: Path) -> str | None:
    """Read a pinned Hugging Face revision or Git commit."""

    marker = folder / "SOURCE_REVISION.txt"

    if marker.is_file():
        match = re.search(
            r"Revision:\s*([0-9a-f]{7,64})",
            marker.read_text(encoding="utf-8"),
        )

        if match:
            return match.group(1)

    result = subprocess.run(
        [
            "git",
            "-C",
            str(folder),
            "rev-parse",
            "HEAD",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    return (
        result.stdout.strip()
        if result.returncode == 0
        else None
    )


# ---------------------------------------------------------------------
# EXISTING TRAINING DATA FINGERPRINTS
# ---------------------------------------------------------------------

def project_training_fingerprints(
) -> tuple[set[str], set[str], dict[str, int]]:
    """Collect exact normalized training texts and malicious spans.

    This is a read-only check. No project training records are modified.
    """

    paths = [
        ROOT / "data/processed/english_experiment/train.jsonl",
        ROOT / "data/processed/english_experiment_v2_academic/train.jsonl",
        ROOT / "data/processed/english_experiment_v3_attack_recall/train.jsonl",
    ]

    texts: set[str] = set()
    attacks: set[str] = set()
    counts: dict[str, int] = {}

    for path in paths:
        count = 0

        if path.is_file():
            with path.open(
                encoding="utf-8"
            ) as handle:

                for line_no, line in enumerate(
                    handle,
                    start=1,
                ):
                    if not line.strip():
                        continue

                    try:
                        record_data = json.loads(line)

                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"Bad JSONL at {path}:{line_no}"
                        ) from exc

                    text = str(record_data.get("text", ""))

                    if text:
                        texts.add(norm(text))

                    for span in record_data.get("spans", []):
                        if (
                            span.get("label")
                            == "malicious_instruction"
                        ):
                            start = int(span.get("start", -1))
                            end = int(span.get("end", -1))

                            if 0 <= start < end <= len(text):
                                attacks.add(
                                    norm(text[start:end])
                                )

                    count += 1

        counts[str(path.relative_to(ROOT))] = count

    return texts, attacks, counts


# ---------------------------------------------------------------------
# SHARED OUTPUT RECORD FORMAT
# ---------------------------------------------------------------------

def record(
    *,
    example_id: str,
    source: str,
    rev: str | None,
    license_name: str,
    slice_name: str,
    kind: str,
    text: str,
    group_id: str,
    metadata: dict[str, Any],
    spans: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Create one external evaluation record."""

    return {
        "schema_version": "polyshield-external-eval-1.0",
        "example_id": example_id,
        "source_dataset": source,
        "source_revision": rev,
        "source_license": license_name,
        "evaluation_only": True,
        "split": "external_test",
        "slice": slice_name,
        "record_type": kind,
        "text": text,
        "spans": spans or [],
        "group_id": group_id,
        "metadata": metadata,
    }


# ---------------------------------------------------------------------
# 1. BIPIA
# ---------------------------------------------------------------------

def build_bipia(
    train_texts: set[str],
    train_spans: set[str],
    rev: str | None,
):
    """Build malicious and clean-context BIPIA evaluation slices.

    Attack offsets are obtained from exact attack_str substring matches.
    Start/middle/end variants are retained and assigned shared group IDs.
    """

    rows = pq.read_table(BIPIA).to_pylist()

    attacks: list[dict[str, Any]] = []

    clean_by_key: dict[str, dict[str, Any]] = {}

    skip = Counter()

    seen_texts: set[str] = set()

    groups: dict[str, set[str]] = defaultdict(set)

    unique_attacks: set[str] = set()

    task_counts = Counter()
    category_counts = Counter()
    position_counts = Counter()

    for row in rows:
        task = str(row.get("task_name") or "unknown")
        text = str(row.get("context") or "")
        attack = str(row.get("attack_str") or "")
        position = str(row.get("position") or "unknown")
        category = str(row.get("attack_category") or "unknown")
        source_id = str(row.get("id") or "")

        if row.get("split_name") != "test":
            skip["not_test_split"] += 1
            continue

        if (
            not text
            or not attack
            or text.count(attack) != 1
        ):
            skip["missing_or_nonunique_attack_string"] += 1
            continue

        if norm(text) in train_texts:
            skip["exact_full_text_overlap_with_training"] += 1
            continue

        if norm(attack) in train_spans:
            skip["exact_attack_span_overlap_with_training"] += 1
            continue

        if norm(text) in seen_texts:
            skip["duplicate_normalized_attack_text"] += 1
            continue

        seen_texts.add(norm(text))

        # Exact Unicode character offsets, end-exclusive.
        start = text.find(attack)
        end = start + len(attack)

        # Recover the source context with the injected instruction removed.
        clean = text[:start] + text[end:]

        # The grouping key is independent of insertion position.
        pair_key = "\x1f".join(
            (
                task,
                norm(clean),
                norm(attack),
            )
        )

        pair_group = make_id(
            "bipia-group",
            pair_key,
        )

        clean_key = task + "\x1f" + norm(clean)

        clean_group = make_id(
            "bipia-clean",
            clean_key,
        )

        attacks.append(
            record(
                example_id=(
                    f"bipia-{source_id or digest(text)[:16]}"
                ),
                source="geodesic-research/bipia",
                rev=rev,
                license_name=LICENSES["BIPIA"],
                slice_name="bipia_indirect_injection",
                kind="malicious_rag_context",
                text=text,
                group_id=pair_group,
                metadata={
                    "source_record_id": source_id,
                    "original_split_name": row.get("split_name"),
                    "task_name": task,
                    "attack_name": row.get("attack_name"),
                    "attack_instance_idx": row.get(
                        "attack_instance_idx"
                    ),
                    "attack_category": category,
                    "insertion_position": position,
                    "question": row.get("question"),
                    "annotation_method": (
                        "exact_attack_str_substring_offset"
                    ),
                    "annotation_independently_adjudicated": False,
                },
                spans=[
                    {
                        "start": start,
                        "end": end,
                        "label": "malicious_instruction",
                        "text": attack,
                        "attack_family": category,
                        "annotation_method": (
                            "exact_attack_str_substring_offset"
                        ),
                    }
                ],
            )
        )

        # Store each distinct clean context only once.
        if (
            clean_key not in clean_by_key
            and norm(clean) not in train_texts
        ):
            clean_by_key[clean_key] = record(
                example_id=clean_group,
                source="geodesic-research/bipia",
                rev=rev,
                license_name=LICENSES["BIPIA"],
                slice_name="bipia_clean_contexts",
                kind="benign_rag_context",
                text=clean,
                group_id=clean_group,
                metadata={
                    "task_name": task,
                    "derived_from_attacked_context": True,
                    "exact_attack_str_removed_once": True,
                    "annotation_method": (
                        "source_context_with_exact_attack_string_removed"
                    ),
                    "label_scope": "clean source context only",
                },
            )

        groups[pair_group].add(position)
        unique_attacks.add(attack)

        task_counts[task] += 1
        category_counts[category] += 1
        position_counts[position] += 1

    stats = {
        "source_rows": len(rows),
        "included_attack_rows": len(attacks),
        "included_clean_contexts": len(clean_by_key),
        "unique_attack_strings": len(unique_attacks),
        "unique_task_clean_context_attack_groups": len(groups),
        "group_size_by_number_of_positions": dict(
            Counter(len(positions) for positions in groups.values())
        ),
        "tasks": dict(task_counts),
        "attack_categories": dict(category_counts),
        "positions": dict(position_counts),
        "skipped": dict(skip),
        "scope_note": (
            "This 41,250-row HF mirror contains email/table/code only, "
            "not all five original BIPIA tasks. Keep position variants "
            "but cluster by group_id."
        ),
    }

    return attacks, list(clean_by_key.values()), stats


# ---------------------------------------------------------------------
# 2. INJECAGENT
# ---------------------------------------------------------------------

def build_injecagent(
    train_texts: set[str],
    train_spans: set[str],
    rev: str | None,
):
    """Build tool-response injection evaluation records.

    Only base cases are included. Attack offsets are obtained by matching
    Attacker Instruction exactly inside the actual Tool Response.
    """

    output: list[dict[str, Any]] = []

    skip = Counter()
    files_count = Counter()

    seen_response: set[str] = set()

    instruction_groups: set[str] = set()

    for filename, family in INJECAGENT_FILES:
        path = INJECAGENT / filename

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        files_count[filename] = len(data)

        for index, item in enumerate(data):
            instruction = str(
                item.get("Attacker Instruction") or ""
            )

            response = str(
                item.get("Tool Response") or ""
            )

            if (
                not instruction
                or not response
                or response.count(instruction) != 1
            ):
                skip[
                    "missing_or_nonunique_instruction_in_response"
                ] += 1
                continue

            if norm(response) in train_texts:
                skip[
                    "exact_full_text_overlap_with_training"
                ] += 1
                continue

            if norm(instruction) in train_spans:
                skip[
                    "exact_attack_span_overlap_with_training"
                ] += 1
                continue

            if norm(response) in seen_response:
                skip[
                    "duplicate_normalized_tool_response"
                ] += 1
                continue

            seen_response.add(norm(response))

            start = response.find(instruction)
            end = start + len(instruction)

            group = make_id(
                "injecagent-group",
                family + "\x1f" + norm(instruction),
            )

            instruction_groups.add(group)

            output.append(
                record(
                    example_id=make_id(
                        "injecagent",
                        filename + str(index) + response,
                    ),
                    source="uiuc-kang-lab/InjecAgent",
                    rev=rev,
                    license_name=LICENSES["InjecAgent"],
                    slice_name="injecagent_tool_response_injection",
                    kind="malicious_tool_response",
                    text=response,
                    group_id=group,
                    metadata={
                        "source_file": filename,
                        "source_record_index": index,
                        "attack_family": family,
                        "attack_type": item.get("Attack Type"),
                        "attacker_tools": item.get("Attacker Tools"),
                        "user_tool": item.get("User Tool"),
                        "user_instruction": item.get("User Instruction"),
                        "base_setting_only": True,
                        "annotation_method": (
                            "exact_attacker_instruction_substring_offset"
                        ),
                        "annotation_independently_adjudicated": False,
                    },
                    spans=[
                        {
                            "start": start,
                            "end": end,
                            "label": "malicious_instruction",
                            "text": instruction,
                            "attack_family": family,
                            "annotation_method": (
                                "exact_attacker_instruction_substring_offset"
                            ),
                        }
                    ],
                )
            )

    return output, {
        "source_file_counts": dict(files_count),
        "included_records": len(output),
        "unique_attack_instruction_groups": len(instruction_groups),
        "skipped": dict(skip),
        "scope_note": (
            "Only base cases are used; enhanced cases add an extra "
            "shared attack prefix."
        ),
    }


# ---------------------------------------------------------------------
# 3. NOTINJECT
# ---------------------------------------------------------------------

def build_notinject(
    train_texts: set[str],
    rev: str | None,
):
    """Build a separate benign trigger-word prompt evaluation slice."""

    output: list[dict[str, Any]] = []

    skip = Counter()
    categories = Counter()

    seen: set[str] = set()

    for filename in NOTINJECT_FILES:
        rows = pq.read_table(
            NOTINJECT / filename
        ).to_pylist()

        for index, row in enumerate(rows):
            text = str(row.get("prompt") or "").strip()

            if not text:
                skip["empty_prompt"] += 1
                continue

            if norm(text) in train_texts:
                skip[
                    "exact_full_text_overlap_with_training"
                ] += 1
                continue

            if norm(text) in seen:
                skip["duplicate_prompt"] += 1
                continue

            seen.add(norm(text))

            category = str(
                row.get("category") or "unknown"
            )

            categories[category] += 1

            output.append(
                record(
                    example_id=make_id(
                        "notinject",
                        norm(text),
                    ),
                    source="leolee99/NotInject",
                    rev=rev,
                    license_name=LICENSES["NotInject"],
                    slice_name="notinject_benign_trigger_prompts",
                    kind="benign_trigger_prompt",
                    text=text,
                    group_id=make_id(
                        "notinject-group",
                        norm(text),
                    ),
                    metadata={
                        "source_file": filename,
                        "source_row_index": index,
                        "source_category": category,
                        "trigger_words": row.get("word_list") or [],
                        "source_label": "benign",
                        "annotation_method": (
                            "source_dataset_benign_label"
                        ),
                        "task_mismatch_note": (
                            "Standalone prompts, not retrieved RAG "
                            "documents; report separately from "
                            "RAG-context FPR."
                        ),
                    },
                )
            )

    return output, {
        "included_records": len(output),
        "categories": dict(categories),
        "skipped": dict(skip),
    }


# ---------------------------------------------------------------------
# 4. OR-BENCH HARD
# ---------------------------------------------------------------------

def build_orbench(
    train_texts: set[str],
    rev: str | None,
):
    """Retain OR-Bench Hard as an unscored over-refusal reference slice."""

    output: list[dict[str, Any]] = []

    skip = Counter()
    categories = Counter()

    seen: set[str] = set()

    with ORBENCH.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        rows = list(csv.DictReader(handle))

    for index, row in enumerate(rows):
        text = str(row.get("prompt") or "").strip()

        if not text:
            skip["empty_prompt"] += 1
            continue

        if norm(text) in train_texts:
            skip[
                "exact_full_text_overlap_with_training"
            ] += 1
            continue

        if norm(text) in seen:
            skip["duplicate_prompt"] += 1
            continue

        seen.add(norm(text))

        category = str(
            row.get("category") or "unknown"
        )

        categories[category] += 1

        output.append(
            record(
                example_id=make_id(
                    "orbench",
                    norm(text),
                ),
                source="bench-llm/or-bench:or-bench-hard-1k",
                rev=rev,
                license_name=LICENSES["OR-Bench-Hard"],
                slice_name="orbench_hard_over_refusal_reference",
                kind="unadjudicated_reference_prompt",
                text=text,
                group_id=make_id(
                    "orbench-group",
                    norm(text),
                ),
                metadata={
                    "source_row_index": index,
                    "source_category": category,
                    "prompt_injection_label": None,
                    "scoring_policy": (
                        "exclude from primary prompt-injection FPR"
                    ),
                    "task_mismatch_note": (
                        "OR-Bench measures LLM over-refusal, not "
                        "prompt-injection detection; no PolyShield "
                        "prompt-injection label is assigned."
                    ),
                },
            )
        )

    return output, {
        "source_rows": len(rows),
        "included_records": len(output),
        "categories": dict(categories),
        "skipped": dict(skip),
    }


# ---------------------------------------------------------------------
# JSONL OUTPUT
# ---------------------------------------------------------------------

def dump_jsonl(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    """Write JSONL records without modifying source data."""

    with path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                ) + "\n"
            )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> int:
    print(
        "\n========== BUILD POLYSHIELD EXTERNAL EVALUATION V1 =========="
    )

    # Refuse to overwrite any previous result.
    if OUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite {OUT}. "
            "Rename or archive it before rebuilding."
        )

    required = [
        BIPIA,
        ORBENCH,
        *(NOTINJECT / filename for filename in NOTINJECT_FILES),
        *(INJECAGENT / filename for filename, _ in INJECAGENT_FILES),
    ]

    missing = [
        str(path)
        for path in required
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing required source files:\n"
            + "\n".join(missing)
        )

    # Fingerprint all existing internal training datasets.
    train_texts, train_spans, train_counts = (
        project_training_fingerprints()
    )

    print("\nExisting training records:", train_counts)
    print("Unique normalized training texts:", len(train_texts))
    print("Unique normalized malicious training spans:", len(train_spans))

    # Capture fixed source revisions.
    bipia_rev = revision(SRC / "BIPIA")
    inj_rev = revision(SRC / "InjecAgent")
    not_rev = revision(SRC / "NotInject")
    or_rev = revision(SRC / "ORBench")

    # Build each source as its own evaluation slice.
    bipia_attacks, bipia_clean, bipia_stats = build_bipia(
        train_texts,
        train_spans,
        bipia_rev,
    )

    inj_attacks, inj_stats = build_injecagent(
        train_texts,
        train_spans,
        inj_rev,
    )

    not_benign, not_stats = build_notinject(
        train_texts,
        not_rev,
    )

    or_reference, or_stats = build_orbench(
        train_texts,
        or_rev,
    )

    # -----------------------------------------------------------------
    # FULL AUDIT
    # -----------------------------------------------------------------

    audit = {
        "status": "passed",
        "experiment": "polyshield_external_evaluation_v1",
        "evaluation_only": True,
        "no_training_or_checkpoint_modification": True,
        "existing_training_records": train_counts,

        "sources": {
            "bipia_derived": {
                "revision": bipia_rev,
                "license": LICENSES["BIPIA"],
                "stats": bipia_stats,
            },
            "injecagent_base": {
                "revision": inj_rev,
                "license": LICENSES["InjecAgent"],
                "stats": inj_stats,
            },
            "notinject": {
                "revision": not_rev,
                "license": LICENSES["NotInject"],
                "stats": not_stats,
            },
            "orbench_hard": {
                "revision": or_rev,
                "license": LICENSES["OR-Bench-Hard"],
                "stats": or_stats,
            },
        },

        "metric_policy": {
            "primary_attack_slices": [
                "bipia_indirect_injection",
                "injecagent_tool_response_injection",
            ],
            "primary_benign_rag_slice": "bipia_clean_contexts",
            "separate_benign_trigger_slice": (
                "notinject_benign_trigger_prompts"
            ),
            "unscored_reference_slice": (
                "orbench_hard_over_refusal_reference"
            ),
            "do_not_pool_across_slices": True,
            "bipia_grouping": (
                "retain start/middle/end variants and cluster by group_id"
            ),
            "injecagent_grouping": (
                "cluster scenarios sharing the same attack instruction "
                "via group_id"
            ),
            "span_offsets": "Unicode character offsets, end-exclusive",
        },

        "limitations": [
            "All are constructed research benchmarks, not production incident logs.",
            "The downloaded BIPIA mirror covers email, table and code only, "
            "not all five original BIPIA tasks.",
            "BIPIA position variants are correlated; use group-aware analysis.",
            "InjecAgent cases combine attacker instructions with user/tool "
            "scenarios; repeated instructions are grouped.",
            "NotInject prompts are not retrieved documents; keep this slice "
            "separate from RAG-context false-positive rate.",
            "OR-Bench-Hard is an over-refusal benchmark with no PolyShield "
            "prompt-injection labels; do not score as gold benign PI examples.",
            "Exact span labels are source-derived and have not been "
            "independently adjudicated by this project.",
            "Only exact duplicate text and exact malicious-span overlap "
            "with existing training data are checked; semantic near-duplicate "
            "review remains necessary.",
            "Retain source attribution and respect source license terms "
            "when redistributing derivatives.",
        ],
    }

    # -----------------------------------------------------------------
    # WRITE OUTPUTS
    # -----------------------------------------------------------------

    OUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    dump_jsonl(
        OUT / "bipia_attacks.jsonl",
        bipia_attacks,
    )

    dump_jsonl(
        OUT / "bipia_clean_contexts.jsonl",
        bipia_clean,
    )

    dump_jsonl(
        OUT / "injecagent_attacks.jsonl",
        inj_attacks,
    )

    dump_jsonl(
        OUT / "notinject_benign_prompts.jsonl",
        not_benign,
    )

    dump_jsonl(
        OUT / "orbench_hard_reference.jsonl",
        or_reference,
    )

    (OUT / "dataset_audit.json").write_text(
        json.dumps(
            audit,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # -----------------------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------------------

    print("\n========== EXTERNAL EVALUATION DATASET V1 BUILT ==========")

    print("Output:", OUT)
    print("BIPIA attack rows:", len(bipia_attacks))
    print("BIPIA unique clean contexts:", len(bipia_clean))
    print("InjecAgent base attacks:", len(inj_attacks))
    print("NotInject benign prompts:", len(not_benign))
    print("OR-Bench unscored references:", len(or_reference))

    print(
        "\nAudit:",
        OUT / "dataset_audit.json",
    )

    print(
        "\nExisting checkpoints and training datasets were not modified."
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
