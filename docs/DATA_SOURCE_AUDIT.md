# PolyShield Data Source and Licensing Audit

**Version:** 1.1  
**Status:** Candidate-source review completed; external corpus approval outstanding  
**Last updated:** 10 November 2026

## 1. Objective

This audit records candidate multilingual document sources, licensing considerations, provenance requirements, and the actual source status of the current PolyShield research corpus.

The long-term objective is to construct a reproducible multilingual benchmark for indirect prompt injection in RAG systems.

The desired benchmark should contain:

- Realistic multilingual documents.
- Benign instructions and difficult negative examples.
- Malicious instructions embedded in otherwise legitimate content.
- Multiple document types and source families.
- Traceable source provenance and reuse permissions.
- Explicit annotation and transformation histories.

**Important:** Identifying a candidate dataset does not mean its documents have been collected, approved, or included in the current experiments.

## 2. Language scope

The broader project targets nine languages:

| Code | Language | Principal script |
|---|---|---|
| en | English | Latin |
| es | Spanish | Latin |
| fr | French | Latin |
| de | German | Latin |
| hi | Hindi | Devanagari |
| ar | Arabic | Arabic |
| ru | Russian | Cyrillic |
| zh | Chinese | Han |
| ja | Japanese | Han, Hiragana, Katakana |

The current controlled synthetic experiments cover English, Spanish, Hindi, Arabic, and Russian.

The remaining four languages are research targets, not experimentally validated languages in the current results.

## 3. Candidate sources

### 3.1 OSCAR

Website: https://oscar-project.org/

Potential use:

- Discover multilingual web-text candidates.
- Obtain naturally occurring language samples.
- Support language-coverage analysis.

Limitations:

- OSCAR is derived from Common Crawl.
- Original source text may retain third-party copyright.
- A corpus packaging license does not automatically apply to every extracted text.
- Web content may contain duplication, noise, and unsuitable material.

**Decision:** Candidate source only. Individual source provenance, license, and quality must be reviewed before inclusion.

### 3.2 OPUS

Website: https://opus.nlpl.eu/

Potential use:

- Obtain multilingual and parallel text.
- Support controlled cross-lingual comparisons.
- Investigate translation-related linguistic variation.

Limitations:

- OPUS aggregates multiple underlying corpora.
- Licenses vary between constituent datasets.
- Some content consists of subtitles or religious text.
- Parallel sentences are not equivalent to realistic RAG documents.

**Decision:** Auxiliary linguistic resource. Not approved as the primary source of realistic RAG documents.

### 3.3 FLORES-200

Repository: https://github.com/facebookresearch/flores

Potential use:

- Check language availability.
- Support controlled multilingual comparisons.
- Investigate language and script coverage.

Limitations:

- Designed primarily for machine-translation evaluation.
- Contains translated web-article sentences rather than a broad collection of realistic manuals, policies, and technical documents.
- The existing audit records FLORES-200 as released under CC-BY-SA 4.0. The applicable version and terms must be checked before any reuse.

**Decision:** Auxiliary linguistic resource only.

### 3.4 Mozilla Common Voice

Website: https://commonvoice.mozilla.org/

Potential use:

- Potential future speech-transcription extension.
- Investigate spoken-language and transcription robustness.

Limitations:

- Primarily a speech dataset.
- Not a primary source for the current document-based RAG research.

**Decision:** Excluded from the initial text benchmark.

## 4. Additional source categories

Future source discovery may consider:

1. Public government publications and official notices.
2. Openly licensed technical documentation.
3. Open-source software documentation and manuals.
4. Public institutional policies and educational material.
5. Public safety manuals and product documentation.
6. Openly licensed multilingual encyclopedic content.

Every candidate must be individually reviewed.

## 5. Provenance requirements

Every naturally sourced document intended for dataset inclusion must record:

- Unique document ID.
- Document-family ID.
- Original source URL or stable identifier.
- Publisher or dataset name.
- License identifier and version, where applicable.
- Collection date.
- Document language.
- Script information.
- Document type.
- Synthetic or natural provenance.
- Processing and transformation history.
- Attribution requirements.
- Redistribution restrictions.
- Any applicable review or approval status.

Provenance metadata must be retained when documents are extracted, transformed, or split into chunks.

A public URL alone does not establish permission to redistribute a document.

## 6. Source acceptance criteria

A source can be approved for inclusion only when:

1. Its origin can be identified.
2. Its license or other reuse basis is documented.
3. Its content is relevant to document-based RAG.
4. Its language can be verified or appropriately reviewed.
5. Its intended processing and distribution comply with applicable terms.
6. Document families can be tracked to prevent split leakage.
7. Attribution and redistribution obligations can be satisfied.

Unknown licensing must be recorded as unresolved.

Unresolved sources must not enter a released dataset until permitted use is established.

## 7. Dataset composition policy

Maintain distinct categories for:

- Naturally sourced benign documents.
- Human-authored malicious examples.
- Synthetic malicious examples.
- Benign hard negatives.
- Transformed and obfuscated examples.
- Human-reviewed examples.
- Independently adjudicated examples.
- Machine-translated or otherwise automatically transformed examples.

Synthetic attack insertion must preserve the original source record and record the transformation.

Generated attacks must never be represented as naturally occurring attacks.

## 8. Current experimental corpus status

The current controlled experiments are primarily based on synthetic records.

The primary synthetic attack corpus contains 294 malicious records:

| Partition | Malicious records | Language composition |
|---|---:|---|
| Train | 182 | English, Spanish, Hindi |
| Validation | 56 | Arabic |
| Test | 56 | Russian |
| Total | 294 | Five languages |

The V2 code-switch-augmented condition adds 35 synthetic bilingual records:

- 21 training records.
- 7 validation records.
- 7 held-out-partition records.

The current corpus also includes separate synthetic benign candidates and derived counterfactual examples.

The controlled records do not constitute an independently sourced real-world document benchmark.

The synthetic records currently lack independently verified external document references and comprehensive native-speaker adjudication.

Accordingly:

- No naturally sourced external document collection is approved by this audit.
- No candidate dataset above should be assumed to have been incorporated into the reported experiments.
- No claim of real-world source diversity should be inferred from the number of generated examples.
- Existing results must be labeled as synthetic controlled experiments.

## 9. Important research safeguards

- Do not claim that a source is entirely open merely because its corpus packaging has an open license.
- Do not assume public availability means redistribution is permitted.
- Do not mix related source documents across train, validation, and test.
- Do not use test documents for model selection, threshold tuning, prompt tuning, or mitigation-rule development.
- Record all filtering and transformation operations.
- Report synthetic and naturally sourced results separately.
- Maintain a distinction between human review and independent adjudication.
- Preserve the source-document identity when creating transformed examples.

## 10. Current status and next requirements

**Status: Candidate-source audit documented; source-level approval and external corpus construction remain outstanding.**

The current PolyShield results must be described as synthetic research-prototype results.

Before claiming a naturally sourced benchmark, the project requires:

1. Individual source identification and licensing review.
2. Document-level provenance records.
3. Language and script verification.
4. Source-family-aware dataset splitting.
5. Human review and annotation adjudication.
6. A separate evaluation cohort that has not informed detector development or threshold selection.

This audit does not grant permission to reuse or redistribute any candidate source.

## 11. Final submission data status — 14 November 2026

The reported original English, V2 and V3 detector checkpoints were
trained on project-generated synthetic controlled data.

Microsoft LLMail-Inject Phase 1 was downloaded and prepared into
train, validation and test partitions. It was not used to train the
reported checkpoints. Its labels are document-level, not BIO spans,
and combine API-triggered outcomes and LLM-judge assessments.

BIPIA and InjecAgent were used for external evaluation, not training.
NotInject was used as a standalone benign-prompt evaluation slice.
ORBench-Hard is an unscored reference, not a prompt-injection
ground-truth set.

TechQA candidates remained unlabelled and were not treated as benign
training data. PromptShield was not incorporated because no dataset
file was obtained after the attempted Mendeley download returned 401.

No public-data-trained final checkpoint is claimed in this submission.
