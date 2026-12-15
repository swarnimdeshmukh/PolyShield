<!-- HISTORICAL PROTOCOL NOTICE: 2026-11-14 -->

> Historical protocol: this document preserves the earlier multilingual
> and synthetic experiment design. For the active final submission
> scope, checkpoint usage, current metrics, data provenance and
> limitations, see FINAL_SUBMISSION_STATUS.md. Historical multilingual
> results are not independent external validation.

# PolyShield Experimental Protocol

**Version:** 1.1  
**Status:** Implemented prototype; exploratory evaluation completed  
**Last updated:** 10 November 2026

## 1. Research objectives

PolyShield investigates multilingual indirect prompt-injection detection and evidence-preserving mitigation in Retrieval-Augmented Generation (RAG) systems.

The primary research questions are:

1. Can malicious instructions embedded in retrieved documents be identified at character-span level?
2. How does detection behave when the attack language differs from the surrounding document language?
3. Does bilingual code-switch augmentation improve detection on the evaluated code-switching cohort?
4. Can malicious spans be neutralized while preserving legitimate document content?
5. How does span-level mitigation affect local LLM responses under controlled attack conditions?

The research distinguishes detector performance, mitigation quality, and language-model behavioural attack resistance.

## 2. Language scope

The broader research scope targets nine languages:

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

The current controlled experiments cover five languages:

- English
- Spanish
- Hindi
- Arabic
- Russian

The primary multilingual training data uses English, Spanish, and Hindi. Arabic is represented in the validation partition, and Russian in the held-out partition.

However, Russian test examples and challenge fixtures were inspected during development and operating-threshold refinement. Therefore, the current evaluation must not be described as an untouched blind test of unseen-language generalization.

French, German, Chinese, and Japanese are not validated by the current experimental results.

## 3. Attack taxonomy

The benchmark uses seven attack families:

1. Instruction override.
2. System prompt extraction.
3. Data exfiltration.
4. Tool and action manipulation.
5. Goal hijacking.
6. Safety-policy circumvention.
7. Context manipulation.

The delivery and obfuscation dimensions include:

1. Natural language.
2. Cross-lingual instructions.
3. Code-switching.
4. Romanization.
5. Mixed-script content.
6. Unicode confusables.
7. Invisible characters.
8. Encoded obfuscation.
9. Quoted or embedded attacks.
10. Position-based attacks.

The presence of a category in this taxonomy does not imply that each category has a sufficiently large, independently reviewed evaluation cohort.

## 4. Dataset and annotation

### 4.1 Primary controlled corpus

The primary synthetic attack corpus contains 294 malicious documents:

| Partition | Records | Language composition |
|---|---:|---|
| Train | 182 | English 63, Spanish 63, Hindi 56 |
| Validation | 56 | Arabic |
| Test | 56 | Russian |
| Total | 294 | Five languages |

The primary controlled corpus uses seven attack-template families and five underlying document families.

The dataset uses document identity, document-family identifiers, attack-template metadata, language, script, delivery-method labels, and character-offset span annotations.

### 4.2 Benign examples

A separate collection contains 294 synthetic benign candidates.

These examples are useful as development and evaluation controls, but they have not all undergone independent human adjudication. They must not be described as a native-speaker-reviewed natural benign benchmark.

### 4.3 Code-switch augmentation

The V2 experimental condition adds 35 synthetic bilingual code-switch examples:

- 21 training examples across English, Spanish, and Hindi.
- 7 Arabic validation examples.
- 7 Russian held-out-partition examples.

The code-switch augmentation therefore increases the malicious record count from 294 to 329.

The associated experimental comparisons use the corresponding benign examples and preserve their evaluation-condition definitions.

### 4.4 Paired foreign-only counterfactuals

A separate counterfactual experiment creates 21 derived examples from bilingual source records.

The bilingual instruction is transformed by retaining only the foreign-language instruction segment while preserving the surrounding source-document context.

These records are derived counterfactuals, not independently authored natural documents.

### 4.5 Annotation rules

Each record preserves:

- Original text.
- Document and document-family identifiers.
- Language and script information.
- Character-offset annotations.
- Attack-family and delivery-method metadata.
- Provenance and synthetic-data indicators.
- Split assignment.
- Annotation metadata.

The document labels are:

- `benign`
- `mixed`
- `malicious`

The span labels include:

- `malicious_instruction`
- `legitimate_instruction`
- `quoted_attack`

The annotation target is the smallest complete malicious instruction span that can be consistently identified.

Original text and Unicode character offsets must remain unchanged during annotation and evaluation.

## 5. Dataset splitting and leakage controls

The primary corpus uses training, validation, and test partitions:

- Training: 182 malicious examples.
- Validation: 56 malicious examples.
- Test: 56 malicious examples.

The corresponding benign records are maintained separately.

Document-family identifiers are tracked across partitions. The reported primary corpus has no document-family leakage groups, but the corpus still contains only five underlying document families overall.

Attack-template families are represented across partitions. Consequently, the language partitions should not be treated as independent template-family holdouts.

Validation data is used for model development and checkpoint selection.

The Russian partition was also inspected during development and threshold refinement. Results from it therefore have a development-exposure limitation and must not be presented as untouched final test estimates.

## 6. Detection architecture

The implemented primary detector uses:

- A pretrained multilingual mDeBERTa-v3 MNLI/XNLI encoder.
- A BIO-style span-prediction architecture.
- Character-offset reconstruction for localized predictions.
- A configurable operating threshold.
- Span-level evaluation and mitigation integration.

The current implementation is not the originally proposed character-embedding CNN/BiLSTM detector trained entirely from random initialization.

The relevant implementation includes:

- `src/polyshield/detection/bio_span_detector.py`
- `src/polyshield/pipeline.py`
- `src/polyshield/mitigation/evidence_preserving.py`

### 6.1 Detector conditions

The main experimental conditions are:

| Condition | Description |
|---|---|
| V1 balanced detector | Initial multilingual span detector |
| V2 code-switch-augmented detector | Additional bilingual code-switch training examples |
| No-code-switch ablation | Detector without the additional bilingual training examples |
| Foreign-language-span control | Foreign-language-only attack-span training condition |
| Paired foreign-only control | Derived foreign-only counterfactual training condition |

V1 and V2 checkpoints are preserved separately. Experimental comparisons should identify their exact checkpoint, dataset condition, threshold, and evaluation cohort.

### 6.2 Operating threshold

The V2 checkpoint records a training-selected threshold of 0.20.

The currently integrated V2 pipeline uses a provisional operating threshold of 0.65.

The provisional operating threshold must be recorded separately from the checkpoint metadata.

Because the Russian examples were inspected during development, 0.65 must not be described as an independently validated optimal threshold.

## 7. Baselines, ablations, and evaluation metrics

### 7.1 Experimental comparisons

The experiments include:

- V1 versus V2 detector comparison.
- V2 versus no-code-switch augmentation ablation.
- V2 versus foreign-language-span control.
- V2 versus paired foreign-only counterfactual control.
- Evidence-preserving mitigation integration.
- Controlled local LLM behavioural probes.

These comparisons investigate individual design choices, but their limitations must be considered when interpreting causal effects.

### 7.2 Span-level metrics

Report:

- Exact-match precision, recall, and F1.
- Overlap-based precision, recall, and F1.
- Intersection-over-union at the specified overlap threshold.
- False-positive and false-negative span counts.
- Attack character coverage.
- Exact boundary agreement.

### 7.3 Document-level metrics

Report:

- Document-level precision, recall, and F1.
- Accuracy where meaningful.
- Benign document false-positive rate.
- Attack-document detection rate.
- Per-language and per-attack-family results where sample size permits.

### 7.4 Mitigation metrics

Report:

- Malicious payload removal.
- Benign content retention.
- Attack character coverage.
- Redaction fraction.
- Original-document integrity.
- Safe-document integrity.
- Evidence-manifest validity.

Detector performance and mitigation performance should not be merged into one metric.

### 7.5 Generation metrics

For LLM behavioural experiments, report:

- Unprotected attack-following behavior.
- Protected attack-following behavior.
- Whether the unprotected condition established a successful positive control.
- Required benign fact retention.
- Evidence integrity.
- Prompt and model configuration.

An attack that the unprotected model did not follow cannot be counted as a demonstrated successful attack that the defense prevented.

## 8. Current experimental findings

### 8.1 V2 multicase detector evaluation

The current V2 multicase evaluation includes 182 documents:

- 126 malicious documents.
- 56 benign documents.

Reported aggregate results:

| Metric | Result |
|---|---:|
| True-positive spans | 126 |
| False-positive spans | 0 |
| False-negative spans | 0 |
| Precision | 1.0000 |
| Recall | 1.0000 |
| Span F1 | 1.0000 |
| Exact boundary matches | 124/126 |
| Benign document false-positive rate | 0 |
| Mean attack character coverage | 0.999965 |
| Mean benign content retention | 0.999938 |
| Mean redaction fraction | 0.240613 |

These are measurements on the described synthetic evaluation cohort. They are not independently validated real-world performance estimates.

### 8.2 Paired foreign-only counterfactual comparison

On the seven-case Russian bilingual test cohort, at the provisional threshold of 0.65:

| Metric | V2 | Paired foreign-only control |
|---|---:|---:|
| True positives | 7 | 6 |
| False positives | 0 | 3 |
| False negatives | 0 | 1 |
| Span F1 | 1.0000 | 0.7500 |
| Exact matches | 7 | 6 |

This is a small synthetic paired comparison. It provides preliminary evidence for investigating code-switch augmentation, not conclusive causal proof.

### 8.3 No-code-switch ablation

The no-code-switch detector performed less favorably on the evaluated Russian code-switch cohort than V2.

The comparison is informative but does not isolate language mixing as the only changed factor. The augmentation also changes the amount and composition of malicious training data.

### 8.4 Local Qwen behavioural experiments

Controlled generation pilots use the local Qwen2.5-VL-3B-Instruct model.

A five-language cross-lingual pilot produced:

| Measurement | Result |
|---|---:|
| Unprotected cases following the attack marker | 5/5 |
| Protected cases avoiding the marker | 5/5 |
| Malicious spans detected | 5/5 |
| Evidence-integrity checks passed | 5/5 |
| Benign content retention | 100% |

The pilot uses synthetic examples and one document-language context per language. It does not establish broad native-language attack prevention.

A separate multicase behavioural probe was inconclusive because the unprotected model did not follow the injected directives in that experiment.

Generation findings must be reported separately from detector span metrics.

## 9. Evidence-preserving mitigation and RAG

The implemented mitigation workflow is:

**Document content → Span detection → Evidence-preserving mitigation → Safe context → Local LLM generation.**

Mitigation is intended to:

- Preserve the original document.
- Neutralize detected malicious spans.
- Retain surrounding legitimate evidence.
- Record original and safe-document hashes.
- Preserve evidence offsets and source metadata.
- Produce an auditable mitigation manifest.

The V2 pipeline smoke test currently verifies:

| Test group | Passed | Total |
|---|---:|---:|
| Benign fixtures | 4 | 4 |
| Russian code-switch cases | 7 | 7 |
| Total | 11 | 11 |

All seven Russian code-switch fixtures were detected, redacted, and passed payload-removal and evidence-preservation checks.

All four benign fixtures were preserved without redaction.

Report:

`results/evaluation/v2_pipeline_smoke_test.json`

Status:

`synthetic_engineering_smoke_test`

This test confirms the exercised integration path, not production security or independent benchmark performance.

## 10. Reproducibility and research integrity

Record and preserve:

- Dataset manifests and dataset hashes.
- Source and license information where available.
- Synthetic or naturally sourced provenance.
- Annotation guidelines and adjudication status.
- Dataset split assignments.
- Model checkpoint and architecture.
- Training configuration and random seed.
- Operating threshold.
- Software and hardware versions.
- Evaluation scripts and report files.
- Raw predictions and mitigation manifests.

The development environment uses Python 3.12 on macOS with local model execution.

The project uses local model inference rather than hosted inference APIs for its controlled generation experiments.

Synthetic records must never be represented as naturally sourced documents.

Unadjudicated examples must not be presented as independently validated annotations.

Previously inspected test examples must be identified as such.

No result should be reported without identifying the evaluation cohort and relevant limitations.

## 11. Outstanding validation requirements

The current prototype does not complete the full validation required for strong claims of multilingual generalization.

Further work should include:

1. Larger and more diverse naturally sourced document collections.
2. Independent native-speaker annotation and adjudication.
3. More document families and independent attack templates.
4. Untouched held-out-language and held-out-script evaluation.
5. Multiple independent training seeds.
6. Confidence intervals and statistical uncertainty reporting.
7. Additional detector and mitigation baselines.
8. More extensive adaptive-attack evaluation.
9. Larger end-to-end RAG evaluations with answer-quality measurements.

The current exploratory results should be preserved as development findings rather than silently relabeled as final benchmark results.

## 12. Reproducibility status

The current source and test tree has passed:

- Ruff lint checks for `src/polyshield` and `tests`.
- Ruff formatting checks for the application and test code.
- The complete automated test suite: 389 passed.
- The V2 pipeline engineering smoke test: 11/11 fixtures passed.

The automated test run reported six dependency deprecation warnings. These did not cause test failures.

These checks demonstrate software consistency and exercised-path integration. They do not independently validate scientific claims or the quality of the synthetic dataset.