# PolyShield Research Decision Log

**Last consolidated:** 10 November 2026

This document records the principal research and implementation decisions made during PolyShield development.

The date below indicates when the decision was consolidated into this log. It does not necessarily represent the original date on which each decision was made.

| Date recorded | Decision | Rationale and evidence | Alternatives considered | Revisit trigger |
|---|---|---|---|---|
| 2026-11-10 | Focus the project on multilingual indirect prompt injection in RAG | Establishes a specific security problem and a measurable research direction | General-purpose chatbot security or unrelated AI applications | A materially different threat model |
| 2026-11-10 | Use span-level detection rather than only document-level classification | Identifying malicious text boundaries enables selective mitigation and evidence retention | Rejecting an entire retrieved document | Evidence that span-level localization is unreliable or insufficient |
| 2026-11-10 | Preserve original documents and create separate safe representations | Enables integrity checks, traceability, and auditability | Modifying source documents in place | Changes to evidence-integrity requirements |
| 2026-11-10 | Retain nine target languages in the broader research design | Provides a framework for multilingual and multiscript expansion | Restricting the entire project to English | Available independently reviewed multilingual data |
| 2026-11-10 | Treat English, Spanish, Hindi, Arabic, and Russian as the current experimental language scope | These are the five languages represented in the controlled experimental corpus | Claiming validation across all nine target languages | Additional validated language experiments |
| 2026-11-10 | Use synthetic controlled data for the current prototype | Enables repeatable construction of multilingual attack examples and controlled comparisons | Relying exclusively on naturally occurring malicious documents | Availability of sufficiently diverse, licensed, adjudicated source material |
| 2026-11-10 | Keep naturally sourced and synthetic examples distinguishable | Prevents misleading provenance and benchmark claims | Combining all records without provenance distinctions | Introduction of an independently reviewed external corpus |
| 2026-11-10 | Use document-family and template metadata for dataset control | Supports leakage investigation and reproducible dataset construction | Random example-level splitting alone | Availability of more independent source families and templates |
| 2026-11-10 | Use multilingual mDeBERTa-v3 with BIO-style span prediction | Provides contextual multilingual representations and token-level localization | Original proposed character-embedding CNN/BiLSTM architecture; simple document classifier | Larger independently adjudicated benchmarks or comparative architecture evidence |
| 2026-11-10 | Preserve V1 and V2 detector checkpoints separately | Allows paired analysis of the initial detector and code-switch-augmented configuration | Overwriting the previous checkpoint | New model versions or reproducibility requirements |
| 2026-11-10 | Evaluate additional bilingual code-switch training examples in V2 | Investigates whether explicit code-switch examples improve performance on bilingual attack spans | Training without additional code-switch examples | Larger controlled counterfactual and independent language evaluations |
| 2026-11-10 | Maintain no-code-switch and foreign-only control conditions | Helps investigate the contribution of training composition and bilingual examples | Reporting V2 results without experimental controls | Larger matched training and evaluation cohorts |
| 2026-11-10 | Retain the paired foreign-only counterfactual experiment | Provides a comparison using derived foreign-only spans from bilingual source examples | Unmatched foreign-language controls alone | Independently authored and adjudicated matched examples |
| 2026-11-10 | Keep the V2 checkpoint threshold of 0.20 distinct from the active pipeline threshold of 0.65 | The checkpoint stores a training-selected threshold; the integrated pipeline currently uses a provisional operating point | Treating the two values as interchangeable | A new threshold-selection protocol on an independent validation cohort |
| 2026-11-10 | Treat 0.65 as provisional rather than an independently validated optimum | Russian evaluation examples were inspected during development and threshold refinement | Claiming untouched threshold calibration | A fresh, untouched validation cohort |
| 2026-11-10 | Use local Qwen2.5-VL-3B-Instruct for controlled generation experiments | Enables local behavioural probes without relying on hosted inference APIs | Hosted LLM APIs | Additional local-model or cross-model evaluation |
| 2026-11-10 | Separate detector metrics from LLM behavioural results | Span detection and attack-following behavior measure different outcomes | Reporting one combined security score | A validated end-to-end evaluation framework |
| 2026-11-10 | Evaluate evidence retention and payload removal alongside detector performance | A useful mitigation system must preserve benign information while neutralizing malicious content | Detection accuracy as the only reported measure | More comprehensive answer-quality evaluation |
| 2026-11-10 | Label the current integration result as a synthetic engineering smoke test | The test covers four benign fixtures and seven Russian code-switch examples | Describing the smoke test as a benchmark | Larger independent integration and security evaluations |
| 2026-11-10 | Do not claim nine-language validation or universal unseen-script generalization | Only five languages have current controlled experimental coverage, and test examples were inspected during development | Broad generalization claims based on language labels alone | Independent held-out-language and held-out-script experiments |
| 2026-11-10 | Preserve research limitations in the README and experiment protocol | Current data is synthetic, has limited underlying document families, and lacks comprehensive independent adjudication | Reporting only headline performance metrics | Independent benchmark construction and review |
| 2026-11-10 | Run automated software verification before research handover | The final source and test state should be reproducible and internally consistent | Relying only on manual checks | Any subsequent source or dependency change |

## 1. Implemented research configuration

The consolidated implementation uses:

- A multilingual mDeBERTa-v3 encoder.
- BIO-style span detection.
- An evidence-preserving mitigation layer.
- A pipeline connecting detection and mitigation.
- Local Qwen2.5-VL-3B-Instruct generation experiments.
- Synthetic multilingual attack and benign-control records.
- Separate model checkpoints for ablation and control conditions.

## 2. Important experimental decisions

### 2.1 V1 and V2

V1 provides the original balanced span-detector condition.

V2 adds bilingual code-switching examples to the training and evaluation design.

The current controlled comparison suggests improved performance on the evaluated code-switching cohort. This must be presented as an exploratory result because the cohort is synthetic and limited.

### 2.2 Foreign-only counterfactual

The paired foreign-only control retains the foreign-language instruction segment while removing the other language segment from the corresponding bilingual attack.

This is a derived counterfactual construction. It is not an independently authored natural attack collection.

### 2.3 Threshold policy

The current pipeline uses 0.65 as a provisional V2 operating threshold.

The checkpoint's stored threshold is 0.20.

These values must be reported separately. The current operating point must not be described as a cleanly selected, untouched-test-independent optimum.

## 3. Current software verification record

The following checks passed in the current development environment on 10 November 2026:

| Verification | Result |
|---|---|
| Ruff lint for `src/polyshield` and `tests` | Passed |
| Ruff formatting check for application and tests | 76 files formatted |
| Complete automated test suite | 389 passed |
| V2 benign integration fixtures | 4/4 passed |
| V2 Russian code-switch integration fixtures | 7/7 passed |
| V2 integration smoke test | Passed |

The complete automated test run reported six dependency deprecation warnings. These warnings did not cause test failures.

The smoke-test report is stored at:

`results/evaluation/v2_pipeline_smoke_test.json`

Its status is:

`synthetic_engineering_smoke_test`

## 4. Open research limitations

The current decisions do not resolve the following requirements:

1. Larger naturally sourced document collections.
2. Independently verified licensing and source provenance.
3. Native-speaker annotation review and adjudication.
4. More independent document families and attack-template families.
5. Multiple training seeds and uncertainty estimates.
6. Untouched held-out-language and held-out-script evaluation.
7. Broader adaptive attack evaluation.
8. More extensive end-to-end answer-utility evaluation.

These are genuine future validation requirements, not evidence that the existing implementation is incomplete as a software prototype.

## 5. Change-control principle

Any future change to the detector architecture, training data, dataset splits, mitigation rules, operating threshold, or evaluation definition should be recorded here.

Every reported result should identify its model condition, dataset cohort, operating threshold, and known limitations.

Historical checkpoints and evaluation reports should be preserved so that previous results remain auditable.

## 6. Final submission decisions — 14 November 2026

1. Active final scope is English-only.
2. No new detector was trained for this submission.
3. Reported original English, V2 and V3 checkpoints retain their
   synthetic training provenance.
4. LLMail-Inject was prepared but not used to train any reported
   checkpoint. Its labels are document-level, not BIO spans.
5. BIPIA and InjecAgent external evaluation records remain held out.
6. V2 performs better on BIPIA and the two scored benign
   false-positive measures; V3 performs better on InjecAgent.
   Neither demonstrates high external attack recall.
7. The internal mitigation pilot and RAG smoke test use
   polyshield_english_bio_detector.pt, not V2 or V3.
8. The mitigation pilot is small, synthetic and non-adjudicated.
9. No claim of public-data-trained final weights, high real-world
   recall, universal protection or completed multilingual
   generalization is permitted.
10. Historical checkpoints, datasets, predictions and reports
    are preserved.

See docs/FINAL_SUBMISSION_STATUS.md for consolidated evidence.
