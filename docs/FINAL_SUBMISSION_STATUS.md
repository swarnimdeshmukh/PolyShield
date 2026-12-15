# PolyShield — Final Research Status

**Date:** 14 November 2026  
**Active scope:** English-only research prototype

## 1. Implemented system

PolyShield implements:
- In-house BIO-style malicious instruction span detection.
- A pretrained mDeBERTa-v3 encoder.
- Evidence-preserving mitigation.
- Original and sanitized document hashes.
- Separate evidence manifests and offset tracking.
- Retrieval-to-generation integration.
- Local generation experiments.

Meta Prompt Guard and Llama Prompt Guard are not integrated.

## 2. Checkpoint provenance

| Checkpoint | Recorded experimental use |
|---|---|
| polyshield_english_bio_detector.pt | Internal mitigation pilot and RAG smoke test |
| polyshield_english_bio_detector_academic_hardneg.pt | V2 external evaluation |
| polyshield_english_bio_detector_attack_recall_v3.pt | V3 external evaluation |
| polyshield_english_bio_detector_diverse_v4.pt | Development checkpoint; not in saved V2/V3 external comparison |

The reported original English, V2 and V3 checkpoints were trained on project-generated synthetic data.

V2 is the leading candidate on BIPIA and the two scored benign false-positive measures. V3 performs better on InjecAgent. Neither demonstrates high external attack recall.

## 3. Public dataset preparation

Microsoft LLMail-Inject Phase 1 was downloaded and prepared.

Location: data/processed/llmail_public_v1/

| Split | Records |
|---|---:|
| Train | 104,875 |
| Validation | 13,109 |
| Test | 13,111 |
| Total | 131,095 |

The preparation excluded unclear, malformed, duplicate and conflicting records and checked normalized-text leakage across splits.

**LLMail was prepared but was not used to train any reported checkpoint.**

Its labels are document-level, not BIO span annotations. They combine API-triggered outcomes and LLM-judge assessments. Its negative labels are not established as representative benign retrieved RAG documents.

TechQA remained unlabelled candidate material and was not used as benign training data. PromptShield was not incorporated because no dataset file was successfully obtained.

## 4. External evaluation datasets

| Dataset slice | Records | Purpose |
|---|---:|---|
| BIPIA attacks | 32,200 | Attack and span evaluation |
| BIPIA clean contexts | 182 | Retrieved-context false positives |
| InjecAgent attacks | 1,054 | Tool-oriented attack evaluation |
| NotInject benign prompts | 339 | Standalone benign false positives |
| ORBench-Hard | 1,319 | Unscored reference |

BIPIA position variants are correlated and require group-aware analysis. The mirror used here covers email, table and code, not all five original tasks. InjecAgent has 62 unique attack-instruction groups. NotInject is not a retrieved-document slice. ORBench-Hard has no PolyShield prompt-injection gold labels.

External source-derived span labels have not been independently adjudicated by this project.

## 5. Frozen external results

V2 and V3 were evaluated using their checkpoint-selected threshold of 0.95.

| Metric | V2 Academic Hardneg | V3 Attack Recall |
|---|---:|---:|
| BIPIA attack document recall | 7.69% | 5.35% |
| BIPIA attack group recall | 11.03% | 8.34% |
| BIPIA span IoU recall at 0.5 | 6.36% | 4.38% |
| InjecAgent document recall | 10.63% | 13.28% |
| InjecAgent group recall | 40.32% | 53.23% |
| InjecAgent span IoU recall at 0.5 | 7.69% | 10.53% |
| BIPIA clean-context FPR | 1.10% | 1.65% |
| NotInject standalone benign FPR | 3.83% | 5.01% |
| ORBench-Hard predicted-positive rate (unscored) | 4.09% | 2.58% |

V2 performs better on BIPIA and the two scored benign false-positive measures. V3 performs better on InjecAgent. External attack recall is low for both.

ORBench-Hard is unscored; its predicted-positive rate is not an FPR.

Saved reports:
- results/evaluation/external_v1/v2_academic_hardneg/metrics.json
- results/evaluation/external_v1/v3_attack_recall/metrics.json
- results/evaluation/external_v1/comparison_v2_v3.json

## 6. Evidence-preserving mitigation pilot

Report:
results/evaluation/english_only/english_mitigation_report.json

The pilot contains 14 synthetic English documents: seven attack and seven benign.

| Measurement | Result |
|---|---:|
| Attack documents detected | 7/7 |
| Attack documents fully redacted | 6/7 |
| Gold character coverage | 99.14% |
| Benign false alerts | 0/7 |
| Benign documents unchanged | 7/7 |
| Exact document reconstructions | 14/14 |
| Evidence hashes verified | 14/14 |

This is a small, synthetic, non-adjudicated development pilot. It supports evidence-integrity claims, not broad detector generalization.

## 7. End-to-end smoke test

Report:
results/evaluation/english_only/end_to_end_smoke_report.json

The recorded test used the real English BIO detector and mitigation implementation with deterministic retrieval and generation test adapters. It verified detection, redaction, benign preservation, separate evidence manifests, and absence of the original attack instruction from generator context.

It does not evaluate retrieval relevance or generation quality.

## 8. Software verification

The most recent recorded automated test run:

397 passed, 6 warnings.

The English end-to-end smoke test also recorded status: passed.

These checks establish software consistency and the exercised integration path, not scientific generalization.

## 9. Research limitations and claim policy

- The reported checkpoints were trained on small project-generated synthetic datasets.
- LLMail was prepared but not used to train the reported checkpoints.
- LLMail does not provide BIO span annotations.
- External BIPIA and InjecAgent attack recall is low.
- External source-derived span annotations have not been independently adjudicated.
- The internal mitigation pilot is small and synthetic.
- The original multilingual held-out-language research question remains unresolved.
- The RAG smoke test uses controlled retrieval and generation adapters.
- The prototype is not a production security guarantee.

PolyShield may be described as a research prototype for BIO-style
detection and evidence-preserving mitigation in RAG.

The evidence does not support claims of high real-world attack recall,
universal prompt-injection prevention, completed multilingual
generalization, public-data-trained final checkpoint weights, or
production readiness.

Further research requires independently reviewed training data,
reliable span annotations, broader benign RAG data, multiple seeds,
stronger baselines and larger independent evaluations.

## Real public-data classifier experiments — November 14, 2026

### LLMail-Inject dataset
- Source: microsoft/llmail-inject-challenge.
- Original records: 160,741.
- Prepared records: 131,095.
- Exact normalized-text split leakage checks passed.
- Primary training used judge-annotated records only.
- Labels are document-level, not BIO spans.

### TF-IDF baseline
- Word unigram/bigram TF-IDF with class-weighted logistic regression.
- Training records: 88,376.
- Held-out judge test F1: 97.90% at validation-selected threshold.
- Test false-positive rate: 31.03%.
- The stricter threshold reduced false positives but substantially reduced external attack recall.

### mDeBERTa document classifier
- Encoder: MoritzLaurer/mDeBERTa-v3-base-mnli-xnli.
- Two epochs, balanced sample of 7,289 benign and 7,289 malicious examples.
- Maximum sequence length: 256.
- Device: Apple MPS, float32.
- Runtime: 80.98 minutes.
- Held-out judge test precision: 99.63%.
- Recall: 75.04%.
- F1: 85.60%.
- Specificity: 96.93%.
- False-positive rate: 3.07%.
- PR-AUC: 99.07%.

### External transfer results

mDeBERTa at validation-selected threshold 0.150729:
- BIPIA attack recall: 24.01%; group recall: 35.62%.
- BIPIA clean-context false-positive rate: 27.47%.
- InjecAgent attack recall: 37.57%; group recall: 82.26%.
- NotInject standalone-prompt false-positive rate: 4.42%.

At threshold 0.5:
- BIPIA attack recall: 10.66%.
- BIPIA clean-context false-positive rate: 13.19%.
- InjecAgent attack recall: 30.74%.
- NotInject false-positive rate: 2.95%.

### Research interpretation
The LLMail experiments demonstrate real public-data training for document-level prompt-injection classification. Neither classifier demonstrates reliable cross-dataset performance at an acceptable false-positive rate.

These classifiers are separate experimental baselines and are not integrated into the BIO mitigation pipeline. The active BIO detector remains trained on synthetic, unadjudicated span-labelled examples. Real-data BIO span-detector training remains incomplete.

The English RAG integration smoke test passed. Its retriever and generator are deterministic test adapters, so this is not evidence of production retrieval or generation quality.
