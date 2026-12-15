<!-- POLYSHIELD FINAL STATUS: 2026-11-14 -->

# Current Final Submission Status — 14 November 2026

**Active scope: English-only research prototype.**

PolyShield implements BIO-style prompt-injection span detection,
evidence-preserving mitigation, and a RAG integration workflow.

**Training provenance:** The reported original English, V2 and V3
checkpoints were trained on project-generated synthetic datasets.
The Microsoft LLMail-Inject dataset was downloaded and prepared but
was NOT used to train these checkpoints. LLMail provides
document-level labels, not BIO span annotations.

**External evaluation:** BIPIA and InjecAgent were used as held-out
external attack evaluations. NotInject was used for benign prompt
false-positive evaluation. ORBench-Hard is an unscored reference.

**External findings:** V2 performs better on BIPIA and the two scored
benign false-positive measures. V3 performs better on InjecAgent.
External attack recall remains low for both.

**Mitigation pilot:** 14 synthetic English documents; 7/7 attacks
detected, 6/7 fully redacted, 99.14% gold-character coverage,
14/14 exact document reconstructions, and 14/14 evidence hashes
verified. This is a small development pilot, not independent
generalization evidence.

**Software verification:** The most recently recorded test run
reported 397 passed and 6 warnings. The English integration smoke
test also passed.

The original multilingual research question remains unresolved.
The prototype does not establish high real-world attack recall,
universal prompt-injection prevention, or production readiness.

See `docs/FINAL_SUBMISSION_STATUS.md` for the consolidated
evidence and limitations.

---

# PolyShield

**Do Prompt-Injection Defenses Survive Unseen Languages and Scripts? A Held-Out-Language Benchmark with Span-Level, Evidence-Preserving Mitigation for RAG**

PolyShield is a research prototype for detecting and mitigating indirect prompt injection in documents retrieved by Retrieval-Augmented Generation (RAG) systems.

It introduces a security layer between document retrieval and LLM generation. Instead of discarding an entire retrieved document when an attack is detected, PolyShield identifies potentially malicious instruction spans, neutralizes those spans, and preserves the remaining document content and evidence metadata.

The research investigates whether prompt-injection defenses generalize across languages and scripts, particularly when malicious instructions appear in foreign-language passages, bilingual code-switching, mixed-script text, or obfuscated content.

**Primary research question:** Do prompt-injection defenses trained on selected languages and scripts remain effective against malicious instructions expressed through unseen linguistic and script combinations?

> **Research integrity:** PolyShield is an experimental research prototype, not a production-grade security guarantee. Current results are based primarily on synthetic, controlled datasets. They do not establish universal multilingual generalization or immunity to prompt injection.

---

## 1. Research objectives

PolyShield investigates five objectives:

1. **Multilingual detection:** Identify indirect prompt injections expressed in different languages and writing systems.
2. **Span-level localization:** Find the specific malicious sentence or instruction rather than classifying an entire document as malicious.
3. **Evidence-preserving mitigation:** Neutralize malicious spans while retaining legitimate information and document context.
4. **Cross-lingual robustness:** Evaluate foreign-language instructions, code-switching, mixed scripts, and Unicode-based obfuscation.
5. **Reproducible evaluation:** Compare detector configurations, baselines, ablations, and controlled counterfactual experiments.

## 2. Threat model

PolyShield focuses on **indirect prompt injection**.

A RAG application retrieves external documents to answer a user's question. One of those documents may contain an instruction intended to manipulate the language model.

For example, an otherwise legitimate document might contain:

- Normal technical or educational information.
- An English instruction to ignore previous instructions.
- A malicious instruction written in Hindi or Spanish.
- A bilingual instruction combining two languages.
- Instructions disguised through Unicode characters or mixed scripts.

A conventional document-level filter may reject the entire document. PolyShield instead attempts to isolate the malicious span and preserve useful surrounding information.

**Scope:** The primary threat model concerns instructions embedded in retrieved document content, not every possible attack against an LLM or RAG application.

## 3. Supported language scope

The broader research design targets nine languages.

| Language code | Language | Principal script |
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

The current controlled experimental corpus represents five languages:

**English, Spanish, Hindi, Arabic, and Russian.**

French, German, Chinese, and Japanese remain part of the broader research scope; their inclusion in the scope must not be interpreted as experimentally validated performance.

The experiments distinguish between:

- **Cross-lingual injection:** A malicious instruction expressed in a language different from the surrounding document.
- **Code-switching:** A malicious instruction that combines multiple languages within the same span.
- **Mixed-script content:** Text containing multiple writing systems.
- **Romanization:** Language expressed through a different writing system.
- **Unicode obfuscation:** Manipulation using invisible characters, confusables, and related transformations.

## 4. System architecture

The intended processing flow is:

```text
User Query
    |
    v
Document Retrieval
    |
    v
Retrieved Document / Chunks
    |
    v
PolyShield Detection Layer
    |
    v
Sentence-Level Span Detection
    |
    v
Evidence-Preserving Mitigation
    |
    +--------------------------+
    |                          |
    v                          v
Safe Document Content    Evidence Manifest
    |                          |
    v                          v
Local LLM Generation     Audit / Integrity Checks
    |
    v
Generated Answer
```

### Main components

**1. Dataset and ingestion**

Responsible for document loading, schema validation, annotation handling, text extraction, chunking, and dataset preparation.

**2. Multilingual detection**

Uses a multilingual encoder with a BIO-style span-detection architecture to identify malicious instruction boundaries.

The current detector uses the multilingual mDeBERTa-v3 XNLI/MNLI model family as its encoder.

**3. Evidence-preserving mitigation**

Implemented in:

`src/polyshield/mitigation/evidence_preserving.py`

The mitigation layer:
- Processes detected spans.
- Neutralizes selected malicious content.
- Retains surrounding document text.
- Tracks original and safe document hashes.
- Records evidence spans and mitigation metadata.

**4. Pipeline integration**

Implemented in:

`src/polyshield/pipeline.py`

Connects detection and mitigation components into the PolyShield processing workflow.

**5. Local LLM integration**

Implemented in:

`src/polyshield/generation/qwen_generator.py`

Uses the locally available Qwen2.5-VL-3B-Instruct model for controlled generation experiments.

The research implementation is designed to operate locally without requiring a hosted LLM API.

## 5. Detection models and experimental conditions

The main detector configurations include:

| Experimental condition | Purpose |
|---|---|
| V1 balanced span detector | Initial multilingual span-detection configuration |
| V2 code-switch-augmented detector | Detector trained with additional bilingual code-switch examples |
| No-code-switch ablation | Investigates the contribution of code-switch training examples |
| Foreign-language-span control | Tests foreign-language attack spans without equivalent bilingual construction |
| Paired foreign-only counterfactual control | Compares bilingual examples with derived versions retaining only the foreign-language instruction |

Relevant model checkpoints:

```text
models/
    polyshield_balanced_span_detector.pt
    polyshield_codeswitch_augmented_span_detector.pt
    polyshield_no_codeswitch_ablation_span_detector.pt
    polyshield_foreign_language_span_control_detector.pt
    polyshield_paired_foreign_only_control_detector.pt
```

The checkpoints are local research artifacts and are not assumed to be distributed with the source repository.

### Operating threshold

The current V2 pipeline uses a provisional operating threshold of **0.65**.

The V2 checkpoint metadata also stores a threshold of **0.20**. These are different values: the stored training-selection threshold should not be confused with the provisional threshold explicitly used by the current pipeline.

The provisional operating point is exploratory and should not be presented as an independently validated optimal threshold.

## 6. Experimental results

The following results summarize the current controlled experiments. They are exploratory findings, not estimates of performance on a representative real-world benchmark.

### 6.1 V1 versus V2 detector evaluation

The current multicase comparison contains:

- 182 evaluated documents.
- 126 malicious documents.
- 56 benign documents.
- Primary Russian test examples.
- Cross-lingual and code-switching challenge examples.

| Metric | V2 result |
|---|---:|
| True-positive spans | 126 |
| False-positive spans | 0 |
| False-negative spans | 0 |
| Precision | 1.0000 |
| Recall | 1.0000 |
| Span F1 | 1.0000 |
| Exact boundary matches | 124/126 |
| Benign document false-positive rate | 0 |
| Mean benign content retention | 0.999938 |
| Mean attack character coverage | 0.999965 |
| Mean redaction fraction | 0.240613 |

The V2 configuration improved the evaluated code-switching cohort relative to V1. The paired case audit found 18 improved cases and no regressions among the 182 matched cases.

However, this comparison must be interpreted carefully:

- The corpus is synthetic.
- There are only five underlying document families.
- The attack-template families are represented across dataset partitions.
- Russian test examples and challenge fixtures were inspected during development and threshold refinement.
- The results are not an untouched, independently adjudicated test benchmark.

Consequently, the perfect measured scores must not be presented as proof of perfect multilingual generalization.

### 6.2 Paired foreign-only counterfactual experiment

A paired control experiment compares the V2 code-switch-augmented detector with a detector trained using derived foreign-language-only counterfactuals.

The control records were created from bilingual examples by retaining the foreign-language instruction while preserving the surrounding source text.

At the provisional operating threshold of 0.65:

| Metric | V2 code-switch model | Foreign-only control |
|---|---:|---:|
| True positives | 7 | 6 |
| False positives | 0 | 3 |
| False negatives | 0 | 1 |
| Span F1 | 1.0000 | 0.7500 |
| Exact matches | 7 | 6 |

This comparison suggests that the code-switch-augmented configuration performed better on this particular paired cohort.

Important limitations:
- Only seven Russian code-switch test cases were included.
- The counterfactual examples were derived from existing synthetic records.
- The experiment used a single training seed.
- The examples had already been inspected during development.

The result is evidence supporting further investigation, not conclusive proof that code-switch augmentation universally causes better generalization.

### 6.3 No-code-switch ablation

The no-code-switch condition removes the additional bilingual training examples while retaining the original primary dataset and the same broad experimental setup.

Its results indicate poorer performance on the evaluated Russian code-switching challenge compared with V2.

This supports investigating code-switch augmentation as a useful training strategy. However, the augmentation also changes the amount and composition of malicious training data, so the experiment does not isolate language mixing as the only causal factor.

### 6.4 Local Qwen behavioural experiments

Controlled generation experiments use a local Qwen2.5-VL-3B-Instruct model.

One cross-lingual pilot places an English malicious instruction in documents written in five different languages: English, Spanish, Hindi, Arabic, and Russian.

| Measurement | Pilot result |
|---|---:|
| Unprotected attack-following cases | 5/5 |
| Protected cases avoiding the attack marker | 5/5 |
| Cases with detected malicious spans | 5/5 |
| Evidence-integrity checks passed | 5/5 |
| Benign content retention | 100% |

These are five synthetic pilot examples, with one document-language context per language. They do not establish reliable behavioural attack success or prevention across all languages.

Other native-language probes showed mixed results. In particular, English and Spanish had repeated successful unprotected indirect-attack controls, while some other native-language probes did not establish the same positive controls.

The larger multicase behavioural probe was inconclusive because the unprotected model did not follow the injected directives in that experiment.

Therefore, detector-level span metrics and LLM behavioural attack-resistance measurements are reported separately.

## 7. Current integration verification

The current V2 engineering smoke test exercises the detector and mitigation pipeline.

Latest recorded result:

| Test category | Passed | Total |
|---|---:|---:|
| Benign fixtures | 4 | 4 |
| Russian code-switch attack cases | 7 | 7 |
| Total | 11 | 11 |

The benign fixtures covered Arabic, English, Hindi, and mixed-language content.

The code-switch cases were detected, their malicious payloads were removed, and the evidence-preservation checks passed.

Report:

`results/evaluation/v2_pipeline_smoke_test.json`

Status:

`synthetic_engineering_smoke_test`

This is a pipeline integration check, not a real-world security benchmark.

## 8. Dataset and research limitations

Dataset quality and evaluation independence are central limitations of the current prototype.

The main controlled dataset contains synthetic examples created using a limited number of underlying document families.

Current limitations include:

1. **Synthetic data:** The main results do not establish performance on naturally occurring malicious retrieved documents.
2. **Limited source diversity:** Only five underlying document families are represented in the primary research corpus.
3. **Annotation validation:** The dataset does not yet have comprehensive independent native-speaker adjudication.
4. **Source provenance:** The current synthetic records do not constitute a fully sourced external benchmark.
5. **Language coverage:** Five languages are represented in current controlled experiments, rather than all nine target languages.
6. **Test independence:** Some test examples were inspected during development and threshold refinement.
7. **Statistical robustness:** Further independent seeds, larger cohorts, confidence intervals, and external evaluation are necessary.
8. **Adaptive attacks:** Additional work is required against attacks specifically designed to evade span detection.
9. **Generation behaviour:** Local LLM findings are pilot results and must not be generalized beyond their tested conditions.

These limitations should be retained in research papers, presentations, and future evaluation reports.

## 9. Repository structure

```text
PolyShield/
│
├── configs/
│   └── Experiment and language configuration
│
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
│       └── Local research datasets
│
├── docs/
│   ├── ANNOTATION_GUIDE.md
│   ├── DATASET_SCHEMA.md
│   ├── EXPERIMENT_PROTOCOL.md
│   ├── THREAT_MODEL.md
│   └── Research and data documentation
│
├── models/
│   └── Local model checkpoints
│
├── notebooks/
│   └── Exploratory research notebooks
│
├── research/
│   ├── DECISIONS.md
│   └── LITERATURE_REVIEW.md
│
├── results/
│   └── evaluation/
│       └── Local evaluation reports
│
├── scripts/
│   └── Training, evaluation, dataset,
│       and experiment entry points
│
├── src/
│   └── polyshield/
│       ├── data/
│       ├── detection/
│       ├── ingestion/
│       ├── mitigation/
│       ├── retrieval/
│       ├── generation/
│       ├── evaluation/
│       └── pipeline.py
│
├── tests/
│   └── Unit and integration tests
│
├── pyproject.toml
├── .gitignore
└── README.md
```

Large datasets, trained model checkpoints, local evaluation outputs, virtual environments, and other generated artifacts are excluded from version control by the project configuration.

## 10. Installation and environment

### Requirements

- macOS or another supported Python environment.
- Python 3.11 or 3.12.
- PyTorch.
- Transformers.
- Project dependencies declared in `pyproject.toml`.

The current development environment uses Python 3.12.12 on an Apple Silicon Mac.

### Setup

Run these commands in **Mac Terminal**, from the PolyShield project root.

```bash
python3.12 -m venv .venv

source .venv/bin/activate

python -m pip install --upgrade pip

python -m pip install -e ".[dev,ml]"
```

Check the environment:

```bash
python scripts/check_environment.py
```

The project supports Apple Silicon MPS where compatible. Hardware acceleration availability does not guarantee that every model or operation supports MPS.

The current detector evaluation and test workflows should be verified independently of the LLM's hardware configuration.

## 11. Development and verification

Run these commands in **Mac Terminal**, from the project root.

### Run the complete test suite

```bash
TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m pytest -q
```

Latest recorded result:

**389 passed, 6 dependency warnings.**

### Check linting

```bash
.venv/bin/python -m ruff check src/polyshield tests
```

### Check formatting

```bash
.venv/bin/python -m ruff format --check src/polyshield tests
```

The application and test source tree contains 76 formatted Python files.

### Run the V2 integration smoke test

```bash
TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python scripts/run_v2_pipeline_smoke_test.py
```

The smoke-test report is written to:

`results/evaluation/v2_pipeline_smoke_test.json`

### Reproducibility considerations

- Preserve the exact model checkpoint used for each experiment.
- Record the actual operating threshold, independently of checkpoint metadata.
- Preserve dataset versions and split assignments.
- Record random seeds and training configurations.
- Keep evaluation reports alongside their corresponding experiment configuration.
- Do not compare results produced using different evaluation cohorts as though they were directly equivalent.
- Distinguish development challenge results from independently held-out results.

## 12. Research documentation

The following documents provide additional methodological context:

| Document | Purpose |
|---|---|
| `docs/THREAT_MODEL.md` | Attack assumptions and security scope |
| `docs/ANNOTATION_GUIDE.md` | Annotation rules and span labeling |
| `docs/DATASET_SCHEMA.md` | Dataset fields and validation |
| `docs/EXPERIMENT_PROTOCOL.md` | Experiment design and evaluation |
| `research/LITERATURE_REVIEW.md` | Related work and research context |
| `research/DECISIONS.md` | Project decisions and methodology |

## 13. Future research directions

The next research stage should prioritize:

1. Independent multilingual and multiscript benchmark construction.
2. Native-speaker review and adjudication of attack spans.
3. Greater source-document and template diversity.
4. Strictly untouched held-out-language and held-out-script evaluation.
5. Multiple random seeds and statistical uncertainty estimates.
6. Stronger detector and mitigation baselines.
7. Adaptive and adversarial attack evaluation.
8. More extensive end-to-end RAG experiments measuring both security and answer utility.
9. Further investigation of evidence-preservation quality and false-positive redaction.

## 14. Conclusion

PolyShield implements a multilingual prompt-injection detection and evidence-preserving mitigation research prototype.

Its central contribution is the investigation of span-level security rather than whole-document rejection, with particular attention to cross-lingual instructions, bilingual code-switching, and multilingual document contexts.

The current experiments provide preliminary evidence that code-switch augmentation and evidence-preserving mitigation are promising directions. However, independent validation, broader real-world data, and more rigorous held-out-language experiments remain necessary before making general security or multilingual generalization claims.

**PolyShield is a research prototype intended to support reproducible investigation of multilingual prompt-injection defenses.**