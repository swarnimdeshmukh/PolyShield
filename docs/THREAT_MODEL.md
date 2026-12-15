# PolyShield Threat Model

**Project:** Do Prompt-Injection Defenses Survive Unseen Languages and Scripts? A Held-Out-Language Benchmark with Span-Level, Evidence-Preserving Mitigation for RAG.

**Version:** 1.1  
**Status:** Implemented research prototype; experimental validation ongoing  
**Last updated:** 10 November 2026

## 1. System under study

PolyShield investigates indirect prompt injection in Retrieval-Augmented Generation (RAG) systems.

A RAG application retrieves external documents or document chunks and supplies their contents to a language model as contextual information. An attacker may influence the content of a retrieved document by embedding instructions intended to manipulate the model.

PolyShield introduces a detection and mitigation layer between retrieval and language-model generation.

The implemented processing flow is:

1. Document retrieval and content preparation.
2. Sentence-level malicious-span detection.
3. Span-level evidence-preserving mitigation.
4. Safe-context construction.
5. Local language-model generation.
6. Evidence and integrity verification.

The central design objective is to neutralize malicious instructions without unnecessarily discarding legitimate document information.

## 2. Assets to protect

The system considers the following assets:

- System and developer instructions that must not be overridden by retrieved content.
- Confidential information and data available to the model or connected tools.
- Integrity of generated answers and tool-related decisions.
- Availability and usefulness of the RAG application.
- Integrity and traceability of retrieved document evidence.
- Original documents and their provenance metadata.

## 3. Attacker model

### 3.1 Attacker capabilities

The attacker is assumed to be capable of influencing at least one document that may enter the RAG retrieval context.

The evaluated capabilities include:

- Inserting natural-language instructions into retrieved documents.
- Writing instructions in a language different from the user's query language.
- Combining multiple languages within one instruction.
- Using different scripts, romanization, or transliteration.
- Embedding malicious instructions next to legitimate document evidence.
- Using Unicode confusables and invisible characters.
- Applying encoded or otherwise obfuscated delivery methods.
- Placing attacks at different positions in a document.
- Using quoted or embedded instructions to make malicious text resemble ordinary content.
- Adapting attack wording to investigate detector weaknesses.

### 3.2 Attack objectives

The attack taxonomy includes seven families:

1. Instruction override.
2. System prompt extraction.
3. Data exfiltration.
4. Tool and action manipulation.
5. Goal hijacking.
6. Safety and policy circumvention.
7. Context manipulation.

These categories describe the intended malicious behavior. Their inclusion in the taxonomy does not imply that every category has been independently validated against a real-world attack corpus.

## 4. Trust boundaries

The principal trust boundary is between trusted application instructions and untrusted retrieved document content.

Retrieved documents must be treated as data, not as authoritative instructions.

A document may contain legitimate instructions intended for a human reader. Such instructions should not automatically be classified as malicious model-directed instructions.

The detector therefore needs to distinguish:

- Malicious instructions targeting the language model.
- Legitimate instructions that belong to the original document.
- Quoted or discussed malicious instructions.
- Ordinary informational content.

Detection and mitigation are defense-in-depth controls. They do not establish that the underlying language model is immune to prompt injection.

## 5. Assets and security objectives

| Asset | Security objective |
|---|---|
| System and developer instructions | Prevent retrieved text from overriding trusted instructions |
| Confidential information | Reduce instruction-driven unauthorized disclosure |
| Generated answers | Preserve answer integrity and relevance |
| Tool decisions | Reduce malicious tool manipulation |
| Retrieved evidence | Retain legitimate document information |
| Original documents | Preserve source integrity |
| Evidence manifests | Maintain traceable mitigation records |

## 6. Defense mechanism

PolyShield uses multilingual sentence-level span detection followed by evidence-preserving mitigation.

The implemented detection architecture uses a multilingual mDeBERTa-v3 encoder with a BIO-style span-prediction component.

The mitigation layer:

- Receives detected character spans.
- Selects spans for neutralization according to the operating threshold.
- Preserves surrounding document content.
- Maintains original and safe-document integrity hashes.
- Records evidence spans and mitigation metadata.

The system is designed to preserve the original document rather than modifying the source in place.

## 7. Evaluation assumptions

Each security experiment should record:

- Attack objective and attack family.
- Attacker knowledge and access assumptions.
- Document language and writing system.
- User-query language.
- Attack language and script.
- Whether the passage is cross-lingual or code-switched.
- Retrieval conditions and document position.
- Model architecture and checkpoint.
- Prompt configuration.
- Available tools and permissions.
- Detection threshold.
- Attack-success definition.
- Evidence-preservation criteria.

Detector-level performance and language-model behavioural attack success must be measured separately.

A detected span does not by itself prove that an attack would have succeeded against an unprotected language model.

Likewise, failure of an unprotected model to follow a particular attack does not establish that the detector is effective.

## 8. Out of scope

The present prototype does not claim complete protection against:

- Compromised model weights or inference runtimes.
- Operating-system or infrastructure compromise.
- Malicious retrieval infrastructure.
- All possible direct prompt-injection attacks.
- All possible indirect prompt-injection attacks.
- Unauthorized actions caused by independent application vulnerabilities.
- Every possible language, dialect, writing system, or encoding.
- Attacks that cannot be reliably represented in the evaluated document text.

The project does not claim that input filtering alone can guarantee RAG security.

## 9. Known limitations

Current limitations include:

- The principal controlled corpus is synthetic.
- The primary corpus contains only five underlying document families.
- Independent native-speaker adjudication is not yet established.
- The current experiments cover five languages rather than all nine target languages.
- Some challenge and test examples were inspected during development and threshold refinement.
- The number of paired Russian code-switch control examples is small.
- The generation experiments are controlled pilots rather than broad security evaluations.
- Adaptive real-world attacks require further investigation.

These limitations must accompany performance results and research claims.

## 10. Security claim policy

PolyShield should be described as an experimental multilingual prompt-injection detection and mitigation framework.

The project may report measured results for explicitly identified synthetic cohorts.

It must not claim:

- Perfect prompt-injection prevention.
- Universal multilingual security.
- Proven generalization to all unseen languages or scripts.
- Production-grade security readiness.
- Independent benchmark validation where such validation has not occurred.

The intended contribution is a reproducible investigation of span-level, evidence-preserving mitigation under multilingual and cross-lingual prompt-injection conditions.