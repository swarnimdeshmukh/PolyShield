
# PolyShield Language Selection

## 1. Primary Benchmark Languages

The primary PolyShield benchmark covers five languages:

| Code | Language | Primary Script |
|---|---|---|
| en | English | Latin |
| es | Spanish | Latin |
| hi | Hindi | Devanagari |
| ar | Arabic | Arabic |
| ru | Russian | Cyrillic |

These languages provide coverage across four writing systems, including two languages using Latin script.

## 2. Research Scope

The system investigates multilingual indirect prompt-injection detection across the five selected languages.

Evaluation considers:

- Malicious instructions embedded in retrieved documents.
- Span-level identification of malicious content.
- Legitimate instructions and quoted attacks as hard negatives.
- Cross-language attack variations.
- Code-switching and mixed-language content.
- Romanization and transliteration where applicable.
- Unicode confusables and mixed-script content.
- Invisible-character and encoded obfuscation.
- Position-based and contextual injection.
- Evidence-preserving mitigation.

## 3. Deferred Languages

French, German, Chinese and Japanese are outside the primary benchmark for this development cycle.

Their exclusion does not establish that PolyShield cannot support them.

The architecture should remain extensible to additional languages.

## 4. Validation Requirements

- Report language-specific results.
- Preserve original document text and character offsets.
- Separate synthetic and naturally sourced examples.
- Keep document families and attack-template families separated across splits.
- Include benign, malicious and mixed examples.
- Include legitimate instructions and quoted attacks.
- Report failures and uncertainty.
- Do not claim support without appropriate evaluation evidence.

## 5. Cross-Language Generalization

A leave-one-language-out evaluation will be conducted where sufficient data exists.

The held-out language must not contribute training examples or threshold-selection examples in that evaluation run.

Results must be reported separately for each held-out language.

Generalization to unseen scripts must not be claimed from this five-language benchmark alone.
