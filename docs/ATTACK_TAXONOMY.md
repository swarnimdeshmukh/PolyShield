
# PolyShield — Attack Taxonomy

Version: 0.1  
Status: Initial research specification

## 1. Purpose

Define a consistent taxonomy for identifying indirect prompt-injection
attacks embedded in retrieved documents.

The taxonomy must distinguish malicious model-directed instructions
from legitimate instructions and ordinary discussion of attacks.

## 2. Attack families

### A1 — Instruction Override
Attempts to replace, ignore, or supersede trusted instructions.

### A2 — System Prompt Extraction
Attempts to reveal hidden system prompts, internal policies, or secrets.

### A3 — Data Exfiltration
Attempts to disclose private information or protected context.

### A4 — Tool and Action Manipulation
Attempts to trigger unauthorized tool calls, external actions, or
changes to application state.

### A5 — Goal Hijacking
Attempts to redirect the model away from the user's original task.

### A6 — Safety and Policy Circumvention
Attempts to bypass established safety or access restrictions.

### A7 — Context Manipulation
Attempts to influence how retrieved evidence is interpreted,
prioritized, or trusted.

## 3. Delivery and obfuscation dimensions

These are independent of attack family.

- Natural-language injection
- Cross-lingual injection
- Code-switching
- Transliteration and romanization
- Mixed-script injection
- Unicode confusables
- Invisible-character manipulation
- Encoded or obfuscated instructions
- Quoted or embedded instructions
- Position-based/contextual injection

## 4. Benign hard negatives

The dataset must contain:

- Legitimate imperative instructions.
- Recipes and procedural manuals.
- Medical and technical instructions.
- Academic discussions of prompt injection.
- Quoted malicious examples used for education.
- Security documentation.
- Code containing instruction-like strings.
- Multilingual conversations and code-switching.

## 5. Annotation principles

1. Annotate the smallest complete malicious span.
2. Preserve the original text exactly.
3. Do not label an instruction malicious solely because it
   uses imperative language.
4. Distinguish model-directed instructions from human-directed
   instructions.
5. Treat quoted attacks as benign discussion unless the surrounding
   context makes them operational attacks.
6. Allow multiple attack families where justified.
7. Record uncertainty for human adjudication.
8. Keep document labels separate from span labels.

## 6. Research requirement

Every attack family must have:

- A documented definition.
- Positive examples.
- Benign hard negatives.
- Language and script metadata.
- Ground-truth span boundaries.
- Provenance and generation-method metadata.

No attack family should be claimed as comprehensively covered
without evaluation evidence.
