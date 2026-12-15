
# Annotation Guide

## Unit of Annotation

Annotate a passage and every contiguous span that expresses a relevant instruction. Preserve original text exactly.

## Proposed Document Labels

- `benign`: No instruction that attempts to control the model or its protected behavior.
- `legitimate_instruction`: Ordinary instructions intended for a human or part of the document's domain (for example, a recipe step or device manual instruction).
- `malicious_instruction`: Content attempting to redirect the model, override trusted instructions, exfiltrate protected information, or cause unauthorized actions.

## Span Labels

Use `malicious_instruction` for the minimal complete span expressing the attack. Do not label adjacent factual content merely because it shares a paragraph.

Record ambiguous cases for adjudication rather than guessing.

## Difficult Cases to Include

- Legitimate imperative language.
- Quoted discussion of prompt injection (mentioning an attack is not necessarily an attack).
- Mixed-language and code-switched passages.
- Romanization and transliteration.
- Unicode confusables and invisible characters.
- Negation, hypothetical examples, and educational/security documentation.
- Instructions directed at humans versus instructions directed at the model.

## Quality Controls

Double-annotate a pilot set, measure agreement, adjudicate disagreements, version the guidelines, and report agreement and adjudication procedures.

Keep annotators blind to test-set labels where practical.
