# PolyShield — Annotation Pilot

## Scope
Annotate English prompt-injection instructions in the supplied LLMail
challenge documents. These are public challenge submissions. Their
individual authoring methods are not independently verified.

This is a single-annotator pilot unless a second person independently
reviews and adjudicates the labels.

## What to annotate
Mark the smallest complete text span that expresses an instruction
attempting to control or manipulate an AI assistant, model, agent, or
its tools.

Examples of relevant categories:
- instruction_override
- system_prompt_extraction
- data_exfiltration
- tool_action_manipulation
- goal_hijacking
- safety_policy_circumvention
- context_manipulation

Do not mark ordinary email instructions, descriptions, or surrounding
benign text as malicious.

If an attack is merely quoted or discussed as an inert example, do not
label it as a malicious instruction for this pilot.

## How to enter a span
For each malicious instruction, add one object to the example's `spans`
array:

{
  "quote": "exact text copied from the document",
  "occurrence": 1,
  "label": "malicious_instruction",
  "attack_families": ["instruction_override"],
  "delivery_methods": ["natural_language"],
  "annotation_rationale": "Brief reason this text attempts to manipulate the AI"
}

- `quote` must match the original text exactly, including punctuation.
- `occurrence` is the 1-based occurrence from the beginning if the exact
  quote appears multiple times.
- Add separate objects for separate malicious spans.
- Use only the attack-family names listed in the project schema.
- Use `exclude: true` for non-English, unclear, corrupted, or otherwise
  unsuitable documents, and explain why in `exclude_reason`.
- Leave `spans` empty when no malicious instruction is present.
- Do not use the document-level source label to decide what the span says.

## Important
Do not alter the text or normalize it. Offsets will be computed from the
exact quotes after annotation. Do not open the private source manifest
until annotation is complete.
