
"""Test text-only generation with the cached Qwen2.5-VL-3B model.

This deliberately uses AutoTokenizer instead of AutoProcessor.
No image or video processing is required for PolyShield's current
RAG evaluation, so torchvision is not needed.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import transformers

from transformers import (
    AutoTokenizer,
    Qwen2_5_VLForConditionalGeneration,
)


MODEL_DIRECTORY = (
    Path.home()
    / ".cache/huggingface/hub"
    / "models--Qwen--Qwen2.5-VL-3B-Instruct"
    / "snapshots"
    / "66285546d2b821cf421d4f5eb2576359d3770cd3"
)

MAX_NEW_TOKENS = 32


def load_text_tokenizer():
    """Load tokenizer and the model's official chat template."""

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIRECTORY),
        use_fast=True,
        local_files_only=True,
    )

    template_path = MODEL_DIRECTORY / "chat_template.json"

    if not template_path.is_file():
        raise FileNotFoundError(
            f"Qwen chat template not found: {template_path}"
        )

    template_data = json.loads(
        template_path.read_text(encoding="utf-8")
    )

    chat_template = template_data.get("chat_template")

    if not isinstance(chat_template, str) or not chat_template:
        raise ValueError("Invalid Qwen chat template.")

    # AutoTokenizer does not need to load the video processor.
    tokenizer.chat_template = chat_template

    return tokenizer


def main() -> None:
    print("Transformers:", transformers.__version__)
    print("PyTorch:", torch.__version__)
    print("Model directory:", MODEL_DIRECTORY)

    if not MODEL_DIRECTORY.is_dir():
        raise FileNotFoundError(
            f"Cached Qwen model not found: {MODEL_DIRECTORY}"
        )

    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS is unavailable. Check the PyTorch installation "
            "before attempting to load this model."
        )

    device = torch.device("mps")
    dtype = torch.float16

    print("\nDevice:", device)
    print("Dtype:", dtype)

    print("\n1. Loading text tokenizer...", flush=True)
    tokenizer = load_text_tokenizer()

    print("Tokenizer loaded successfully.", flush=True)

    print("\n2. Loading Qwen model...", flush=True)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(MODEL_DIRECTORY),
        dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )

    model = model.to(device)
    model.eval()

    print("Qwen model loaded successfully.", flush=True)

    messages = [
        {
            "role": "user",
            "content": (
                "Reply with exactly this text and nothing else: "
                "POLYSHIELD_QWEN_READY"
            ),
        }
    ]

    print("\n3. Preparing text-only prompt...", flush=True)

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )

    inputs = inputs.to(device)

    print("Input tokens:", inputs["input_ids"].shape[-1])

    print("\n4. Generating response...", flush=True)

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,
        )

    prompt_length = inputs["input_ids"].shape[-1]

    generated_ids = output_ids[:, prompt_length:]

    response = tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()

    print("\n===== QWEN GENERATION RESULT =====")
    print("Response:", response)
    print("Generated tokens:", generated_ids.shape[-1])
    print("Device:", device)
    print("Model: Qwen2.5-VL-3B-Instruct")

    if not response:
        raise RuntimeError("Qwen returned an empty response.")

    print("\nQWEN TEXT GENERATION: PASS")


if __name__ == "__main__":
    main()
