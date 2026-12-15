
"""Smoke test the actual QwenGenerator adapter."""

from polyshield.generation.qwen_generator import QwenGenerator


def main():
    generator = QwenGenerator(
        device="mps",
        max_new_tokens=64,
        max_input_tokens=8192,
        local_files_only=True,
    )

    answer = generator.generate(
        query="What does PolyShield do?",
        context=[
            (
                "PolyShield is a multilingual security layer for "
                "retrieval-augmented generation systems. It detects "
                "malicious instructions in retrieved documents and "
                "neutralizes identified spans while preserving "
                "original evidence separately."
            )
        ],
    )

    print("\n===== REAL QWEN GENERATOR TEST =====")
    print("Answer:", answer)

    if not answer:
        raise RuntimeError("Qwen generated an empty answer.")

    print("\nREAL QWEN GENERATOR: PASS")


if __name__ == "__main__":
    main()
