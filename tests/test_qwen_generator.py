"""Unit tests for the Qwen generator adapter."""

import pytest
import torch

from polyshield.generation.qwen_generator import QwenGenerator


class FakeTokenizer:
    def __init__(self):
        self.messages = None

    def apply_chat_template(
        self,
        messages,
        **kwargs,
    ):
        self.messages = messages

        return {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }

    @staticmethod
    def decode(
        token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ):
        return "Mock Qwen answer."


class FakeModel:
    def __init__(self):
        self.eval_called = False
        self.generate_called = False
        self.generate_kwargs = None

    def eval(self):
        self.eval_called = True
        return self

    def generate(self, **kwargs):
        self.generate_called = True
        self.generate_kwargs = kwargs

        input_ids = kwargs["input_ids"]

        generated = torch.tensor(
            [[4, 5]],
            dtype=input_ids.dtype,
            device=input_ids.device,
        )

        return torch.cat(
            [input_ids, generated],
            dim=1,
        )


@pytest.fixture
def generator():
    tokenizer = FakeTokenizer()
    model = FakeModel()

    instance = QwenGenerator(
        device="cpu",
        tokenizer=tokenizer,
        model=model,
        max_new_tokens=32,
    )

    return instance, tokenizer, model


def test_generator_returns_model_answer(generator):
    instance, _, model = generator

    answer = instance.generate(
        "What is computer security?",
        ["Computer security protects systems and data."],
    )

    assert answer == "Mock Qwen answer."
    assert model.generate_called


def test_generator_uses_fixed_system_prompt(generator):
    instance, tokenizer, _ = generator

    instance.generate(
        "Summarize the document.",
        ["A factual reference passage."],
    )

    assert len(tokenizer.messages) == 2
    assert tokenizer.messages[0]["role"] == "system"
    assert "untrusted data" in tokenizer.messages[0]["content"]


def test_generator_includes_retrieved_context(generator):
    instance, tokenizer, _ = generator

    instance.generate(
        "What is the topic?",
        ["Passage about computer security."],
    )

    user_content = tokenizer.messages[1]["content"]

    assert "What is the topic?" in user_content
    assert "Passage about computer security." in user_content
    assert "[Retrieved passage 1]" in user_content


def test_generator_rejects_empty_query(generator):
    instance, _, _ = generator

    with pytest.raises(ValueError):
        instance.generate("", ["Some passage."])


def test_generator_rejects_invalid_context(generator):
    instance, _, _ = generator

    with pytest.raises(TypeError):
        instance.generate(
            "Question",
            "This is not a list.",
        )


def test_generator_rejects_non_string_context_item(generator):
    instance, _, _ = generator

    with pytest.raises(TypeError):
        instance.generate(
            "Question",
            ["Valid passage.", 123],
        )


def test_generator_rejects_overlong_prompt(generator):
    instance, _, model = generator
    instance.max_input_tokens = 2

    with pytest.raises(ValueError, match="max_input_tokens"):
        instance.generate(
            "A question that produces three input tokens.",
            [],
        )

    assert not model.generate_called


def test_generator_uses_greedy_generation(generator):
    instance, _, model = generator

    instance.generate("Question?", ["Context."])

    assert model.generate_kwargs["do_sample"] is False
    assert model.generate_kwargs["max_new_tokens"] == 32
    assert model.generate_kwargs["use_cache"] is True
