"""Model adapter interface; implement only after choosing runtime and model."""

from typing import Protocol


class Generator(Protocol):
    def generate(self, query: str, context: list[str]) -> str: ...
