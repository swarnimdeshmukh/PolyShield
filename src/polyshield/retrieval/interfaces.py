"""Interfaces for retrieval components; concrete implementations come later."""

from typing import Protocol


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> list[list[float]]: ...


class Retriever(Protocol):
    def search(self, query: str, top_k: int = 5) -> list[dict]: ...
