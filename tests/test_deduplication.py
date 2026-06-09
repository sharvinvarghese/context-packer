import pytest
from context_packer.deduplication import deduplicate


def test_exact_duplicates_removed():
    chunks = ["The cat sat on the mat."] * 3
    result = deduplicate(chunks, method="cosine", threshold=0.99)
    assert len(result) == 1


def test_unique_chunks_preserved():
    chunks = [
        "The Eiffel Tower is in Paris.",
        "Python is a programming language.",
        "context-packer helps with LLM token limits.",
    ]
    result = deduplicate(chunks, method="cosine", threshold=0.85)
    assert len(result) == 3


def test_near_duplicates_removed():
    chunks = [
        "The Eiffel Tower is located in Paris, France.",
        "Paris, France is home to the Eiffel Tower.",
        "The Louvre Museum is also in Paris.",
    ]
    result = deduplicate(chunks, method="cosine", threshold=0.7)
    assert len(result) < 3
