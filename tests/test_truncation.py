import pytest
from context_packer.truncation import truncate

SAMPLE = " ".join([f"Word{i}" for i in range(200)])


def test_head_truncation():
    result = truncate(SAMPLE, max_tokens=20, strategy="head", tokenizer="char")
    assert len(result) < len(SAMPLE)
    assert result.startswith("Word0")


def test_tail_truncation():
    result = truncate(SAMPLE, max_tokens=20, strategy="tail", tokenizer="char")
    assert result.endswith("Word199")


def test_middle_truncation():
    result = truncate(SAMPLE, max_tokens=40, strategy="middle", tokenizer="char")
    assert "[...]" in result


def test_no_truncation_needed():
    short = "Hello world."
    result = truncate(short, max_tokens=1000, strategy="smart", tokenizer="char")
    assert result == short
