import pytest
from context_packer import ContextPacker
from context_packer.types import Chunk


def make_chunks():
    return [
        Chunk(content="System: You are a helpful assistant.", priority=10, label="system"),
        Chunk(content="User asked: what is the capital of France? " * 10, priority=5, label="user"),
        Chunk(content="Old history: talk about weather. " * 20, priority=1, label="history"),
    ]


def test_packer_respects_token_budget():
    packer = ContextPacker(max_tokens=50, tokenizer="char", dedup=False)
    result = packer.pack(make_chunks())
    assert result.tokens_used <= 50


def test_high_priority_always_kept():
    packer = ContextPacker(max_tokens=20, tokenizer="char", dedup=False)
    result = packer.pack(make_chunks())
    labels = [m["role"] for m in result.messages]
    assert "system" in labels


def test_low_priority_dropped_first():
    packer = ContextPacker(max_tokens=30, tokenizer="char", dedup=False)
    result = packer.pack(make_chunks())
    if result.dropped:
        assert all(c.label == "history" for c in result.dropped)


def test_pack_result_report():
    packer = ContextPacker(max_tokens=20, tokenizer="char", dedup=False)
    result = packer.pack(make_chunks())
    report = result.report()
    assert "tokens used" in report
