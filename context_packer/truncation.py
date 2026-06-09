"""
Truncation strategies: head, tail, middle, smart (sentence-boundary aware).
"""
import re
from typing import Literal

from .tokenizer import Tokenizer, TokenizerBackend

Strategy = Literal["head", "tail", "middle", "smart"]


def truncate(
    text: str,
    max_tokens: int,
    strategy: Strategy = "smart",
    tokenizer: TokenizerBackend = "char",
    model: str = "gpt-4o",
) -> str:
    """
    Truncate *text* to fit within *max_tokens*.

    Strategies
    ----------
    head   : keep the first N tokens
    tail   : keep the last N tokens
    middle : keep head + tail, drop the middle
    smart  : like tail but snaps to the nearest sentence boundary
    """
    tok = Tokenizer(backend=tokenizer, model=model)
    if tok.count(text) <= max_tokens:
        return text

    if strategy == "head":
        return _keep_head(text, max_tokens, tok)
    elif strategy == "tail":
        return _keep_tail(text, max_tokens, tok)
    elif strategy == "middle":
        return _keep_middle(text, max_tokens, tok)
    elif strategy == "smart":
        return _smart_tail(text, max_tokens, tok)
    else:
        raise ValueError(f"Unknown truncation strategy: {strategy!r}")


def _keep_head(text: str, max_tokens: int, tok: Tokenizer) -> str:
    words = text.split()
    result, budget = [], max_tokens
    for word in words:
        cost = tok.count(word + " ")
        if cost > budget:
            break
        result.append(word)
        budget -= cost
    return " ".join(result)


def _keep_tail(text: str, max_tokens: int, tok: Tokenizer) -> str:
    words = text.split()
    result, budget = [], max_tokens
    for word in reversed(words):
        cost = tok.count(word + " ")
        if cost > budget:
            break
        result.append(word)
        budget -= cost
    return " ".join(reversed(result))


def _keep_middle(text: str, max_tokens: int, tok: Tokenizer) -> str:
    half = max_tokens // 2
    head = _keep_head(text, half, tok)
    tail = _keep_tail(text, half, tok)
    return head + " [...] " + tail


def _smart_tail(text: str, max_tokens: int, tok: Tokenizer) -> str:
    """Tail truncation that snaps to the nearest sentence boundary."""
    raw_tail = _keep_tail(text, max_tokens, tok)
    match = re.search(r'(?<=[.!?])\s+', raw_tail)
    if match:
        return raw_tail[match.end():]
    return raw_tail
