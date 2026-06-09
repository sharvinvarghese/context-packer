"""
ContextPacker: priority-aware packing engine.
"""
from typing import List, Literal, Optional

from .deduplication import deduplicate
from .summarizer import SummarizationHook
from .tokenizer import Tokenizer, TokenizerBackend
from .truncation import Strategy, truncate
from .types import Chunk, PackResult


class ContextPacker:
    """
    Main entry point for context-packer.

    Example
    -------
    packer = ContextPacker(tokenizer="tiktoken", model="gpt-4o", max_tokens=4096)
    result = packer.pack(chunks)
    """

    def __init__(
        self,
        max_tokens: int = 4096,
        tokenizer: TokenizerBackend = "char",
        model: str = "gpt-4o",
        strategy: Strategy = "smart",
        dedup: bool = True,
        dedup_method: Literal["cosine", "minhash"] = "cosine",
        dedup_threshold: float = 0.85,
        summarizer: Optional[SummarizationHook] = None,
    ):
        self.max_tokens = max_tokens
        self.strategy = strategy
        self.dedup = dedup
        self.dedup_method = dedup_method
        self.dedup_threshold = dedup_threshold
        self.summarizer = summarizer
        self._tok = Tokenizer(backend=tokenizer, model=model)

    def pack(self, chunks: List[Chunk]) -> PackResult:
        """
        Pack *chunks* into a list of messages that fits within max_tokens.

        Pipeline
        --------
        1. Optionally summarize long chunks
        2. Optionally deduplicate
        3. Sort by priority (desc)
        4. Greedily fill the token budget
        5. Truncate the last admitted chunk if it partially fits
        """
        working = list(chunks)

        # Step 1: Summarize
        if self.summarizer:
            for c in working:
                c.content = self.summarizer.compress(c.content)

        # Step 2: Deduplicate
        if self.dedup and len(working) > 1:
            contents = [c.content for c in working]
            unique_contents = set(
                deduplicate(contents, method=self.dedup_method, threshold=self.dedup_threshold)
            )
            working = [c for c in working if c.content in unique_contents]

        # Step 3: Sort by priority descending
        working.sort(key=lambda c: c.priority, reverse=True)

        # Step 4: Greedy fill
        kept, dropped, budget = [], [], self.max_tokens
        for chunk in working:
            cost = self._tok.count(chunk.content)
            if cost <= budget:
                kept.append(chunk)
                budget -= cost
            elif budget > 0 and self.strategy:
                chunk.content = truncate(
                    chunk.content, max_tokens=budget,
                    strategy=self.strategy,
                    tokenizer=self._tok.backend, model=self._tok.model,
                )
                kept.append(chunk)
                budget = 0
            else:
                dropped.append(chunk)

        tokens_used = self.max_tokens - budget
        messages = [{"role": c.label or "user", "content": c.content} for c in kept]

        return PackResult(
            messages=messages,
            tokens_used=tokens_used,
            max_tokens=self.max_tokens,
            kept=kept,
            dropped=dropped,
        )
