"""
SummarizationHook: pluggable summarizer that fires when a chunk exceeds a token budget.
"""
from typing import Callable, List

from .tokenizer import Tokenizer, TokenizerBackend


class SummarizationHook:
    """
    Wraps an arbitrary summarization callable.
    Only fires when the input exceeds *trigger_tokens*.

    Parameters
    ----------
    fn             : Callable[[str], str] — your summarizer function
    trigger_tokens : compress only if chunk exceeds this many tokens
    tokenizer      : tokenizer backend to measure length
    model          : model name (for tiktoken)
    """

    def __init__(
        self,
        fn: Callable[[str], str],
        trigger_tokens: int = 500,
        tokenizer: TokenizerBackend = "char",
        model: str = "gpt-4o",
    ):
        self.fn = fn
        self.trigger_tokens = trigger_tokens
        self._tok = Tokenizer(backend=tokenizer, model=model)

    def compress(self, text: str) -> str:
        """Return summarized version if text exceeds trigger_tokens, else return as-is."""
        if self._tok.count(text) > self.trigger_tokens:
            return self.fn(text)
        return text

    def compress_many(self, texts: List[str]) -> List[str]:
        """Apply compress() to each text in a list."""
        return [self.compress(t) for t in texts]
