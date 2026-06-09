"""
Tokenizer backends: tiktoken, HuggingFace, or fast character estimate.
"""
from typing import Literal

TokenizerBackend = Literal["tiktoken", "huggingface", "char"]


class Tokenizer:
    def __init__(self, backend: TokenizerBackend = "char", model: str = "gpt-4o"):
        self.backend = backend
        self.model = model
        self._enc = None

        if backend == "tiktoken":
            try:
                import tiktoken
                self._enc = tiktoken.encoding_for_model(model)
            except ImportError:
                raise ImportError(
                    "tiktoken not installed. Run: pip install context-packer[openai]"
                )
        elif backend == "huggingface":
            try:
                from transformers import AutoTokenizer
                self._enc = AutoTokenizer.from_pretrained(model)
            except ImportError:
                raise ImportError(
                    "transformers not installed. Run: pip install context-packer[huggingface]"
                )

    def count(self, text: str) -> int:
        if self.backend == "tiktoken":
            return len(self._enc.encode(text))
        elif self.backend == "huggingface":
            return len(self._enc.encode(text, add_special_tokens=False))
        else:  # char estimate: ~4 chars per token
            return max(1, len(text) // 4)
