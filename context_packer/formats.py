"""
Format helpers: OpenAI chat messages, LangChain messages.
"""
from typing import Dict, List

from .packer import ContextPacker
from .tokenizer import TokenizerBackend
from .truncation import Strategy
from .types import Chunk


def pack_openai_messages(
    messages: List[Dict[str, str]],
    max_tokens: int = 4096,
    model: str = "gpt-4o",
    tokenizer: TokenizerBackend = "tiktoken",
    strategy: Strategy = "smart",
    dedup: bool = True,
) -> List[Dict[str, str]]:
    """
    Pack a list of OpenAI-format messages into the token budget.

    Rules
    -----
    - system messages always get priority=10
    - the last user message always gets priority=9
    - assistant/user turns in the middle get decreasing priority based on recency
    """
    chunks = []
    n = len(messages)

    for i, msg in enumerate(messages):
        role = msg.get("role", "user")
        if role == "system":
            priority = 10
        elif i == n - 1 and role == "user":
            priority = 9
        else:
            priority = max(1, int(7 * (i / max(n - 1, 1))))

        chunks.append(Chunk(content=msg["content"], priority=priority, label=role))

    packer = ContextPacker(
        max_tokens=max_tokens,
        tokenizer=tokenizer,
        model=model,
        strategy=strategy,
        dedup=dedup,
    )
    result = packer.pack(chunks)
    return result.messages
