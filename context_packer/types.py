from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Chunk:
    """A single unit of content to be packed."""
    content: str
    priority: int = 5          # 1 (lowest) to 10 (highest)
    label: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def token_estimate(self) -> int:
        """Rough character-based token estimate (4 chars ≈ 1 token)."""
        return max(1, len(self.content) // 4)


@dataclass
class PackResult:
    """Result of a packing operation."""
    messages: List[Any]
    tokens_used: int
    max_tokens: int
    kept: List[Chunk]
    dropped: List[Chunk]

    def report(self) -> str:
        lines = [
            f"context-packer report",
            f"  tokens used    : {self.tokens_used} / {self.max_tokens}",
            f"  chunks kept    : {len(self.kept)}",
            f"  chunks dropped : {len(self.dropped)}",
        ]
        for c in self.dropped:
            lines.append(f"    - dropped [{c.label or 'unlabeled'}] priority={c.priority}")
        return "\n".join(lines)
