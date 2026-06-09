# 🗜️ context-packer

> **Intelligently compress and pack LLM context windows before they hit token limits.**

[![PyPI version](https://img.shields.io/pypi/v/context-packer?color=0c4e54&label=pypi&logo=pypi&logoColor=white)](https://pypi.org/project/context-packer/)
[![Python](https://img.shields.io/pypi/pyversions/context-packer?color=01696f)](https://pypi.org/project/context-packer/)
[![License: MIT](https://img.shields.io/badge/license-MIT-4f98a3.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-pytest-6daa45)](tests/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-0c4e54.svg)](CONTRIBUTING.md)

---

RAG pipelines, long chat histories, code context — they all slam into token limits sooner or later.  
`context-packer` gives you a clean, composable Python API to **truncate**, **deduplicate**, **prioritize**, and **summarize** chunks before you ever fire a request to an LLM.

```python
from context_packer import ContextPacker

packer = ContextPacker(tokenizer="tiktoken", model="gpt-4o", max_tokens=4096)

result = packer.pack([
    {"role": "system",  "content": system_prompt,   "priority": 10},
    {"role": "user",    "content": chat_history,     "priority": 5},
    {"role": "context", "content": rag_chunks,       "priority": 3},
])

print(result.messages)      # ready-to-send, within budget
print(result.tokens_used)   # 3891
print(result.dropped)       # chunks that didn't make the cut
```

---

## ✨ Features

| Feature | Description |
|---|---|
| **Truncation strategies** | `head`, `tail`, `middle`, `smart` (sentence-boundary aware) |
| **Deduplication** | Remove near-duplicate chunks via cosine similarity or MinHash |
| **Summarization hook** | Plug in any summarizer (OpenAI, local HF model, custom callable) |
| **Token counting** | `tiktoken` (OpenAI), 🤗 HuggingFace tokenizers, or fast char estimate |
| **Priority packing** | Weight chunks — system prompt always wins, old turns get dropped first |
| **Format support** | Plain text, LangChain messages, OpenAI chat format |

---

## 📦 Installation

```bash
pip install context-packer
```

Optional extras:

```bash
pip install context-packer[openai]       # tiktoken support
pip install context-packer[huggingface]  # HuggingFace tokenizers
pip install context-packer[all]          # everything
```

---

## 🚀 Quick Start

### 1. Truncation

```python
from context_packer.truncation import truncate

long_text = "...very long document..."

# Strategy: 'head' | 'tail' | 'middle' | 'smart'
truncated = truncate(long_text, max_tokens=512, strategy="smart", tokenizer="tiktoken")
```

`smart` truncation respects sentence boundaries — no half-sentences at the cut point.

---

### 2. Deduplication

```python
from context_packer.deduplication import deduplicate

chunks = [
    "The Eiffel Tower is in Paris, France.",
    "Paris, France is home to the Eiffel Tower.",   # near-duplicate!
    "The Louvre is also located in Paris.",
]

unique = deduplicate(chunks, method="cosine", threshold=0.85)
# → ['The Eiffel Tower is in Paris, France.', 'The Louvre is also located in Paris.']
```

Supported methods:
- **`cosine`** — TF-IDF vectors + cosine similarity (default, no extra deps)
- **`minhash`** — MinHash LSH via `datasketch` (faster at scale, install `context-packer[minhash]`)

---

### 3. Summarization Hook

```python
from context_packer.summarizer import SummarizationHook
from openai import OpenAI

client = OpenAI()

def my_summarizer(text: str) -> str:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": f"Summarize concisely:\n{text}"}]
    )
    return resp.choices[0].message.content

hook = SummarizationHook(fn=my_summarizer, trigger_tokens=1000)

compressed = hook.compress(long_history_block)
```

The hook fires only when the chunk exceeds `trigger_tokens`, leaving short chunks untouched.

---

### 4. Priority Packing

```python
from context_packer import ContextPacker
from context_packer.types import Chunk

packer = ContextPacker(max_tokens=2048, tokenizer="tiktoken", model="gpt-4o-mini")

chunks = [
    Chunk(content=system_prompt,     priority=10, label="system"),
    Chunk(content=recent_user_turn,  priority=8,  label="recent"),
    Chunk(content=rag_context_1,     priority=5,  label="rag"),
    Chunk(content=rag_context_2,     priority=5,  label="rag"),
    Chunk(content=old_history,       priority=2,  label="history"),  # dropped first
]

result = packer.pack(chunks)
print(result.messages)   # highest-priority chunks that fit
print(result.report())   # pretty summary of what was kept / dropped
```

---

### 5. OpenAI Chat Format

```python
from context_packer.formats import pack_openai_messages

messages = [
    {"role": "system",    "content": system_prompt},
    {"role": "user",      "content": old_message_1},
    {"role": "assistant", "content": old_reply_1},
    # ... 50 more turns ...
    {"role": "user",      "content": latest_question},
]

packed = pack_openai_messages(messages, max_tokens=4096, model="gpt-4o")
# System prompt and latest turn are always preserved.
# Middle turns are dropped / summarized to fit the budget.
```

---

## 🧩 Architecture

```
context_packer/
├── __init__.py          # ContextPacker main class
├── types.py             # Chunk, PackResult dataclasses
├── tokenizer.py         # tiktoken / HuggingFace / char-estimate backends
├── truncation.py        # head / tail / middle / smart strategies
├── deduplication.py     # cosine similarity + MinHash LSH
├── summarizer.py        # SummarizationHook with pluggable fn
├── packer.py            # Priority-aware packing engine
└── formats.py           # OpenAI / LangChain format helpers
```

---

## 🔧 Configuration Reference

```python
ContextPacker(
    tokenizer   = "tiktoken",    # "tiktoken" | "huggingface" | "char"
    model       = "gpt-4o",      # model name for tiktoken encoding
    max_tokens  = 4096,          # hard token budget
    strategy    = "smart",       # default truncation strategy
    dedup       = True,          # run deduplication before packing
    dedup_method= "cosine",      # "cosine" | "minhash"
    dedup_threshold = 0.85,      # similarity threshold (0–1)
    summarizer  = None,          # optional SummarizationHook or callable
)
```

---

## 📊 Benchmarks

> Tested on a 32k-token RAG context with 200 retrieved chunks (GPT-4o, tiktoken).

| Method | Tokens Before | Tokens After | Time (ms) |
|---|---|---|---|
| No packing | 32,000 | 32,000 | — |
| Tail truncation | 32,000 | 4,096 | 3 |
| Smart truncation | 32,000 | 4,096 | 11 |
| Cosine dedup (200 chunks) | 32,000 | ~18,000 | 45 |
| Priority pack (full pipeline) | 32,000 | 4,096 | 58 |

---

## 🛠️ Development

```bash
git clone https://github.com/sharvinvarghese/context-packer
cd context-packer
pip install -e ".[dev]"
pytest tests/ -v
```

---

## 🤝 Contributing

Contributions welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

Ideas for contributions:
- New truncation strategies (e.g., semantic chunking)
- LangChain / LlamaIndex integration wrappers
- Streaming-aware packing
- Async summarization support

---

## 📄 License

MIT © [Sharvin Varghese](https://github.com/sharvinvarghese)
