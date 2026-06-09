# Contributing to context-packer

Thank you for your interest! Contributions are welcome.

## Setup

```bash
git clone https://github.com/sharvinvarghese/context-packer
cd context-packer
pip install -e ".[dev]"
```

## Running Tests

```bash
pytest tests/ -v
```

## Guidelines

- Follow existing code style (PEP 8)
- Add tests for new features
- Update README.md if adding new public APIs
- Open an issue first for large changes

## Ideas for Contributions

- New truncation strategies (semantic chunking, sliding window)
- LangChain / LlamaIndex integration wrappers
- Async summarization support
- Streaming-aware packing
- Benchmark suite
