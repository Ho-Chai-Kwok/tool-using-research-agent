# tool-using-research-agent

[![CI](https://github.com/Ho-Chai-Kwok/tool-using-research-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Ho-Chai-Kwok/tool-using-research-agent/actions/workflows/ci.yml)

An LLM agent that answers research questions by planning, calling typed tools and citing the
steps behind its answer.

Status: early scaffold. The features below are planned and not built yet.

## Planned

- Provider-agnostic LLM client (OpenAI or Anthropic), with a deterministic mock so tests and CI
  need no API keys
- Typed tool registry with pydantic schemas: web search stub, calculator, document lookup
- Agent loop (plan, act, observe) with step and cost limits
- Structured answers with citations, and a trace of every step stored in SQLite
- FastAPI endpoints, with steps streamed as they happen
- Offline evaluation suite, and a React + TypeScript trace viewer

## Development

Requires Python 3.12 or newer.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && pytest
```
