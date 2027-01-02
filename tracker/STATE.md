# State

Progress tracker for the portfolio projects. Moved here from Ho-Chai-Kwok/sentiment-mlops-pipeline (done 2026-12-20).

current_project: tool-using-research-agent
repo: Ho-Chai-Kwok/tool-using-research-agent
start_date: 2026-12-22
end_date: 2027-01-20
status: in progress

## User preferences (override the scheduled prompt where they differ)
- Tiny pushes: exactly 1 small commit per run, about 30-60 minutes of human work: roughly 20-60 changed lines incl. tests, never more than ~80 (lockfiles/generated files excluded). One focused change: a function, a test, a small fix or a docs tweak.
- Projects take as many runs as the plan needs at this pace; extend end_date rather than making commits bigger.
- Do NOT add Co-Authored-By or any other AI attribution lines to commit messages.
- No emojis in code, docs or commit messages.
- Before starting a project, check that its repo exists on GitHub and that you can push to it. If not, stop and ask me to create the repo or update the permissions; do not create it yourself, and do not log work in ai-portfolio-tracker until its commits are on GitHub.

## Project
**tool-using-research-agent** (GenAI / agents, full-stack)
   - Pitch: an LLM agent that answers research questions by planning, calling typed tools (web search stub, calculator, document lookup) and citing its steps, with a trace viewer and an offline evaluation suite.
   - Stack: Python 3.12, FastAPI, pydantic, provider-agnostic LLM client (OpenAI or Anthropic from env, deterministic mock fallback), SQLite traces, React + TypeScript (Vite), pytest, vitest, Docker Compose, GitHub Actions.
   - Shows: agent loop design, tool calling with schema validation, guardrails (step and cost limits), tracing, LLM evaluation, typed frontend, CI without API keys.
   - Plan: (1) scaffold, CI; (2) LLM client interface + mock; (3) tool registry with pydantic schemas; (4) calculator and document lookup tools; (5) agent loop (plan, act, observe) with step limit; (6) structured final answer with citations; (7) trace model + SQLite store; (8) FastAPI /ask and /traces; (9) streaming steps over SSE; (10) eval dataset + exact-match and tool-use metrics; (11) eval CLI with a CI regression gate; (12) Vite + TypeScript frontend scaffold; (13) ask form and streamed steps view; (14) trace viewer; (15) Docker Compose; (16-17) README, diagram, HOW_IT_WORKS.

## Plan
- (1) scaffold, CI
- (2) LLM client interface + mock
- (3) tool registry with pydantic schemas
- (4) calculator and document lookup tools
- (5) agent loop (plan, act, observe) with step limit
- (6) structured final answer with citations
- (7) trace model + SQLite store
- (8) FastAPI /ask and /traces
- (9) streaming steps over SSE
- (10) eval dataset + exact-match and tool-use metrics
- (11) eval CLI with a CI regression gate
- (12) Vite + TypeScript frontend scaffold
- (13) ask form and streamed steps view
- (14) trace viewer
- (15) Docker Compose
- (16-17) README, diagram, HOW_IT_WORKS

## Progress log
(Each run appends one line: date, morning/afternoon, what was done.)
- 2026-12-24 morning (step 1, part 1): Rebuilt the project scaffold, because the original commits from 2026-12-22 never reached GitHub. Tracker moved in from sentiment-mlops-pipeline; Python 3.12 package (src layout, pyproject with pytest, Ruff and strict mypy config), `__version__` plus a smoke test, short README describing the planned agent. Next: GitHub Actions CI (ruff, mypy, pytest).
- 2026-12-24 morning (step 1, done): Rebuilt the GitHub Actions CI workflow, also lost on 2026-12-22 (Python 3.12, pip cache, ruff lint, ruff format check, strict mypy, pytest) with per-branch concurrency cancelling; CI badge in the README. Next: step 2, LLM client interface and a deterministic mock.
- 2026-12-24 morning (step 2, part 1): `llm.py` with the `Message`, `ToolCall` and `LLMResponse` types, the `LLMClient` protocol and a scripted `MockLLMClient` that records its calls, plus 2 tests (about 70 lines). Next: step 2, part 2, choose the client from the environment (mock when no API key is set) and add .env.example.
- 2026-12-24 afternoon (step 2, part 2): `config.py` with `load_llm_settings`, which picks the provider from `LLM_PROVIDER` or the one API key that is set, falls back to the mock and rejects ambiguous or incomplete settings; `.env.example` and tests (about 75 lines). It only selects the provider; no real client exists yet. Next: step 2, part 3, a real provider client behind `LLMClient` and a factory that builds the client from the settings.
- 2026-12-25 morning (step 2, part 3): `anthropic_client.py` with `AnthropicClient`, a text-only provider client behind `LLMClient` that sends the system prompt separately and rejects refused or cut-off replies; `anthropic` optional extra; tests run the real SDK against a local mock transport (about 75 lines). Not wired to the settings yet, and no OpenAI client yet. Next: step 2, part 4, a factory that builds the client from `LLMSettings`, with the model name read from the environment (mock and Anthropic first, a clear error for OpenAI until its client exists).
- 2026-12-26 morning (step 2, part 4): `factory.py` with `create_llm_client`, which builds the mock or the Anthropic client from `LLMSettings` and rejects OpenAI until its client exists; settings now carry the model name from `LLM_MODEL`, required for real providers; `.env.example` and tests updated (about 65 lines). Next: step 3, part 1, a typed `Tool` definition with a pydantic argument schema (the OpenAI client is still to be added later).
- 2026-12-26 afternoon (step 3, part 1): `tools.py` with a generic `Tool` dataclass that pairs a function with a pydantic argument model, exposes its JSON Schema and validates raw arguments before the call; pydantic added as a dependency, plus tests (about 65 lines). Validation errors propagate for the agent loop to handle. Next: step 3, part 2, a `ToolRegistry` that looks tools up by name, rejects duplicates and runs a `ToolCall`.
- 2026-12-27 morning (step 3, part 2): `ToolRegistry` in `tools.py`, which keeps tools in registration order, rejects duplicate names and runs a `ToolCall` by name, with an `UnknownToolError` that lists the available tools, plus 3 tests (about 55 lines). Next: step 4, part 1, a calculator tool that evaluates arithmetic safely without `eval` (sending tool schemas to the LLM client is still to be added before the agent loop).
- 2026-12-27 afternoon (step 4, part 1): `calculator.py` with `calculate`, which parses an expression with `ast` and evaluates only numbers, + - * / and parentheses, with no `eval` and no power operator; bad syntax, division by zero and overflow become readable `ValueError`s, plus tests (about 70 lines). Not a `Tool` yet. Next: step 4, part 2, wrap it as a calculator `Tool` with an argument model that caps the expression length, then the document lookup tool.
- 2026-12-28 morning (step 4, part 2): `CALCULATOR` in `calculator.py`, a `Tool` that wraps `calculate` with a `CalculatorArgs` model limiting expressions to 1-200 characters, plus tests through the registry and at the length limits (about 45 lines). Next: step 4, part 3, a document lookup tool over a small set of local documents.
- 2026-12-28 afternoon (step 4, part 3): `documents.py` with a `Document` type and `search_documents`, a keyword search over titles and text that ranks by shared words, counts rarer words for more and keeps ties in order, plus tests (about 65 lines). Not a `Tool` yet. Next: step 4, part 4, wrap it as a document lookup `Tool` whose result includes document ids, so answers can cite them.
- 2026-12-29 morning (step 4, done): `create_document_lookup` in `documents.py`, which builds a document lookup `Tool` over a given set of documents; each result starts with its `[id]` so answers can cite it, no match is reported as a normal result and duplicate ids are rejected, plus 3 tests (about 60 lines). Next: step 5, part 1, pass the tool schemas to the LLM client (extend the `LLMClient` protocol and the mock) before writing the agent loop.
- 2026-12-29 afternoon (step 5, part 1): `ToolSpec` in `llm.py` (name, description, argument schema) and an optional `tools` argument on `LLMClient.complete`; `ToolRegistry.specs` builds the specs and the mock records which tools each call was offered, plus 2 tests (about 50 lines). `AnthropicClient` raises `NotImplementedError` when offered tools, because it cannot send them or read tool calls yet. Next: step 5, part 2, represent tool calls and their results in the message history (with call ids), then the agent loop on the mock; Anthropic tool support after that.
- 2026-12-30 morning (step 5, part 2): `ToolCall` in `llm.py` now has an `id`, and `Message` can hold the assistant's tool calls or, with the new "tool" role, one result with its `tool_call_id`; mismatched combinations raise `ValueError`, plus tests (about 80 lines). `AnthropicClient` rejects histories that contain tool calls or results, because it cannot send them yet. Next: step 5, part 3, the agent loop on the mock (call the model, run its tool calls, append the results, stop at the answer or the step limit).
- 2026-12-30 afternoon (step 5, part 3): `agent.py` with `run_agent`, the agent loop: it calls the model with the tool specs, runs the requested tools, appends their results and stops at an answer or after `max_steps` model calls, returning an `AgentRun` with the answer (None at the limit) and the full history, plus 3 tests on the mock (about 75 lines). Tool errors still propagate and end the run. Next: step 5, part 4, report tool errors (unknown tool, invalid arguments, failed calculation) back to the model as results so it can recover; Anthropic tool support after that.
- 2027-01-02 morning (step 5, part 4): `run_agent` now reports tool errors back to the model as results: an unknown tool, invalid arguments (shortened to field and message) and any `ValueError` a tool raises become an "Error: ..." tool message, while other exceptions count as bugs and still end the run, plus 2 tests, one with 3 cases (about 65 lines). Next: step 5, part 5, Anthropic tool support, starting with sending tool specs and reading tool calls from replies.
- 2027-01-02 afternoon (step 5, part 5): `AnthropicClient` now sends the offered tool specs and reads tool calls (id, name, arguments) from replies, next to any text; a `tool_use` stop counts as a complete reply, plus a test through the real SDK on the mock transport (about 70 lines). Histories with tool calls or results still raise `NotImplementedError`, so the agent loop cannot finish a tool step on Anthropic yet. Next: step 5, part 6, send tool calls and results back (all results of one turn in a single user message), and decide how to keep the reply's thinking blocks, which the API expects back unchanged and `Message` cannot hold yet.

## Upcoming options
(None yet. Options for the project after tool-using-research-agent go here. Choose by putting 1, 2 or 3 on the choice line in tracker/NEXT.md; option 1 is used if nothing is chosen.)
