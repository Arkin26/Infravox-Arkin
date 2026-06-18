# AI Code Reviewer

Multi-agent code review pipeline built with FastAPI, LangGraph, and Groq (`llama-3.3-70b-versatile`). Five specialist agents analyse a code diff in parallel, then a merge node consolidates findings into a structured `ReviewReport`.

> **Note:** The assignment spec references `llama3-70b-8192`, which Groq has decommissioned. This project uses `llama-3.3-70b-versatile`, Groq's supported 70B replacement.

## Setup

```bash
cd ai_code_reviewer
pip install -r requirements.txt
cp .env.example .env
# Add your Groq API key from https://console.groq.com
uvicorn main:app --reload
```

The API runs at `http://localhost:8000`. Interactive docs: `http://localhost:8000/docs`.

## Run sample reviews

With the server running:

```bash
python run_reviews.py
```

This POSTs the three sample diffs in `diffs/` to `/review` and saves full JSON reports to `reviews/`.

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/review` | Run the review pipeline on a diff |
| `GET` | `/review/{review_id}` | Fetch a stored review by ID |
| `GET` | `/reviews` | List all stored reviews (summary) |
| `GET` | `/health` | Health check + Groq connectivity |

## Architectural decisions

### Parallel specialist agents

All five reviewers (security, performance, correctness, style, test coverage) run **in parallel** via LangGraph fan-out from `START`. Each agent has a focused system prompt and returns structured JSON findings. Parallel execution keeps wall-clock time close to a single LLM call rather than five sequential calls, while preserving independent expert perspectives.

### Merge node (fan-in)

After every agent completes, the `merge` node:

1. **Collects** findings from all five agent-specific state fields
2. **Deduplicates** overlapping issues using `(line, category, normalized title)` as the key
3. **Assigns** sequential IDs (`F-001`, `F-002`, …)
4. **Computes** `overall_severity` as the highest severity across all findings
5. **Determines** verdict (`approve`, `request_changes`, `needs_discussion`) from severity and category
6. **Builds** the final `ReviewReport` with timing, counts, and missing-test suggestions

### State schema

`ReviewState` holds the input (`diff`, `language`, `context`), one list per agent (`security_findings`, `performance_findings`, etc.), pipeline metadata (`start_time`), and the output (`final_report`). Separate lists per agent avoid write conflicts during parallel execution — each node only updates its own key.

## Design choices: what worked and what didn't

### Most happy with

**Parallel fan-out / fan-in via LangGraph.** Running all five specialist agents concurrently keeps review latency practical (one round-trip to Groq per agent, not five in series) while preserving distinct expert perspectives. The merge node gives a single place to deduplicate, score severity, and produce a consistent `ReviewReport` schema.

**Strict per-agent system prompts with JSON-only output.** Forcing each agent to return structured findings (line, severity, title, suggestion) makes downstream merging predictable. Pydantic validation on the response catches malformed LLM output instead of crashing the pipeline.

**Separate state fields per agent.** Avoids LangGraph reducer complexity and keeps parallel writes conflict-free — each node only touches its own findings list.

### Least happy with

**LLM output consistency across agents.** The same bug is often flagged by multiple agents (e.g. SQL injection reported by security, correctness, and test_coverage), and line numbers drift from the diff. Deduplication by `(line, category, title)` helps but is imperfect — some duplicates slip through, others get over-merged.

**Groq free-tier rate limits with parallel calls.** Five simultaneous 70B requests routinely hit TPM limits. Retry-with-backoff and pauses between batch runs are band-aids; a production system would need queuing, a smaller/faster model for some agents, or a paid tier.

**In-memory review store.** Fine for the assignment and local demos, but reviews are lost on server restart. A persistent store (SQLite or Redis) would be the obvious next step for anything beyond a prototype.

## Project structure

```
ai_code_reviewer/
├── main.py              # FastAPI app + endpoints
├── graph.py             # LangGraph pipeline
├── agents.py            # Five specialist agent functions
├── models.py            # Pydantic models
├── run_reviews.py       # Batch review script
├── diffs/               # Sample PR diffs
├── reviews/             # JSON output from run_reviews.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```
# Infravox-Arkin
