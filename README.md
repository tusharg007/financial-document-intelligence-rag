# Financial Document Intelligence RAG

> Local-first SEC filing RAG with grounded answers, real source URLs, deterministic evaluation, and developer-facing observability.

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](#local-quickstart) [![Streamlit Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-red.svg)](https://financial-document-intelligence-rag-heq3wynx8iusxe5caw32fr.streamlit.app/)

**Live demo:**  
[https://financial-document-intelligence-rag-heq3wynx8iusxe5caw32fr.streamlit.app/](https://financial-document-intelligence-rag-heq3wynx8iusxe5caw32fr.streamlit.app/)

Financial Document Intelligence RAG is an evidence-preserving question-answering system built on real SEC EDGAR filings. It ingests filings, extracts section-aware chunks, builds dense and sparse indexes, retrieves grounded evidence with metadata filters, and generates cited answers with explicit no-answer handling when the indexed corpus does not support the query.

The repository is designed to be rebuilt locally. Generated SEC artifacts and indexes stay out of Git, while the code, verification scripts, evaluation harness, and developer-facing tooling remain reproducible and reviewable.

## Table of Contents

- [What This Demonstrates](#what-this-demonstrates)
- [Live Demo vs Full Local Run](#live-demo-vs-full-local-run)
- [Evaluation Snapshots](#evaluation-snapshots)
- [Architecture](#architecture)
- [Verified SEC Answers](#verified-sec-answers)
- [Developer Evaluation Kit](#developer-evaluation-kit)
- [RAG Observability](#rag-observability)
- [Cookbooks](#cookbooks)
- [Local Quickstart](#local-quickstart)
- [Repository Layout](#repository-layout)
- [Known Limitations](#known-limitations)
- [Testing](#testing)

## What This Demonstrates

- SEC filing ingestion over real EDGAR documents
- Section-aware parsing and quality-scored chunk generation
- Hybrid dense plus BM25 retrieval with reranking support
- Grounded citation-based answering with source URLs
- Honest no-answer and insufficient-evidence handling
- A curated evaluation harness for retrieval and answering quality
- Lightweight guardrails and observability for developer workflows
- SDK-style ergonomics for debugging, local checks, and documentation-driven reproducibility

## Live Demo vs Full Local Run

The hosted Streamlit app is a **lightweight interface preview**. The full SEC corpus and generated retrieval artifacts are intentionally excluded from GitHub so the repository stays small, reproducible, and clean.

Intentionally excluded from version control:

- raw SEC filings
- processed chunks
- Chroma dense index
- BM25 sparse index
- LoRA adapters

Because of that, the hosted Streamlit app may show dataset status, evaluation outputs, or demo-style pages instead of performing full live retrieval over the complete local indexes.

This is **intentional engineering hygiene, not a missing feature**. The full RAG workflow is reproducible locally with the commands below.

| Capability | Live Streamlit demo | Full local run |
| --- | --- | --- |
| UI navigation | Supported | Supported |
| Dataset and status views | Supported | Supported |
| Evaluation report display | Supported from saved artifacts | Supported with fresh runs |
| Live retrieval over full indexes | Limited by hosted artifacts | Supported after indexing |
| SEC ingestion | Not intended for hosted demo | Supported |
| Index rebuilding | Not intended for hosted demo | Supported |
| Optional LoRA experiment | UI-visible but not required | Optional, not required |

## Evaluation Snapshots

The legacy local evaluation snapshot below is retained for reference. It is not a score for the hosted demo or the opt-in verified workflow.

| Metric | Value |
| --- | ---: |
| Companies | `5` |
| Filings | `40` |
| Chunks | `14,019` |
| Citation coverage (`citation_coverage`) | `0.9259` |
| Source URL coverage (`source_url_coverage`) | `1.000` |
| No-answer handling (`no_answer_handling`) | `1.000` |
| Weak evidence rate (`weak_evidence_rate`) | `0.2222` |
| Keyword hit rate (`keyword_hit_rate`) | `0.500` |

The verified workflow was checked separately against a local snapshot with **5 companies, 40 filings, and 20,397 chunks**. Its 18 development questions include two required abstentions, both of which passed. In the latest offline replay, the verifier passed using BM25 because the local dense index had no recorded embedding identity. Source URL coverage was **16/18 (0.889)**, with the two abstentions included in the denominator. This is not a production hybrid benchmark.

## Architecture

```text
SEC EDGAR filings
  -> parser + section extraction
  -> quality-scored chunks
  -> dense index + BM25 index
  -> hybrid retrieval + reranking
  -> grounded answer generation
  -> evaluation + observability
```

The underlying local pipeline also includes ingestion, manifest generation, index verification, retrieval smoke tests, and grounded-answer verification. See the [architecture guide](docs/architecture.md) for the full pipeline.

## Verified SEC Answers

The opt-in workflow verifies each published extract against its original filing text, SEC accession URL, and requested issuer and period. It can verify supported annual revenue calculations from two cited values. If the filing scope is ambiguous or a comparison side is not indexed, it abstains rather than presenting a one-sided answer. The extractive path requires no API key.

```powershell
$env:SEC_VERIFIED_ANSWERS = "1"
python scripts/query_answer.py "What are Apple's main risk factors?" --ticker AAPL --section "Risk Factors"
```

Set the flag before starting the CLI, Streamlit, or FastAPI. See the [verified workflow](docs/verified_sec_workflow.md) for local checks and multi-model evaluation, and the [release runbook](docs/release_validation.md) for index provenance, calibration, cost, and latency gates. Live multi-model judging, independent calibration, blind evaluation, and production-model benchmarking are still pending.

## Developer Evaluation Kit

This repository includes a lightweight, deterministic package for developer-facing RAG checks: `rag_eval_kit`.

It is useful for:

- quick local response evaluation
- CI-style sanity checks
- debugging unsupported answers
- measuring citation presence and lexical grounding

It is **not** a replacement for richer LLM-as-judge evaluation. The goal is fast, offline, deterministic signal for engineering workflows.

### SDK API

```python
from rag_eval_kit import evaluate_rag_response

result = evaluate_rag_response(
    question="What was the revenue risk?",
    answer=answer,
    contexts=retrieved_chunks,
    ground_truth=None,
)

print(result.faithfulness)
print(result.context_relevance)
print(result.citation_coverage)
print(result.guardrail_status)
```

The result object exposes:

- `faithfulness`
- `context_relevance`
- `citation_coverage`
- `answer_completeness`
- `hallucination_flag`
- `guardrail_status`
- `warnings`

### CLI Usage

```powershell
python -m rag_eval_kit.cli `
  --input examples/rag_eval_cookbook/sample_eval_input.json `
  --output reports/rag_eval_kit_sample_output.json
```

The CLI writes JSON output containing fields such as:

- `faithfulness`
- `context_relevance`
- `citation_coverage`
- `hallucination_flag`
- `guardrail_status`
- `warnings`

## RAG Observability

The kit also includes lightweight query-level observability through `rag_eval_kit.observability.log_rag_observation()`.

It records JSONL events for:

- question text
- answer preview
- retrieved document count
- citation count
- faithfulness and context relevance signals
- citation coverage
- hallucination flag and guardrail status
- latency
- optional user feedback

This is useful for debugging weak retrieval, missing citations, unsupported answers, and slow queries. Logs should remain local and should not be committed.

Example command:

```powershell
python scripts/query_answer_observed.py "What are Apple's main risk factors?" --ticker AAPL
```

That command requires locally built indexes.

## Cookbooks

The repository includes short developer-facing guides for common RAG debugging and instrumentation tasks.

| Cookbook | Focus |
| --- | --- |
| [01_evaluate_rag_pipeline.md](cookbooks/01_evaluate_rag_pipeline.md) | Evaluate a RAG pipeline with deterministic local metrics |
| [02_debug_low_retrieval_quality.md](cookbooks/02_debug_low_retrieval_quality.md) | Debug low retrieval quality and weak evidence |
| [03_add_guardrails_to_rag_answers.md](cookbooks/03_add_guardrails_to_rag_answers.md) | Add simple guardrails to grounded answers |
| [04_prompt_optimization_examples.md](cookbooks/04_prompt_optimization_examples.md) | Compare prompt-shaping patterns for grounded answering |
| [05_observe_rag_queries.md](cookbooks/05_observe_rag_queries.md) | Observe RAG queries with JSONL logging |

The [evaluation kit examples](examples/rag_eval_cookbook) include sample input/output JSON, an example script, and a quickstart notebook.

## Local Quickstart

This project is designed to be rebuilt locally on Windows PowerShell.

### Environment setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Minimum `.env` values:

```dotenv
SEC_EDGAR_USER_AGENT=Your Name your_email@example.com
LLM_PROVIDER=extractive
CHROMA_PERSIST_DIR=./data/indexes/chroma
```

### Full local SEC workflow

```powershell
python scripts/ingest_sec.py --tickers AAPL MSFT TSLA NVDA JPM --forms 10-K 10-Q --start-year 2022 --end-year 2024 --limit-per-company 8
python scripts/verify_dataset.py
python scripts/build_indexes.py
python scripts/verify_indexes.py
python scripts/query_answer.py "What are Apple's main risk factors?" --ticker AAPL --section "Risk Factors" --top-k 5
python scripts/run_evaluation.py
python scripts/verify_evaluation.py
```

### Streamlit locally

```powershell
python -m streamlit run app.py --server.port 8502
```

### Evaluation kit CLI

```powershell
python -m rag_eval_kit.cli `
  --input examples/rag_eval_cookbook/sample_eval_input.json `
  --output reports/rag_eval_kit_sample_output.json
```

See the [quickstart guide](docs/quickstart.md) for the full command sequence.

## Repository Layout

```text
app.py                      Streamlit entrypoint
api.py                      FastAPI entrypoint
rag_eval_kit/              Lightweight RAG evaluation and observability helpers
scripts/                    Ingestion, indexing, verification, and CLI commands
src/data/                   SEC ingestion, parsing, chunking
src/embeddings/             Dense and sparse indexing
src/retrieval/              Hybrid retrieval, reranking, confidence logic
src/answering/              Grounded answer generation
src/evaluation/             Evaluation harness and metrics
cookbooks/                  Developer-facing workflow guides
examples/                   Sample evaluation-kit inputs, outputs, and notebook
docs/                       Architecture, quickstart, demo, metrics, limitations
reports/                    Generated evaluation and project reports
tests/                      Unit and integration tests
```

## Known Limitations

- SEC filings are hard to parse perfectly across issuers and years.
- Financial tables are not deeply modeled as structured analytical objects.
- The hosted demo does not bundle the generated SEC artifacts or local indexes.
- LoRA is optional and not trained by default.
- Deterministic evaluation heuristics are useful for debugging, but they are not a perfect judge of answer quality.

See [known limitations](docs/known_limitations.md) for more detail.

## Testing

```powershell
python scripts/verify_project_docs.py
python -m pytest -q --basetemp=.pytest-tmp-readme-rag-eval-final
```

Core verification commands:

```powershell
python scripts/verify_dataset.py
python scripts/verify_indexes.py
python scripts/verify_retrieval.py
python scripts/verify_answering.py
python scripts/verify_evaluation.py
```

## Troubleshooting

### Missing indexes in the hosted app

That is expected for the public GitHub and Streamlit deployment. The large generated artifacts are intentionally excluded from version control. Use the local quickstart commands to rebuild the full pipeline.

### Pytest temp-folder locks on Windows

If pytest fails on a stale temp folder, rerun with a fresh base temp:

```powershell
python -m pytest -q --basetemp=.pytest-tmp-readme-rag-eval-final-run2
```
