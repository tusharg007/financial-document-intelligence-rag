# Verified SEC answer workflow

Set `SEC_VERIFIED_ANSWERS=1` before starting Streamlit, FastAPI or the answer CLI. The flag selects the same evidence workflow across those entry points. Set it to `0` and restart to roll back.

```powershell
$env:SEC_VERIFIED_ANSWERS = "1"
./.venv/Scripts/python.exe -m streamlit run app.py --server.port 8502
```

The workflow presents exact filing extracts or a reproducible calculation from two cited, comparable annual revenue totals. An LLM can select the most relevant extracts through structured JSON. The verifier checks source IDs, original text offsets, SEC accession URLs, issuer, form and year before rendering a citation. A request can make one correction attempt. Insufficient evidence returns an abstention. A missing Groq key, transport failure or invalid JSON can fall back to extractive answering. Free-form paraphrases need an independently validated entailment check before they can be published.

Retrieval keeps Chroma, BM25 and the existing quality scoring. It reranks the combined candidates once when enabled. Optional `SEC_RETRIEVAL_CACHE=1` enables a bounded 60-second process cache for candidate retrieval keyed by configuration, filters and local index file versions. The answer deadline is cooperative around local retrieval and reranking. Remote calls receive the remaining time as a transport timeout.

## Reproduce the local checks

```powershell
$env:RERANKER_MODE = "fallback"
$env:SEC_VERIFIED_ANSWERS = "1"
./.venv/Scripts/python.exe scripts/verify_grounding_runtime.py
./.venv/Scripts/python.exe scripts/verify_evaluation.py --gold data/evaluation/sec_gold_v1.jsonl --results .tmp/candidate_results.json --summary .tmp/candidate_summary.md
./.venv/Scripts/python.exe scripts/benchmark_grounding.py --with-cold
./.venv/Scripts/python.exe -m pytest -q --basetemp=.pytest-tmp-grounding
```

The benchmark checks quote and accession anchors against the local chunks and preserves per-case answers and timings in `.tmp/grounding_benchmark.json`. It records the corpus and index fingerprints and compares legacy and verified entry points without overwriting the existing reports. Exact gold quote hits measure retrieval and extraction of the reference passage. Relevant alternative passages can receive credit in the rubric-based evaluation.

The verified snapshot had 5 companies, 40 filings, and 20,397 chunks in each index. The gold set contains 18 cases and 19 positive anchors. Nvidia's cash dividend disclosure in accession `0001045810-24-000029` invalidates the legacy no-answer label for `sec-eval-018` on this snapshot. The companion gold set records the disclosure while the legacy evaluation remains reproducible with the flag off. The 2021 Apple and JPMorgan bitcoin-mining cases remain abstention cases.

## Local scorecard

All 19 gold anchors resolved against both the indexed chunks and the original downloaded filings. Each verified entry point returned 15 of 19 exact reference passages on the benchmark, with zero invalid citation URLs. The reviewed verifier reported 2 of 2 honest abstentions, 0.611 keyword hit rate and 0.889 citation coverage across the 18 cases. The two abstentions account for the cases without citations. A gold passage hit is a narrower measure than relevance or human judgment.

| Path | Warm p50 | Warm p95 | Cold first-query range |
| --- | ---: | ---: | ---: |
| Legacy CLI | 144 ms | 201 ms | 2.92 to 3.26 s |
| Verified CLI | 110 ms | 275 ms | 2.75 to 4.44 s |
| Legacy graph | 82 ms | 233 ms | 3.18 to 3.22 s |
| Verified graph | 110 ms | 257 ms | 2.75 to 3.03 s |

The run used the deterministic hash embedding and lexical reranking fallbacks. Each cold range comes from two fresh processes. The measured rise in warm p95 is one reason to keep the feature opt-in. FastAPI and Streamlit smoke checks passed, including the missing-Groq-key path. No live provider spend was incurred in these checks.

## Opt-in multi-model evaluation

Run `scripts/run_evaluation.py --experiment <config.json> --split development` with the project's Python. The config has `generators` and `judges` arrays of at least two distinct model specs each, `max_spend_usd`, `rates_as_of` in YYYY-MM-DD format, and optional `timeout_seconds` and `seed`. Each spec contains `provider` (groq or huggingface), the actual `model` ID, and `input_per_million_usd` and `output_per_million_usd`. Supply provider credentials using the existing environment variables. Use current rates from the configured providers. JSON reports default to `.tmp/judged_evaluation.json`.

The experiment freezes retrieval per question, includes the extractive baseline, and sends anonymized candidates to the judges. It reports per-model denominators, invalid responses, skipped calls, paired recall deltas and disagreements. Generation and judging costs are reported separately. When token usage is unavailable, the report retains the call's reservation and leaves actual cost unknown.

For calibration, export the frozen development packets with `--replay-experiment <report.json> --review-packets-output <packets.jsonl>`. After independent review, use `--replay-experiment <report.json> --human-reviews <labels.jsonl>` to replay calibration without new calls. See the [release validation runbook](release_validation.md) for label format and release gates. The original holdout has already been seen and does not count as blind release evidence.

Local tests exercise fake generators and independent judges. Live model runs, independent human adjudication, and a release latency target are pending. Use the feature flag for local acceptance while those checks are outstanding.

## Implementation audit

The verified workflow now accepts a complete final sentence without requiring a following sentence. It rejects conflicts between explicit question scope and filters, and requires matching fiscal-quarter metadata for explicit quarter questions. Missing quarter metadata is not treated as a match. Contradictory extracts differing by direct negation in the same issuer, form and reporting period are withheld; this is a narrow rule, not a general semantic contradiction detector.

The top-K response still contains the original ranked chunks. When the verifier cites a chunk from deeper in the candidate pool, `additional_cited_contexts` supplies its original text separately so clients can resolve its offsets without changing retrieval metrics. The gold loader rejects omitted cases, a supported arithmetic verdict must cite both operands, and a caution in the warnings field cannot turn a confident answer into a correct abstention.

The offline audit used the 20,397-document indexes. Both evaluation modes passed: 2/2 reviewed abstentions and 3/3 under the legacy labels. The reviewed run retained 0.611 keyword hit rate and 0.889 citation and URL coverage across all 18 cases, including abstentions. Both verified paths hit 15/19 exact anchors with zero invalid citation URLs. In a paired warm run, p95 was 270 ms versus 206 ms for the CLI and 257 ms versus 241 ms for the graph (verified versus legacy). These short local runs are not a production latency guarantee.

Before default rollout, validate live generators and judges with an explicit budget, independently adjudicate disagreements and numeric cases, and benchmark the intended model backends against an agreed latency target. The existing 18 cases have been replayed during development; use new, unseen cases for a blind release estimate.
