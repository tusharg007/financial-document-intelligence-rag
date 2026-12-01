# Verified answer release validation

Keep `SEC_VERIFIED_ANSWERS` opt-in until the gates pass. Work on the current branch. The existing 18 questions are development cases, including those previously labeled holdout.

## Freeze before evaluation

Record the clean Git revision, questions/labels and corpus SHA-256, dense index and BM25 hashes, machine and hardware, pinned embedding and reranking model revisions, two independent generator IDs, two distinct judge IDs, generation settings, dated rates, and opt-in spend limit. Record the absolute warm p95 limit and local/live costs separately. The machine, models, reviewers, absolute limit, and spend limit are not yet approved. Pin model snapshots explicitly when building and querying; a mutable model alias does not identify the weights.

Proposed pass criteria: every published verified citation resolves to its original chunk, offsets, and SEC URL; zero observed critical unsupported, wrong-issuer, wrong-period or wrong-unit claims; all mandatory abstentions pass; verified required-fact coverage is at least legacy coverage; verified warm p95 is no more than 1.20 times legacy p95 and below the agreed absolute limit on the same stack; no budget breach. Report denominators and unknown costs rather than treating them as zero.

## Separate production-model index

Use the project Python on the target machine. Point both commands at the same pinned model snapshots. Pre-stage the intended model weights in that environment to run offline.

```powershell
$embedding = '<pinned embedding snapshot path>'
$reranker = '<pinned cross-encoder snapshot path>'
$releaseIndex = (Join-Path $PWD 'data/indexes/chroma-release').ToString()
./.venv/Scripts/python.exe scripts/build_release_dense_index.py --output $releaseIndex --model $embedding
$env:CHROMA_PERSIST_DIR = $releaseIndex
$env:EMBEDDING_MODEL_ID = $embedding
$env:RERANKER_MODEL_ID = $reranker
$env:RERANKER_MODE = ''
$env:DISABLE_RERANKER_MODEL_LOADING = ''
$env:SEC_RETRIEVAL_CACHE = '0'
./.venv/Scripts/python.exe scripts/verify_indexes.py --chroma-dir $releaseIndex --require-complete
./.venv/Scripts/python.exe scripts/benchmark_grounding.py --repeats 7 --with-cold --require-model-stack $embedding $reranker --absolute-p95-ms <agreed-ms> --output .tmp/release_model_latency.json
```

Replace the absolute-latency placeholder before running. The build only accepts a fresh, separate directory and refuses to index fallback vectors. It publishes a completion marker atomically after verifying the exact document IDs against the parquet and checking that the corpus did not change. Strict verification rechecks the selected collection against the marker and parquet; matching counts alone are not enough. Strict benchmarking also rejects unknown provenance, embedding/corpus mismatches, missing backends, and lexical reranker fallback. Strict mode requires 100 or more warm requests per path; seven passes of 18 cases give 108 after warm-up. It reports cold first-answer timing separately, excluding interpreter launch and imports. A latency-gate failure writes the scorecard and exits nonzero. The local benchmark uses extractive answering, not provider latency or live-provider cost. Restore the original environment after the run.

Ordinary queries use BM25 with a warning if the dense index is unmarked. When you know how an older index was built, set `SEC_LEGACY_DENSE_BACKEND=stable_hash` or `SEC_LEGACY_DENSE_BACKEND=sentence_transformers:<model>` before starting the app; the transformer model must match `EMBEDDING_MODEL_ID`. The override never permits writes or satisfies strict release verification. Tagged hash indexes always use hash queries, even if transformer weights are installed.

Strict benchmarking also requires BM25 to load successfully and verifies its document IDs against the parquet. A healthy BM25 query can return no matches without failing the run. Metadata filtering limits the documents eligible for BM25 ranking before top-K is applied. For multi-year issuer comparisons, spell out each pair, for example "Compare Apple's 2022 revenue with Microsoft's 2024 revenue." Unclear pairings require clarification instead of expanding to every issuer-year combination.

## Live development and human calibration

After approval, prepare a private experiment config with the exact four model IDs and dated rates using the format in [Verified SEC answer workflow](verified_sec_workflow.md). Set a provider-side cap where available in addition to the experiment reservation budget. A reservation is an estimate, not a provider billing guarantee. Keep keys in environment variables. Run one development experiment and preserve the resulting report:

```powershell
./.venv/Scripts/python.exe scripts/run_evaluation.py --experiment .tmp/approved-experiment.json --split development --experiment-output .tmp/live-development.json
./.venv/Scripts/python.exe scripts/run_evaluation.py --replay-experiment .tmp/live-development.json --review-packets-output .tmp/blinded-review.jsonl
./.venv/Scripts/python.exe scripts/run_evaluation.py --replay-experiment .tmp/live-development.json --human-reviews .tmp/adjudicated-labels.jsonl
```

Give reviewers only the blinded packets. Replay validates every packet digest before producing any export, even when no labels have been submitted yet. Each label record contains `candidate_digest`, `reviewer`, and `support_by_claim` (supported, unsupported or contradicted by claim ID). Optional `covered_fact_ids`, `numeric_correct`, and `appropriate_abstention` score the corresponding rubric dimensions. Submit one adjudicated record per digest. Review examples of wrong issuer, period, unit, unsupported answers, and honest abstention; add a separate offline challenge set when live outputs lack negatives. Have a second reviewer adjudicate numerical disputes and disagreements. Counts are per scored verdict on reviewed candidates, not per unique question. A judge that accepts a critical error cannot certify rollout.

## Blind run and decision

An independent reviewer prepares 30-40 new case families against the frozen corpus, resolving the exact anchors or documenting why each no-answer case is unanswerable. Include comparisons, time scope, unsupported topics, conflicting disclosures, and unit-sensitive calculations. Keep the dataset and answer key outside the shared worktree until the candidate and criteria are frozen. The reviewer runs baseline and verified on the same artifacts, scores required facts and critical errors from the actual outputs, and publishes counts, paired latency and spend, and the promote or remain-opt-in decision. Fixes after unblinding invalidate that set as a future blind release gate.

## Local evidence so far

After the review fixes, 105 offline tests passed. The working Chroma index matched all 20,397 parquet document IDs, and fresh BM25 reload also returned 20,397 documents. FastAPI and Streamlit smoke checks passed with BM25-only retrieval and no Groq key. A read-only spot check matched 16 stored vectors to the hash implementation and confirmed that the explicit legacy hash override works without loading a model. Strict mode still rejected the unmarked index.

After the retrieval and comparison fixes, 109 offline tests passed. The real BM25 query `revenue` filtered to Apple FY2023 returned all 15 requested results, up from zero. The verified comparison cited Apple FY2022 and Microsoft FY2024 only. The reviewed 18-case evaluation verifier passed in BM25 fallback mode. Neither the working corpus nor its indexes was rebuilt.

A previous offline run used the unmarked 20,397-document working index with hash embeddings, lexical reranking, extractive generation and retrieval caching disabled. The strict model benchmark rejected that index as intended. These are historical compatibility-mode measurements:

| Path | Legacy warm p95 | Verified warm p95 | Change |
| --- | ---: | ---: | ---: |
| CLI | 488.50 ms | 592.47 ms | +21.3% |
| Graph | 501.71 ms | 641.41 ms | +27.8% |

Each warm row used 108 serial requests per mode. Two first-answer samples per mode ranged from 2.95 to 3.60 seconds overall. The local detail is in `.tmp/release_latency_fallback.json`. Both warm comparisons miss the proposed 20% threshold in this fallback run; neither measures production-model performance. No live model calls, independent human calibration, or blind release evaluation have run.
