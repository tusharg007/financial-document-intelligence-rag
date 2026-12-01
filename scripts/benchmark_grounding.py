"""Compare the legacy and verified CLI/graph paths on the same SEC snapshot."""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from statistics import median, quantiles

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import PROJECT_ROOT
from src.agents.langgraph_rag import get_langgraph_rag
from src.answering.evidence import valid_sec_source
from src.answering.grounded_answer import get_grounded_answerer
from src.data.chunking import load_chunks
from src.evaluation.evaluator import DEFAULT_EVAL_PATH, _honest_no_answer, load_evaluation_questions
from src.evaluation.gold import DEFAULT_GOLD_PATH, load_gold, unresolved_anchors
from src.embeddings.dense_embedder import HASH_IDENTITY
from src.indexing.provenance import chunk_ids, fingerprint, verify_completion


def stats(values):
    return {"samples": len(values), "p50": round(median(values), 2),
            "p95": round(quantiles(values, n=100, method="inclusive")[94], 2) if len(values) > 1 else values[0]}


def quote_matches(fact, span, citations):
    return fact.quote in span["quote"] and any(
        row.get("doc_id") == span["doc_id"] and row.get("accession_number") == fact.accession_number
        for row in citations
    )


def run_case(path, item, provider):
    filters = item.get("filters")
    if path == "graph":
        result = get_langgraph_rag().run(
            item["question"], filters=filters, llm_provider=provider, debug=True, use_multi_query=False,
        )
        if "grounding_status" not in result:
            result["grounding_status"] = "insufficient_evidence" if result["refusal"] else "grounded"
        result["latency_ms"] = 1000 * result["latency"]
    else:
        result = get_grounded_answerer().answer_question(item["question"], filters=filters, provider_name=provider)
    return result


def check_model_stack(pipeline, embedding_model, reranker_model, expected_ids):
    collection = pipeline.dense.collection
    if collection is None or not collection.count():
        raise RuntimeError("Production benchmark requires a non-empty dense index.")
    identity = pipeline.dense.check_provenance(expected_identity=f"sentence_transformers:{embedding_model}")
    verify_completion(pipeline.dense.persist_dir, collection, pipeline.dense.corpus_sha256, identity, expected_ids)
    if pipeline.reranker.model_name != reranker_model or pipeline.reranker.model is None:
        raise RuntimeError(f"Expected cross-encoder {reranker_model!r}; an absent or fallback reranker is not valid.")
    pipeline.require_sparse_index()
    if chunk_ids(pipeline.sparse.documents) != expected_ids:
        raise ValueError("BM25 index document IDs do not match chunks.parquet.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".tmp/grounding_benchmark.json"))
    parser.add_argument("--repeats", type=int, choices=range(2, 11), default=2)
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD_PATH)
    parser.add_argument("--with-cold", action="store_true", help="Measure the same first query in fresh processes.")
    parser.add_argument("--cold-path", choices=["cli", "graph"], help=argparse.SUPPRESS)
    parser.add_argument("--require-model-stack", nargs=2, metavar=("EMBEDDING_MODEL", "RERANKER_MODEL"))
    parser.add_argument("--absolute-p95-ms", type=float, help="Pre-agreed end-to-end limit for the local path.")
    parser.add_argument("--max-p95-ratio", type=float, default=1.2)
    args = parser.parse_args()
    questions = load_evaluation_questions(DEFAULT_EVAL_PATH)
    pipeline = get_grounded_answerer().retriever
    source = PROJECT_ROOT / "data/processed/chunks.parquet"
    chunks = None
    if args.require_model_stack:
        if not (Path(pipeline.dense.persist_dir) / "chroma.sqlite3").is_file():
            parser.exit(1, "Model benchmark preflight failed: the configured dense index does not exist.\n")
        pipeline.require_both_backends = True
        pipeline.dense.require_provenance = True
        if not args.cold_path:
            if len(questions) * (args.repeats - 1) < 100:
                parser.error("Strict model benchmarks require at least 100 warm requests per path; use --repeats 7 or higher.")
            if not (args.absolute_p95_ms and 0 < args.absolute_p95_ms < float("inf")
                    and 0 < args.max_p95_ratio < float("inf")):
                parser.error("Strict model benchmarks require positive, finite latency thresholds.")
            try:
                pipeline.dense.corpus_sha256 = fingerprint(source)
                chunks = load_chunks(source)
                check_model_stack(pipeline, *args.require_model_stack, chunk_ids(chunks))
            except (OSError, ValueError, RuntimeError) as exc:
                parser.exit(1, f"Model benchmark preflight failed: {exc}\n")
        else:
            pipeline.dense.corpus_sha256 = fingerprint(source)
    if args.cold_path:
        started = time.perf_counter()
        run_case(args.cold_path, questions[0], "extractive")
        elapsed = (time.perf_counter() - started) * 1000
        if args.require_model_stack:
            check_model_stack(pipeline, *args.require_model_stack, chunk_ids(load_chunks(source)))
        print(elapsed)
        return
    gold = load_gold(args.gold, questions)
    if chunks is None:
        chunks = load_chunks(source)
    missing = unresolved_anchors(gold, chunks)
    if missing:
        raise SystemExit(f"Unresolved gold anchors: {', '.join(missing)}")
    rows = []
    for path in ("cli", "graph"):
        for repeat in range(args.repeats):
            for enabled in ("0", "1") if repeat % 2 == 0 else ("1", "0"):
                os.environ["SEC_VERIFIED_ANSWERS"] = enabled
                for item in questions:
                    started = time.perf_counter()
                    result = run_case(path, item, "extractive")
                    wall_ms = (time.perf_counter() - started) * 1000
                    references = gold.get(item["id"])
                    evidence = result.get("evidence", [])
                    rows.append({
                        "path": path, "verified": enabled == "1", "repeat": repeat, "id": item["id"],
                        "question": item["question"], "status": result["grounding_status"], "answer": result["answer"],
                        "cited_files": sorted({source["source_url"] for source in result["citations"] if source.get("source_url")}),
                        "invalid_source_count": sum(not valid_sec_source(row) for row in result["citations"]),
                        "abstains": (_honest_no_answer(result)
                                     if references and not references.facts else None),
                        "gold_quote_hits": sum(
                            any(quote_matches(fact, span, result["citations"]) for span in evidence)
                            for fact in references.facts
                        ) if references and references.facts and enabled == "1" else None,
                        "gold_fact_count": len(references.facts) if references and references.facts else None,
                        "latency_ms": round(wall_ms, 2), "answer_latency_ms": result["latency_ms"],
                        "telemetry": result.get("telemetry"),
                    })
    grouped = {}
    for row in rows:
        group = f"{row['path']}:{'verified' if row['verified'] else 'legacy'}"
        grouped.setdefault(group, []).append(row)
    pairs = {(row["path"], row["verified"], row["id"]): row for row in rows if row["repeat"] == 0}
    dense_dir = Path(pipeline.dense.persist_dir).resolve()
    collection = pipeline.dense.collection
    active_backend = pipeline.dense.embedding_backend
    identity = {
        "stable_hash": HASH_IDENTITY,
        "sentence_transformers": f"sentence_transformers:{pipeline.dense.model_name}",
    }.get(active_backend)
    report = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "dirty_worktree": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=PROJECT_ROOT)),
        "python": platform.python_version(), "platform": platform.platform(), "logical_cpus": os.cpu_count(),
        "embedding_backend": pipeline.dense.embedding_backend,
        "embedding_identity": identity,
        "legacy_embedding_backend_override": pipeline.dense.legacy_backend or None,
        "collection_metadata": collection.metadata if collection is not None else None,
        "reranker_mode": os.getenv("RERANKER_MODE"),
        "reranker_identity": pipeline.reranker.model_name if pipeline.reranker.model is not None else "lexical",
        "require_model_stack": args.require_model_stack,
        "provider": "extractive", "provider_cost_usd": 0.0,
        "retrieval_cache": os.getenv("SEC_RETRIEVAL_CACHE", "0"),
        "dense_index_dir": str(dense_dir), "dense_collection": pipeline.dense.collection_name,
        "dense_index_sha256": {str(path.relative_to(dense_dir)): fingerprint(path)
                               for path in sorted(dense_dir.rglob("*")) if path.is_file()},
        "artifact_sha256": {str(path.relative_to(PROJECT_ROOT)): fingerprint(path)
                            for pattern in ("data/processed/chunks.parquet", "data/indexes/bm25/*")
                            for path in PROJECT_ROOT.glob(pattern) if path.is_file()},
        "question_count": len(questions), "gold_cases": len(gold),
        "warm_latency_ms": {group: stats([row["latency_ms"] for row in group_rows if row["repeat"] > 0])
                            for group, group_rows in grouped.items()},
        "legacy_cli_graph_disagreements": [
            item["id"] for item in questions
            if (pairs["cli", False, item["id"]]["status"], pairs["cli", False, item["id"]]["cited_files"])
            != (pairs["graph", False, item["id"]]["status"], pairs["graph", False, item["id"]]["cited_files"])
        ],
        "cases": rows,
    }
    report["latency_gates"] = {}
    if args.absolute_p95_ms is not None:
        for path in ("cli", "graph"):
            measured = report["warm_latency_ms"]
            verified, legacy = (measured[f"{path}:{mode}"]["p95"] for mode in ("verified", "legacy"))
            report["latency_gates"][path] = {
                "relative_limit": args.max_p95_ratio, "absolute_limit_ms": args.absolute_p95_ms,
                "passed": verified <= min(legacy * args.max_p95_ratio, args.absolute_p95_ms),
            }
    if args.with_cold:
        report["cold_first_query_ms"] = {}
        for path in ("cli", "graph"):
            for enabled in ("0", "1"):
                environment = {**os.environ, "SEC_VERIFIED_ANSWERS": enabled}
                command = [sys.executable, __file__, "--cold-path", path]
                if args.require_model_stack:
                    command.extend(("--require-model-stack", *args.require_model_stack))
                values = [
                    float(subprocess.check_output(
                        command, env=environment, text=True,
                        stderr=subprocess.DEVNULL,
                    ).strip().splitlines()[-1])
                    for _ in range(2)
                ]
                report["cold_first_query_ms"][f"{path}:{'verified' if enabled == '1' else 'legacy'}"] = {
                    **stats(values), "values_ms": values,
                }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("question_count", "gold_cases", "warm_latency_ms")}, indent=2))
    print(f"Report: {args.output}")
    if any(not gate["passed"] for gate in report["latency_gates"].values()):
        raise SystemExit("One or more latency gates failed; see the benchmark report.")


if __name__ == "__main__":
    main()
