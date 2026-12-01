"""Run SEC retrieval and grounded-answer evaluation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.evaluator import (
    DEFAULT_COMPARISON_PATH,
    DEFAULT_EVAL_PATH,
    DEFAULT_RESULTS_PATH,
    DEFAULT_SUMMARY_PATH,
    run_evaluation,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SEC evaluation harness.")
    parser.add_argument("--dataset", default=str(DEFAULT_EVAL_PATH))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS_PATH))
    parser.add_argument("--summary", default=str(DEFAULT_SUMMARY_PATH))
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--provider", default="extractive")
    parser.add_argument("--experiment", type=Path, help="Opt-in JSON configuration for paid model judging.")
    parser.add_argument("--experiment-output", type=Path, default=Path(".tmp/judged_evaluation.json"))
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--human-reviews", type=Path, help="JSONL claim labels for development calibration.")
    parser.add_argument("--replay-experiment", type=Path, help="Read a frozen report without making provider calls.")
    parser.add_argument("--review-packets-output", type=Path, help="Export blinded reviewer packets during replay.")
    parser.add_argument("--split", choices=["development", "holdout"], default="development")
    args = parser.parse_args()

    if args.replay_experiment:
        from src.evaluation.judging import HumanReview, calibrate_frozen

        if args.experiment or not (args.human_reviews or args.review_packets_output):
            parser.error("Replay cannot run a live experiment and requires a reviewer input or output path.")
        report = json.loads(args.replay_experiment.read_text(encoding="utf-8"))
        reviews = [
            HumanReview.model_validate_json(line)
            for line in (args.human_reviews.read_text(encoding="utf-8").splitlines() if args.human_reviews else [])
            if line.strip()
        ]
        calibration = calibrate_frozen(report, reviews)
        if args.review_packets_output:
            args.review_packets_output.parent.mkdir(parents=True, exist_ok=True)
            with args.review_packets_output.open("x", encoding="utf-8") as output:
                for digest, row in sorted(report["review_packets"].items()):
                    output.write(json.dumps({"candidate_digest": digest, **row}) + "\n")
        if args.human_reviews:
            print(json.dumps(calibration, indent=2))
        return

    if args.human_reviews or args.review_packets_output:
        parser.error("Reviewer inputs and exports require --replay-experiment, not a fresh run.")
    if args.experiment:
        from src.answering.grounded_answer import get_grounded_answerer
        from src.evaluation.evaluator import load_evaluation_questions
        from src.evaluation.gold import DEFAULT_GOLD_PATH, load_gold
        from src.evaluation.judging import ExperimentConfig, run_experiment

        config = ExperimentConfig.model_validate_json(args.experiment.read_text(encoding="utf-8"))
        questions = load_evaluation_questions(args.dataset)
        gold = load_gold(args.gold or DEFAULT_GOLD_PATH, questions)
        if args.experiment_output.exists():
            parser.error("Experiment output already exists; choose a new path to preserve the frozen run.")
        report = run_experiment(questions, gold, config, get_grounded_answerer(), split=args.split)
        args.experiment_output.parent.mkdir(parents=True, exist_ok=True)
        args.experiment_output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"summary": report["summary"], "cost": report["cost"],
                          "report": str(args.experiment_output)}, indent=2))
        return

    comparison = args.comparison or (
        DEFAULT_COMPARISON_PATH if Path(args.results) == DEFAULT_RESULTS_PATH
        else Path(args.results).with_name(f"{Path(args.results).stem}_comparison.md")
    )
    evaluation = run_evaluation(
        dataset_path=args.dataset,
        results_path=args.results,
        summary_path=args.summary,
        comparison_path=comparison,
        top_k=args.top_k,
        provider_name=args.provider,
        gold_path=args.gold,
    )
    metrics = evaluation["summary"]["metrics"]
    compact = {
        "questions": evaluation["summary"]["question_count"],
        "answerable": evaluation["summary"]["answerable_count"],
        "no_answer": evaluation["summary"]["no_answer_count"],
        "keyword_hit_rate": round(metrics["keyword_hit_rate"], 4),
        "citation_coverage": round(metrics["citation_coverage"], 4),
        "source_url_coverage": round(metrics["source_url_coverage"], 4),
        "weak_evidence_rate": round(metrics["weak_evidence_rate"], 4),
        "no_answer_handling": round(metrics["no_answer_handling"], 4),
        "latency_ms_avg": round(metrics["latency_ms_avg"], 2),
        "results_path": str(Path(args.results)),
        "summary_path": str(Path(args.summary)),
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
