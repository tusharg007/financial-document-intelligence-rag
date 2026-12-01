import json

import pytest

from src.answering.evidence import Candidate, Claim, EvidenceSpan, content_version, query_scopes, verify_claims
from src.answering.grounded_answer import GroundedAnswerer
from src.answering.verified import verified_answer
from src.evaluation.evaluator import DEFAULT_EVAL_PATH, load_evaluation_questions
from src.evaluation.gold import DEFAULT_GOLD_PATH, load_gold
from src.evaluation.judging import ExperimentConfig, ModelSpec, run_experiment
from src.llm.base import BaseLLM


QUOTE = "Strong competition from global businesses could adversely affect our financial results."
OTHER = "Our board approved an employee compensation plan that includes stock options."


def filing(quote=QUOTE, key="a", year=2024, ticker="AAPL"):
    return {
        "doc_id": key, "content": quote + " We report these statements in the annual filing.",
        "ticker": ticker, "fiscal_year": year, "fiscal_period": "FY", "form_type": "10-K",
        "source_url": "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl.htm",
        "accession_number": "0000320193-24-000123", "section": "Risk Factors",
        "company": "Apple", "filing_date": "2024-11-01",
    }


class Retriever:
    use_reranker = False

    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def retrieve(self, query, *, top_k, filters, use_reranker=False):
        self.calls.append((query, filters, use_reranker))
        return self.rows


class Provider(BaseLLM):
    name = "fake"

    def __init__(self, replies):
        self.replies = iter(replies)

    def health_check(self):
        return {"ok": True}

    def generate(self, messages, temperature=0.2, max_tokens=512):
        return {"text": next(self.replies), "provider": self.name, "model": "fake"}


def proposal(quote=QUOTE, ref="E1"):
    return json.dumps({"claims": [{"claim_id": "C1", "evidence_ids": [ref], "text": quote}]})


def test_same_filing_unrelated_span_and_fabricated_source_fail():
    row = filing(OTHER)
    span = EvidenceSpan(evidence_id="E1", doc_id="a", start=0, end=len(OTHER),
                        quote=OTHER, corpus_version=content_version(row["content"]))
    verified, findings = verify_claims(
        Candidate.model_validate_json(proposal()), {"E1": span}, {"a": row}, [{"ticker": "AAPL"}],
    )
    assert not verified and findings[0].code == "unsupported_claim"
    row["source_url"] = "https://www.sec.gov.example.com/filing"
    verified, findings = verify_claims(
        Candidate.model_validate_json(proposal(OTHER)), {"E1": span}, {"a": row}, [{}],
    )
    assert not verified and findings[0].code == "invalid_source"


@pytest.mark.parametrize("replies,expected", [
    ([proposal(ref="forged"), proposal()], "grounded_with_warnings"),
    ([proposal("Competition has no impact."), proposal("Competition has no impact.")], "insufficient_evidence"),
    (["{}", proposal()], "grounded_with_warnings"),
])
def test_bounded_repair(replies, expected):
    retriever = Retriever([filing()])
    result = verified_answer(GroundedAnswerer(retriever, Provider(replies)), "What competition risks does AAPL disclose?")
    assert result["grounding_status"] == expected
    assert len(retriever.calls) == 1
    assert result["telemetry"]["provider_calls"] <= 2
    assert "Competition has no impact." not in result["answer"]
    if result["claims"]:
        assert result["evidence"][0]["quote"] == QUOTE


def test_missing_provider_falls_back_and_wrong_year_stays_in_scope(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    retriever = Retriever([filing()])
    answerer = GroundedAnswerer(retriever)
    result = verified_answer(answerer, "What competition risks does AAPL disclose?", provider_name="groq")
    assert result["used_provider"] == "extractive"
    assert result["grounding_status"] == "grounded_with_warnings"
    result = verified_answer(answerer, "What competition risks did AAPL disclose in 2021?")
    assert result["grounding_status"] == "no_evidence"
    assert all(call[1]["fiscal_year"] == 2021 for call in retriever.calls[-2:])


def test_calculation_uses_two_scoped_operands():
    older = filing("Total revenue was $900 million for fiscal year 2023.", "old", 2023)
    newer = filing("Total revenue was $1.8 billion for fiscal year 2024.", "new", 2024)
    result = verified_answer(
        GroundedAnswerer(Retriever([older, newer])), "Calculate the percent change in AAPL revenue from 2023 to 2024.",
        provider_name="extractive",
    )
    assert "+100.00%" in result["answer"]
    assert len(result["evidence"]) == len(result["citations"]) == 2


def test_comparison_binds_and_cites_only_the_requested_issuer_year_pairs():
    question = "Compare Apple's 2022 revenue with Microsoft's 2024 revenue."
    scope = [{"ticker": "AAPL", "fiscal_year": 2022}, {"ticker": "MSFT", "fiscal_year": 2024}]
    assert query_scopes(question, None) == scope
    assert query_scopes("Compare AAPL FY2022 and MSFT FY2024 revenue.", None) == scope
    rows = [
        filing(f"Total revenue increased by {year - 2020}% during the reporting period.", f"{ticker}-{year}", year, ticker)
        for ticker in ("AAPL", "MSFT") for year in (2022, 2024)
    ]
    retriever = Retriever(rows)
    result = verified_answer(GroundedAnswerer(retriever), question, provider_name="extractive")
    assert [call[1] for call in retriever.calls] == scope
    assert {row["doc_id"] for row in result["citations"]} == {"AAPL-2022", "MSFT-2024"}
    assert result["grounding_status"] == "grounded"


def test_comparison_preserves_a_shared_year_but_declines_unclear_pairing():
    assert query_scopes("In 2024, compare Apple's revenue with Microsoft's revenue.", None) == [
        {"ticker": "AAPL", "fiscal_year": 2024}, {"ticker": "MSFT", "fiscal_year": 2024},
    ]
    retriever = Retriever([])
    result = verified_answer(GroundedAnswerer(retriever), "Compare Apple and Microsoft revenue in 2022 and 2024.",
                             provider_name="extractive")
    assert not retriever.calls and not result["claims"]
    assert result["grounding_status"] == "no_evidence"
    assert "clarify the filing scope" in result["answer"]


@pytest.mark.parametrize("question,field,values", [
    ("Compare Apple's Q1 2024 revenue with Microsoft's Q4 2024 revenue.", "fiscal_period", ("Q1", "Q4")),
    ("Compare Apple's 2024 10-K revenue with Microsoft's 2024 10-Q revenue.", "form_type", ("10-K", "10-Q")),
])
def test_comparison_only_retrieves_and_cites_each_issuers_requested_filing(question, field, values):
    expected = [
        {"ticker": ticker, "fiscal_year": 2024, field: value}
        for ticker, value in zip(("AAPL", "MSFT"), values)
    ]
    rows = []
    for ticker in ("AAPL", "MSFT"):
        for i, value in enumerate(values, 1):
            quote = f"Total revenue increased by {i + 2}% during the reporting period."
            rows.append({**filing(quote, f"{ticker}-{value}", 2024, ticker), field: value})
    assert query_scopes(question, None) == expected
    retriever = Retriever(rows)
    result = verified_answer(GroundedAnswerer(retriever), question, provider_name="extractive")
    assert [call[1] for call in retriever.calls] == expected
    assert {(row["ticker"], row[field]) for row in result["citations"]} == set(zip(("AAPL", "MSFT"), values))
    assert result["grounding_status"] == "grounded"


def test_comparison_binds_all_filing_qualifiers_at_once():
    question = "Compare Apple's first fiscal quarter FY2023 10-Q with Microsoft's Q4 FY2024 8-K."
    assert query_scopes(question, {"section": "Financial Statements"}) == [
        {"ticker": "AAPL", "fiscal_year": 2023, "fiscal_period": "Q1", "form_type": "10-Q",
         "section": "Financial Statements"},
        {"ticker": "MSFT", "fiscal_year": 2024, "fiscal_period": "Q4", "form_type": "8-K",
         "section": "Financial Statements"},
    ]
    assert query_scopes(question, {"form_type": "10-Q"}) == []
    assert query_scopes("In 2024, compare Apple's Q1 revenue with Microsoft's Q4 revenue.", None) == [
        {"ticker": "AAPL", "fiscal_year": 2024, "fiscal_period": "Q1"},
        {"ticker": "MSFT", "fiscal_year": 2024, "fiscal_period": "Q4"},
    ]


@pytest.mark.parametrize("question", [
    "Compare Apple's and Microsoft's 2024 revenue in Q1 and Q4.",
    "Compare Apple and Microsoft across the 2024 10-K and 10-Q.",
    "Compare Apple's Q1 2024 revenue with Microsoft's 2024 revenue.",
])
def test_comparison_does_not_guess_how_to_assign_filing_qualifiers(question):
    retriever = Retriever([])
    result = verified_answer(GroundedAnswerer(retriever), question, provider_name="extractive")
    assert not retriever.calls and not result["citations"]
    assert "clarify the filing scope" in result["answer"]


@pytest.mark.parametrize("question,missing", [
    ("Compare Apple's supply chain risks with Amazon's supply chain risks.", "Amazon"),
    ("Compare Amazon's supply chain risks with Apple's.", "Amazon"),
    ("What do Apple and Amazon say about supply chain risks?", "Amazon"),
    ("Compare AAPL, MSFT, AMZN on supply chain risks.", "AMZN"),
    ("Alphabet versus Amazon", "Alphabet"),
    ("apple vs amazon", "amazon"),
    ("compare apple revenue with amazon revenue", "amazon"),
])
def test_unindexed_comparison_side_abstains_before_retrieval(question, missing):
    retriever = Retriever([filing()])
    result = verified_answer(GroundedAnswerer(retriever), question, filters={"ticker": "AAPL"})
    assert not retriever.calls and result["telemetry"]["provider_calls"] == 0
    assert result["grounding_status"] == "no_evidence"
    assert not result["claims"] and not result["citations"]
    assert missing in result["answer"]
    assert "unresolved_comparison_issuer" in {item["code"] for item in result["findings"]}


def test_comparison_of_two_measures_is_not_a_missing_company():
    assert query_scopes("Compare Apple's international sales and warranty liabilities.", None) == [{"ticker": "AAPL"}]


def test_graph_api_and_cli_share_verified_answer(monkeypatch):
    import api
    from fastapi.testclient import TestClient
    from src.agents import langgraph_rag

    monkeypatch.setenv("SEC_VERIFIED_ANSWERS", "1")
    retriever = Retriever([filing()])
    monkeypatch.setattr(langgraph_rag, "get_retrieval_pipeline", lambda: retriever)
    graph = langgraph_rag.LangGraphRAG()
    monkeypatch.setattr(api, "get_langgraph_rag", lambda: graph)
    question = "What competition risks does AAPL disclose?"
    payload = {"question": question, "use_multi_query": False, "use_reranking": False}
    response = TestClient(api.app).post("/query", json=payload)
    assert response.status_code == 200
    cli = GroundedAnswerer(retriever).answer_question(question, provider_name="extractive")
    public = response.json()
    assert public["claims"] == cli["claims"]
    assert public["evidence"] == cli["evidence"]
    assert public["grounding_status"] == cli["grounding_status"] == "grounded"
    graph.verified_graph = None
    assert graph.run(**payload)["evidence"] == cli["evidence"]
    retriever.calls.clear()
    missing = TestClient(api.app).post("/query", json={**payload, "question": "Compare Apple's risks with Amazon's risks."})
    assert missing.status_code == 200
    assert missing.json()["grounding_status"] == "no_evidence"
    assert "Amazon" in missing.json()["answer"]
    assert not missing.json()["citations"] and not retriever.calls


def test_rerank_once_across_variants():
    retriever = Retriever([filing()])
    calls = []

    class Reranker:
        def rerank(self, question, docs, top_k):
            calls.append([row["doc_id"] for row in docs])
            return docs

    retriever.reranker = Reranker()
    answerer = GroundedAnswerer(retriever)
    question = "What competition risks does AAPL disclose?"
    enabled = verified_answer(answerer, question, reranking=True, multi_query=True, provider_name="extractive")
    disabled = verified_answer(answerer, question, reranking=False, multi_query=True, provider_name="extractive")
    assert calls == [["a"]]
    assert enabled["telemetry"]["rerank_calls"] == 1
    assert disabled["telemetry"]["rerank_calls"] == 0
    assert all(call[2] is False for call in retriever.calls)


def test_cited_single_sentence_below_top_k_is_resolvable():
    first = filing(OTHER, "unrelated")
    last = {**filing(key="relevant"), "content": "  " + QUOTE + "  "}
    result = verified_answer(GroundedAnswerer(Retriever([first, last])),
                             "What competition risks does AAPL disclose?", top_k=1,
                             provider_name="extractive")
    span, = result["evidence"]
    assert [row["doc_id"] for row in result["retrieval_results"]] == ["unrelated"]
    context, = result["additional_cited_contexts"]
    assert context["doc_id"] == span["doc_id"] == result["citations"][0]["doc_id"] == "relevant"
    assert context["content"][span["start"]:span["end"]] == QUOTE
    last["content"] = QUOTE.rstrip(".")
    assert not verified_answer(GroundedAnswerer(Retriever([last])), "AAPL competition risks",
                               provider_name="extractive")["claims"]


@pytest.mark.parametrize("filters", [{"ticker": "MSFT"}, {"fiscal_year": 2023}, {"form_type": "10-Q"}])
def test_contradictory_filters_do_not_silently_change_the_question(filters):
    retriever = Retriever([filing()])
    result = verified_answer(GroundedAnswerer(retriever), "AAPL competition risks in the 2024 10-K",
                             filters=filters, provider_name="extractive")
    assert not retriever.calls and not result["claims"]
    assert "conflicting_query_scope" in result["warnings"]


@pytest.mark.parametrize("period", ["Q1", "first fiscal quarter", "1998"])
def test_annual_filing_does_not_support_other_periods(period):
    result = verified_answer(GroundedAnswerer(Retriever([filing()])),
                             f"What competition risks did AAPL report in {period}?", provider_name="extractive")
    assert not result["claims"]


def test_unresolved_opposite_disclosures_are_not_published():
    positive = filing()
    negative = filing(QUOTE.replace("could adversely", "could not adversely"), key="negative")
    result = verified_answer(GroundedAnswerer(Retriever([positive, negative])), "AAPL competition risks",
                             provider_name="extractive")
    assert result["grounding_status"] == "insufficient_evidence" and not result["citations"]
    assert "conflicting_disclosures" in result["warnings"]


def test_gold_file_cannot_silently_omit_a_question(tmp_path):
    truncated = tmp_path / "gold.jsonl"
    truncated.write_text(DEFAULT_GOLD_PATH.read_text(encoding="utf-8").splitlines()[0], encoding="utf-8")
    with pytest.raises(ValueError, match="Missing gold cases"):
        load_gold(truncated, load_evaluation_questions(DEFAULT_EVAL_PATH))


def test_judge_cannot_verify_calculation_using_only_one_operand():
    from types import SimpleNamespace
    from src.evaluation.judging import judge_candidate

    rows = [filing("Total revenue was $900 million for fiscal year 2023.", "old", 2023),
            filing("Total revenue was $1.8 billion for fiscal year 2024.", "new", 2024)]
    question = "Calculate the percent change in AAPL revenue from 2023 to 2024."
    result = verified_answer(GroundedAnswerer(Retriever(rows)), question, provider_name="extractive")
    judge = Provider([json.dumps({
        "claims": [{"claim_id": "C1", "support": "supported", "evidence_ids": ["E1"],
                    "reason_code": "one_operand", "reason": "Only checked one year."}],
        "covered_fact_ids": [], "numeric_correct": True, "appropriate_abstention": False,
    })])
    judge.timeout = 1
    gold = SimpleNamespace(facts=[], abstention_reason="", unacceptable_errors=[])
    with pytest.raises(ValueError, match="incomplete IDs"):
        judge_candidate(judge, question, result, gold)


def test_frozen_evaluation_models_and_invalid_or_disagreeing_judges(tmp_path, monkeypatch, capsys):
    items = load_evaluation_questions(DEFAULT_EVAL_PATH)
    gold = load_gold(DEFAULT_GOLD_PATH, items)
    config = ExperimentConfig(
        generators=[ModelSpec(provider="groq", model=f"generator-{i}", input_per_million_usd=1.0,
                              output_per_million_usd=1.0) for i in range(2)],
        judges=[ModelSpec(provider="groq", model=f"judge-{i}", input_per_million_usd=1.0,
                         output_per_million_usd=1.0) for i in range(3)],
        max_spend_usd=1.0, rates_as_of="2026-12-01",
    )

    class FakeModel(Provider):
        def __init__(self, model):
            self.model = model

        def generate_bounded(self, messages, **kwargs):
            if self.model.startswith("generator"):
                text = proposal()
            elif self.model == "judge-2":
                text = "invalid JSON"
            else:
                text = json.dumps({
                    "claims": [{"claim_id": "C1", "support": "supported" if self.model == "judge-0" else "unsupported",
                                "evidence_ids": ["E1"], "reason_code": "agreement_test", "reason": "Test verdict."}],
                    "covered_fact_ids": [], "numeric_correct": None, "appropriate_abstention": True,
                })
            return {"text": text, "model": self.model, "provider": self.name,
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    retriever = Retriever([filing()])
    report = run_experiment(items[:1], gold, config, GroundedAnswerer(retriever),
                            adapter_factory=lambda spec: FakeModel(spec.model))
    assert len(retriever.calls) == 1
    assert len(report["disagreements"]) == 3
    assert sum(row["status"] == "invalid_or_failed_judge" for row in report["cases"]) == 3
    assert report["cost"]["judging"]["known_usd"] > 0
    from scripts.run_evaluation import main

    frozen = tmp_path / "run.json"
    frozen.write_text(json.dumps(report), encoding="utf-8")
    packets = tmp_path / "blinded.jsonl"
    monkeypatch.setattr("sys.argv", ["run_evaluation", "--replay-experiment", str(frozen),
                                     "--review-packets-output", str(packets)])
    main()
    rows = [json.loads(line) for line in packets.read_text(encoding="utf-8").splitlines()]
    assert rows and all("generator" not in row and "judge" not in row for row in rows)
    row = rows[0]
    assert row["packet"]["answer"] and row["packet"]["evidence"][0]["source_url"].startswith("https://www.sec.gov/")
    labels = tmp_path / "labels.jsonl"
    labels.write_text(json.dumps({
        "candidate_digest": row["candidate_digest"], "reviewer": "synthetic-test",
        "support_by_claim": {"C1": "contradicted"}, "appropriate_abstention": False,
    }), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["run_evaluation", "--replay-experiment", str(frozen),
                                     "--human-reviews", str(labels)])
    main()
    calibration = json.loads(capsys.readouterr().out)
    assert calibration["judge-0"]["false_accept"] > 0
    assert calibration["judge-1"]["false_accept"] == 0
    assert calibration["judge-2"]["reviewed_candidates"] == 0
    assert len(retriever.calls) == 1
    report["review_packets"][row["candidate_digest"]]["packet"]["answer"] = "Edited after review."
    frozen.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown or changed review packet"):
        main()
    rejected_export = tmp_path / "rejected.jsonl"
    monkeypatch.setattr("sys.argv", ["run_evaluation", "--replay-experiment", str(frozen),
                                     "--review-packets-output", str(rejected_export)])
    with pytest.raises(ValueError, match="Unknown or changed review packet"):
        main()
    assert not rejected_export.exists()
