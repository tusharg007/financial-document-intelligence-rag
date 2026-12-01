"""Reviewed SEC labels and exact corpus anchor validation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import Field

from config.settings import PROJECT_ROOT
from src.answering.evidence import StrictModel, matches_scope, valid_sec_source

DEFAULT_GOLD_PATH = PROJECT_ROOT / "data" / "evaluation" / "sec_gold_v1.jsonl"


class GoldFact(StrictModel):
    fact_id: str
    text: str
    ticker: str
    accession_number: str
    form_type: str
    fiscal_year: int
    fiscal_period: str
    source_url: str
    quote: str = Field(min_length=20)
    unit: str | None = None
    reporting_period: str | None = None


class GoldCase(StrictModel):
    id: str
    family: str
    split: Literal["development", "holdout"]
    facts: list[GoldFact]
    abstention_reason: str = ""
    unacceptable_errors: list[str]
    legacy_label_note: str = ""


def load_gold(path: Path, questions: list[dict]) -> dict[str, GoldCase]:
    questions_by_id = {item["id"]: item for item in questions}
    cases, splits = {}, {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        case = GoldCase.model_validate(json.loads(line))
        if case.id in cases or case.id not in questions_by_id:
            raise ValueError(f"Duplicate or unknown gold ID: {case.id}")
        if splits.setdefault(case.family, case.split) != case.split:
            raise ValueError(f"Question family crosses splits: {case.family}")
        if bool(case.facts) == bool(case.abstention_reason):
            raise ValueError(f"Expected facts or an abstention reason: {case.id}")
        label_changed = bool(case.facts) != bool(questions_by_id[case.id].get("answerable", True))
        if label_changed and not (case.facts and case.legacy_label_note):
            raise ValueError(f"Gold answerability conflicts with question: {case.id}")
        if len({fact.fact_id for fact in case.facts}) != len(case.facts):
            raise ValueError(f"Duplicate fact IDs: {case.id}")
        for fact in case.facts:
            if not valid_sec_source(fact.model_dump()):
                raise ValueError(f"Invalid SEC provenance: {case.id}/{fact.fact_id}")
        cases[case.id] = case
    if not cases:
        raise ValueError("The golden set is empty.")
    missing = questions_by_id.keys() - cases.keys()
    if missing:
        raise ValueError(f"Missing gold cases: {', '.join(sorted(missing))}")
    return cases


def unresolved_anchors(cases: dict[str, GoldCase], chunks: list[dict]) -> list[str]:
    by_accession = {}
    for chunk in chunks:
        by_accession.setdefault(chunk["accession_number"], []).append(chunk)
    missing = []
    for case in cases.values():
        for fact in case.facts:
            scope = fact.model_dump(exclude={"fact_id", "text", "quote", "unit", "reporting_period"})
            if not any(matches_scope(chunk, scope) and fact.quote in chunk["content"]
                       for chunk in by_accession.get(fact.accession_number, [])):
                missing.append(f"{case.id}/{fact.fact_id}")
    return missing
