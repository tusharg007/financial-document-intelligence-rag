"""Strict claim and evidence contracts for the verified answer workflow."""
from __future__ import annotations

import hashlib
import os
import re
from decimal import Decimal
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class EvidenceSpan(StrictModel):
    evidence_id: str
    doc_id: str
    corpus_version: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    quote: str = Field(min_length=1, max_length=2000)


class Claim(StrictModel):
    claim_id: str = Field(min_length=1, max_length=40)
    text: str = Field(min_length=1, max_length=2000)
    evidence_ids: list[str] = Field(min_length=1, max_length=2)
    operation: Literal["revenue_difference", "revenue_percent_change"] | None = None


class Candidate(StrictModel):
    claims: list[Claim] = Field(max_length=4)


class VerificationFinding(StrictModel):
    code: str
    claim_id: str = ""
    detail: str = ""


class AnswerEnvelope(StrictModel):
    schema_version: Literal["sec-evidence-v1"] = "sec-evidence-v1"
    claims: list[Claim]
    evidence: list[EvidenceSpan]
    findings: list[VerificationFinding]
    grounding_status: Literal["grounded", "grounded_with_warnings", "partial", "insufficient_evidence", "no_evidence"]


ISSUERS = {
    "AAPL": r"apple", "MSFT": r"microsoft", "TSLA": r"tesla",
    "NVDA": r"nvidia", "JPM": r"jpmorgan|jp morgan",
}
FISCAL_YEAR_RE = re.compile(r"\b(?:FY\s*)?((?:19|20)\d{2})\b", re.I)


def verified_answers_enabled() -> bool:
    return os.getenv("SEC_VERIFIED_ANSWERS", "0").lower() in {"1", "true", "yes"}


def _mentioned_issuers(text: str) -> list[str]:
    return [ticker for ticker, names in ISSUERS.items()
            if re.search(rf"\b(?:{ticker}|{names})\b", text, re.I)]


def comparison_issuer_warning(question: str) -> str:
    """Account for unresolved comparison operands before reducing them to catalog tickers."""
    text = question.strip()
    explicit = re.search(r"\b(?:compar(?:e[ds]?|ing|ison)|contrast(?:s|ed|ing)?|versus|vs|between)\b", text, re.I)
    subjects = re.search(
        r"\b(?:what|how|where|why)\s+(?:do|does|did|are|were|have|will|can)\s+"
        r"(.+?)\s+(?:say|discuss|describe|report|disclose|differ|address|perform|compare)\b", text, re.I,
    )
    if not explicit and not (subjects and re.search(r"\band\b|[,&]", subjects[1], re.I)):
        return ""
    if not explicit:
        text = subjects[1]
    # The compare endpoint prefixes a participant list before the topic and free-form question.
    header = re.match(r"^compare\s+(.+?)\s+on\s+", text, re.I)
    if header and re.fullmatch(r"[\w\s,&.'’-]+", header[1]) and re.search(r"[,&]|\band\b", header[1], re.I):
        _, _, followup = text[header.end():].partition(". ")
        if followup:
            warning = comparison_issuer_warning(followup)
            if warning:
                return warning
        text = header[1]
    text = re.sub(r"\b(?:jpmorgan|jp morgan)\s+chase\s*&\s*co\b\.?", "JPM", text, flags=re.I)
    parts = re.split(
        r"\b(?:compar(?:e|ed)\s+(?:to|with)|versus|vs\.?|against|with|to|and|between)\b|[,;&]",
        text, flags=re.I,
    )
    if len(parts) == 1 and _mentioned_issuers(text):
        return ""
    for part in parts:
        side = re.sub(r"^(?:please\s+)?(?:compare|contrast)\b\s*", "", part.strip(), flags=re.I).strip(" .?!")
        if not side or _mentioned_issuers(side):
            continue
        # A comparison can have a period or measure as an operand, rather than another issuer.
        remainder = FISCAL_YEAR_RE.sub("", side)
        remainder = re.sub(r"\b(?:Q[1-4]|10-[KQ]|8-K)\b", "", remainder, flags=re.I)
        words = set(re.findall(r"[\w-]+", remainder.casefold()))
        if words <= {
            "in", "for", "during", "from", "the", "its", "their", "fiscal", "year", "quarter",
            "first", "second", "third", "fourth", "revenue", "revenues", "profit", "profits",
            "sales", "growth", "margin", "margins", "risk", "risks", "supply", "chain", "demand",
            "international", "domestic", "warranty", "liabilities", "assets", "expenses", "cash", "flow",
            "net", "income", "operating", "filing", "filings", "difference", "differences",
            "what", "is", "are", "how", "does", "a", "comparison", "of",
        }:
            continue
        label = re.split(r"['’]s\b|\s+(?:on|regarding)\s+", side, maxsplit=1, flags=re.I)[0]
        return (f"I cannot match the comparison side '{label[:100]}' to an indexed company. "
                f"The indexed tickers are {', '.join(ISSUERS)}. Please name an indexed issuer for each side.")
    return ""


def _filing_qualifiers(text: str) -> dict[str, set]:
    periods = set(re.findall(r"\bQ[1-4]\b", text.upper()))
    for number, ordinal in enumerate(("first", "second", "third", "fourth"), 1):
        if re.search(rf"\b{ordinal} (?:fiscal )?quarter\b", text, re.I):
            periods.add(f"Q{number}")
    return {
        "fiscal_year": {int(year) for year in FISCAL_YEAR_RE.findall(text)},
        "fiscal_period": periods,
        "form_type": set(re.findall(r"\b(?:10-K|10-Q|8-K)\b", text.upper())),
    }


def _comparison_scopes(question: str, tickers: list[str], qualifiers: dict[str, set], filters: dict) -> list[dict]:
    shared = {key: filters[key] for key in qualifiers if key in filters}
    lead, comma, rest = question.partition(",")
    if comma and re.match(r"\s*(?:in|for|during)\b", lead, re.I) and not _mentioned_issuers(lead):
        leading = _filing_qualifiers(lead)
        if any(leading.values()) and all(len(values) <= 1 for values in leading.values()):
            shared.update({key: next(iter(values)) for key, values in leading.items() if values})
            question = rest

    separator = r"\b(?:as compared (?:with|to)|compared (?:with|to)|versus|vs\.?|against|with)(?=\W|$)"
    for split_on in (separator, rf"{separator}|\band\b"):
        scopes = []
        for clause in re.split(split_on, question, flags=re.I):
            issuers = _mentioned_issuers(clause)
            local = _filing_qualifiers(clause)
            if not issuers and not any(local.values()):
                continue
            if not issuers and len(tickers) == 1:
                issuers = tickers
            if len(issuers) != 1 or any(len(values) > 1 for values in local.values()):
                break
            bound = {**filters, **shared, "ticker": issuers[0]}
            for key, values in local.items():
                if values:
                    bound[key] = next(iter(values))
            if (any(bound[key] != value for key, value in shared.items())
                    or any(values and key not in bound for key, values in qualifiers.items())):
                break
            if bound not in scopes:
                scopes.append(bound)
        else:
            if (len(scopes) > 1 and {scope["ticker"] for scope in scopes} == set(tickers)
                    and all({scope[key] for scope in scopes} == values
                            for key, values in qualifiers.items() if values)):
                return scopes
    return []


def query_scopes(question: str, filters: dict | None) -> list[dict]:
    scopes, _ = resolve_query_scopes(question, filters)
    return scopes


def resolve_query_scopes(question: str, filters: dict | None) -> tuple[list[dict], str]:
    warning = comparison_issuer_warning(question)
    return ([], warning) if warning else (_filing_scopes(question, filters), "")


def _filing_scopes(question: str, filters: dict | None) -> list[dict]:
    scope = dict(filters or {})
    if "filing_type" in scope:
        scope.setdefault("form_type", scope.pop("filing_type"))
    tickers = _mentioned_issuers(question)
    if "ticker" in scope:
        scope["ticker"] = str(scope["ticker"]).upper()
        if set(tickers) - {scope["ticker"]}:
            return []
        tickers = [scope["ticker"]]
    qualifiers = _filing_qualifiers(question)
    has_text_qualifiers = any(qualifiers.values())
    if "fiscal_year" in scope:
        year = str(scope["fiscal_year"])
        if not re.fullmatch(r"\d{4}", year):
            return []
        scope["fiscal_year"] = int(year)
    for key in ("form_type", "fiscal_period"):
        if key in scope:
            scope[key] = str(scope[key]).upper()
    for key, values in qualifiers.items():
        if key in scope:
            if values - {scope[key]}:
                return []
            qualifiers[key] = {scope[key]}

    varying = [key for key, values in qualifiers.items() if len(values) > 1]
    if (len(tickers) > 1 and has_text_qualifiers) or len(varying) > 1:
        return _comparison_scopes(question, tickers, qualifiers, scope)

    shared = {key: next(iter(values)) for key, values in qualifiers.items() if len(values) == 1}
    scopes = [{**scope, **shared, **({"ticker": ticker} if ticker else {})} for ticker in tickers or [None]]
    if varying:
        axis = varying[0]
        scopes = [{**base, axis: value} for base in scopes for value in sorted(qualifiers[axis])]
    return scopes


def matches_scope(row: dict, scope: dict) -> bool:
    return all(str(row.get(key, "")).casefold() == str(value).casefold()
               for key, value in scope.items())


def valid_sec_source(row: dict) -> bool:
    try:
        url = urlsplit(str(row.get("source_url", "")))
        accession = str(row.get("accession_number", "")).replace("-", "")
        return bool(
            url.scheme == "https" and url.netloc in {"www.sec.gov", "sec.gov"}
            and re.fullmatch(r"\d{18}", accession)
            and re.fullmatch(rf"/Archives/edgar/data/\d+/{accession}/[^/]+", url.path)
        )
    except ValueError:
        return False


def content_version(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def revenue_calculation(operation: str, spans: list[EvidenceSpan], rows: dict[str, dict]) -> str | None:
    """Calculate only from comparable, explicitly labeled USD annual totals."""
    operands = []
    for span in spans:
        row = rows.get(span.doc_id, {})
        year = str(row.get("fiscal_year", ""))
        match = re.fullmatch(
            rf"(?:For (?:fiscal year|FY) {year}, )?(?:total )?(net )?revenue (?:was|of) "
            r"\$([\d,]+(?:\.\d+)?) (million|billion) (?:for|in) (?:fiscal year|FY) (20\d{2})\.",
            span.quote, re.I,
        )
        if not (match and match[4] == year and row.get("fiscal_period") == "FY" and row.get("form_type") == "10-K"):
            return None
        amount = Decimal(match[2].replace(",", "")) * (1000 if match[3].lower() == "billion" else 1)
        operands.append((year, row["ticker"], bool(match[1]), amount))
    older, newer = sorted(operands)
    if older[0] == newer[0] or older[1:3] != newer[1:3]:
        return None
    difference = newer[3] - older[3]
    if operation == "revenue_percent_change":
        if not older[3]:
            return None
        result = f"{difference / older[3] * 100:+,.2f}%"
    else:
        result = f"{difference:+,.2f} million USD"
    return f"{newer[1]} {'net ' if newer[2] else ''}revenue change from FY {older[0]} to FY {newer[0]}: {result}."


def verify_claims(
    candidate: Candidate, spans: dict[str, EvidenceSpan], rows: dict[str, dict],
    scopes: list[dict],
) -> tuple[list[Claim], list[VerificationFinding]]:
    accepted, findings = [], []
    seen = set()
    for claim in candidate.claims:
        code = ""
        if claim.claim_id in seen:
            code = "duplicate_claim"
        seen.add(claim.claim_id)
        chosen = [spans.get(key) for key in claim.evidence_ids]
        if not code and (len(chosen) != (2 if claim.operation else 1) or any(span is None for span in chosen)):
            code = "missing_operand" if claim.operation else "unknown_evidence_id"
        for span in chosen if not code else []:
            row = rows.get(span.doc_id, {})
            content = str(row.get("content", ""))
            if (span.end > len(content) or span.start >= span.end
                    or content[span.start:span.end] != span.quote
                    or content_version(content) != span.corpus_version):
                code = "invalid_span"
            elif not valid_sec_source(row):
                code = "invalid_source"
            elif not any(matches_scope(row, scope) for scope in scopes):
                code = "wrong_scope"
        if not code:
            expected = revenue_calculation(claim.operation, chosen, rows) if claim.operation else chosen[0].quote
            if claim.text != expected or re.search(r"\[Source\s+\d+\]", claim.text, re.I):
                code = "unsupported_claim"
        if code:
            findings.append(VerificationFinding(code=code, claim_id=claim.claim_id))
        else:
            accepted.append(claim)
    return accepted, findings
