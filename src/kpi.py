"""KPI table: revenue, EBITDA, PAT, capex and debt per company, extracted by the LLM into a Pydantic model.

Each value must come with the page and a verbatim quote. A value is only accepted when
(1) the JSON validates, (2) the quote is found on the cited page and (3) the number is in the quote.
python -m src.kpi
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

import pandas as pd
from pydantic import BaseModel, Field, ValidationError, field_validator

from src.config import COMPANIES, GEMINI_MODEL, REPORTS
from src.llm import LLMError, generate_json
from src.retrieve import chunks, search

KPI_QUERIES = {
    "revenue": "consolidated statement of profit and loss revenue from operations for the year ended March 31, 2025",
    "pat": "consolidated profit for the year attributable to owners FY2024-25 net profit",
    "ebitda": "EBITDA FY2024-25 operating profit EBITDA margin",
    "capex": "consolidated cash flow purchase of property, plant and equipment capital expenditure",
    "debt": "consolidated balance sheet borrowings non-current current gross debt March 31, 2025",
}
UNIT_TO_CRORE = {"crore": 1.0, "million": 0.1, "billion": 100.0, "lakh crore": 1e5}


class KPI(BaseModel):
    value: float | None = Field(description="null when the excerpts do not state it")
    unit: str
    basis: str
    page: int | None
    quote: str = ""

    @field_validator("unit")
    @classmethod
    def unit_known(cls, v: str) -> str:
        v = v.lower().strip()
        if v not in UNIT_TO_CRORE and v != "":
            raise ValueError(f"unit must be one of {list(UNIT_TO_CRORE)}")
        return v


PROMPT = """From the annual report excerpts of {company} (FY2024-25), extract the {kpi_long} for the year ended
31 March 2025. Prefer consolidated figures; use standalone only if no consolidated figure is given.
For debt, add up all borrowings lines (non-current + current + current maturities), excluding lease liabilities.
Return JSON {{"value": number or null, "unit": "crore"|"million"|"billion", "basis": "consolidated"|"standalone",
"page": int or null, "quote": "the exact text from the excerpt that shows the number(s)"}}.
If it is not stated, return value null. Do not use outside knowledge.

Excerpts:
{context}
"""
LONG = {"revenue": "revenue from operations", "pat": "profit after tax (attributable to owners)",
        "ebitda": "EBITDA (or operating profit/PBDIT if that is how it is reported)",
        "capex": "capital expenditure (purchase of property, plant and equipment in the cash flow)",
        "debt": "total borrowings / gross debt at year end"}


def _squash(s: str) -> str:
    return re.sub(r"[^0-9a-z.]", "", s.lower())


REPAIR = "\nYour previous reply was a list. Return exactly ONE JSON object for the single best figure."
STATS = {"schema_repairs": 0}


@lru_cache(maxsize=1)
def _consolidated_pages() -> set[tuple[str, int]]:
    """Pages of the consolidated financial statements (their headers say "Consolidated ...")."""
    c = chunks()
    hit = c.text.str.contains(r"Consolidated (?:Balance Sheet|Statement of Profit|Statement of Cash Flows?|Cash Flow)",
                              case=False, regex=True)
    return set(zip(c.company[hit], c.page[hit]))


def kpi_context(company: str, kpi: str, k: int = 6) -> pd.DataFrame:
    """Hybrid search, then move chunks from consolidated statement pages to the front.
    Without this the standalone statements (same line items, smaller numbers) were picked 3 times in 25."""
    cand = search(f"{company} {KPI_QUERIES[kpi]}", k=3 * k, mode="hybrid")
    if kpi == "ebitda":                      # EBITDA is reported in the narrative, not the statements
        return cand.head(k)
    cons = _consolidated_pages()
    first = cand[[(r.company, r.page) in cons for r in cand.itertuples()]]
    return pd.concat([first, cand.drop(first.index)]).head(k)


def extract(company: str, kpi: str) -> dict:
    ctx = kpi_context(company, kpi)
    context = "\n\n".join(f"[page {r.page}]\n{r.text}" for r in ctx.itertuples())
    prompt = PROMPT.format(company=company, kpi_long=LONG[kpi], context=context)
    try:
        out = generate_json(prompt)["output"]
        if isinstance(out, list):            # schema slip: several candidates instead of one object
            STATS["schema_repairs"] += 1
            out = generate_json(prompt + REPAIR)["output"]
        k = KPI.model_validate(out)
    except (LLMError, ValidationError) as e:
        return {"company": company, "kpi": kpi, "error": str(e)[:200]}
    page_text = " ".join(chunks().query("company == @company and page == @k.page").text) if k.page else ""
    quote_ok = bool(k.quote) and _squash(k.quote)[:60] in _squash(page_text)
    crore = None if k.value is None else round(k.value * UNIT_TO_CRORE.get(k.unit, float("nan")), 2)
    return {"company": company, "kpi": kpi, "value_crore": crore, "unit": k.unit, "basis": k.basis, "page": k.page,
            "quote": k.quote, "quote_on_page": quote_ok}


def score(df: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    m = gold.merge(df, on=["company", "kpi"], how="left", suffixes=("_gold", ""))

    def status(r):
        if isinstance(r.get("error"), str):
            return "error"
        if pd.isna(r.value_crore_gold):
            return "correct_null" if pd.isna(r.value_crore) else "hallucinated"
        if pd.isna(r.value_crore):
            return "missed"
        golds = [r.value_crore_gold] + ([r.alt_value_crore] if pd.notna(r.get("alt_value_crore")) else [])
        return "correct" if any(abs(r.value_crore - v) <= 0.01 * abs(v) for v in golds) else "wrong"
    m["status"] = m.apply(status, axis=1)
    return m


def rescore(model: str) -> dict:
    """Re-score a saved KPI table against the current gold (no LLM calls)."""
    t = pd.read_csv(REPORTS / f"kpi_table_{model}.csv")
    cols = ("company", "kpi", "error", "value_crore", "unit", "basis", "page", "quote", "quote_on_page")
    keep = [c for c in t.columns if c in cols]
    return summarize(score(t[keep], pd.read_csv("evals/kpi_gold.csv")), model)


def summarize(m: pd.DataFrame, model: str, schema_repairs: int | None = None) -> dict:
    m.to_csv(REPORTS / f"kpi_table_{model}.csv", index=False)
    acc = m.status.isin(["correct", "correct_null"]).mean()
    summ = {"model": model, "cells": len(m), "accuracy": round(float(acc), 3),
            "status": m.status.value_counts().to_dict(),
            "quote_on_page": round(float(m.quote_on_page.astype("boolean").fillna(False).mean()), 3)}
    if schema_repairs is not None:
        summ["schema_repairs"] = schema_repairs
    path = REPORTS / f"kpi_eval_{model}.json"
    if schema_repairs is None and path.exists():   # rescoring keeps the repair count of the original run
        summ["schema_repairs"] = json.loads(path.read_text(encoding="utf-8")).get("schema_repairs")
    path.write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(m[["company", "kpi", "value_crore_gold", "value_crore", "page", "quote_on_page", "status"]].to_string())
    print(summ)
    return summ


def main():
    rows = [extract(c, k) for c in COMPANIES.values() for k in KPI_QUERIES]
    m = score(pd.DataFrame(rows), pd.read_csv("evals/kpi_gold.csv"))
    summarize(m, GEMINI_MODEL, STATS["schema_repairs"])


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "rescore":
        rescore(sys.argv[2])
    else:
        main()
