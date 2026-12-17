"""Question -> retrieved pages -> Gemini answer with page citations, or a refusal when the pages don't support it.

Every answer is checked after generation:
  * the output must validate against the Pydantic schema;
  * every cited (company, page) must be one of the retrieved pages;
  * every number in the answer must appear in the cited pages (numeric grounding).
An answer that fails a check is flagged, so the app can show it as unverified instead of hiding the problem.
"""
from __future__ import annotations

import re

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from src.llm import LLMError, generate_json
from src.retrieve import company_filter, search

REFUSAL = "NOT_IN_REPORT"


class Citation(BaseModel):
    company: str
    page: int = Field(ge=1)


class Answer(BaseModel):
    answer: str
    supported: bool
    citations: list[Citation] = []


PROMPT = """You are a financial analyst answering questions about Indian companies' FY2024-25 annual reports.
Use ONLY the numbered excerpts below. Each excerpt shows the company and the PDF page number.
Rules:
- If the excerpts do not contain the answer, reply with answer "{refusal}", supported false and no citations.
  Do not use outside knowledge, do not guess, do not answer about a company or year that is not in the excerpts.
- Otherwise answer in one or two sentences, quote figures exactly as written (with units such as crore or million,
  and say standalone or consolidated when the excerpt says so), and cite every page you used.
Return JSON: {{"answer": str, "supported": bool, "citations": [{{"company": str, "page": int}}]}}

Question: {question}

Excerpts:
{context}
"""

NUM = re.compile(r"\d[\d,]*\.?\d*")
PAGE_REF = re.compile(r"\b(?:pages?|pp?\.)\s*\d+(?:\s*(?:,|and|&|-)\s*\d+)*", re.I)


def _norm_num(s: str) -> str:
    return s.replace(",", "").rstrip(".").lstrip("0") or "0"


def grounding(ans: Answer, ctx) -> dict:
    pages = {(r.company, int(r.page)) for r in ctx.itertuples()}
    cited = {(c.company, c.page) for c in ans.citations}
    bad_cites = [c for c in cited if c not in pages]
    cited_text = " ".join(r.text for r in ctx.itertuples() if (r.company, int(r.page)) in cited)
    cited_nums = {_norm_num(n) for n in NUM.findall(cited_text)}
    text = PAGE_REF.sub(" ", ans.answer)  # "(page 38)" is a citation, not a figure to verify
    nums = [n for n in NUM.findall(text) if len(_norm_num(n)) >= 2 and not re.fullmatch(r"20\d\d", n)]
    ungrounded = [n for n in nums if _norm_num(n) not in cited_nums]
    return {"citations_valid": not bad_cites, "numbers_grounded": not ungrounded,
            "ungrounded_numbers": ungrounded, "bad_citations": [list(c) for c in bad_cites]}


def retrieve_context(question: str, k: int = 6, mode: str = "hybrid") -> pd.DataFrame:
    """One company named: search within it. Several named: search each and take an equal share,
    so a comparison question sees evidence for every company instead of the best-matching one only."""
    comps = company_filter(question) or []
    if len(comps) < 2:
        return search(question, k=k, mode=mode)
    per = max(2, k // len(comps) + 1)
    parts = [search(question, k=per, mode=mode, companies=[c]) for c in comps]
    return pd.concat(parts)


def answer(question: str, k: int = 6, mode: str = "hybrid", model: str | None = None) -> dict:
    ctx = retrieve_context(question, k=k, mode=mode)
    context = "\n\n".join(f"[{i + 1}] {r.company}, page {r.page}:\n{r.text}" for i, r in enumerate(ctx.itertuples()))
    prompt = PROMPT.format(refusal=REFUSAL, question=question, context=context)
    out = {"question": question, "retrieved": [(r.company, int(r.page)) for r in ctx.itertuples()]}
    try:
        rec = generate_json(prompt, model=model)
    except LLMError as e:
        return {**out, "error": str(e)}
    try:
        ans = Answer.model_validate(rec["output"])
    except ValidationError as e:
        return {**out, "error": f"schema: {e.errors()[:2]}", "raw": rec["output"]}
    refused = (not ans.supported) or ans.answer.strip().upper().startswith(REFUSAL)
    g = grounding(ans, ctx) if not refused else {"citations_valid": True, "numbers_grounded": True,
                                                  "ungrounded_numbers": [], "bad_citations": []}
    return {**out, "answer": ans.answer, "refused": refused, "citations": [c.model_dump() for c in ans.citations],
            **g, "model": rec["model"], "latency_s": rec["latency_s"], "in_tokens": rec["in_tokens"],
            "out_tokens": rec["out_tokens"]}


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(answer(sys.argv[1]), indent=2, ensure_ascii=False))
