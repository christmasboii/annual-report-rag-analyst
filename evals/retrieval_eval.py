"""Retrieval eval: hit-rate@k and MRR per retrieval mode.

A retrieved chunk counts as relevant when it is from the right company and contains the gold evidence
pattern (a number or name written in the report). That is checked automatically, so no hand-labelled pages.
python -m evals.retrieval_eval
"""
import json
import re
import sys
import time

import pandas as pd

from src.config import REPORTS, RERANK_MODEL
from src.retrieve import chunks, search

QFILE = "evals/questions.jsonl"


def load():
    return [json.loads(line) for line in open(QFILE, encoding="utf-8")]


def relevant(row, q) -> bool:
    if q["company"] and row.company != q["company"]:
        return False
    return re.search(q["evidence"], row.text, re.I) is not None


def check_gold():
    """Every answerable question must have at least one evidence chunk in the corpus."""
    df = chunks()
    bad = []
    for q in load():
        if q["type"] == "unanswerable":
            continue
        n = sum(relevant(r, q) for r in df.itertuples())
        if n == 0:
            bad.append(q["id"])
    return bad


def run(modes=("bm25", "dense", "hybrid", "hybrid_rerank"), k=5, pool=40, tag="main"):
    qs = [q for q in load() if q["type"] != "unanswerable"]
    rows = []
    for mode in modes:
        for use_filter in (True, False) if mode == "hybrid_rerank" else (True,):
            for q in qs:
                t = time.perf_counter()
                res = search(q["q"], k=10, mode=mode, pool=pool, use_filter=use_filter)
                ms = (time.perf_counter() - t) * 1000
                rel = [relevant(r, q) for r in res.itertuples()]
                first = next((i + 1 for i, x in enumerate(rel) if x), None)
                rows.append({"mode": mode if use_filter else mode + "_nofilter", "id": q["id"], "type": q["type"],
                             "hit@1": first == 1, "hit@5": first is not None and first <= 5,
                             "hit@10": first is not None, "rr": 1 / first if first else 0.0, "ms": ms})
    df = pd.DataFrame(rows)
    summ = df.groupby("mode", sort=False).agg(**{"hit@1": ("hit@1", "mean"), "hit@5": ("hit@5", "mean"),
                                               "hit@10": ("hit@10", "mean"), "MRR@10": ("rr", "mean"),
                                               "median_ms": ("ms", "median"), "n": ("id", "size")}).round(3)
    REPORTS.mkdir(exist_ok=True)
    summ["reranker"] = [RERANK_MODEL if "rerank" in m else "" for m in summ.index]
    df.to_csv(REPORTS / f"retrieval_eval_rows_{tag}.csv", index=False)
    summ.to_csv(REPORTS / f"retrieval_eval_{tag}.csv")
    return summ


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fast":  # no reranker: quick before/after checks
        print(run(modes=("bm25", "dense", "hybrid"), tag=sys.argv[2]))
    elif len(sys.argv) > 1 and sys.argv[1] == "bge":  # stronger reranker, smaller pool (CPU cost)
        print(run(modes=("hybrid_rerank",), pool=20, tag="bge_reranker"))
    else:
        print("questions with no evidence chunk in corpus:", check_gold())
        print(run())
