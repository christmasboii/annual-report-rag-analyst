"""Hybrid retrieval: BM25 + dense embeddings fused with reciprocal rank fusion, then a cross-encoder reranker.

Build the dense index once: python -m src.retrieve
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from src.config import COMPANIES, EMBED_MODEL, INDEX_DIR, RERANK_MODEL

TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
STOP = set("the of and to in a for on is by with as at from that this be are or an its it was were which our we".split())
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge convention for queries


BIGRAMS = os.getenv("BM25_BIGRAMS", "1") == "1"


def tokenize(t: str) -> list[str]:
    """Unigrams plus adjacent-word bigrams, so phrases like 'net debt' or 'other income' score as phrases."""
    words = [w for w in TOKEN.findall(t.lower()) if w not in STOP]
    if not BIGRAMS:
        return words
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


@lru_cache(maxsize=1)
def chunks() -> pd.DataFrame:
    return pd.read_parquet(INDEX_DIR / "chunks.parquet")


@lru_cache(maxsize=1)
def bm25() -> BM25Okapi:
    df = chunks()
    return BM25Okapi([tokenize(f"{c} {t}") for c, t in zip(df.company, df.text)])


@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="cpu")


@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL, device="cpu")


@lru_cache(maxsize=1)
def dense_matrix() -> np.ndarray:
    return np.load(INDEX_DIR / "embeddings.npy")


def build_dense():
    df = chunks()
    texts = [f"{c}: {t}" for c, t in zip(df.company, df.text)]
    emb = embedder().encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    np.save(INDEX_DIR / "embeddings.npy", emb.astype(np.float32))


def company_filter(question: str) -> list[str] | None:
    """Restrict to a company when the question names one (simple alias match)."""
    q = question.lower()
    aliases = {"Bajaj Auto": ["bajaj"], "Larsen & Toubro": ["larsen", "l&t", "l & t"], "Reliance Industries": ["reliance", "ril"],
               "Sun Pharmaceutical": ["sun pharma"], "Titan Company": ["titan"]}
    hits = [c for c, al in aliases.items() if any(a in q for a in al)]
    return hits or None


def search(question: str, k: int = 5, mode: str = "hybrid_rerank", pool: int = 40, use_filter: bool = True,
           companies: list[str] | None = None) -> pd.DataFrame:
    """mode: bm25 | dense | hybrid | hybrid_rerank"""
    df = chunks()
    mask = np.ones(len(df), bool)
    comp = companies or (company_filter(question) if use_filter else None)
    if comp:
        mask = df.company.isin(comp).to_numpy()
    ranks = {}
    if mode in ("bm25", "hybrid", "hybrid_rerank"):
        s = bm25().get_scores(tokenize(question))
        s = np.where(mask, s, -np.inf)
        ranks["bm25"] = np.argsort(-s)[:pool]
    if mode in ("dense", "hybrid", "hybrid_rerank"):
        q = embedder().encode([QUERY_PREFIX + question], normalize_embeddings=True)[0]
        s = dense_matrix() @ q
        s = np.where(mask, s, -np.inf)
        ranks["dense"] = np.argsort(-s)[:pool]
    if len(ranks) == 1:
        idx = list(next(iter(ranks.values())))
        scores = list(range(len(idx), 0, -1))
    else:  # reciprocal rank fusion
        rrf: dict[int, float] = {}
        for r in ranks.values():
            for pos, i in enumerate(r):
                rrf[int(i)] = rrf.get(int(i), 0) + 1 / (60 + pos + 1)
        idx = sorted(rrf, key=lambda i: -rrf[i])[:pool]
        scores = [rrf[i] for i in idx]
    out = df.iloc[idx].copy()
    out["score"] = scores
    if mode == "hybrid_rerank":
        out["score"] = reranker().predict([(question, t) for t in out.text], batch_size=32)
        out = out.sort_values("score", ascending=False)
    return out.head(k)


if __name__ == "__main__":
    build_dense()
    print(search("What was Bajaj Auto's revenue from operations in FY2024-25?")[["company", "page", "score"]])
    _ = COMPANIES
