"""PDF -> page text -> overlapping word chunks with company and page metadata. python -m src.ingest"""
import re

import pandas as pd
import pymupdf

from src.config import CHUNK_OVERLAP, CHUNK_WORDS, COMPANIES, INDEX_DIR, PDF_DIR


def clean(t: str) -> str:
    t = t.replace("–", "-").replace("—", "-").replace("’", "'").replace("₹", "Rs ")
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\n{2,}", "\n", t).strip()


def chunks_for(stem: str) -> list[dict]:
    doc = pymupdf.open(PDF_DIR / f"{stem}.pdf")
    out = []
    for i, page in enumerate(doc):
        words = clean(page.get_text()).split(" ")
        words = " ".join(words).split()
        if len(words) < 15:
            continue
        step = CHUNK_WORDS - CHUNK_OVERLAP
        for j, s in enumerate(range(0, max(len(words) - CHUNK_OVERLAP, 1), step)):
            out.append({"doc": stem, "company": COMPANIES[stem], "page": i + 1, "chunk": j,
                        "text": " ".join(words[s:s + CHUNK_WORDS])})
    return out


def main():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    rows = [c for stem in COMPANIES for c in chunks_for(stem)]
    df = pd.DataFrame(rows)
    df["chunk_id"] = range(len(df))
    df.to_parquet(INDEX_DIR / "chunks.parquet", index=False)
    print(df.groupby("company").agg(pages=("page", "nunique"), chunks=("chunk_id", "size")))
    print("total chunks", len(df))


if __name__ == "__main__":
    main()
