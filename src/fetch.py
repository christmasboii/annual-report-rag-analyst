"""Download the annual reports from the companies' own websites (they are not stored in this repo),
then rebuild the chunk table. The committed embeddings are checked against the rebuilt chunks.
python -m src.fetch
"""
import hashlib

import pandas as pd
import requests

from src.config import INDEX_DIR, PDF_DIR, SOURCES

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"}


def download(force: bool = False) -> list[str]:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    for stem, url in SOURCES.items():
        path = PDF_DIR / f"{stem}.pdf"
        if path.exists() and not force:
            continue
        r = requests.get(url, headers=UA, timeout=300)
        if r.status_code != 200 or not r.content.startswith(b"%PDF"):
            failed.append(stem)
            continue
        path.write_bytes(r.content)
    return failed


def text_hash(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8")).hexdigest()[:12]


def write_manifest():
    df = pd.read_parquet(INDEX_DIR / "chunks.parquet")
    df.assign(h=df.text.map(text_hash))[["chunk_id", "doc", "page", "chunk", "h"]].to_csv(
        INDEX_DIR / "chunk_manifest.csv", index=False)


def verify() -> float:
    """Share of chunks whose text matches the manifest the embeddings were built from."""
    df = pd.read_parquet(INDEX_DIR / "chunks.parquet")
    man = pd.read_csv(INDEX_DIR / "chunk_manifest.csv")
    if len(df) != len(man):
        return 0.0
    return float((df.text.map(text_hash).to_numpy() == man.h.to_numpy()).mean())


def ensure_index() -> dict:
    """Used by the app on first start: fetch PDFs if needed, rebuild chunks, check alignment."""
    status = {"failed_downloads": []}
    if not (INDEX_DIR / "chunks.parquet").exists():
        status["failed_downloads"] = download()
        from src.ingest import main as ingest
        ingest()
    status["aligned"] = verify()
    return status


if __name__ == "__main__":
    print("failed:", download())
    from src.ingest import main as ingest
    ingest()
    print("aligned share:", verify())
