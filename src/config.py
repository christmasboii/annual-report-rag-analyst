"""Paths and settings."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
PDF_DIR = ROOT / "data" / "pdfs"
INDEX_DIR = ROOT / "data" / "index"
CACHE_DIR = ROOT / ".cache"
REPORTS = ROOT / "reports"

COMPANIES = {  # file stem -> display name; FY2024-25 annual reports from the companies' own websites
    "bajajauto_fy25": "Bajaj Auto",
    "lt_fy25": "Larsen & Toubro",
    "reliance_fy25": "Reliance Industries",
    "sunpharma_fy25": "Sun Pharmaceutical",
    "titan_fy25": "Titan Company",
}
SOURCES = {
    "bajajauto_fy25": "https://investors.bajajauto.com/ar25/wp-content/uploads/2025/07/BAL_Annual_Report_2025.pdf",
    "lt_fy25": "https://investors.larsentoubro.com/upload/AnnualRep/FY2025AnnualRepL&T-ANNUAL%20REPORT%202024-25%20-%20LOW%202.pdf",
    "reliance_fy25": "https://www.ril.com/reports/RIL-Integrated-Annual-Report-2024-25.pdf",
    "sunpharma_fy25": "https://sunpharma.com/wp-content/uploads/2025/07/SPIL-Annual-Report-2024-25.pdf",
    "titan_fy25": "https://www.titancompany.in/sites/default/files/2025-06/SEagm_0.pdf",
}
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
CHUNK_WORDS, CHUNK_OVERLAP = 220, 40
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
