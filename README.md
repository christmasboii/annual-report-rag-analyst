# Annual Report Analyst: hybrid-search RAG over Indian annual reports

Ask a question about the FY2024-25 annual reports of five NIFTY 50 companies and get a short answer with
**page citations**, or an explicit **"not in the reports"** when the pages don't support one. Every answer is
checked after generation: the citations must be pages that were actually retrieved, and every number in the answer
must appear on a cited page.

**Companies:** Bajaj Auto · Larsen & Toubro · Reliance Industries · Sun Pharmaceutical · Titan Company
(1,966 PDF pages, 5,501 chunks, downloaded from each company's own investor website).

**Stack:** Python · PyMuPDF · BM25 (rank-bm25) · `BAAI/bge-small-en-v1.5` embeddings (local, free) · reciprocal
rank fusion · cross-encoder rerankers (tested) · Google Gemini free tier with a response cache · Pydantic · Streamlit

## Business impact
An equity or credit analyst reads hundreds of pages per company to find a dividend, a debt figure or the auditor's
name. Search inside a PDF finds words, not answers, and a chatbot without retrieval invents numbers. This tool
finds the passage, quotes the figure **with the page to check it on**, and says so when the report doesn't contain
the answer. The KPI table turns five reports into one comparable sheet, each number traceable to a page.

```mermaid
flowchart LR
    P[Annual report PDFs<br/>company websites] --> C[Page text -> 220-word chunks<br/>company + page kept]
    C --> B[BM25<br/>words + phrases]
    C --> E[bge-small embeddings]
    Q[Question] --> F{Company named?<br/>filter}
    F --> B & E
    B --> R[Reciprocal rank fusion<br/>top 6 chunks]
    E --> R
    R --> L[Gemini: answer from excerpts only<br/>JSON with citations, or NOT_IN_REPORT]
    L --> V[Checks: Pydantic schema,<br/>citations retrieved?,<br/>numbers on cited page?]
    V --> A[Answer + pages / refusal]
```

## Results (all measured, see `reports/`)

### Evaluation set
72 questions written from the reports (`evals/questions.jsonl`): 60 single-company facts (numbers, names, events),
2 cross-company comparisons and **10 unanswerable questions** (future guidance, companies not in the corpus,
details annual reports don't contain). Each answerable question has an evidence pattern (the figure or name as
printed), so retrieval is scored automatically: a hit means a retrieved chunk from the right company contains it.

### Retrieval (62 answerable questions)
| Method | hit@1 | hit@5 | hit@10 | MRR@10 | median latency |
|---|---|---|---|---|---|
| BM25 | 45.2% | 67.7% | 79.0% | 0.556 | 18 ms |
| Dense (bge-small) | 40.3% | 74.2% | 79.0% | 0.534 | 29 ms |
| Hybrid (RRF) | 51.6% | 75.8% | 90.3% | 0.616 | 49 ms |
| Hybrid + MiniLM cross-encoder reranker | 50.0% | 74.2% | 88.7% | 0.599 | 2,753 ms |
| Hybrid + bge-reranker-base | 54.8% | 75.8% | 85.5% | 0.643 | 8,242 ms |
| Hybrid + reranker, **no company filter** | 48.4% | 69.4% | 87.1% | 0.574 | 2,809 ms |
| **Hybrid + phrase (bigram) BM25 (final)** | 50.0% | **79.0%** | **90.3%** | 0.625 | 158 ms |

What the numbers say:
- **Hybrid beats either retriever alone.** BM25 is better at exact figures and names, dense at paraphrases;
  fusing them lifts hit@10 from 79% to 90%.
- **Rerankers did not pay for themselves.** The MS MARCO cross-encoder is trained on web search snippets and made
  hit@5 slightly worse. The larger bge reranker improved the top-1 position (MRR 0.616 → 0.643) but not hit@5,
  and costs 8 seconds a question on a CPU. I left reranking out of the final pipeline.
- **Restricting the search to the named company matters** (hit@5 74% → 69% without it). Five annual reports share
  a lot of boilerplate, so a dividend paragraph from the wrong company is a real risk.
- **Phrase matching helped a little**: indexing word pairs ("net debt", "capital expenditure") lifted hit@5 from
  75.8% to 79.0%. That is 2 questions out of 62, so I report it as small.

### Answers (all 72 questions, `gemma-4-31b-it` on the Gemini API free tier)
| Metric | Result |
|---|---|
| Correct answers, answerable questions | **53 / 62 (85.5%)** |
| Correct when it chose to answer (precision) | **53 / 55 (96.4%)** |
| Unanswerable questions refused | **10 / 10** |
| False refusals ("not in the reports" when it is) | 7 / 62 (11.3%) |
| Citations that point to a retrieved page | 100% |
| Numbers in answers found on a cited page | 100% |
| Median latency / tokens per question | 41 s (free-tier queueing) / ~2,550 in, ~90 out |

The system is tuned to refuse rather than guess: of the 9 misses, 7 are refusals and only 2 are wrong answers.
Scoring is automatic: an answer is correct when it contains the gold figure or name (`answer_pattern`), a refusal
is correct only for the unanswerable set.

**Two gold answers were widened after reading the reports**, because the report itself states two numbers:
L&T's permanent headcount (58,244 in the Board's report, 52,505 in the BRSR section) and Reliance's capex
(1,31,107 in the MD&A, 1,39,967 on the cash-flow line that also includes spectrum). Both figures now count, and
the reason is recorded next to the question.

### KPI table (5 companies × 5 KPIs, checked against values I verified by hand)
Each value comes back as a Pydantic object with value, unit, basis (consolidated/standalone), page and a verbatim
quote; the quote must be found on that page. A cell is correct within 1% of the hand-verified value.

| Version | Model | Correct | Wrong / invented | Not returned |
|---|---|---|---|---|
| v1: plain hybrid search | gemma-4-31b-it | 16 / 25 | 4 | 5 (returned a list, rejected by the schema) |
| **v2: consolidated pages first + one schema repair** | gemma-4-31b-it | **22 / 25** | 2 | 1 (server busy) |
| v2 | gemini-3.7-flash | 20 / 25 | 1 | 4 (daily quota ran out) |

- **The v1 errors were basis errors**: the model picked the *standalone* cash flow or balance sheet (same line items,
  smaller numbers) for Reliance debt, Sun Pharma capex and Titan capex, and said so in its `basis` field. Putting
  chunks from consolidated statement pages first in the context fixed all three.
- **EBITDA is the hard one.** It is not a line in the financial statements. Both models took Reliance's "operating
  profit before working capital changes" (1,66,904) from the cash flow instead of the EBITDA in the MD&A
  (1,83,422), and Gemma invented an EBITDA for Titan from the same cash-flow line, where the report states none.
- **Sun Pharma states two EBITDA figures** (₹153 billion in the Chairman's message, ₹144,299.8 million in the
  performance highlights); both count, recorded in `evals/kpi_gold.csv`.
- I found three mistakes in my own Reliance gold values (MD&A figures mixed with statement figures) while checking
  the model's answers, and corrected them before the final scoring.

## Failure analysis
Retrieval misses (hybrid, before the phrase fix) fall into three groups:
1. **Very long reports drown the right page.** L&T's report is 738 pages; "other income", "net worth" and the AGM
   date appear on dozens of pages of notes and tables, and the narrative page that states the answer ranks below them.
2. **Narrative vs table wording.** "How much capital expenditure did Reliance incur" matches hundreds of cash-flow
   table cells; the sentence "Capital expenditure for the financial year stood at ..." ranked lower until word
   pairs were indexed.
3. **Short entity questions.** "Who are Titan's auditors?" has almost no words to match; the auditor's name sits in a
   one-line corporate-information box.

Answer failures (Gemma run, 9 of 62 answerable questions):
- **8 of the 9 trace back to retrieval.** The evidence was not in the top 5 chunks for b07, b11, l09, l11, r04,
  r05, r09 and t05, and the model said "not in the reports" or answered from the closest passage. Answering is
  not the bottleneck; finding the page is.
- **Wrong entity of the right type.** "Who are Titan's auditors?" was answered with the *secretarial* auditor,
  because the statutory auditor's page was not retrieved. The answer was grounded in a real page, so the numeric
  check could not catch it. A question-type check ("statutory" vs "secretarial") would.
- **Partly right.** For "why was Bajaj Auto's consolidated profit hit", the model found the share of loss from
  the associate but did not name KTM / Pierer Mobility, so it is scored wrong.
- **Comparison questions** first failed because search for "Bajaj Auto or Titan" returned chunks from one company
  only. Comparisons now search each named company separately and take an equal share of chunks; one of the two
  comparison questions is answered correctly, the other ("same statutory auditor?") is still refused.
- **The grounding check flagged page numbers as numbers.** "(page 38)" in an answer was treated as a figure that
  must appear on the page. Citation text is now stripped before the check; after the fix 100% of figures are
  grounded.

## Problems found and fixed
- **Four company websites refused automated downloads** (Infosys, TCS, Hindustan Unilever and Tata Steel returned
  "Access Denied" pages saved as `.pdf`). I check that every download starts with `%PDF` and kept the five reports
  that downloaded cleanly, instead of using copies from third-party sites.
- **Reliance's PDF prints two report pages per PDF page.** Citations use the PDF page number (what you jump to in
  a viewer), which can differ from the number printed on the page.
- **Rupee signs come out as odd letters** (`J`, `K`, `H`, `` ` ``) depending on the font in each PDF. Numbers are
  matched on digits, so this does not break scoring or grounding checks.
- **The reranker run overwrote the main results** because both wrote the same file. Each run now writes its own
  file (`retrieval_eval_<tag>.csv`).
- **A hung HTTP call can stall an eval for hours.** The Gemini client now has a timeout, retries with backoff, and
  a disk cache so reruns only pay for what is missing.
- **The free tier's daily quotas ran out** across all Gemini models during one night of evals. The eval writes as
  it goes and resumes from the cache.

## Data and copyright
The annual reports are public documents published by each company; they are **not stored in this repo**.
`python -m src.fetch` downloads them from the companies' own websites (`src/config.py: SOURCES`) and rebuilds the
chunks. The repo stores only the embeddings and a manifest of chunk hashes, and the app checks that the rebuilt
chunks match the stored embeddings.

## Run it
```bash
pip install -r requirements.txt
cp .env.example .env                 # GEMINI_API_KEY=... (free key from https://aistudio.google.com)
python -m src.fetch                  # download the 5 PDFs and chunk them
python -m src.retrieve               # (optional) rebuild embeddings, ~13 min on a laptop CPU
python -m evals.retrieval_eval       # retrieval table
python -m evals.answer_eval          # answers, refusals, grounding
python -m src.kpi                    # KPI table vs hand-verified values
streamlit run app/streamlit_app.py
pytest -q
```

### Deploy on Streamlit Community Cloud (free)
1. share.streamlit.io → **Create app** → this repo, branch `main`, main file `app/streamlit_app.py`.
2. **Advanced settings → Secrets:** `GEMINI_API_KEY = "your key"` for live questions. Without it the app shows
   the recorded evaluation answers.
3. The first start downloads the five PDFs from the company websites and indexes them (about a minute).

## Screenshots
| Ask (keyless demo mode) | Evaluation |
|---|---|
| ![Ask](docs/screenshots/01_ask.png) | ![Evaluation](docs/screenshots/04_evaluation.png) |
| **Search the reports** | **KPI table** |
| ![Search](docs/screenshots/02_search_the_reports.png) | ![KPI](docs/screenshots/03_kpi_table.png) |

## CV bullets
- Built a cited question-answering system over 5 NIFTY 50 annual reports (1,966 pages) with hybrid BM25 +
  embedding search; evaluated 7 retrieval variants on 62 questions and shipped the one with the best hit@5 (79%,
  vs 68% BM25 and 74% dense), rejecting cross-encoder rerankers that added 3–8 s per query without gains.
- Designed for "no invented numbers": answers cite pages, every figure is checked against the cited page
  (100% grounded), and the model refused all 10 unanswerable questions while answering 96% of the rest correctly
  when it answered.
- Automated a 25-cell KPI table (revenue, PAT, EBITDA, capex, debt) with schema-validated extraction and page
  quotes; raised accuracy against hand-verified values from 16/25 to 22/25 by diagnosing standalone-vs-consolidated
  errors.
