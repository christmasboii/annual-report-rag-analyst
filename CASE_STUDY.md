# Case study: an annual-report analyst that cites its pages and says "not in the report"

## The problem
Equity and credit analysts spend hours inside 300–700 page annual reports looking for a handful of facts: revenue,
debt, capex, the dividend, who the auditor is. Ctrl+F finds words, not answers, and a general chatbot will happily
produce a plausible number that is not in the report. For this work a wrong number is worse than no number.

So the goal was: **answer from the report only, show the page to check, and refuse when the report doesn't say.**
And measure each of those separately instead of reporting one "accuracy".

## Data
FY2024-25 annual reports of five NIFTY 50 companies (Bajaj Auto, Larsen & Toubro, Reliance Industries, Sun
Pharmaceutical, Titan), downloaded from each company's investor website: 1,966 PDF pages, 5,501 chunks of
220 words. Four other companies' websites blocked automated downloads; I did not substitute third-party copies.

## What I built
- **Ingestion:** PyMuPDF page text → overlapping chunks that keep company and page number.
- **Retrieval:** BM25 (words plus word pairs) and local `bge-small` embeddings, fused with reciprocal rank fusion,
  filtered to the company the question names. Comparison questions search each company separately.
- **Answering:** the LLM sees only the retrieved excerpts and must return JSON (Pydantic-validated) with citations,
  or `NOT_IN_REPORT`.
- **Checks after generation:** every citation must be a retrieved page, and every number in the answer must appear
  on a cited page.
- **KPI table:** revenue, PAT, EBITDA, capex and debt per company, each with a page and a verbatim quote that is
  checked against the page text, then compared with values I verified by hand.
- **Streamlit app** with live mode (own API key) and a keyless mode that shows recorded answers.

## How I measured it
| Test | What it checks |
|---|---|
| 62 answerable questions with evidence patterns | Retrieval hit@k and MRR, answer accuracy |
| 10 unanswerable questions | Does it refuse instead of inventing? |
| Citation and number checks | Is every claim traceable to a page? |
| 25 KPI cells vs hand-verified values | Structured extraction accuracy within 1% |
| 7 retrieval variants | BM25, dense, hybrid, two rerankers, filter on/off, word pairs |

## Results
- Retrieval: hybrid search finds the evidence in the top 5 for **79%** of questions (BM25 68%, dense 74%) and in
  the top 10 for 90%. Cross-encoder rerankers added 3–8 seconds per question without improving hit@5.
- Answers: **53/62 correct, 96% precision when it answers, 10/10 unanswerable questions refused**, 100% of
  citations valid and 100% of numbers found on the cited page.
- KPI table: **22/25 cells within 1%** of hand-verified values (v1: 16/25). The remaining misses are EBITDA,
  which isn't a line item in the statements, and one call the free-tier server never answered.

## What went wrong and what I changed
1. **Most answer failures were retrieval failures.** 8 of 9 misses had no evidence in the top 5 chunks. The model
   refused instead of guessing, which is the behaviour I wanted, but it means the next gain is in search.
2. **Comparisons only saw one company.** Fixed by searching each named company separately.
3. **The KPI extractor picked standalone statements** (same line items, smaller numbers) instead of consolidated.
   Fixed by moving consolidated-statement pages to the front of the context.
4. **My own gold answers were wrong twice.** For Reliance I had mixed figures from the MD&A and the statements,
   and two questions have two figures stated in the same report. I corrected the gold and wrote down why.
5. **Page numbers in answers were flagged as ungrounded numbers.** Citation text is now stripped first.

## What I would do next
- A metadata layer for document sections (statements, notes, MD&A, BRSR) so "consolidated revenue" searches only
  the consolidated statements.
- Table-aware parsing; much of the remaining difficulty is numbers in tables flattened into text.
- More companies, once their sites can be fetched politely, and questions written by an analyst rather than by me.
