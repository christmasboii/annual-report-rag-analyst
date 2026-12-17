# Interview prep: annual-report RAG analyst

## 30-second pitch
I built a question-answering tool over five Indian companies' annual reports, about 2,000 pages. It combines
keyword and embedding search, answers only from the retrieved pages with page citations, and refuses when the
report doesn't say. I measured each part separately: retrieval finds the evidence in the top 5 for 79% of
questions, the answers are right 96% of the time when it answers, and it refused all 10 questions the reports
can't answer. Every number it gives is checked against the page it cites.

## Likely questions and my answers

**Why hybrid search instead of just embeddings?**
I measured both. BM25 is better at exact figures, names and dates; embeddings are better when the question uses
different words from the report. Fusing the two rankings lifted hit@10 from 79% to 90%. Fusion is rank-based
(reciprocal rank fusion), so I didn't have to calibrate two different score scales.

**Did you use a reranker?**
I tested two. The MS MARCO MiniLM cross-encoder made hit@5 slightly worse; it was trained on web search snippets,
not financial tables. The bge reranker improved the first position a bit (MRR 0.616 → 0.643) but not hit@5, and it
costs 8 seconds a question on a CPU. So I left it out. A reranker is not free accuracy; it has to be measured.

**How do you stop it from making up numbers?**
Three layers. The prompt allows only the excerpts and a `NOT_IN_REPORT` answer. The output is a Pydantic schema
with citations. Then code checks that each cited page was actually retrieved and that every number in the answer
appears on a cited page. In the final run, 100% of the numbers passed that check.

**What is your accuracy?**
I report four numbers, because one hides the trade-off: 53/62 correct on answerable questions, 96% correct when
it answers, 10/10 refusals on unanswerable questions, and 11% false refusals. The system prefers to refuse over
guessing; in finance that's the right default, but the false-refusal rate is what I'd work on next.

**What failed?**
8 of the 9 misses were retrieval: the page with the answer wasn't in the top 5. The others: it named Titan's
secretarial auditor when asked for the auditor, and it explained Bajaj's profit hit without naming KTM.

**What surprised you?**
That my own gold answers had mistakes. For Reliance I had mixed MD&A figures with financial-statement figures, and
two questions have two different numbers in the same report (headcount in two sections, capex with and without
spectrum). I fixed the gold, kept a note per question, and re-scored. Evaluation data needs the same review as code.

**How did you handle the KPI table?**
Each KPI is a separate extraction into a schema with value, unit, basis (consolidated or standalone), page and a
verbatim quote. A value counts only if the quote is on that page. The first version often took standalone figures;
putting consolidated-statement pages first in the context fixed most of that. Gemma also sometimes returned a list
of candidates instead of one object; one repair prompt handles that.

**Why these five companies?**
They are the NIFTY 50 reports I could download directly from the companies' own websites. Four others blocked
automated downloads, and I chose not to use third-party copies of the PDFs.

**What does it cost?**
About 2,550 input and 90 output tokens per question. It runs on the free tier with a disk cache, so re-running the
evaluation only pays for new calls. Embeddings are computed locally once (about 13 minutes on a laptop CPU).

**How would you scale it to 500 companies?**
Precompute embeddings in a vector store, add document-section metadata so searches can target the statements,
batch ingestion, and keep the evaluation set growing with every new failure type.
