"""Annual Report Analyst: ask questions about five NIFTY 50 companies' FY2024-25 annual reports."""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

for k in ("GEMINI_API_KEY", "GEMINI_MODEL"):
    try:
        if k in st.secrets and not os.getenv(k):
            os.environ[k] = st.secrets[k]
    except Exception:  # no secrets file
        pass

st.set_page_config(page_title="Annual Report Analyst", page_icon="📑", layout="wide")
REPORTS = ROOT / "reports"
LIVE = bool(os.getenv("GEMINI_API_KEY"))
# recorded results: prefer the Gemini run, fall back to the open Gemma run
RESULT_MODELS = ["gemini-3.5-flash-lite", "gemma-4-31b-it"]


def result_file(pattern: str):
    for m in RESULT_MODELS:
        p = REPORTS / pattern.format(m=m)
        if p.exists():
            return p
    return None


FIRST_RUN = "First start: downloading the annual reports from the company websites and indexing them (about a minute)..."


@st.cache_resource(show_spinner=FIRST_RUN)
def index_status():
    from src.fetch import ensure_index
    return ensure_index()


@st.cache_data
def recorded():
    p = result_file("answer_eval_rows_{m}.jsonl")
    if p is None:
        return pd.DataFrame()
    return pd.DataFrame([json.loads(line) for line in open(p, encoding="utf-8")])


def read_json(pattern):
    p = result_file(pattern)
    return json.loads(p.read_text(encoding="utf-8")) if p is not None else None


st.title("📑 Annual Report Analyst")
st.caption("Hybrid search (BM25 + embeddings) over the FY2024-25 annual reports of Bajaj Auto, Larsen & Toubro, "
           "Reliance Industries, Sun Pharma and Titan (1,966 pages). Every answer cites its pages, and the model "
           "refuses when the reports don't support an answer.")

status = index_status()
if status.get("aligned", 0) < 0.99:
    st.warning(f"Index check: only {status.get('aligned', 0):.0%} of chunks match the stored embeddings "
               f"(failed downloads: {status.get('failed_downloads')}). Search quality may be lower.")

tabs = st.tabs(["Ask", "Search the reports", "KPI table", "Evaluation"])

with tabs[0]:
    if LIVE:
        q = st.text_input("Question", "What was Larsen & Toubro's order inflow in FY2024-25?")
        if st.button("Answer", type="primary") and q:
            from src.answer import answer
            with st.spinner("Searching and answering..."):
                r = answer(q)
            if "error" in r:
                st.error(r["error"])
            elif r["refused"]:
                st.info("**Not in the reports.** The retrieved pages don't support an answer, so the model declined.")
            else:
                st.success(r["answer"])
                st.write("Cited: " + ", ".join(f"{c['company']} p.{c['page']}" for c in r["citations"]))
                checks = []
                checks.append("✅ citations are retrieved pages" if r["citations_valid"]
                              else "⚠️ a citation is not a retrieved page")
                checks.append("✅ every number appears on a cited page" if r["numbers_grounded"]
                              else f"⚠️ numbers not found on cited pages: {r['ungrounded_numbers']}")
                st.caption(" · ".join(checks))
            st.caption("Retrieved: " + ", ".join(f"{c} p.{p}" for c, p in r["retrieved"]))
    else:
        rec = recorded()
        st.info("Demo mode (no API key): showing the recorded answers from the evaluation run. "
                "Add `GEMINI_API_KEY` in the app's secrets to ask your own questions.")
        if rec.empty:
            st.write("No recorded answers yet.")
        else:
            rec = rec[rec.status != "infra_error"]
            pick = st.selectbox("Question", rec.question.tolist())
            r = rec[rec.question == pick].iloc[0]
            if r.refused:
                st.info("**Not in the reports.** The model declined to answer.")
            else:
                st.success(r.answer)
                st.write("Cited: " + ", ".join(f"{c['company']} p.{c['page']}" for c in r.citations))
            st.caption(f"Gold answer: {r.gold} · scored: {r.status}")

with tabs[1]:
    from src.retrieve import search
    c1, c2 = st.columns([3, 1])
    sq = c1.text_input("Search", "capital expenditure for the year")
    mode = c2.selectbox("Method", ["hybrid", "bm25", "dense"])
    if sq:
        res = search(sq, k=8, mode=mode)
        for r in res.itertuples():
            with st.expander(f"{r.company} · page {r.page}"):
                st.write(r.text)

with tabs[2]:
    p = result_file("kpi_table_{m}.csv")
    if p is not None:
        k = pd.read_csv(p)
        st.markdown("Extracted by the LLM into a Pydantic schema, each with its page and quote, then checked against "
                    "a hand-verified table. **Rs crore.** Sun Pharma reports in Rs million, converted here.")
        piv = k.pivot(index="company", columns="kpi", values="value_crore")[["revenue", "ebitda", "pat", "capex", "debt"]]
        st.dataframe(piv.style.format("{:,.0f}", na_rep="not stated"), width="stretch")
        show = k[["company", "kpi", "value_crore_gold", "value_crore", "basis", "page", "quote_on_page", "status"]]
        st.dataframe(show, width="stretch", hide_index=True)
        m = k.dropna(subset=["value_crore"]).pivot(index="company", columns="kpi", values="value_crore")
        if {"pat", "revenue"} <= set(m.columns):
            m["PAT margin %"] = 100 * m.pat / m.revenue
            st.plotly_chart(px.bar(m.reset_index(), x="company", y="PAT margin %", title="PAT margin, FY2024-25"),
                            width="stretch")
    else:
        st.write("KPI table not built yet (`python -m src.kpi`).")

with tabs[3]:
    st.subheader("Retrieval: does the right passage come back?")
    st.caption("62 answerable questions. A hit means a retrieved passage from the right company "
               "contains the gold figure or name.")
    frames = []
    labels = {"main": "", "bge_reranker": " (bge reranker)", "bigrams": " + phrase BM25 (final)"}
    for tag, suffix in labels.items():
        p = REPORTS / f"retrieval_eval_{tag}.csv"
        if p.exists():
            d = pd.read_csv(p)
            if tag == "bigrams":
                d = d[d["mode"] == "hybrid"]
            d["mode"] = d["mode"] + suffix
            frames.append(d)
    if frames:
        st.dataframe(pd.concat(frames).drop(columns=["n"], errors="ignore"), width="stretch", hide_index=True)
    s = read_json("answer_eval_hybrid_{m}.json")
    if s:
        st.subheader("Answers")
        c = st.columns(4)
        c[0].metric("Correct (answerable)", f"{s['answer_accuracy']:.0%}")
        c[1].metric("Correct when it answers", f"{s['accuracy_when_answered']:.0%}")
        st.caption(f"Unanswerable questions refused: {s['unanswerable_refused']:.0%} · "
                   f"false refusals: {s['false_refusal_rate']:.0%}")
        c[2].metric("Numbers grounded on cited pages", f"{s['numbers_grounded']:.0%}")
        c[3].metric("Citations valid", f"{s['citations_valid']:.0%}")
        st.json(s, expanded=False)
    k = read_json("kpi_eval_{m}.json")
    if k:
        st.subheader("KPI extraction")
        st.json(k)
