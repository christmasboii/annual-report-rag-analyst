"""Answer eval: accuracy, refusal behaviour, citation validity and numeric grounding.

python -m evals.answer_eval [--mode hybrid] [--out reports/answer_eval_rows.jsonl]
"""
import argparse
import json
import re

import pandas as pd

from src.answer import answer
from src.config import GEMINI_MODEL, REPORTS

QFILE = "evals/questions.jsonl"


def score(q, r):
    if "error" in r:
        return {"status": "infra_error"}
    unans = q["type"] == "unanswerable"
    if unans:
        return {"status": "correct_refusal" if r["refused"] else "hallucinated"}
    if r["refused"]:
        return {"status": "false_refusal"}
    ok = re.search(q["answer_pattern"], r["answer"].replace("₹", "Rs "), re.I | re.S) is not None
    return {"status": "correct" if ok else "wrong"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="hybrid")
    ap.add_argument("--out", default=str(REPORTS / f"answer_eval_rows_{GEMINI_MODEL}.jsonl"))
    a = ap.parse_args()
    qs = [json.loads(line) for line in open(QFILE, encoding="utf-8")]
    rows = []
    with open(a.out, "w", encoding="utf-8") as f:
        for q in qs:
            r = answer(q["q"], mode=a.mode)
            s = score(q, r)
            row = {"id": q["id"], "type": q["type"], "gold": q["answer"], **r, **s}
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(q["id"], s["status"], flush=True)
    df = pd.DataFrame(rows)
    ok = df[df.status != "infra_error"]
    ans = ok[ok.type != "unanswerable"]
    una = ok[ok.type == "unanswerable"]
    given = ans[ans.status.isin(["correct", "wrong"])]
    summary = {
        "mode": a.mode, "n": len(df), "infra_errors": int((df.status == "infra_error").sum()),
        "answer_accuracy": round((ans.status == "correct").mean(), 3),
        "accuracy_when_answered": round((given.status == "correct").mean(), 3),
        "false_refusal_rate": round((ans.status == "false_refusal").mean(), 3),
        "unanswerable_refused": round((una.status == "correct_refusal").mean(), 3),
        "citations_valid": round(given.citations_valid.mean(), 3),
        "numbers_grounded": round(given.numbers_grounded.mean(), 3),
        "median_latency_s": round(ok.latency_s.median(), 2),
        "mean_in_tokens": round(ok.in_tokens.mean()), "mean_out_tokens": round(ok.out_tokens.mean()),
        "models": ok.model.value_counts().to_dict(),
    }
    (REPORTS / f"answer_eval_{a.mode}_{GEMINI_MODEL}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
