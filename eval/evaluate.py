"""
evaluate.py
-----------
Measures the running RAG API on a set of test questions and prints the numbers
you can honestly put on a resume. It can run the same questions through either
pipeline, so you can compare them:

    python eval/evaluate.py --mode classic    # original: vector search only
    python eval/evaluate.py --mode graph      # LangGraph flow with hybrid search
    python eval/compare.py                    # side-by-side table of the two runs

For each question in eval/questions.csv it records:
  - response time (retrieval, generation, total)
  - for "in_doc" questions: was the expected page among the retrieved sources?
    and was the question wrongly refused or sent back for clarification?
  - for "out_of_doc" questions: did the system correctly decline to answer?
  - the best vector-similarity score, so you can pick a good MIN_DENSE_SCORE

Start the API first (uvicorn main:app, or the Docker container), then run it.
Results are saved to eval/results_<mode>.csv and eval/summary_<mode>.json.
(The older eval/results.csv and eval/summary.json come from the first version.)
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

import requests

REFUSAL_TEXT = "i don't have enough information"


def page_matches(sources, expected_source, expected_page):
    for s in sources:
        same_page = str(s.get("page")) == str(expected_page)
        same_file = (not expected_source) or s.get("source") == expected_source
        if same_page and same_file:
            return True
    return False


def judge(question, data):
    """Turns one API answer into one result row."""
    declined = REFUSAL_TEXT in data["answer"].lower()
    route = data.get("route", "classic")
    if question["type"] == "in_doc":
        correct = page_matches(data["sources"], question.get("expected_source", ""), question["expected_page"])
    else:  # out_of_doc: the right behaviour is to decline
        correct = declined
    scores = [s.get("score") or 0.0 for s in data["sources"]]
    return {
        "question": question["question"],
        "type": question["type"],
        "correct": int(correct),
        "declined": int(declined),
        "route": route,
        "top_score": round(max(scores), 3) if scores else "",
        "retrieval_ms": data["timing_ms"]["retrieval"],
        "generation_ms": data["timing_ms"]["generation"],
        "total_ms": data["timing_ms"]["total"],
        "answer": data["answer"],
    }


def summarise(rows, mode):
    in_doc = [r for r in rows if r["type"] == "in_doc"]
    out_doc = [r for r in rows if r["type"] == "out_of_doc"]
    totals = [r["total_ms"] for r in rows]
    return {
        "mode": mode,
        "questions_tested": len(rows),
        "retrieval_hit_rate": f"{sum(r['correct'] for r in in_doc)}/{len(in_doc)}" if in_doc else None,
        "correct_refusals": f"{sum(r['correct'] for r in out_doc)}/{len(out_doc)}" if out_doc else None,
        "answerable_but_declined": sum(r["declined"] for r in in_doc),
        "sent_back_for_clarification": sum(r["route"] == "clarify" for r in rows),
        "avg_total_ms": round(statistics.mean(totals), 1) if totals else None,
        "median_total_ms": round(statistics.median(totals), 1) if totals else None,
        "avg_retrieval_ms": round(statistics.mean(r["retrieval_ms"] for r in rows), 1) if rows else None,
        "avg_generation_ms": round(statistics.mean(r["generation_ms"] for r in rows), 1) if rows else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--questions", default="eval/questions.csv")
    parser.add_argument("--out", default="eval")
    parser.add_argument("--mode", choices=["classic", "graph"], default="graph")
    args = parser.parse_args()

    with open(args.questions, newline="", encoding="utf-8") as f:
        questions = [row for row in csv.DictReader(f) if row.get("question", "").strip()]
    if not questions:
        raise SystemExit("No questions found. Fill in eval/questions.csv first.")

    rows = []
    for i, q in enumerate(questions, start=1):
        resp = requests.post(f"{args.url}/api/ask", json={"question": q["question"], "mode": args.mode}, timeout=120)
        resp.raise_for_status()
        row = judge(q, resp.json())
        rows.append(row)
        print(f"[{i}/{len(questions)}] {'OK ' if row['correct'] else 'MISS'} {row['route']:8} "
              f"{row['total_ms']:>8.1f} ms  top={row['top_score']}  {q['question'][:50]}")

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    with open(out / f"results_{args.mode}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarise(rows, args.mode)
    with open(out / f"summary_{args.mode}.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n===== SUMMARY =====")
    for k, v in summary.items():
        print(f"{k:28}: {v}")
    print(f"\nSaved {out / f'results_{args.mode}.csv'} and {out / f'summary_{args.mode}.json'}")


if __name__ == "__main__":
    main()
