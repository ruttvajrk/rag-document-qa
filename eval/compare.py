"""
compare.py
----------
Prints the classic and graph results side by side.
Run after:  python eval/evaluate.py --mode classic   and   python eval/evaluate.py --mode graph
"""

import json
from pathlib import Path

FIELDS = ["retrieval_hit_rate", "correct_refusals", "answerable_but_declined",
          "sent_back_for_clarification", "median_total_ms", "avg_retrieval_ms", "avg_generation_ms"]


def table(classic: dict, graph: dict) -> str:
    lines = [f"{'measure':30}{'classic':>12}{'graph':>12}", "-" * 54]
    for field in FIELDS:
        lines.append(f"{field:30}{str(classic.get(field)):>12}{str(graph.get(field)):>12}")
    return "\n".join(lines)


def main(folder: str = "eval") -> None:
    summaries = {}
    for mode in ("classic", "graph"):
        path = Path(folder) / f"summary_{mode}.json"
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run: python eval/evaluate.py --mode {mode}")
        summaries[mode] = json.loads(path.read_text())
    print(table(summaries["classic"], summaries["graph"]))


if __name__ == "__main__":
    main()
