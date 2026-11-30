import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "eval" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


evaluate, compare = load("evaluate"), load("compare")

TIMING = {"retrieval": 10.0, "generation": 90.0, "total": 100.0}


def data(answer, sources, route="answer"):
    return {"answer": answer, "sources": sources, "route": route, "timing_ms": TIMING}


IN_DOC = {"question": "q", "type": "in_doc", "expected_source": "a.pdf", "expected_page": "3"}
OUT_DOC = {"question": "q", "type": "out_of_doc"}


def test_in_doc_is_correct_when_the_expected_page_was_retrieved():
    hit = data("x", [{"source": "a.pdf", "page": 3, "score": 0.6}])
    miss = data("x", [{"source": "a.pdf", "page": 4, "score": 0.6}])
    wrong_file = data("x", [{"source": "b.pdf", "page": 3, "score": 0.6}])
    assert evaluate.judge(IN_DOC, hit)["correct"] == 1
    assert evaluate.judge(IN_DOC, miss)["correct"] == 0
    assert evaluate.judge(IN_DOC, wrong_file)["correct"] == 0


def test_out_of_doc_is_correct_only_when_declined():
    refusal = data("I don't have enough information to answer that.", [], "refuse")
    assert evaluate.judge(OUT_DOC, refusal)["correct"] == 1
    assert evaluate.judge(OUT_DOC, data("Paris.", [{"score": 0.4}]))["correct"] == 0


def test_top_score_is_recorded_for_threshold_tuning():
    assert evaluate.judge(IN_DOC, data("x", [{"source": "a.pdf", "page": 3, "score": 0.61234}]))["top_score"] == 0.612


def test_summary_counts_wrongly_declined_and_clarified_questions():
    rows = [
        evaluate.judge(IN_DOC, data("x", [{"source": "a.pdf", "page": 3, "score": 0.6}])),
        evaluate.judge(IN_DOC, data("I don't have enough information to answer that.", [], "refuse")),
        evaluate.judge(OUT_DOC, data("I don't have enough information to answer that.", [], "refuse")),
        evaluate.judge(OUT_DOC, data("please be specific", [], "clarify")),
    ]
    summary = evaluate.summarise(rows, "graph")
    assert summary["retrieval_hit_rate"] == "1/2" and summary["correct_refusals"] == "1/2"
    assert summary["answerable_but_declined"] == 1 and summary["sent_back_for_clarification"] == 1
    assert summary["median_total_ms"] == 100.0


def test_compare_table_lists_both_modes():
    text = compare.table({"retrieval_hit_rate": "17/20"}, {"retrieval_hit_rate": "18/20"})
    assert "17/20" in text and "18/20" in text and "classic" in text and "graph" in text
