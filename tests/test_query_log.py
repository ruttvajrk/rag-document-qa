from storage.query_log import QueryLogger, REFUSAL_TEXT

SOURCES = [{"source": "a.pdf", "page": 1, "score": 0.8}, {"source": "a.pdf", "page": "2", "score": 0.5},
           {"source": "b.pdf", "page": "?", "score": 0.1}]


def test_logging_and_stats(tmp_path):
    log = QueryLogger(str(tmp_path / "q.db"))
    log.log("q1", "an answer", SOURCES, 4, 10.0, 90.0)
    log.log("q2", REFUSAL_TEXT, [], 4, 5.0, 45.0)
    stats = log.stats()
    assert stats["total_questions"] == 2 and stats["declined_answers"] == 1
    assert stats["avg_total_ms"] == 75.0
    assert stats["most_retrieved_documents"][0] == {"source": "a.pdf", "times_retrieved": 2}


def test_non_numeric_page_is_stored_as_null(tmp_path):
    import sqlite3
    from contextlib import closing
    path = str(tmp_path / "q.db")
    QueryLogger(path).log("q", "a", SOURCES, 4, 1.0, 1.0)
    with closing(sqlite3.connect(path)) as conn:
        pages = [r[0] for r in conn.execute("SELECT page FROM sources ORDER BY rank")]
    assert pages == [1, 2, None]
