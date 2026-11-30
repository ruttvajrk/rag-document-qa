from prompts import build_messages, format_context

MATCHES = [{"source": "a.pdf", "page": 3, "text": "First {braces} chunk"},
           {"source": "b.pdf", "page": 9, "text": "Second chunk"}]


def test_context_labels_each_source():
    context = format_context(MATCHES)
    assert "[Source 1: a.pdf, page 3]" in context and "[Source 2: b.pdf, page 9]" in context


def test_messages_have_system_then_user_roles():
    messages = build_messages("What?", MATCHES)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "only the provided context" in messages[0]["content"]
    assert "Question: What?" in messages[1]["content"]


def test_curly_braces_in_documents_do_not_break_the_template():
    assert "First {braces} chunk" in build_messages("Q", MATCHES)[1]["content"]
