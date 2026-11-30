from splitters.text_splitter import TextSplitter


def test_short_text_stays_one_chunk():
    chunks = TextSplitter(500, 50)._split_text("A short sentence.")
    assert chunks == ["A short sentence."]


def test_long_text_is_split_and_every_word_is_kept():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = TextSplitter(200, 20)._split_text(text)
    assert len(chunks) > 1
    joined = " ".join(chunks)
    assert all(f"word{i}" in joined for i in range(400))


def test_documents_keep_metadata_and_get_chunk_numbers():
    docs = [{"text": "x " * 600, "metadata": {"source": "a.pdf", "page": 2}}]
    chunks = TextSplitter(200, 0).split_documents(docs)
    assert [c["metadata"]["chunk_id"] for c in chunks] == list(range(len(chunks)))
    assert all(c["metadata"]["source"] == "a.pdf" and c["metadata"]["page"] == 2 for c in chunks)


def test_blank_text_gives_no_chunks():
    assert TextSplitter()._split_text("   ") == []
