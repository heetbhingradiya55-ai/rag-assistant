import pytest

from app.services.chunking import chunk_pages, clean_text, split_text


def test_short_text_is_one_chunk():
    assert split_text("Hello world.", 800, 150) == ["Hello world."]


def test_empty_text_gives_no_chunks():
    assert split_text("   \n\n  ", 800, 150) == []


def test_chunks_respect_size_limit():
    text = " ".join(f"Sentence number {i} is here." for i in range(300))
    chunks = split_text(text, 200, 40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_overlap_shares_text_between_neighbours():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = split_text(text, 200, 50)
    for a, b in zip(chunks, chunks[1:]):
        tail_words = a.split()[-3:]
        assert any(w in b.split()[:15] for w in tail_words)


def test_no_text_lost():
    words = [f"w{i}" for i in range(500)]
    chunks = split_text(" ".join(words), 150, 30)
    joined = " ".join(chunks)
    assert all(w in joined.split() for w in words)


def test_paragraphs_preferred_boundaries():
    para = "A" * 100
    text = f"{para}\n\n{para}\n\n{para}"
    chunks = split_text(text, 220, 0)
    assert chunks[0] == f"{para}\n\n{para}"
    assert chunks[1] == para


def test_very_long_word_is_hard_split():
    chunks = split_text("x" * 1000, 300, 50)
    assert all(len(c) <= 300 for c in chunks)


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        split_text("text", 100, 100)


def test_clean_text_normalises_whitespace():
    assert clean_text("a \t b\r\n\r\n\r\n\r\nc\x00") == "a b\n\nc"


def test_chunk_pages_keeps_page_numbers():
    chunks = chunk_pages([(1, "First page text."), (2, "Second page text.")], 800, 150)
    assert [c["page"] for c in chunks] == [1, 2]
    assert [c["index"] for c in chunks] == [0, 1]
