from textproc import *


def test_sentence_chunks_no_overlap():
    text = " ".join(f"Это предложение номер {i} в тексте." for i in range(200))
    chunks, ov = chunk_text(text, max_words=100)
    assert not ov
    assert " ".join(chunks).split() == text.split()
    assert all(len(c.split()) <= 100 for c in chunks)


def test_raw_text_uses_word_windows():
    text = " ".join(["слово"] * 1500)
    chunks, ov = chunk_text(text, max_words=600, overlap=50)
    assert ov and len(chunks) == 3


def test_dedup_seams():
    a = "a\nb\nc\nd"
    b = "c\nd\ne\nf"
    assert deduplicate_seams([a, b]) == "a\nb\nc\nd\ne\nf"


def test_preservation():
    src = "ну вот это ёж идёт домой"
    assert preservation_ratio(src, "Ну, вот, это ёж идёт домой.") == 1.0
    assert check_output("punctuation", src, "Ну, вот, это ёж идёт домой.")
    assert not check_output("punctuation", src, "Это ёж идёт домой.")
    long_src = "ну вот мы сегодня разберём как работает градиентный спуск на простом примере с одной переменной"
    assert check_output("clean", long_src, "Мы сегодня разберём, как работает градиентный спуск на простом примере с одной переменной.")
    assert not check_output("clean", src, "")
    assert not check_output("clean", src, "Ёж.")


def test_norm():
    assert norm_words("Ёж, ЕЖ!") == ["еж", "еж"]
