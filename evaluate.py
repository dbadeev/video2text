"""Метрики для регрессионных тестов: WER и доля изменённых слов."""
from __future__ import annotations
import sys
from textproc import norm_words


def wer(ref: str, hyp: str) -> float:
    import jiwer
    r, h = " ".join(norm_words(ref)), " ".join(norm_words(hyp))
    return jiwer.wer(r, h)


if __name__ == "__main__":
    ref, hyp = open(sys.argv[1], encoding="utf-8").read(), open(sys.argv[2], encoding="utf-8").read()
    print(f"WER = {wer(ref, hyp):.4f}")
