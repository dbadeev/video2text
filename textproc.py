"""Чистая текстовая логика постобработки (без modal/openai)."""
from __future__ import annotations
import re
from difflib import SequenceMatcher

SENT_END = re.compile(r"(?<=[.!?…])\s+")


def norm_words(text: str) -> list[str]:
    t = text.lower().replace("ё", "е")
    return re.findall(r"[a-zа-я0-9]+", t)


def punct_density(text: str) -> float:
    n = len(text.split())
    return len(re.findall(r"[.!?…]", text)) / max(n, 1)


def split_sentences(text: str) -> list[str]:
    parts = []
    for line in text.splitlines():
        parts += [p.strip() for p in SENT_END.split(line) if p.strip()]
    return parts


def chunk_by_sentences(text: str, max_words: int = 450) -> list[str]:
    """Чанки по границам предложений БЕЗ перекрытия — склейка тривиальна."""
    chunks, cur, n = [], [], 0
    for s in split_sentences(text):
        k = len(s.split())
        if cur and n + k > max_words:
            chunks.append(" ".join(cur))
            cur, n = [], 0
        cur.append(s)
        n += k
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def chunk_by_words(text: str, max_words: int = 600, overlap: int = 50) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    out, start = [], 0
    while start < len(words):
        end = min(start + max_words, len(words))
        out.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = end - overlap
    return out


def chunk_text(text: str, max_words: int = 450, overlap: int = 50,
               min_density: float = 1 / 60) -> tuple[list[str], bool]:
    """Возвращает (чанки, has_overlap). Есть пунктуация -> по предложениям без перекрытия."""
    if punct_density(text) >= min_density:
        return chunk_by_sentences(text, max_words), False
    return chunk_by_words(text, max_words, overlap), True


def deduplicate_seams(parts: list[str], window: int = 30) -> str:
    if not parts:
        return ""
    res = parts[0].splitlines()
    for part in parts[1:]:
        pl = part.splitlines()
        a = [l.strip() for l in res[-window:]]
        b = [l.strip() for l in pl[:window]]
        m = SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b))
        res = res + (pl[m.b + m.size:] if m.size > 0 else pl)
    return "\n".join(res)


def preservation_ratio(src: str, out: str) -> float:
    """Доля слов исходного текста, найденных в ответе LLM (по порядку)."""
    a, b = norm_words(src), norm_words(out)
    if not a:
        return 1.0
    m = SequenceMatcher(None, a, b, autojunk=False)
    return sum(t.size for t in m.get_matching_blocks()) / len(a)


def growth_ratio(src: str, out: str) -> float:
    a, b = len(norm_words(src)), len(norm_words(out))
    return b / max(a, 1)


def check_output(kind: str, src: str, out: str) -> bool:
    """punctuation: слова не меняются; clean: допускается удаление паразитов (до ~25%)."""
    if not out.strip():
        return False
    pr, gr = preservation_ratio(src, out), growth_ratio(src, out)
    if kind == "punctuation":
        return pr >= 0.97 and 0.97 <= gr <= 1.03
    return pr >= 0.75 and 0.75 <= gr <= 1.02
