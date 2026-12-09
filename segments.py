"""Чистая логика сегментов и нарезки (без modal/torch) — легко тестируется."""
from __future__ import annotations
import io
import numpy as np
import soundfile as sf

SR = 16000


def merge_segments(segs: list[dict], max_gap: float) -> list[dict]:
    if not segs:
        return []
    out = [dict(segs[0])]
    for s in segs[1:]:
        if s["start"] - out[-1]["end"] < max_gap:
            out[-1]["end"] = s["end"]
        else:
            out.append(dict(s))
    return out


def drop_short(segs: list[dict], min_dur: float) -> list[dict]:
    return [s for s in segs if s["end"] - s["start"] >= min_dur]


def quietest_point(wav: np.ndarray, sr: int, lo: float, hi: float,
                   frame_ms: int = 50, hop_ms: int = 25) -> float:
    """Время (сек) самого тихого места в [lo, hi] — для разреза длинного сегмента по паузе."""
    i0, i1 = int(lo * sr), min(int(hi * sr), len(wav))
    x = wav[i0:i1].astype(np.float32)
    fr, hp = int(sr * frame_ms / 1000), int(sr * hop_ms / 1000)
    if len(x) < fr:
        return (lo + hi) / 2
    n = 1 + (len(x) - fr) // hp
    rms = np.array([np.sqrt(np.mean(x[i * hp:i * hp + fr] ** 2)) for i in range(n)])
    rms = np.convolve(rms, np.ones(3) / 3, mode="same")
    k = int(np.argmin(rms))
    return lo + (k * hp + fr / 2) / sr


def split_long_segments(wav: np.ndarray, segs: list[dict], max_dur: float = 25.0,
                        min_part: float = 8.0, sr: int = SR) -> list[dict]:
    """Режет сегменты длиннее max_dur по самой тихой точке, а не на равные части."""
    out = []
    for s in segs:
        start, end = s["start"], s["end"]
        while end - start > max_dur:
            cut = quietest_point(wav, sr, start + min_part, start + max_dur)
            out.append({"start": start, "end": cut})
            start = cut
        out.append({"start": start, "end": end})
    return out


def pack_segments(segs: list[dict], target_dur: float = 20.0, max_dur: float = 25.0,
                  max_gap: float = 1.5) -> list[dict]:
    """Склеивает соседние короткие сегменты до ~target_dur: меньше вызовов ASR, больше контекста."""
    out: list[dict] = []
    for s in segs:
        if out:
            cur = out[-1]
            new_dur = s["end"] - cur["start"]
            if s["start"] - cur["end"] <= max_gap and new_dur <= max_dur and \
               (cur["end"] - cur["start"]) < target_dur:
                cur["end"] = s["end"]
                continue
        out.append(dict(s))
    return out


def pad_segments(segs: list[dict], total: float, pad: float = 0.15) -> list[dict]:
    """Небольшой запас по краям, чтобы не обрезать слова; соседи не перекрываются."""
    out = []
    for i, s in enumerate(segs):
        a = max(0.0, s["start"] - pad)
        b = min(total, s["end"] + pad)
        if out:
            a = max(a, out[-1]["end"])
        if i + 1 < len(segs):
            b = min(b, segs[i + 1]["start"])
        out.append({"start": a, "end": max(b, a)})
    return out


def wav_bytes(wav: np.ndarray, sr: int = SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def slice_chunks(wav: np.ndarray, segs: list[dict], sr: int = SR) -> list[bytes]:
    """Нарезка из массива в памяти (вместо N запусков ffmpeg)."""
    return [wav_bytes(wav[int(s["start"] * sr):int(s["end"] * sr)], sr) for s in segs]


def make_batches(durations: list[float], max_items: int = 16, max_seconds: float = 240.0) -> list[list[int]]:
    """Индексы чанков по батчам (порядок сохраняется)."""
    batches, cur, acc = [], [], 0.0
    for i, d in enumerate(durations):
        if cur and (len(cur) >= max_items or acc + d > max_seconds):
            batches.append(cur)
            cur, acc = [], 0.0
        cur.append(i)
        acc += d
    if cur:
        batches.append(cur)
    return batches
