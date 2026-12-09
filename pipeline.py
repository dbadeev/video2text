import io
import json
import logging
import time
from pathlib import Path

import soundfile as sf

from app import app
from preprocessor import extract_audio
from segments import (SR, merge_segments, drop_short, split_long_segments, pack_segments,
                      pad_segments, slice_chunks, make_batches)
from vad import VADProcessor
from asr import GigaAMInference
from splitter import process_long_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("v2t")


def _timer(d: dict, name: str, t0: float):
    d[name] = round(time.time() - t0, 1)
    log.info(f"  [{name}] {d[name]} с")


@app.local_entrypoint()
def main(
    video_path: str,
    output_path: str = "output.txt",
    # asr = e2e-текст GigaAM без LLM; clean = LLM убирает паразитов; punctuation = LLM по raw;
    # both = asr + clean
    mode: str = "both",
    asr_mode: str = "chunks",       # chunks (Silero + батчи) | longform (нативный GigaAM VAD, эксперимент)
    max_batch_items: int = 16,
    max_batch_seconds: float = 240.0,
):
    out = Path(output_path)
    stem, suf = out.stem, (out.suffix or ".txt")
    art = out.parent / f"{stem}_artifacts"
    art.mkdir(parents=True, exist_ok=True)
    tm: dict = {}
    T0 = time.time()

    # 1. аудио
    t = time.time()
    audio_path = str(art / "audio.wav")
    extract_audio(video_path, audio_path)
    wav, sr = sf.read(audio_path, dtype="float32")
    assert sr == SR and wav.ndim == 1
    total = len(wav) / SR
    audio_bytes = Path(audio_path).read_bytes()
    _timer(tm, "1_audio", t)
    log.info(f"  длительность {total / 60:.1f} мин")

    # 2-3. ASR
    gm = GigaAMInference()
    if asr_mode == "longform":
        t = time.time()
        segs_out = gm.transcribe_longform.remote(audio_bytes)
        _timer(tm, "3_asr_longform", t)
    else:
        t = time.time()
        raw = VADProcessor().detect_speech.remote(audio_bytes)
        segs = drop_short(merge_segments(raw, 0.4), 0.3)
        segs = split_long_segments(wav, segs, max_dur=25.0)
        segs = pack_segments(segs, target_dur=20.0, max_dur=25.0, max_gap=1.5)
        segs = pad_segments(segs, total, pad=0.15)
        _timer(tm, "2_vad", t)
        log.info(f"  сырых {len(raw)} -> чанков {len(segs)}")

        t = time.time()
        chunks = slice_chunks(wav, segs)
        batches = make_batches([s["end"] - s["start"] for s in segs], max_batch_items, max_batch_seconds)
        _timer(tm, "3a_slice", t)

        t = time.time()
        res = list(gm.transcribe_batch.map([[chunks[i] for i in b] for b in batches], order_outputs=True))
        flat = [r for batch in res for r in batch]
        segs_out = [{"start": s["start"], "end": s["end"], **r} for s, r in zip(segs, flat)]
        _timer(tm, "3b_asr", t)
        log.info(f"  батчей {len(batches)}")

    (art / "asr_segments.json").write_text(json.dumps(segs_out, ensure_ascii=False, indent=1), encoding="utf-8")
    e2e = "\n".join(s["e2e"] for s in segs_out if s.get("e2e"))
    raw_txt = " ".join(s["raw"] for s in segs_out if s.get("raw"))
    (art / "e2e.txt").write_text(e2e, encoding="utf-8")
    (art / "raw.txt").write_text(raw_txt, encoding="utf-8")
    log.info(f"  слов (e2e): {len(e2e.split())}")

    # 4. постобработка
    t = time.time()
    kinds = []
    if mode in ("asr", "both"):
        p = out.with_name(f"{stem}_asr{suf}")
        p.write_text(e2e, encoding="utf-8")
        log.info(f"  сохранён: {p}")
    if mode in ("clean", "both"):
        kinds.append("clean")
    if mode == "punctuation":
        kinds.append("punctuation")
    results = {}
    for k in kinds:
        src = raw_txt if k == "punctuation" else e2e
        r = process_long_text.remote(src, [k])[k]
        results[k] = r
        p = out.with_name(f"{stem}_{k}{suf}")
        p.write_text(r["text"], encoding="utf-8")
        log.info(f"  сохранён: {p}  (чанков {r['chunks']}, откатов {r['failed_chunks']})")
    _timer(tm, "4_llm", t)

    tm["total"] = round(time.time() - T0, 1)
    (art / "timings.json").write_text(json.dumps(tm, indent=1), encoding="utf-8")
    log.info(f"Готово: {tm}")
