import logging
import tempfile
from pathlib import Path

import modal
from app import app
from preprocessor import extract_audio, split_audio_by_segments
from vad import VADProcessor
from asr import GigaAMInference
from splitter import process_long_text

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


@app.local_entrypoint()
def main(
    video_path: str,
    output_path: str = "output.txt",
    mode: str = "both",         # "punctuation" | "clean" | "both"
):
    """
    Полный пайплайн video → текст.

    Использование:
        modal run pipeline.py --video-path lecture.mp4
        modal run pipeline.py --video-path lecture.mp4 --mode clean
    """
    output = Path(output_path)

    with tempfile.TemporaryDirectory() as tmp_dir:
        audio_path = str(Path(tmp_dir) / "audio.wav")

        # ── Этап 1: Извлечение аудио ──────────────────────────────────
        logger.info("\n[1/4] Извлечение аудио из видео...")
        extract_audio(video_path, audio_path)

        # ── Этап 2: VAD (Silero, CPU) ─────────────────────────────────
        logger.info("\n[2/4] Детекция речевых сегментов (Silero VAD)...")
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()

        vad = VADProcessor()
        segments = vad.detect_speech.remote(audio_bytes)
        logger.info(f"\n  Найдено сегментов: {len(segments)}")

        # ── Этап 3: ASR (GigaAM v3, параллельно) ─────────────────────
        logger.info("\n[3/4] Транскрибация чанков (GigaAM v3, parallel map)...")
        chunk_paths = split_audio_by_segments(audio_path, segments, tmp_dir)

        chunk_bytes_list = []
        for path in chunk_paths:
            with open(path, "rb") as f:
                chunk_bytes_list.append(f.read())

        asr = GigaAMInference()
        # Параллельная обработка через Modal .map()
        transcriptions = list(asr.transcribe_single.map(chunk_bytes_list))

        raw_text = " ".join(t for t in transcriptions if t)
        logger.info(f"  Распознано слов: {len(raw_text.split())}")

        # ── Этап 4: Постобработка LLM ─────────────────────────────────
        logger.info(f"\n[4/4] Постобработка текста (mode={mode!r})...")
        results = process_long_text.remote(raw_text, mode=mode)

        # ── Запись результатов ────────────────────────────────────────
        stem = output.stem
        suffix = output.suffix or ".txt"
        parent = output.parent

        if "punctuation" in results:
            p = parent / f"{stem}_punctuation{suffix}"
            p.write_text(results["punctuation"], encoding="utf-8")
            logger.info(f"  Сохранён (с пунктуацией):    {p}")

        if "clean" in results:
            p = parent / f"{stem}_clean{suffix}"
            p.write_text(results["clean"], encoding="utf-8")
            logger.info(f"  Сохранён (очищенный):        {p}")

        logger.info("Готово.")
