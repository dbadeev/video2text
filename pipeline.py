import tempfile
from pathlib import Path

import modal

from app import app
from preprocessor import extract_audio, split_audio_by_segments
from vad import VADProcessor
from asr import GigaAMInference
from splitter import process_long_text

@app.local_entrypoint()
def main(video_path: str, output_path: str = "output.txt"):
    """Run the full video-to-text pipeline.

    Usage:
        modal run pipeline.py --video-path /path/to/video.mp4
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        audio_path = str(Path(tmp_dir) / "audio.wav")

        # Stage 1: Extract audio
        print("[1/4] Extracting audio from video...")
        extract_audio(video_path, audio_path)

        # Stage 2: Diarization
        print("[2/4] Running speaker diarization...")
        vad = VADProcessor()

        # Читаем локальный файл в память
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()

        # Отправляем байты в облако
        segments = vad.diarize.remote(audio_bytes)
        print(f"  Found {len(segments)} segments")

        # Stage 3: ASR
        print("[3/4] Transcribing audio chunks...")
        chunk_paths = split_audio_by_segments(audio_path, segments, tmp_dir)
        asr = GigaAMInference()
        # Читаем все локальные аудио-чанко в память
        chunk_bytes_list = []
        for path in chunk_paths:
            with open(path, "rb") as f:
                chunk_bytes_list.append(f.read())

        # Отправляем массив байтов в облако
        transcriptions = asr.transcribe_chunks.remote(chunk_bytes_list)

        # Разворачиваем возможные вложенные списки и фильтруем пустоты
        flat_texts = []
        for t in transcriptions:
            if isinstance(t, list):
                # Если это длинный фрагмент (список словарей)
                for sub_t in t:
                    if isinstance(sub_t, dict) and "text" in sub_t and sub_t["text"]:
                        flat_texts.append(sub_t["text"])
            elif isinstance(t, dict):
                # На всякий случай, если вернется одиночный словарь
                if "text" in t and t["text"]:
                    flat_texts.append(t["text"])
            elif isinstance(t, str) and t:
                # Если это обычная строка (короткий фрагмент)
                flat_texts.append(t)

        raw_text = " ".join(flat_texts)

        # Stage 4: LLM sentence splitting
        print("[4/4] Splitting into sentences via Nebius LLM...")
        # from splitter import process_long_text

        final_text = process_long_text.remote(raw_text)
        # final_text = process_long_text(raw_text)

        # Write output
        Path(output_path).write_text(final_text, encoding="utf-8")
        print(f"Done! Output saved to {output_path}")
