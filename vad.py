import modal
from app import app, VAD_IMAGE

MIN_SEGMENT_DURATION = 0.5
MAX_MERGE_GAP = 0.4
MAX_SEGMENT_DURATION = 25.0

@app.cls(
    image=VAD_IMAGE,
    cpu=2,
    timeout=300,
)
class VADProcessor:
    @modal.enter()
    def load_model(self):
        from silero_vad import load_silero_vad
        print("[VAD] Загрузка модели Silero VAD...")
        self.model = load_silero_vad()
        print("[VAD] Модель загружена.")

    @modal.method()
    def detect_speech(self, audio_data: bytes) -> list[dict]:
        import tempfile, os
        from silero_vad import read_audio, get_speech_timestamps

        print(f"[VAD] Получено аудио: {len(audio_data) / 1024 / 1024:.1f} MB")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_data)
            tmp_path = tmp.name

        try:
            print("[VAD] Читаем аудио...")
            wav = read_audio(tmp_path)
            print(f"[VAD] Длина аудио: {wav.shape[0] / 16000:.1f} сек. Запуск VAD...")
            raw_segments = get_speech_timestamps(
                wav,
                self.model,
                return_seconds=True,
                min_speech_duration_ms=int(MIN_SEGMENT_DURATION * 1000),
                min_silence_duration_ms=300,
            )
            print(f"[VAD] Найдено {len(raw_segments)} сырых сегментов.")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        segments = [{"start": s["start"], "end": s["end"]} for s in raw_segments]
        segments = _merge_segments(segments, MAX_MERGE_GAP)
        segments = [s for s in segments if s["end"] - s["start"] >= MIN_SEGMENT_DURATION]
        segments = _split_long_segments(segments, MAX_SEGMENT_DURATION)

        print(f"[VAD] После обработки: {len(segments)} сегментов.")
        return segments

def _merge_segments(segments: list[dict], max_gap: float) -> list[dict]:
    """Объединить сегменты, разделённые паузой < max_gap секунд."""
    if not segments:
        return []
    merged = [segments[0].copy()]
    for seg in segments[1:]:
        if seg["start"] - merged[-1]["end"] < max_gap:
            merged[-1]["end"] = seg["end"]
        else:
            merged.append(seg.copy())
    return merged

def _split_long_segments(segments: list[dict], max_dur: float) -> list[dict]:
    """Разбить сегменты длиннее max_dur на равные части."""
    result = []
    for seg in segments:
        dur = seg["end"] - seg["start"]
        if dur <= max_dur:
            result.append(seg)
        else:
            import math
            n = math.ceil(dur / max_dur)
            step = dur / n
            for i in range(n):
                result.append({
                    "start": seg["start"] + i * step,
                    "end": seg["start"] + (i + 1) * step,
                })
    return result