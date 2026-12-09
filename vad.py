import modal
from app import app, VAD_IMAGE

MIN_SPEECH_MS = 300
MIN_SILENCE_MS = 300


@app.cls(image=VAD_IMAGE, cpu=2, timeout=300)
class VADProcessor:
    @modal.enter()
    def load_model(self):
        from silero_vad import load_silero_vad
        self.model = load_silero_vad()

    @modal.method()
    def detect_speech(self, audio_data: bytes) -> list[dict]:
        """Только сырые сегменты Silero. Объединение/разрез/упаковка — локально (segments.py)."""
        import io
        import numpy as np, soundfile as sf, torch
        from silero_vad import get_speech_timestamps
        x, sr = sf.read(io.BytesIO(audio_data), dtype="float32")
        assert sr == 16000, f"ожидался 16 кГц, получено {sr}"
        raw = get_speech_timestamps(torch.from_numpy(x), self.model, sampling_rate=16000,
                                    return_seconds=True,
                                    min_speech_duration_ms=MIN_SPEECH_MS,
                                    min_silence_duration_ms=MIN_SILENCE_MS)
        print(f"[VAD] {len(x) / 16000:.0f} с аудио, {len(raw)} сырых сегментов")
        return [{"start": s["start"], "end": s["end"]} for s in raw]
