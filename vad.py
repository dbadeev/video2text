import modal

from app import app, VAD_IMAGE, HF_SECRET


DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"


@app.cls(
    # Прикрепляем app.py напрямую к базовому образу
    image=VAD_IMAGE.add_local_file("app.py", remote_path="/root/app.py"),
    gpu="L4",
    timeout=300,
    secrets=[HF_SECRET]
)
class VADProcessor:
    @modal.enter()
    def load_model(self):
        import os
        import torch
        from pyannote.audio import Pipeline
        self.pipeline = Pipeline.from_pretrained(
            DIARIZATION_MODEL,
            token=os.environ["HF_TOKEN"],
        )
        self.pipeline.to(torch.device("cuda"))

    @modal.method()
    def diarize(self, audio_data: bytes) -> list[dict]:
        import os
        import tempfile
        """Run speaker diarization, return list of {start, end, speaker}."""

        # Создаем временный файл внутри контейнера Modal
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_data)
            cloud_tmp_path = tmp.name

        try:
            # Получаем объект-обертку DiarizeOutput
            output = self.pipeline(cloud_tmp_path)

            # Извлекаем саму диаризацию
            # (также доступна новая версия: output.exclusive_speaker_diarization)
            diarization = output.speaker_diarization

            segments = []
            # Теперь itertracks работает как положено!
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                segments.append({
                    "start": turn.start,
                    "end": turn.end,
                    "speaker": speaker,
                })
            return segments
        finally:
            if os.path.exists(cloud_tmp_path):
                os.remove(cloud_tmp_path)
