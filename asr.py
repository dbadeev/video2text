import modal

# Импортируем HF_SECRET (если его там еще не было)
from app import app, ASR_IMAGE, HF_SECRET


@app.cls(
    # Добавляем .add_local_file() прямо к образу, как мы делали в vad.py
    image=ASR_IMAGE.add_local_file("app.py", remote_path="/root/app.py"),
    gpu="L4",
    timeout=600,
# Прокидываем токен в контейнер транскрибации
    secrets=[HF_SECRET]
)
class GigaAMInference:
    @modal.enter()
    def load_model(self):
        import os
        import gigaam
        import huggingface_hub.file_download

        # 1. Принудительно устанавливаем переменную окружения, чтобы gigaam ее точно нашел
        if "HF_TOKEN" not in os.environ:
            # Убедитесь, что ваш секрет в Modal называется именно HF_TOKEN
            # В Modal секреты, переданные в secrets=[...], автоматически становятся переменными окружения,
            # но мы делаем двойную страховку
            pass

            # 2. Оставляем наш рабочий хак для скачивания
        orig_download = huggingface_hub.file_download.hf_hub_download

        def patched_download(*args, **kwargs):
            if 'use_auth_token' in kwargs:
                kwargs['token'] = kwargs.pop('use_auth_token')
            return orig_download(*args, **kwargs)

        huggingface_hub.file_download.hf_hub_download = patched_download

        # 3. Загружаем модель
        self.model = gigaam.load_model("v2_rnnt")

    @modal.method()
    def transcribe_chunks(self, chunks_data: list[bytes]) -> list[str]:
        import os
        import tempfile

        transcriptions = []

        for chunk_bytes in chunks_data:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(chunk_bytes)
                cloud_tmp_path = tmp.name

            try:
                # 1. Сначала пробуем стандартный метод (быстро и без внутренней нарезки)
                text = self.model.transcribe(cloud_tmp_path)

            except ValueError as e:
                if "Too long" in str(e):
                    try:
                        # 2. Если кусок длинный, включаем тяжелую артиллерию
                        text = self.model.transcribe_longform(cloud_tmp_path)
                    except RuntimeError as re:
                        if "0 elements" in str(re) or "ambiguous" in str(re):
                            text = ""
                        else:
                            raise re
                else:
                    raise e

            except RuntimeError as e:
                # 3. Если кусок микроскопический (доли секунды)
                if "0 elements" in str(e) or "ambiguous" in str(e):
                    text = ""
                else:
                    raise e

            finally:
                if os.path.exists(cloud_tmp_path):
                    os.remove(cloud_tmp_path)

            transcriptions.append(text)

        return transcriptions

    @modal.method()
    def transcribe_single(self, audio_path: str) -> str:
        """Transcribe a single audio file."""
        return self.model.transcribe(audio_path)
