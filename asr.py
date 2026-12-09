import modal
from app import app, ASR_IMAGE

# v3_e2e_rnnt: встроенная пунктуация + нормализация + word timestamps
GIGAAM_MODEL = "v3_e2e_rnnt"

@app.cls(
    image=ASR_IMAGE,
    gpu=["L4", "A10G"],
    timeout=600,
    # min_containers=1,
    max_containers=2,
)
class GigaAMInference:
    @modal.enter()
    def load_model(self):
        import gigaam
        # fp16_encoder=True — FP16 на GPU для скорости
        # use_flash=False — flash_attn опционален
        self.model = gigaam.load_model(GIGAAM_MODEL, fp16_encoder=True, use_flash=False)
        print(f"Загружена модель: {GIGAAM_MODEL}")
        if hasattr(self.model, "encoder"):
            print(f"Количество слоев Conformer: {len(self.model.encoder.layers)}")

    @modal.method()
    def transcribe_single(self, chunk_bytes: bytes) -> str:
        """
        Транскрибировать один аудио-чанк (bytes → str).
        Совместим с modal .map() для параллельной обработки.
        """
        import os
        import tempfile

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(chunk_bytes)
            tmp_path = tmp.name

        try:
            duration = len(chunk_bytes) / (16000 * 2)  # ~оценка для 16kHz/16bit
            print(f"[ASR] Транскрибируем чанк ~{duration:.1f}s ({len(chunk_bytes) // 1024}KB)")
            result = self.model.transcribe(tmp_path)
            text = result.text if result.text else ""
            print(f"[ASR] Результат: {text[:60]}{'...' if len(text) > 60 else ''}")
            return text
        except ValueError as e:
            if "Too long" in str(e):
                print("[ASR] Чанк > 25s, используем longform...")
                lf_result = self.model.transcribe_longform(tmp_path)
                texts = [seg.text for seg in lf_result.segments if seg.text]
                return " ".join(texts)
            raise
        except RuntimeError as e:
            err = str(e)
            if "0 elements" in err or "ambiguous" in err:
                print("[ASR] Пропущен пустой/слишком короткий чанк")
                return ""
            raise
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)