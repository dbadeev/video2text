import modal
from app import app, ASR_IMAGE, GIGAAM_MODEL


def _heads(result) -> dict:
    """v4 -> {"e2e": res, "raw": res}; v3 -> объект с .text (кладём в e2e)."""
    if isinstance(result, dict):
        return {k: (v.text or "").strip() for k, v in result.items()}
    return {"e2e": (result.text or "").strip(), "raw": ""}


@app.cls(
    image=ASR_IMAGE,
    gpu=["L4", "A10G"],
    timeout=900,
    max_containers=10,          # было 2 — главный тормоз
    scaledown_window=120,       # контейнер живёт между батчами/лекциями
)
class GigaAMInference:
    @modal.enter()
    def load_model(self):
        import gigaam
        try:
            self.model = gigaam.load_model(GIGAAM_MODEL, fp16_encoder=True, use_flash=False)
        except TypeError:
            self.model = gigaam.load_model(GIGAAM_MODEL)
        print(f"[ASR] loaded {GIGAAM_MODEL}")

    def _one(self, wav_bytes: bytes) -> dict:
        import os, tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(wav_bytes)
            path = f.name
        try:
            try:
                return _heads(self.model.transcribe(path))
            except ValueError as e:               # > 25-30 c
                if "Too long" not in str(e):
                    raise
                lf = self.model.transcribe_longform(path)
                if isinstance(lf, dict):
                    return {k: " ".join(s.text for s in v.segments if s.text) for k, v in lf.items()}
                return {"e2e": " ".join(s.text for s in lf.segments if s.text), "raw": ""}
        except RuntimeError as e:
            if "0 elements" in str(e) or "ambiguous" in str(e):
                return {"e2e": "", "raw": ""}
            raise
        finally:
            os.remove(path)

    @modal.method()
    def transcribe_batch(self, chunks: list[bytes]) -> list[dict]:
        """Один вызов = пачка чанков; порядок результатов = порядок входа."""
        import time
        t0 = time.time()
        out = [self._one(c) for c in chunks]
        print(f"[ASR] batch of {len(chunks)} in {time.time() - t0:.1f}s")
        return out

    @modal.method()
    def transcribe_longform(self, wav_bytes: bytes) -> list[dict]:
        """Экспериментально: весь файл целиком, нативный GigaAM VAD. Возвращает сегменты с таймкодами."""
        import os, tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(wav_bytes)
            path = f.name
        try:
            res = self.model.transcribe_longform(path)
            e2e, raw = res["e2e"].segments, res["raw"].segments
            return [{"start": s.start, "end": s.end, "e2e": s.text,
                     "raw": raw[i].text if i < len(raw) and abs(raw[i].start - s.start) < 1 else ""}
                    for i, s in enumerate(e2e)]
        finally:
            os.remove(path)
