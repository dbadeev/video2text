import os
import re
import modal
from openai import OpenAI
from app import app, SPLITTER_IMAGE, NEBIUS_SECRET
from textproc import chunk_text, deduplicate_seams, check_output

NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
NEBIUS_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"   # не-reasoning, дешёвая, 262K контекст

_RULES_COMMON = "Только результат, без комментариев и markdown-разметки."

SYSTEM_PROMPT_PUNCTUATION = f"""\
Ты — редактор текстов на русском языке.
Перед тобой сырой поток текста из ASR-распознавания речи.
Правила:
1. Разбей на предложения, каждое с новой строки.
2. Расставь знаки препинания и заглавные буквы.
3. Числительные и аббревиатуры оформляй только там, где это однозначно по смыслу.
4. ЗАПРЕЩЕНО удалять, добавлять или заменять слова — только пунктуация и регистр.
5. {_RULES_COMMON}"""

SYSTEM_PROMPT_CLEAN = f"""\
Ты — редактор текстов на русском языке.
Перед тобой транскрипция лекции (уже с пунктуацией). Сделай читабельную версию.
Правила:
1. Удали слова-паразиты и заполнители пауз, когда они не несут смысла: "ну", "вот", "так",
   "значит", "то есть", "как бы", "в общем-то", "собственно", "короче", "типа", "эм", "э-э",
   а также запинки и повторы слов. Если слово необходимо по смыслу — оставь.
2. Каждое предложение с новой строки; поправь пунктуацию и регистр.
3. Не перефразируй, не улучшай стиль, не добавляй и не заменяй слова. Термины не меняй.
4. {_RULES_COMMON}"""

PROMPTS = {"punctuation": SYSTEM_PROMPT_PUNCTUATION, "clean": SYSTEM_PROMPT_CLEAN}


def _call(client: OpenAI, system: str, chunk: str, temperature: float) -> str:
    words = len(chunk.split())
    r = client.chat.completions.create(
        model=NEBIUS_MODEL,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": f"Текст для обработки:\n\n{chunk}"}],
        temperature=temperature, top_p=0.1,
        max_tokens=min(8192, int(words * 3.5) + 256),
    )
    return re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.DOTALL).strip()


@app.function(image=SPLITTER_IMAGE, secrets=[NEBIUS_SECRET], timeout=300,
              retries=modal.Retries(max_retries=3, initial_delay=2.0, backoff_coefficient=2.0))
def process_chunk(args: tuple[str, str]) -> dict:
    """Один чанк + валидация: слова не должны теряться/меняться; иначе повтор и откат на исходник."""
    chunk, kind = args
    client = OpenAI(base_url=NEBIUS_BASE_URL, api_key=os.environ["NEBIUS_API_KEY"],
                    timeout=120, max_retries=2)
    for attempt, temp in enumerate((0.0, 0.3)):
        out = _call(client, PROMPTS[kind], chunk, temp)
        if check_output(kind, chunk, out):
            return {"text": out, "ok": True, "attempts": attempt + 1}
    print(f"[LLM] validation failed ({kind}); fallback to source chunk")
    return {"text": chunk, "ok": False, "attempts": 2}


@app.function(image=SPLITTER_IMAGE, secrets=[NEBIUS_SECRET], timeout=1800)
def process_long_text(text: str, kinds: list[str]) -> dict:
    """kinds ⊆ {"punctuation","clean"}. Возвращает {kind: {"text":..., "failed_chunks": n, "chunks": n}}."""
    chunks, overlap = chunk_text(text)
    jobs = [(c, k) for k in kinds for c in chunks]
    outs = list(process_chunk.map(jobs, order_outputs=True))
    n, res = len(chunks), {}
    for i, k in enumerate(kinds):
        part = outs[i * n:(i + 1) * n]
        texts = [p["text"] for p in part]
        res[k] = {"text": deduplicate_seams(texts) if overlap else "\n".join(texts),
                  "chunks": n, "failed_chunks": sum(not p["ok"] for p in part)}
    return res


@app.local_entrypoint()
def postprocess(raw_path: str, output_path: str = "output.txt", kind: str = "clean"):
    """Повторная постобработка сохранённого текста без повторной оплаты GPU."""
    from pathlib import Path
    r = process_long_text.remote(Path(raw_path).read_text(encoding="utf-8"), [kind])
    Path(output_path).write_text(r[kind]["text"], encoding="utf-8")
    print({k: {kk: vv for kk, vv in v.items() if kk != "text"} for k, v in r.items()})
