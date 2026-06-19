import os
import modal
from openai import OpenAI
# Импортируем подготовленный образ и секрет из app.py
from app import app, SPLITTER_IMAGE, NEBIUS_SECRET

NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
NEBIUS_MODEL = "Qwen/Qwen3-235B-A22B-Instruct-2507"

SYSTEM_PROMPT = """\
Ты — высококвалифицированный лингвист и редактор текстов на русском языке.
Перед тобой сырой поток текста, полученный в результате распознавания речи (ASR).
Твоя задача — превратить его в структурированный, легко читаемый текст.

Строгие правила работы:
1. Разбей текст на логически завершенные предложения. Каждое предложение должно начинаться со строго новой строки (символ \n).
2. Расставь правильные знаки препинания и заглавные буквы согласно правилам пунктуации и орфографии русского языка.
3. Оформи числительные (где это уместно по смыслу) и аббревиатуры.
4. ЗАПРЕЩЕНО удалять, добавлять или заменять слова исходного текста. Не пытайся улучшить стиль спикера или перефразировать его. Сохраняй всю лексику без изменений.
5. Выводи только результат обработки. Никаких вводных слов, пояснений или разметки markdown (типа ```text)."""

# Создаем легковесный образ только с зависимостью openai
splitter_image = modal.Image.debian_slim().pip_install("openai")


def chunk_text(text: str, max_words: int = 700, overlap_words: int = 75) -> list[str]:
    """Split text into overlapping chunks for long-form processing."""
    words = text.split()
    if len(words) <= max_words:
        return [text]

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
        start = end - overlap_words
    return chunks


def deduplicate_seams(parts: list[str]) -> str:
    """Remove duplicated sentences at chunk boundaries using exact match."""
    if not parts:
        return ""

    result = parts[0]
    for part in parts[1:]:
        result_lines = result.split("\n")
        part_lines = part.split("\n")

        overlap = 0
        for i in range(1, min(len(result_lines), len(part_lines)) + 1):
            if result_lines[-i].strip() == part_lines[i - 1].strip():
                overlap = i
            else:
                break

        if overlap > 0:
            result = "\n".join(result_lines) + "\n" + "\n".join(part_lines[overlap:])
        else:
            result = "\n".join(result_lines) + "\n" + "\n".join(part_lines)

    return result


# Используем импортированные переменные в декораторе
@app.function(
    image=SPLITTER_IMAGE,
    secrets=[NEBIUS_SECRET],
    timeout=600
)
def process_long_text(raw_text: str) -> str:
    """Full post-processing: chunk, send to Nebius, deduplicate seams. Runs entirely in Modal."""
    # Имя переменной должно в точности совпадать с тем,
    # что прописано ВНУТРИ секрета nebius-secret
    api_key = os.environ.get("NEBIUS_API_KEY")

    if not api_key:
        raise ValueError("Переменная NEBIUS_API_KEY не найдена в секрете!")

    client = OpenAI(
        base_url=NEBIUS_BASE_URL,
        api_key=api_key,
    )

    chunks = chunk_text(raw_text)
    processed = []

    # Инициализируем клиента внутри облачной функции Modal
    client = OpenAI(
        base_url=NEBIUS_BASE_URL,
        api_key=os.environ["NEBIUS_API_KEY"],
    )

    for chunk in chunks:
        response = client.chat.completions.create(
            model=NEBIUS_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Вот исходный текст для обработки:\n\n{chunk}"},
            ],
            temperature=0.0,
            max_tokens=4096,
            top_p=0.1,
        )
        processed.append(response.choices[0].message.content)

    return deduplicate_seams(processed)