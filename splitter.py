import os
import re
import modal
from openai import OpenAI
from app import app, SPLITTER_IMAGE, NEBIUS_SECRET

NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
# NEBIUS_MODEL = "Qwen/Qwen3-235B-A22B-Instruct-2507"
NEBIUS_MODEL = "Qwen/Qwen3.8-27B"

# ── Промпты ───────────────────────────────────────────────────────────

SYSTEM_PROMPT_PUNCTUATION = """\
Ты — редактор текстов на русском языке.
Перед тобой сырой поток текста из ASR-распознавания речи.
Твоя задача — сделать текст читабельным, строго сохраняя все слова.

Правила:
1. Разбей на предложения, каждое с новой строки.
2. Расставь знаки препинания и заглавные буквы.
3. Оформи числительные и аббревиатуры там, где это однозначно по смыслу.
4. ЗАПРЕЩЕНО удалять, добавлять или заменять слова — только пунктуация и регистр.
5. Только результат, без комментариев и markdown-разметки."""

SYSTEM_PROMPT_CLEAN = """\
Ты — редактор текстов на русском языке.
Перед тобой транскрипция речи. Твоя задача — сделать читабельную версию.

Правила:
1. Удали слова-паразиты и заполнители пауз, когда они не несут смысловой нагрузки:
   "ну", "вот", "так", "значит", "то есть", "как бы", "в общем-то", "собственно",
   "короче", "типа", "эм", "э-э", "м-м", "ааа", "ммм", а также запинки и повторы
   слов ("это... это...", "я я пошёл"). Если слово ("так", "значит", "то есть")
   необходимо по смыслу фразы — оставь его.
2. Разбей на предложения, каждое с новой строки.
3. Расставь знаки препинания и заглавные буквы.
4. Смысл и остальные слова не трогай — не перефразируй и не улучшай стиль.
5. Только результат, без комментариев и markdown-разметки."""


# ── Разбивка на чанки ─────────────────────────────────────────────────

def chunk_text(text: str, max_words: int = 600, overlap_words: int = 50) -> list[str]:
    """
    Разбить текст на перекрывающиеся чанки по словам.
    Разрез ищется у ближайшей границы предложения (. ! ?),
    чтобы не резать посередине фразы.
    """
    import re
    words = text.split()
    if len(words) <= max_words:
        return [text]

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        # Сдвинуть конец к ближайшей границе предложения (назад до 50 слов)
        if end < len(words):
            for offset in range(0, min(50, end - start)):
                candidate = words[end - 1 - offset]
                if re.search(r"[.!?]$", candidate):
                    end = end - offset
                    break
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = end - overlap_words
    return chunks


# ── Дедупликация швов ─────────────────────────────────────────────────

def deduplicate_seams(parts: list[str]) -> str:
    """
    Удалить дублирующиеся предложения на стыках чанков.
    Использует SequenceMatcher для надёжного поиска перекрытия.
    """
    from difflib import SequenceMatcher

    if not parts:
        return ""

    result_lines = parts[0].splitlines()

    for part in parts[1:]:
        part_lines = part.splitlines()
        # Ищем максимальное совпадение хвоста result и начала part
        matcher = SequenceMatcher(
            None,
            [l.strip() for l in result_lines[-30:]],  # смотрим последние 30 строк
            [l.strip() for l in part_lines[:30]],
        )
        best = matcher.find_longest_match(
            0, len(result_lines[-30:]),
            0, len(part_lines[:30]),
        )
        if best.size > 0:
            # Сдвиг: best.a — позиция в хвосте result_lines
            overlap_start_in_part = best.b + best.size
            result_lines = result_lines + part_lines[overlap_start_in_part:]
        else:
            result_lines = result_lines + part_lines

    return "\n".join(result_lines)


# ── Modal-функция ─────────────────────────────────────────────────────
import itertools

@app.function(
    image=SPLITTER_IMAGE,
    secrets=[NEBIUS_SECRET],
    timeout=300,
    retries=modal.Retries(max_retries=3, initial_delay=2.0, backoff_coefficient=2.0),
)
def process_chunk(args: tuple[str, str]) -> str:
    """Обработка ОДНОГО чанка одним промптом."""
    chunk, system_prompt = args
    client = OpenAI(
        base_url=NEBIUS_BASE_URL,
        api_key=os.environ["NEBIUS_API_KEY"],
        timeout=120,
        max_retries=2,
    )
    response = client.chat.completions.create(
        model=NEBIUS_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Текст для обработки:\n\n{chunk}"},
        ],
        temperature=0.0,
        max_tokens=4096,
        top_p=0.1,
        # Отключаем встроенные рассуждения (thinking), чтобы ускорить ответ и не тратить токены
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    text = response.choices[0].message.content or ""
    # Страховка: вырезаем блок <think>...</think>, если API его всё же вернёт
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return text
    # return response.choices[0].message.content.strip()


@app.function(
    image=SPLITTER_IMAGE,
    secrets=[NEBIUS_SECRET],
    timeout=600,
)
def process_long_text(raw_text: str, mode: str = "both") -> dict[str, str]:
    """
    Постобработка ASR-текста через Nebius LLM.

    Параметры
    ---------
    raw_text : str
        Сырой текст из ASR.
    mode : str
        "punctuation" — только пунктуация/регистр, слова не трогаем.
        "clean"       — пунктуация + удаление слов-паразитов.
        "both"        — оба варианта (по умолчанию).

    Возвращает
    ----------
    dict с ключами "punctuation" и/или "clean" в зависимости от mode.
    """
    api_key = os.environ.get("NEBIUS_API_KEY")
    if not api_key:
        raise ValueError("Переменная NEBIUS_API_KEY не найдена в секрете!")

    # client = OpenAI(base_url=NEBIUS_BASE_URL, api_key=api_key)
    chunks = chunk_text(raw_text)
    prompts = {}
    if mode in ("punctuation", "both"):
        prompts["punctuation"] = SYSTEM_PROMPT_PUNCTUATION
    if mode in ("clean", "both"):
        prompts["clean"] = SYSTEM_PROMPT_CLEAN

    # Все (чанк × промпт) задачи одним параллельным map
    jobs = [(c, p) for p in prompts.values() for c in chunks]
    outputs = list(process_chunk.map(jobs, order_outputs=True))

    result, it = {}, iter(outputs)
    for name in prompts:
        parts = list(itertools.islice(it, len(chunks)))
        result[name] = deduplicate_seams(parts)
    return result

    def _process(system_prompt: str) -> str:
        processed = []
        for chunk in chunks:
            response = client.chat.completions.create(
                model=NEBIUS_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Текст для обработки:\n\n{chunk}"},
                ],
                temperature=0.0,
                max_tokens=4096,
                top_p=0.1,
            )
            processed.append(response.choices[0].message.content.strip())
        return deduplicate_seams(processed)

    result = {}
    if mode in ("punctuation", "both"):
        result["punctuation"] = _process(SYSTEM_PROMPT_PUNCTUATION)
    if mode in ("clean", "both"):
        result["clean"] = _process(SYSTEM_PROMPT_CLEAN)
    return result