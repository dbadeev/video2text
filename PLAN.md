# План апдейта video2text (v2)

| Этап | Изменение | Тест / критерий приёмки |
|---|---|---|
| 0 | Baseline: прогнать текущую версию на эталонной лекции 5–10 мин, сохранить `timings.json`, текст, WER | `python evaluate.py ref.txt hyp.txt` |
| 1 | Нарезка из памяти (`segments.py`), без N× ffmpeg; разрез длинных по паузе; упаковка до ~20 с | `pytest tests/test_segments.py`; число чанков падает в 3-5 раз; WER не растёт |
| 2 | `asr.py`: GigaAM v4_rnnt, e2e+raw, батчи, `max_containers=10`, `scaledown_window` | время этапа 3b меньше baseline; WER(e2e) <= WER(v3) |
| 3 | `splitter.py`: Qwen3-30B-A3B-Instruct-2507, чанки по предложениям без перекрытия, валидация вывода и откат | `pytest tests/test_textproc.py`; `failed_chunks` ~ 0 |
| 4 | Режимы `asr` (без LLM) / `clean` / `both`; артефакты и `timings.json` | сравнить `_asr` и `_clean` на 1 лекции |
| 5 | (эксперимент) `--asr-mode longform`: нативный GigaAM VAD | WER и время против `chunks` на тех же лекциях |

Запуск тестов: `pip install pytest numpy soundfile jiwer && pytest -q tests`
Запуск пайплайна: `modal run pipeline.py --video-path lecture.mp4 --output-path out.txt --mode both`
Повторная постобработка: `modal run splitter.py::postprocess --raw-path out_artifacts/e2e.txt --output-path out_clean.txt --kind clean`
