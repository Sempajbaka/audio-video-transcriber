# Транскрибатор для Windows (GUI)

Минималистичное окно: выбрали файл → «Транскрибировать» → прогресс → TXT рядом с исходником.
Движок тот же, что и в CLI (`python -m transcriber.cli --progress-json`): ffprobe/ffmpeg → Silero VAD → GigaAM v3 e2e-rnnt int8 (ONNX Runtime, CPU).

![схема](../ARCHITECTURE.md)

## Требования

- Windows 10/11 x64, Python 3.11+ (проверено на 3.12.10).
- ~1 ГБ диска: веса моделей (≈0,3 ГБ) + ONNX Runtime.
- ffmpeg/ffprobe — локальная копия в `tools/ffmpeg/bin` (см. корневой README) либо установленный в PATH.

## Установка (один раз)

```bat
cd <корень репозитория>
python -m venv transcriber\.venv
transcriber\.venv\Scripts\pip install -e transcriber
transcriber\.venv\Scripts\python transcriber\download_weights.py
```

`download_weights.py` однократно скачивает GigaAM v3 (int8) + Silero VAD из Hugging Face.
После этого приложение работает полностью офлайн (переменные HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE выставляются автоматически).

## Запуск

- двойной клик по `windows\run_gui.bat` (предпочитает venv-питон, окно без консоли);
- или `transcriber\.venv\Scripts\pythonw.exe windows\transcriber_gui.py`.

Галочка «Разрешить однократную загрузку весов» — на случай чистой машины (веса ещё не скачаны);
если веса уже на диске — снимите её для строгого офлайна.

**Разделение по спикерам (экспериментально):** чекбокс «Разделять по спикерам» + поле
«спикеров (0 — авто)». В TXT появятся метки `[Спикер N]` при смене говорящего.
После обработки внизу окна — панель «Спикеры»: **▶ Прослушать** фрагмент речи каждого
спикера (WAV рядом с TXT, до 3 фрагментов на спикера), вписать имя и нажать
«Сохранить имена и переписать TXT» — метки станут `[Павел]`, `[Олег]`…; имена сохраняются
в `<txt>.speakers.json` и подставляются при следующей обработке.
Модель эмбеддингов CAM++ (28 МБ) скачивается однократно: `transcriber\.venv\Scripts\python transcriber\fetch_embedder.py`.
Требуется `pip install -e transcriber` (подтягивает scikit-learn). Качество и ограничения — в корневом README.

## Проверка без ручных кликов

```bat
transcriber\.venv\Scripts\python.exe windows\transcriber_gui.py --selftest
transcriber\.venv\Scripts\python.exe windows\transcriber_gui.py --selftest-cancel
```

1. Первый: полный сквозной прогон на тестовом файле с речью → PASS = TXT создан и непуст.
2. Второй: отмена через 6 с → PASS = graceful-отмена, temp-каталоги заданий выметены.

Фактический прогон (2026-11-20, Windows dev): SELFTEST PASS (TXT 3753 байта), SELFTEST-CANCEL PASS (leftover_jobs=0).

## Поведение отмены и temp-файлов

- «Отмена» шлёт движку CTRL_BREAK/SIGTERM → движок сам удаляет temp-каталог задания (exit 130).
- Если движок пришлось завершить принудительно (8 с таймаут) — GUI запускает `sweep_stale_jobs(max_age_s=0)`, подметающий temp-каталоги.
- Осиротевшие temp старше 24 ч подметаются при каждом следующем запуске CLI.

## Ограничения (честно)

- Интерфейс на английском языке Windows — тексты на русском; масштабирование берётся системное (tkinter 8.6).
- Открытие TXT/папки — через `os.startfile` (Windows). На macOS используйте SwiftUI-приложение из `mac/` (сборка на Mac: `mac/README.md`).
- Аппаратное ускорение не используется (CPU int8, RTF ≈ 0,05–0,08 на настольном CPU) — замеры M3/Metal вынесены в `mac/README.md`.
