# Локальный офлайн-транскрибатор русской речи (Windows GUI + macOS SwiftUI)

Аудио/видео с русской речью → TXT, полностью локально: без платных API, аккаунтов и сети
после однократной загрузки весов. Движок: ffprobe/ffmpeg → Silero VAD → GigaAM v3 e2e-rnnt int8
(ONNX Runtime, CPU) → TXT. Точность на замороженном корпусе FLEURS-ru: **(см. `BENCHMARK_RESULTS.md`; замеры Windows CPU, на M3 не воспроизводились).
Полный план: `00_Полный_план_разработки.txt`; статус и факты: `PROGRESS.md`, `QA_REPORT.md`.

## Быстрый старт (разработка, Windows/macOS)

```bash
# 1. Окружение
py -3 -m venv transcriber/.venv            # Windows; на Mac: python3 -m venv ...
transcriber/.venv/Scripts/python.exe -m pip install -e transcriber   # на Mac: .venv/bin/pip

# 2. ffmpeg: на Windows уже лежит в tools/ffmpeg/bin; на Mac — поставить в PATH или tools/

# 3. Однократная загрузка весов (требует сеть один раз)
cd transcriber
.venv/Scripts/python.exe download_weights.py     # GigaAM v3 int8 ×2 + Silero VAD
.venv/Scripts/python.exe fetch_test_media.py     # (опц.) свободные тестовые записи

# 4. Транскрибация (офлайн)
.venv/Scripts/python.exe -m transcriber.cli "видео.mp4" -o результат.txt --json job.json
# варианты: --model gigaam-v3-e2e-rnnt|gigaam-v3-rnnt|gigaam-v3-e2e-ctc, --quantization int8
```

## Приложения

| Платформа | Что | Где | Статус |
|---|---|---|---|
| **Windows** | GUI (tkinter): выбор файла → прогресс → TXT, отмена с чисткой temp | `windows/` (запуск `windows\run_gui.bat`) | **работает**, самотесты PASS (сквозной прогон + отмена) |
| **macOS** | SwiftUI-приложение (drag&drop, прогресс, отмена SIGTERM→SIGKILL) | `mac/` (сборка `mac/build_app.sh` на Mac) | код готов, **не компилировалось** (нет Mac) |

Установка GUI и проверка без ручных кликов — в `windows/README.md`; сборка .app и чек-лист приёмки — в `mac/README.md`.

## Тесты и бенчмарки

```bash
.venv/Scripts/python.exe -m transcriber.selftest                 # краевые случаи (8)
.venv/Scripts/python.exe -m transcriber.selftest --full          # + с весами
.venv/Scripts/python.exe -m transcriber.selftest_guardrail       # diff-валидатор (9)
.venv/Scripts/python.exe -m transcriber.selftest_arbitration     # риски/арбитраж (8)
```

## Структура

| Путь | Что |
|---|---|
| `transcriber/transcriber/` | ядро: media → vad → asr → (risks/align/arbitrate) → format → cli |
| `transcriber/transcriber/bench/` | корпус, нормализация, WER/CER, ensemble (Oracle/Gain/Damage) |
| `windows/` | GUI-приложение Windows (tkinter, без новых зависимостей) |
| `mac/` | SwiftUI-приложение + сборка .app (только на Mac) |

Локально, в git не входит: `corpus/` (создаётся скриптами `transcriber/fetch_fleurs.py` + `prepare_fleurs.py`, FLEURS-ru CC-BY-4.0), `tests_media/` (`fetch_test_media.py`), `tools/ffmpeg/` (положить ffmpeg/ffprobe вручную), веса моделей (кеш Hugging Face, `download_weights.py`).

## Релизная конфигурация (по замерам этапа 4)

**Одиночная GigaAM v3 e2e_rnnt int8 + Silero VAD + детерминированное форматирование.**
Ансамбль/LLM по умолчанию выключены — измерения не показали Gain (см. BENCHMARK_RESULTS.md §Этап 4). Модули арбитража сохранены и включаются после калибровки на пользовательском корпусе.

## Telegram-бот (файлы из личной переписки → TXT)

`telegram_bot.bat` (или `python -m transcriber.tgbot`) — бот long polling, сеть нужна
только для обмена сообщениями Telegram; само распознавание полностью офлайн.

Подключение (разово):
1. Создайте бота у **@BotFather**, скопируйте токен.
2. Сохраните токен одной строкой в `transcriber/telegram_token.txt` **локально**
   (файл в git не входит; в чат его не отправляйте).
3. Запустите `telegram_bot.bat`, отправьте боту `/id`, впишите свой числовой ID
   в `transcriber/telegram_owner.txt` и перезапустите — теперь вы владелец.

Возможности: голосовые/аудио/видео/документы ≤ 20 МБ (лимит Bot API) → TXT; кнопки
«Диаризация вкл/выкл» и «Спикеров: авто/2..5» (настройки на пользователя);
после диаризации бот присылает фрагменты речи каждого спикера — подпишите их ответом
`1=Павел, 2=Мама`, получите TXT с именами; обработка по одной задаче (очередь).

**Архив** (`archive/<user_id>/...`, index.jsonl) доступен **только владельцу**: `/archive`
— последние расшифровки, `/get <id>` — скачать файл. Остальным пользователям архив и
чужие расшифровки недоступны — они получают лишь ответ на свой собственный файл.
Самотест офлайн-логики: `python -m transcriber.tgbot --selftest`.

## Разделение по спикерам (экспериментально)

Полностью офлайн: speaker-эмбеддинги **CAM++** (Wespeaker voxceleb, Apache-2.0, ONNX 28 МБ,
`transcriber/fetch_embedder.py`) + сферический k-means с выбором числа спикеров по силуэту
(`transcriber/transcriber/diarize.py`, scikit-learn). Спикер привязывается к каждому слову
по таймкодам GigaAM, поэтому слипшиеся VAD-сегменты не смешивают говорящих.

- **CLI:** `--diarize [--num-speakers N]` (N=0 — авто); TXT: `[Спикер N]` при смене говорящего;
  job.json: `speaker` на каждом сегменте и слове + блок `diarization`.
- **Фрагменты для опознания:** при `--diarize` рядом с TXT создаются WAV-фрагменты
  `<имя>_speakerN_K.wav` (до 3 на спикера, по ~6 с самой длинной непрерывной речи) —
  послушайте и решите, кто есть кто.
- **Подпись имён:** в GUI — панель «Спикеры» (прослушать фрагмент ▶, вписать имя,
  «Сохранить имена и переписать TXT» → метки станут `[Павел]`, `[Олег]`…; имена хранятся
  в `<txt>.speakers.json` и при повторной обработке подставляются сами).
  Из консоли: `python -m transcriber.names <job.json> -o out.txt --names "1=Павел,2=Олег"`.
- **GUI Windows:** чекбокс «Разделять по спикерам» + поле числа спикеров (0 — авто).
- **Качество (синтетическая смесь двух реальных дикторов, 78 с):** оконная чистота сопоставления
  меток **1.000** (окна 3 с/шаг 1.5 с), авто-определение числа спикеров верно (2);
  негативный контроль — одиночные записи дают 1 спикера (PASS). RTF-оверхед эмбеддингов ≈ 0.08.
- **Ограничения (честно):** перекрытия голосов не детектируются; гранулярность смены спикера 1.5 с;
  калибровка выполнена на синтетике — сверка на реальных созвонах с известным числом участников
  остаётся за пользователем. Протокол: `transcriber/eval_diarization.py`, `eval_single_speaker.py`.

## Известные ограничения

- Замеры WER/RTF выполнены на Windows CPU; **на M3 не измерялись** (нет доступа) — команды для Mac в `mac/README.md`.
- Whisper int8-порт (onnx-community) пуст на русской речи → Whisper в fp16 и только как опция.
- Длинные записи >3 ч не тестировались на речи (синтетика 1 ч — OK, пик RSS 454 МБ).
