"""Telegram-бот транскрибатора: файлы из личной переписки → TXT обратно.

- Токен: env TRANSCRIBER_TG_TOKEN или файл transcriber/telegram_token.txt
  (создаётся пользователем, в git не входит; получить у @BotFather).
- Владелец: env TRANSCRIBER_TG_OWNER или файл transcriber/telegram_owner.txt
  (числовой Telegram ID; /id в чате показывает ваш ID).
  Архив доступен ТОЛЬКО владельцу; остальные пользователи получают лишь ответ
  на свои собственные файлы, доступа к архиву и чужим расшифровкам у них нет.
- Кнопки: диаризация вкл/выкл, число спикеров (авто/2..5).
- Файлы: голосовые, аудио, видео, видео-заметки, документы ≤ 20 МБ (лимит Bot API).
- Обработка строго по одной (очередь) — ограниченная RAM машины.
- Подпись спикеров: ответом в чат «1=Павел, 2=Мама» — TXT переписывается с именами.
- Архив: archive/<user_id>/<метка>/ (job.json, TXT, клипы) + archive/index.jsonl.

Запуск: python -m transcriber.tgbot   (или telegram_bot.bat в корне репозитория)
Самотест офлайн-логики: python -m transcriber.tgbot --selftest
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("tgbot")

PKG_DIR = Path(__file__).resolve().parent
PROJ_DIR = PKG_DIR.parent
ARCHIVE_DIR = PROJ_DIR / "archive"
STATE_FILE = ARCHIVE_DIR / "tg_state.json"
INDEX_FILE = ARCHIVE_DIR / "index.jsonl"
TOKEN_FILE = PROJ_DIR / "telegram_token.txt"
OWNER_FILE = PROJ_DIR / "telegram_owner.txt"

MAX_FILE_MB = 20          # лимит скачивания Bot API
MAX_CLIPS_SENT = 4        # максимум аудио-фрагментов спикеров на сообщение
TELEGRAM_TEXT_LIMIT = 4000
NAME_RE = re.compile(r"^\s*\d+\s*=")

HELP_TEXT = (
    "Пришлите аудио/видео (голосовое, документ, видео ≤ 20 МБ) — верну русскую "
    "транскрипцию TXT, полностью офлайн-распознавание.\n\n"
    "Кнопки:\n• Диаризация — разделять ли по спикерам;\n"
    "• Спикеров — авто или фиксированное число.\n\n"
    "После диаризации пришлю характерные фрагменты речи каждого спикера — "
    "подпишите их ответом вида: 1=Павел, 2=Мама — пришлю TXT с именами.\n\n"
    "Архив всех расшифровок доступен только владельцу бота."
)


def read_secret(env_var: str, path: Path) -> str | None:
    """Токен/ID из переменной окружения или локального файла (не в чат, не в git)."""
    val = os.environ.get(env_var, "").strip()
    if val:
        return val
    try:
        val = path.read_text(encoding="utf-8").strip()
        return val or None
    except OSError:
        return None


def owner_id() -> int | None:
    raw = read_secret("TRANSCRIBER_TG_OWNER", OWNER_FILE)
    if raw and raw.isdigit():
        return int(raw)
    return None


# --- настройки пользователя (state) ----------------------------------------

DEFAULT_SETTINGS = {"diarize": True, "num_speakers": 0}


def load_settings(state_path: Path, user_id: int) -> dict:
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        s = dict(DEFAULT_SETTINGS)
        s.update(data.get(str(user_id), {}))
        s["diarize"] = bool(s.get("diarize"))
        n = int(s.get("num_speakers", 0))
        s["num_speakers"] = n if 0 <= n <= 8 else 0
        return s
    except (ValueError, OSError):
        return dict(DEFAULT_SETTINGS)


def save_settings(state_path: Path, user_id: int, settings: dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        data = {}
    data[str(user_id)] = settings
    state_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def cycle_speakers(n: int) -> int:
    """авто(0) → 2 → 3 → 4 → 5 → авто(0)."""
    order = [0, 2, 3, 4, 5]
    return order[(order.index(n) + 1) % len(order)] if n in order else 0


def spk_label(n: int) -> str:
    return "АВТО" if n == 0 else str(n)


def settings_text(s: dict) -> str:
    return (f"Диаризация: {'ВКЛ' if s['diarize'] else 'выкл'}\n"
            f"Спикеров: {spk_label(s['num_speakers'])}")


def archive_index_append(index_path: Path, entry: dict) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with index_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def archive_index_tail(index_path: Path, n: int = 20) -> list[dict]:
    try:
        lines = index_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in lines[-n:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


# --- бот -------------------------------------------------------------------

def build_keyboard(s: dict):
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup
    rows = [
        [InlineKeyboardButton(f"Диаризация: {'ВКЛ' if s['diarize'] else 'выкл'}",
                              callback_data="toggle_diar")],
        [InlineKeyboardButton(f"Спикеров: {spk_label(s['num_speakers'])}",
                              callback_data="cycle_spk")],
        [InlineKeyboardButton("ℹ Помощь", callback_data="help")],
    ]
    return InlineKeyboardMarkup(rows)


class TranscriberBot:
    """Обёртка над python-telegram-bot: очередь, архив, владелец."""

    def __init__(self, token: str):
        self.token = token
        self.semaphore = asyncio.Semaphore(1)
        self.queue_pos = 0
        self.last_job: dict[int, dict] = {}  # user_id → {job_json, txt, job_id}

    async def run(self) -> None:
        from telegram.ext import (Application, CallbackQueryHandler, CommandHandler,
                                  MessageHandler, filters)

        app = Application.builder().token(self.token).build()
        app.add_handler(CommandHandler("start", self.cmd_start))
        app.add_handler(CommandHandler("help", self.cmd_help))
        app.add_handler(CommandHandler("id", self.cmd_id))
        app.add_handler(CommandHandler("archive", self.cmd_archive))
        app.add_handler(CommandHandler("get", self.cmd_get))
        app.add_handler(CallbackQueryHandler(self.on_button))
        app.add_handler(MessageHandler(
            filters.VOICE | filters.AUDIO | filters.VIDEO | filters.VIDEO_NOTE
            | filters.Document.ALL, self.handle_file))
        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_text))
        log.info("Бот запущен (long polling). Остановка: Ctrl+C")
        await app.run_polling()

    # --- команды -----------------------------------------------------------

    async def _send_menu(self, update, context) -> None:
        from telegram import Update
        s = load_settings(STATE_FILE, update.effective_user.id)
        await update.message.reply_text(settings_text(s), reply_markup=build_keyboard(s))

    async def cmd_start(self, update, context) -> None:
        await update.message.reply_text(
            "Привет! Я офлайн-транскрибатор русской речи.\n\n" + HELP_TEXT)
        await self._send_menu(update, context)

    async def cmd_help(self, update, context) -> None:
        await update.message.reply_text(HELP_TEXT)

    async def cmd_id(self, update, context) -> None:
        uid = update.effective_user.id
        oid = owner_id()
        role = ("вы владелец" if oid == uid else
                "владелец — это вы, но в файле другой ID" if oid is not None else
                "владелец пока не настроен")
        await update.message.reply_text(f"Ваш Telegram ID: {uid} ({role}).")

    async def cmd_archive(self, update, context) -> None:
        uid = update.effective_user.id
        oid = owner_id()
        if oid is None:
            await update.message.reply_text("Владелец не настроен (telegram_owner.txt).")
            return
        if uid != oid:
            await update.message.reply_text("Архив доступен только владельцу бота.")
            return
        entries = archive_index_tail(INDEX_FILE, 20)
        if not entries:
            await update.message.reply_text("Архив пуст.")
            return
        lines = [f"{e['ts'][:16]} | {e.get('username') or e['user_id']} | "
                 f"{e.get('src_name', '?')} | id={e['job_id'][:18]} | спикеров: {e.get('n_speakers', '—')}"
                 for e in reversed(entries)]
        await update.message.reply_text("Последние расшифровки:\n" + "\n".join(lines)
                                        + "\n\nФайл: /get <id>")

    async def cmd_get(self, update, context) -> None:
        uid = update.effective_user.id
        oid = owner_id()
        if oid is None:
            await update.message.reply_text("Владелец не настроен (telegram_owner.txt).")
            return
        if uid != oid:
            await update.message.reply_text("Архив доступен только владельцу бота.")
            return
        args = (context.args or [])
        if not args:
            await update.message.reply_text("Формат: /get <id из /archive>")
            return
        key = args[0]
        entries = [e for e in archive_index_tail(INDEX_FILE, 200) if e["job_id"].startswith(key)]
        if not entries:
            await update.message.reply_text("Не нашёл такой id.")
            return
        txt = Path(entries[0]["archive_dir"]) / entries[0]["txt_name"]
        if not txt.is_file():
            await update.message.reply_text("Файл расшифровки не найден на диске.")
            return
        await update.message.reply_document(document=txt)

    # --- кнопки ------------------------------------------------------------

    async def on_button(self, update, context) -> None:
        query = update.callback_query
        await query.answer()
        uid = query.from_user.id
        s = load_settings(STATE_FILE, uid)
        if query.data == "toggle_diar":
            s["diarize"] = not s["diarize"]
        elif query.data == "cycle_spk":
            s["num_speakers"] = cycle_speakers(s["num_speakers"])
        elif query.data == "help":
            await query.edit_message_text(HELP_TEXT + "\n\n" + settings_text(s),
                                          reply_markup=build_keyboard(s))
            return
        save_settings(STATE_FILE, uid, s)
        await query.edit_message_text(settings_text(s), reply_markup=build_keyboard(s))

    # --- файлы -------------------------------------------------------------

    async def handle_file(self, update, context) -> None:
        msg = update.effective_message
        uid = update.effective_user.id
        username = update.effective_user.username or str(uid)
        tg_obj = (msg.voice or msg.audio or msg.video or msg.video_note or msg.document)
        size_mb = (getattr(tg_obj, "file_size", 0) or 0) / 2**20
        if size_mb > MAX_FILE_MB:
            await msg.reply_text(f"Файл {size_mb:.1f} МБ — лимит Bot API {MAX_FILE_MB} МБ. "
                                 "Сожмите или отправьте частями.")
            return
        self.queue_pos += 1
        pos = self.queue_pos
        await msg.reply_text(f"Принял ({size_mb:.1f} МБ). В очереди на обработку: позиция {pos}.")
        async with self.semaphore:
            self.queue_pos = max(0, self.queue_pos - 1)
            try:
                await self._transcribe_and_reply(update, context, uid, username, tg_obj)
            except Exception as e:  # noqa: BLE001 — наружу пользователю коротко, в лог — стек
                log.error("ошибка обработки: %s\n%s", e, traceback.format_exc())
                await msg.reply_text(f"Ошибка обработки: {e}")

    async def _transcribe_and_reply(self, update, context, uid: int, username: str,
                                    tg_obj) -> None:
        from telegram import Update

        msg = update.effective_message
        stem = (getattr(tg_obj, "file_name", "") or
                f"{msg.media_value.name if hasattr(msg, 'media_value') else 'media'}")
        stem = Path(stem).stem or "media"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        job_dir = ARCHIVE_DIR / str(uid) / f"{stamp}_{stem[:40]}"
        job_dir.mkdir(parents=True, exist_ok=True)
        ext = Path(getattr(tg_obj, "file_name", "") or "voice.ogg").suffix or ".bin"
        src = job_dir / f"src{ext}"

        tg_file = await tg_obj.get_file()
        await tg_file.download_to_drive(str(src))
        await msg.reply_text("Скачал, распознаю… (идёт офлайн, файл на моей машине)")

        settings = load_settings(STATE_FILE, uid)
        from .cli import transcribe_file
        t0 = time.perf_counter()
        txt_path = job_dir / "transcript.txt"
        job = await asyncio.to_thread(
            transcribe_file, src, txt_path, job_dir / "job.json",
            allow_download=False, diarize=bool(settings["diarize"]),
            num_speakers=(int(settings["num_speakers"]) or None))
        wall = time.perf_counter() - t0

        job_id = job["job_id"]
        n_spk = len({s.get("speaker") for s in job.get("segments", [])
                     if s.get("speaker") is not None})
        archive_index_append(INDEX_FILE, {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "user_id": uid, "username": username, "job_id": job_id,
            "archive_dir": str(job_dir), "txt_name": txt_path.name,
            "src_name": Path(src).name, "diarize": bool(settings["diarize"]),
            "n_speakers": n_spk,
        })
        self.last_job[uid] = {"job_json": job_dir / "job.json", "txt": txt_path,
                              "job_id": job_id}

        text = txt_path.read_text(encoding="utf-8")
        if not text.strip():
            await msg.reply_text("В файле не нашёл речи — пустой TXT. "
                                 "(Возможно, это музыка/шум или другой язык.)")
            return
        if len(text) <= TELEGRAM_TEXT_LIMIT:
            await msg.reply_text(text)
        else:
            await msg.reply_document(document=txt_path, caption="Транскрипция")
        rtf = job.get("timings", {}).get("rtf")
        await msg.reply_text(f"Готово за {wall:.0f} с (RTF≈{rtf})."
                             + ("\n\nПодпишите спикеров ответом вида: 1=Павел, 2=Мама"
                                if settings["diarize"] else ""))

        # фрагменты спикеров — прослушать и опознать
        if settings["diarize"]:
            clips = (job.get("diarization") or {}).get("clips") or {}
            sent = 0
            for spk in sorted(clips, key=int):
                if sent >= MAX_CLIPS_SENT:
                    break
                f = clips[spk][0]
                p = job_dir / f
                if p.is_file():
                    await msg.reply_audio(audio=p, title=f"Спикер {spk}",
                                          performer=f"фрагмент {spk}")
                    sent += 1

    # --- подпись спикеров / текст ------------------------------------------

    async def handle_text(self, update, context) -> None:
        msg = update.effective_message
        uid = update.effective_user.id
        if not NAME_RE.match(msg.text or ""):
            await msg.reply_text("Пришлите аудио/видео файл. Список команд: /help")
            return
        last = self.last_job.get(uid)
        if not last or not last["job_json"].is_file():
            await msg.reply_text("Сначала пришлите файл с диаризацией, потом подписывайте.")
            return
        from .names import parse_names, render_named_txt
        names = parse_names(msg.text)
        if not names:
            await msg.reply_text('Не понял формат. Пример: 1=Павел, 2=Мама')
            return
        job = json.loads(last["job_json"].read_text(encoding="utf-8"))
        named = render_named_txt(job, names)
        named_path = last["txt"].with_name("transcript_named.txt")
        named_path.write_text(named, encoding="utf-8")
        sidecar = last["txt"].with_suffix(".speakers.json")
        sidecar.write_text(json.dumps({str(k): v for k, v in names.items()},
                                      ensure_ascii=False, indent=1), encoding="utf-8")
        await msg.reply_text("Переписал с именами:")
        if len(named) <= TELEGRAM_TEXT_LIMIT:
            await msg.reply_text(named)
        else:
            await msg.reply_document(document=named_path, caption="Транскрипция с именами")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if "--selftest" in (argv or sys.argv[1:]):
        return _selftest()
    token = read_secret("TRANSCRIBER_TG_TOKEN", TOKEN_FILE)
    if not token:
        print("[ошибка] токен не найден. Получите его у @BotFather и сохраните в "
              f"{TOKEN_FILE} (одной строкой) или в переменной окружения "
              "TRANSCRIBER_TG_TOKEN. Токен в чат не отправляйте.", file=sys.stderr)
        return 2
    if owner_id() is None:
        print("[предупреждение] владелец не настроен: архив недоступен. "
              f"Отправьте боту /id и впишите число в {OWNER_FILE}.", file=sys.stderr)
    bot = TranscriberBot(token)
    try:
        return asyncio.run(bot.run())
    except KeyboardInterrupt:
        print("остановлено", flush=True)
        return 0


def _selftest() -> int:
    """Офлайн-проверка логики (без сети): настройки, кнопки, индекс, парсер имён."""
    import tempfile

    from .names import parse_names
    ok = True

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        st = tmp / "state.json"
        uid = 12345
        s = load_settings(st, uid)
        ok &= s == {"diarize": True, "num_speakers": 0}
        s["diarize"] = False
        s["num_speakers"] = 3
        save_settings(st, uid, s)
        ok &= load_settings(st, uid) == {"diarize": False, "num_speakers": 3}
        ok &= cycle_speakers(0) == 2 and cycle_speakers(5) == 0 and cycle_speakers(7) == 0
        kb = build_keyboard({"diarize": True, "num_speakers": 0})
        ok &= kb.inline_keyboard[0][0].text == "Диаризация: ВКЛ"
        idx = tmp / "index.jsonl"
        archive_index_append(idx, {"job_id": "20261122_1", "user_id": 1})
        archive_index_append(idx, {"job_id": "20261122_2", "user_id": 2})
        tail = archive_index_tail(idx, 1)
        ok &= len(tail) == 1 and tail[0]["job_id"] == "20261122_2"
        ok &= parse_names("1=Павел, 2=Мама") == {1: "Павел", 2: "Мама"}

    token_status = "есть" if read_secret("TRANSCRIBER_TG_TOKEN", TOKEN_FILE) else "НЕТ"
    owner_status = "есть" if owner_id() is not None else "НЕТ"
    print(f"SELFTEST-TG {'PASS' if ok else 'FAIL'} | токен: {token_status} | "
          f"владелец: {owner_status}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
