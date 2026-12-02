r"""Windows GUI транскрибатора: tkinter-оболочка над офлайн CLI-движком (без новых зависимостей).

Запуск:        windows\run_gui.bat
               или  transcriber\.venv\Scripts\pythonw.exe windows\transcriber_gui.py
Самопроверка:  transcriber\.venv\Scripts\python.exe windows\transcriber_gui.py --selftest
Отмена-тест:   transcriber\.venv\Scripts\python.exe windows\transcriber_gui.py --selftest-cancel

Движок запускается сабпроцессом `python -m transcriber.cli --progress-json` — тот же
конвейер, что прошёл bench на FLEURS-ru (WER 0.0435, см. BENCHMARK_RESULTS.md).
Прогресс приходит JSON-строками в stdout; ошибки — в stderr (хвост показывается в GUI).
Сетевой доступ только при включённой галочке загрузки весов (один раз, затем офлайн).
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from importlib.metadata import version
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "transcriber"
sys.path.insert(0, str(PKG_DIR))  # для from transcriber.names import render_named_txt

if os.name == "nt":
    import winsound  # воспроизведение фрагментов спикеров (stdlib Windows)

FILETYPES = [
    ("Аудио/видео", "*.mp3 *.wav *.m4a *.aac *.flac *.ogg *.oga *.opus *.mp4 *.mkv *.mov *.avi *.webm"),
    ("Все файлы", "*.*"),
]

FROZEN = getattr(sys, "frozen", False)
APP_VERSION = version("transcriber") if FROZEN else "0.3.0 (диаризация + подпись спикеров)"
WORKER_CWD = Path(sys.executable).parent if FROZEN else PKG_DIR


def worker_python() -> Path:
    """venv-питон, если есть (зависимости onnx), иначе текущий интерпретатор."""
    rel = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    cand = PKG_DIR / ".venv" / rel
    return cand if cand.is_file() else Path(sys.executable)


def worker_command() -> list[str]:
    if FROZEN:
        return [str(WORKER_CWD / "engine" / "TranscriberWorker.exe")]
    return [str(worker_python()), "-m", "transcriber.cli"]


class Runner:
    """Сабпроцесс движка + разбор JSON-прогресса. Колбэки вызываются из фонового потока."""

    def __init__(self, on_progress, on_finish):
        self.on_progress = on_progress
        self.on_finish = on_finish
        self.proc: subprocess.Popen | None = None
        self._cancel = False

    def start(self, input_path: Path, out_txt: Path, allow_download: bool,
              diarize: bool = False, num_speakers: int = 0) -> None:
        threading.Thread(target=self._run,
                         args=(input_path, out_txt, allow_download, diarize, num_speakers),
                         daemon=True).start()

    def _run(self, input_path: Path, out_txt: Path, allow_download: bool,
             diarize: bool = False, num_speakers: int = 0) -> None:
        cmd = [*worker_command(), str(input_path),
               "-o", str(out_txt), "--progress-json"]
        if allow_download:
            cmd.append("--download")
        if diarize:
            cmd.append("--diarize")
            if num_speakers > 0:
                cmd += ["--num-speakers", str(num_speakers)]
        kwargs = dict(cwd=str(WORKER_CWD), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                      text=True, encoding="utf-8", errors="replace")
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            if FROZEN:
                kwargs["creationflags"] |= subprocess.CREATE_NO_WINDOW
        try:
            self.proc = subprocess.Popen(cmd, **kwargs)
        except OSError as e:
            self.on_finish("error", f"Не удалось запустить движок: {e}")
            return
        err_tail: list[str] = []
        threading.Thread(target=self._drain_err, args=(self.proc, err_tail),
                         daemon=True).start()
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                try:
                    doc = json.loads(line)
                    self.on_progress(str(doc.get("stage", "")), float(doc.get("pct", 0.0)))
                except (ValueError, TypeError):
                    pass
            # прочие строки stdout (OK/RTF) в UI не нужны
        code = self.proc.wait()
        if self._cancel or code == 130:
            self._sweep()
            self.on_finish("cancelled", "Обработка отменена, временные файлы очищены.")
        elif code == 0 and out_txt.exists():
            self.on_finish("done", str(out_txt))
        elif code == 3:
            self.on_finish("error", "Недостаточно памяти (код 3). " + " | ".join(err_tail[-2:]))
        elif code == 2:
            self.on_finish("error", "Файл не читается. " + " | ".join(err_tail[-2:]))
        else:
            tail = " | ".join(err_tail[-3:]) or f"код выхода {code}"
            self.on_finish("error", f"Ошибка движка ({code}). {tail}")

    @staticmethod
    def _drain_err(proc: subprocess.Popen, tail: list[str]) -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            line = line.strip()
            if line:
                tail.append(line)
        del tail[:-6]  # хвост не разрастается

    def cancel(self) -> None:
        """CTRL_BREAK (чистая уборка движком) → через 8 с TerminateProcess + sweep."""
        self._cancel = True
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        sent = False
        if os.name == "nt" and signal.CTRL_BREAK_EVENT is not None:
            try:
                proc.send_signal(signal.CTRL_BREAK_EVENT)
                sent = True
            except (OSError, ValueError):
                pass
        elif os.name != "nt":
            try:
                proc.send_signal(signal.SIGTERM)
                sent = True
            except (OSError, ValueError):
                pass
        if not sent:
            try:
                proc.terminate()
            except OSError:
                pass
        threading.Thread(target=self._cancel_watchdog, daemon=True).start()

    def _cancel_watchdog(self) -> None:
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            try:
                proc.terminate()
            except OSError:
                pass

    def _sweep(self) -> None:
        """Чистка temp-каталогов заданий (в т.ч. после TerminateProcess, когда движок не успел сам)."""
        cmd = [*worker_command(), "--sweep-stale-jobs"] if FROZEN else [
            str(worker_python()), "-c",
            "from transcriber.cli import sweep_stale_jobs; sweep_stale_jobs(max_age_s=0)",
        ]
        try:
            subprocess.run(
                cmd, cwd=str(WORKER_CWD), capture_output=True, timeout=120,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" and FROZEN else 0)
        except (OSError, subprocess.SubprocessError):
            pass


class App:
    """Главное окно: выбор файла → прогресс → TXT. Минимализм по приоритетам плана."""

    def __init__(self, root: tk.Tk):
        self.root = root
        root.title(f"Транскрибатор {APP_VERSION}")
        root.minsize(640, 380)
        self.input_path: Path | None = None
        self.out_path: Path | None = None
        self.state = "idle"  # idle | running | done | cancelled | error
        self.runner: Runner | None = None
        self.silent = False  # в самотесте messagebox не используется
        # События из фонового потока — только через очередь (tkinter не потокобезопасен)
        self._q: queue.Queue = queue.Queue()
        root.after(50, self._poll_queue)

        self.input_var = tk.StringVar()
        self.out_var = tk.StringVar(value="(файл не выбран)")
        self.stage_var = tk.StringVar(value="Готово к работе. Файлы не покидают компьютер.")
        self.dl_var = tk.BooleanVar(value=True)
        self.diar_var = tk.BooleanVar(value=False)
        self.nspk_var = tk.IntVar(value=0)
        self._build()
        root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build(self) -> None:
        frm = ttk.Frame(self.root, padding=16)
        frm.pack(fill="both", expand=True)
        frm.columnconfigure(0, weight=1)

        ttk.Label(frm, text="1. Аудио или видео с русской речью:").grid(row=0, column=0, sticky="w")
        row_file = ttk.Frame(frm)
        row_file.grid(row=1, column=0, sticky="ew")
        row_file.columnconfigure(0, weight=1)
        ttk.Entry(row_file, textvariable=self.input_var).grid(row=0, column=0, sticky="ew")
        ttk.Button(row_file, text="Выбрать файл…", command=self.pick_file).grid(row=0, column=1, padx=(8, 0))

        ttk.Label(frm, text="2. Результат (TXT рядом с исходным файлом):").grid(row=2, column=0, sticky="w", pady=(12, 0))
        ttk.Label(frm, textvariable=self.out_var, foreground="#555").grid(row=3, column=0, sticky="w")

        self.dl_cb = ttk.Checkbutton(
            frm, variable=self.dl_var,
            text="Разрешить однократную загрузку весов модели при первом запуске (≈0,3 ГБ; далее полностью офлайн)")
        self.dl_cb.grid(row=4, column=0, sticky="w", pady=(10, 0))

        row_diar = ttk.Frame(frm)
        row_diar.grid(row=5, column=0, sticky="w", pady=(8, 0))
        self.diar_cb = ttk.Checkbutton(row_diar, variable=self.diar_var,
                                       text="Разделять по спикерам (экспериментально, ≈+8% времени)")
        self.diar_cb.grid(row=0, column=0)
        ttk.Label(row_diar, text="  спикеров:").grid(row=0, column=1)
        self.nspk_spin = ttk.Spinbox(row_diar, from_=0, to=8, width=3, textvariable=self.nspk_var)
        self.nspk_spin.grid(row=0, column=2, padx=(4, 0))
        ttk.Label(row_diar, text="(0 — определить автоматически)", foreground="#777").grid(row=0, column=3, padx=(4, 0))

        row_btn = ttk.Frame(frm)
        row_btn.grid(row=6, column=0, sticky="w", pady=(14, 0))
        self.run_btn = ttk.Button(row_btn, text="Транскрибировать", command=self.start_run)
        self.run_btn.grid(row=0, column=0)
        self.cancel_btn = ttk.Button(row_btn, text="Отмена", command=self.cancel, state="disabled")
        self.cancel_btn.grid(row=0, column=1, padx=(8, 0))
        self.open_txt_btn = ttk.Button(row_btn, text="Открыть TXT", state="disabled", command=self.open_txt)
        self.open_txt_btn.grid(row=0, column=2, padx=(24, 0))
        self.open_dir_btn = ttk.Button(row_btn, text="Открыть папку", state="disabled", command=self.open_dir)
        self.open_dir_btn.grid(row=0, column=3, padx=(8, 0))

        self.bar = ttk.Progressbar(frm, maximum=100)
        self.bar.grid(row=7, column=0, sticky="ew", pady=(14, 4))
        ttk.Label(frm, textvariable=self.stage_var, foreground="#333").grid(row=8, column=0, sticky="w")

        self.spk_frame = ttk.LabelFrame(frm, text="Спикеры: послушайте фрагмент и впишите имя")
        self.spk_frame.grid(row=9, column=0, sticky="ew", pady=(12, 0))
        self.spk_frame.columnconfigure(2, weight=1)
        self.spk_frame.grid_remove()  # показывается после транскрибации с диаризацией

        ttk.Label(frm, text=f"версия {APP_VERSION} · полностью офлайн, файлы не покидают компьютер",
                  foreground="#999").grid(row=10, column=0, sticky="w", pady=(8, 0))

    # --- действия ---------------------------------------------------------

    def pick_file(self) -> None:
        path = filedialog.askopenfilename(title="Выберите аудио или видео", filetypes=FILETYPES)
        if path:
            self.set_input(Path(path))

    def set_input(self, path: Path) -> None:
        self.input_path = path
        self.out_path = path.with_suffix(".txt")
        self.input_var.set(str(path))
        self.out_var.set(str(self.out_path))

    def start_run(self) -> None:
        if self.state == "running":
            return
        if self.input_path is None or not self.input_path.is_file():
            if not self.silent:
                messagebox.showwarning("Нет файла", "Сначала выберите аудио или видео.")
            self.state = "error"
            return
        assert self.out_path is not None
        if not self.out_path.parent.is_dir():
            if not self.silent:
                messagebox.showerror("Папка недоступна", f"Нет каталога: {self.out_path.parent}")
            self.state = "error"
            return
        self.state = "running"
        self._diarize_used = bool(self.diar_var.get())
        self._set_ui_running(True)
        self.stage_var.set("Запуск движка…")
        self.runner = Runner(self._cb_progress, self._cb_finish)
        self.runner.start(self.input_path, self.out_path, allow_download=bool(self.dl_var.get()),
                          diarize=bool(self.diar_var.get()), num_speakers=int(self.nspk_var.get() or 0))

    def cancel(self) -> None:
        if self.runner is not None and self.state == "running":
            self.stage_var.set("Отмена… (чистка временных файлов)")
            self.runner.cancel()

    # --- колбэки из фонового потока: кладём в очередь; UI меняет _poll_queue ----

    def _cb_progress(self, stage: str, pct: float) -> None:
        self._q.put(("progress", stage, pct))

    def _cb_finish(self, state: str, message: str) -> None:
        self._q.put(("finish", state, message))

    def _poll_queue(self) -> None:
        """Разбор очереди событий в главном потоке; вызывается по after(50) и из selftest-цикла."""
        while True:
            try:
                kind, stage, pct = self._q.get_nowait()
            except queue.Empty:
                break
            if kind == "progress":
                self._ui_progress(stage, pct)
            else:
                self._ui_finish(stage, pct)
        self.root.after(50, self._poll_queue)

    def _ui_progress(self, stage: str, pct: float) -> None:
        self.bar["value"] = max(0.0, min(100.0, pct * 100))
        self.stage_var.set(f"{stage} — {pct * 100:.0f}%")

    def _ui_finish(self, state: str, message: str) -> None:
        self.state = state
        self._set_ui_running(False)
        self.bar["value"] = 100 if state == "done" else 0
        if state == "done":
            self.stage_var.set(f"Готово: {message}")
            self.open_txt_btn["state"], self.open_dir_btn["state"] = "normal", "normal"
            if self._diarize_used:
                self._build_speaker_panel()
        elif state == "cancelled":
            self.stage_var.set(message)
        else:
            self.stage_var.set("")
            if not self.silent:
                messagebox.showerror("Ошибка", message)

    def _set_ui_running(self, running: bool) -> None:
        self.run_btn["state"] = "disabled" if running else "normal"
        self.cancel_btn["state"] = "normal" if running else "disabled"
        if running:
            self.open_txt_btn["state"] = self.open_dir_btn["state"] = "disabled"

    def open_txt(self) -> None:
        if self.out_path and self.out_path.is_file() and os.name == "nt":
            os.startfile(self.out_path)  # noqa: S606

    def open_dir(self) -> None:
        if self.out_path and os.name == "nt":
            os.startfile(self.out_path.parent)  # noqa: S606

    # --- панель спикеров: фрагменты + подпись имён -------------------------

    def _build_speaker_panel(self) -> None:
        for child in self.spk_frame.winfo_children():
            child.destroy()
        self._spk_entries: dict[int, ttk.Entry] = {}
        self._spk_clips: dict[int, list[Path]] = {}
        self._spk_play_idx: dict[int, int] = {}
        if not self.out_path:
            return
        job_path = self.out_path.with_suffix(".job.json")
        try:
            job = json.loads(job_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return
        clips_raw = (job.get("diarization") or {}).get("clips") or {}
        spk_nums = sorted({int(k) for k in clips_raw}
                          | {s.get("speaker") + 1 for s in job.get("segments", [])
                             if s.get("speaker") is not None})
        if not spk_nums:
            return
        for n in spk_nums:
            self._spk_clips[n] = [self.out_path.parent / f
                                  for f in clips_raw.get(str(n), [])]
        names_path = self.out_path.with_suffix(".speakers.json")
        saved: dict[int, str] = {}
        if names_path.is_file():
            try:
                saved = {int(k): str(v) for k, v in
                         json.loads(names_path.read_text(encoding="utf-8")).items()}
            except (ValueError, OSError):
                pass
        for row_i, n in enumerate(spk_nums):
            row = ttk.Frame(self.spk_frame)
            row.grid(row=row_i, column=0, columnspan=4, sticky="ew", pady=2)
            ttk.Label(row, text=f"[Спикер {n}]", width=12).grid(row=0, column=0, sticky="w")
            files = self._spk_clips.get(n) or []
            if files:
                self._spk_play_idx[n] = 0
                txt = f"▶ Прослушать ({len(files)} фрагм.)" if len(files) > 1 else "▶ Прослушать"
                ttk.Button(row, text=txt, width=18,
                           command=lambda n=n: self._play_speaker_clip(n)).grid(row=0, column=1, padx=(0, 8))
            else:
                ttk.Label(row, text="(речь короче 1 с — фрагмента нет)", foreground="#888")\
                    .grid(row=0, column=1, sticky="w")
            ttk.Label(row, text="имя:").grid(row=0, column=2, sticky="e")
            ent = ttk.Entry(row)
            ent.insert(0, saved.get(n, ""))
            ent.grid(row=0, column=3, sticky="ew", padx=(4, 0))
            self._spk_entries[n] = ent
        foot = ttk.Frame(self.spk_frame)
        foot.grid(row=len(spk_nums), column=0, columnspan=4, sticky="ew", pady=(8, 0))
        ttk.Button(foot, text="Сохранить имена и переписать TXT",
                   command=self._save_speaker_names).grid(row=0, column=0)
        if files or self._spk_clips:
            ttk.Button(foot, text="■ Стоп", width=8,
                       command=self._stop_playback).grid(row=0, column=1, padx=(8, 0))
        self.spk_frame.grid()

    def _play_speaker_clip(self, n: int) -> None:
        files = self._spk_clips.get(n) or []
        if not files:
            return
        idx = self._spk_play_idx.get(n, 0) % len(files)
        self._spk_play_idx[n] = idx + 1
        path = files[idx]
        if os.name == "nt" and path.is_file():
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)

    def _stop_playback(self) -> None:
        if os.name == "nt":
            winsound.PlaySound(None, winsound.SND_PURGE)

    def _save_speaker_names(self) -> None:
        if not self.out_path:
            return
        names = {}
        for n, ent in self._spk_entries.items():
            v = ent.get().strip()
            if v:
                names[n] = v
        names_path = self.out_path.with_suffix(".speakers.json")
        try:
            names_path.write_text(
                json.dumps({str(k): v for k, v in names.items()}, ensure_ascii=False, indent=1),
                encoding="utf-8")
            from transcriber.names import render_named_txt
            job = json.loads(self.out_path.with_suffix(".job.json").read_text(encoding="utf-8"))
            text = render_named_txt(job, names)
            self.out_path.write_text(text, encoding="utf-8")
            self.stage_var.set(f"TXT переписан с именами: {self.out_path}")
        except (OSError, ValueError) as e:
            if not self.silent:
                messagebox.showerror("Ошибка", f"Не удалось переписать TXT: {e}")

    def _on_close(self) -> None:
        if self.state == "running":
            if not messagebox.askyesno("Идёт обработка", "Отменить транскрибацию и выйти?"):
                return
            self.cancel()
        self.root.destroy()


# --- самопроверка (без ручных кликов) --------------------------------------

def run_selftest(input_path: Path, cancel_after_s: float | None = None,
                 diarize: bool = False) -> int:
    out_txt = REPO_ROOT / "tests_media" / "gui_selftest_out.txt"
    if out_txt.exists():
        out_txt.unlink()
    for old in out_txt.parent.glob(out_txt.stem + "_speaker*.wav"):
        old.unlink()
    root = tk.Tk()
    app = App(root)
    root.withdraw()
    app.silent = True
    app.set_input(input_path)
    app.out_path = out_txt  # результат самотеста — в отдельный файл
    app.dl_var.set(False)  # самотест офлайн: веса уже на диске
    app.diar_var.set(diarize)
    app.start_run()
    if app.state != "running":
        print(f"SELFTEST FAIL state={app.state} (не запустился)")
        root.destroy()
        return 1
    deadline = time.time() + 300
    if cancel_after_s is not None:
        time.sleep(cancel_after_s)
        app.cancel()
    while app.state == "running" and time.time() < deadline:
        root.update()
        time.sleep(0.02)
    if cancel_after_s is None:
        ok = app.state == "done" and out_txt.is_file() and out_txt.stat().st_size > 0
        txt = out_txt.read_text(encoding="utf-8") if out_txt.is_file() else ""
        preview = txt[:60]
        if diarize and ok:
            # панель спикеров построена, клип существует, подпись имени переписывает TXT
            ok = ok and bool(app._spk_entries) and bool(app._spk_clips.get(1)) \
                and app._spk_clips[1][0].is_file() and "[Спикер 1]" in txt
            if ok:
                app._spk_entries[1].delete(0, "end")
                app._spk_entries[1].insert(0, "Тестовое имя")
                app._save_speaker_names()
                txt = out_txt.read_text(encoding="utf-8")
                ok = "[Тестовое имя]" in txt
        print(f"SELFTEST{'-DIAR' if diarize else ''} {'PASS' if ok else 'FAIL'} state={app.state} "
              f"bytes={out_txt.stat().st_size if out_txt.is_file() else 0} preview={preview!r}")
    else:
        # после отмены: состояние cancelled и temp-каталоги заданий выметены
        sys.path.insert(0, str(PKG_DIR))
        from transcriber.config import JOBS_DIR  # venv-питон: импорт безопасен
        leftovers = [p for p in JOBS_DIR.iterdir() if p.is_dir()] if JOBS_DIR.exists() else []
        ok = app.state == "cancelled" and not leftovers
        print(f"SELFTEST-CANCEL {'PASS' if ok else 'FAIL'} state={app.state} "
              f"leftover_jobs={len(leftovers)}")
    root.destroy()
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="transcriber_gui")
    ap.add_argument("input", nargs="?", default=None, help="видео/аудио, подставить в окно сразу")
    ap.add_argument("--selftest", nargs="?", const="", default=None, metavar="INPUT")
    ap.add_argument("--selftest-cancel", nargs="?", const="", default=None, metavar="INPUT")
    ap.add_argument("--selftest-diarize", nargs="?", const="", default=None, metavar="INPUT")
    args, _ = ap.parse_known_args(argv)
    default_media = REPO_ROOT / "tests_media" / "Ru-Russian language part 3 Writing.oga"
    if args.selftest_cancel is not None:
        inp = Path(args.selftest_cancel) if args.selftest_cancel else default_media
        return run_selftest(inp, cancel_after_s=6.0)
    if args.selftest_diarize is not None:
        inp = Path(args.selftest_diarize) if args.selftest_diarize else default_media
        return run_selftest(inp, diarize=True)
    if args.selftest is not None:
        inp = Path(args.selftest) if args.selftest else default_media
        return run_selftest(inp)
    root = tk.Tk()
    app = App(root)
    if args.input:
        p = Path(args.input)
        if p.is_file():
            app.set_input(p)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
