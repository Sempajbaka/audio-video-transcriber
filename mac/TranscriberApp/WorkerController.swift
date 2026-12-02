// WorkerController.swift — запуск локального Python-воркера как дочернего процесса.
// Безопасность: прямые аргументы Process API (без shell-строки → нет shell-инъекций),
// отмена = SIGTERM группе процессов, при зависании SIGKILL (план этапа 7 п.3).

import AppKit
import Foundation

@MainActor
final class WorkerController: ObservableObject {
    @Published var running = false
    @Published var progress: Double = 0
    @Published var statusLine = "Готово к работе"
    @Published var text = ""
    @Published var error: String?
    var pendingURL: URL?

    private var process: Process?
    private var stdoutPipe: Pipe?
    private var stderrPipe: Pipe?

    private var workerPython: URL {
        // Встроенное изолированное окружение внутри .app (mac/setup_python.sh создаёт его до сборки)
        Bundle.main.bundleURL.appendingPathComponent("Contents/Resources/python/bin/python3")
    }

    private var workerScript: URL {
        Bundle.main.bundleURL.appendingPathComponent("Contents/Resources/transcriber/run_worker.py")
    }

    func reset() {
        text = ""; progress = 0; statusLine = "Готово к работе"; error = nil
    }

    func start(fileName: String?) {
        guard let url = pendingURL, !running else { return }
        text = ""; progress = 0.05
        statusLine = "Запуск воркера…"
        running = true

        let proc = Process()
        proc.executableURL = workerPython
        // Путь передаётся как аргумент процесса — экранирование shell не требуется
        proc.arguments = [workerScript.path, "--input", url.path,
                          "--output-txt", url.deletingPathExtension().appendingPathExtension("txt").path,
                          "--json-progress", "/tmp/transcriber_\(Int.random(in: 1000...9999)).json"]
        proc.environment = ["PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"]
        proc.currentDirectoryURL = Bundle.main.resourceURL

        let out = Pipe(); let err = Pipe()
        proc.standardOutput = out; proc.standardError = err
        stdoutPipe = out; stderrPipe = err
        process = proc

        out.fileHandleForReading.readabilityHandler = { [weak self] h in
            let data = h.availableData
            guard !data.isEmpty, let s = String(data: data, encoding: .utf8) else { return }
            DispatchQueue.main.async { self?.handleWorkerOutput(s) }
        }
        err.fileHandleForReading.readabilityHandler = { h in
            let data = h.availableData
            if let s = String(data: data, encoding: .utf8), !s.isEmpty {
                DispatchQueue.main.async { /* лог ошибок — в статус при крахе */ }
            }
        }
        proc.terminationHandler = { [weak self] p in
            DispatchQueue.main.async {
                self?.running = false
                if p.terminationStatus == 0 {
                    self?.progress = 1
                    self?.statusLine = "Готово"
                } else {
                    self?.statusLine = "Ошибка воркера (код \(p.terminationStatus))"
                    self?.error = self?.readStderr() ?? "воркер завершился с ошибкой"
                }
            }
        }
        do {
            try proc.run()
        } catch {
            running = false
            self.error = "Не удалось запустить воркер: \(error.localizedDescription)"
        }
    }

    func cancel() {
        guard let proc = process else { return }
        statusLine = "Отмена…"
        // SIGTERM группе (spawn type posix), затем SIGKILL при зависании — как в плане
        if let pid = proc.processIdentifier as pid_t?, pid > 0 {
            kill(-pid, SIGTERM)
            DispatchQueue.global().asyncAfter(deadline: .now() + 2) {
                if proc.isRunning { kill(-pid, SIGKILL) }
            }
        }
        proc.terminate()
    }

    func copyToPasteboard() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }

    private func readStderr() -> String? {
        guard let data = try? stderrPipe?.fileHandleForReading.readDataToEndOfFile() else { return nil }
        return String(data: data, encoding: .utf8)?.suffix(800).description
    }

    private func handleWorkerOutput(_ line: String) {
        // Воркер печатает JSON-строки прогресса: {"stage": "...", "pct": 0.42}
        for linePart in line.split(separator: "\n") where linePart.hasPrefix("{") {
            if let data = linePart.data(using: .utf8),
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                if let pct = obj["pct"] as? Double {
                    progress = min(max(pct, progress), 0.99)
                }
                if let stage = obj["stage"] as? String {
                    statusLine = stage
                }
            }
        }
    }
}
