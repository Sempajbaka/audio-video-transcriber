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
    private var outputBuffer = Data()
    private var cancelled = false

    func reset() {
        text = ""
        progress = 0
        statusLine = "Готово к работе"
        error = nil
    }

    func start(allowDownload: Bool) {
        guard let input = pendingURL, !running else { return }
        guard let resources = Bundle.main.resourceURL else {
            error = "Ресурсы приложения недоступны."
            return
        }
        reset()
        cancelled = false
        outputBuffer.removeAll()
        let job = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let result = job.appendingPathComponent("transcript.txt")
        let log = job.appendingPathComponent("worker.log")
        let securityScope = input.startAccessingSecurityScopedResource()
        do {
            try FileManager.default.createDirectory(at: job, withIntermediateDirectories: false)
            try Data().write(to: log)
            let logHandle = try FileHandle(forWritingTo: log)
            let proc = Process()
            let pipe = Pipe()
            let executable = resources.appendingPathComponent("TranscriberWorker/TranscriberWorker")
            if FileManager.default.isExecutableFile(atPath: executable.path) {
                proc.executableURL = executable
                proc.arguments = [input.path, "-o", result.path, "--progress-json"]
                if allowDownload { proc.arguments?.append("--download") }
            } else {
                proc.executableURL = resources.appendingPathComponent("python/bin/python3")
                proc.arguments = [resources.appendingPathComponent("transcriber/run_worker.py").path,
                                  "--input", input.path, "--output-txt", result.path]
            }
            proc.standardOutput = pipe
            proc.standardError = logHandle
            pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
                let data = handle.availableData
                if !data.isEmpty {
                    DispatchQueue.main.async { self?.receive(data) }
                }
            }
            proc.terminationHandler = { [weak self] finished in
                DispatchQueue.main.async {
                    pipe.fileHandleForReading.readabilityHandler = nil
                    try? logHandle.close()
                    defer {
                        if securityScope { input.stopAccessingSecurityScopedResource() }
                        try? FileManager.default.removeItem(at: job)
                    }
                    self?.finish(status: finished.terminationStatus, result: result, log: log)
                }
            }
            try proc.run()
            process = proc
            running = true
            statusLine = "Запуск движка"
        } catch {
            if securityScope { input.stopAccessingSecurityScopedResource() }
            try? FileManager.default.removeItem(at: job)
            self.error = "Не удалось запустить движок: \(error.localizedDescription)"
        }
    }

    func cancel() {
        guard let process, process.isRunning else { return }
        cancelled = true
        statusLine = "Отмена…"
        process.terminate()
    }

    func copyToPasteboard() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }

    private func finish(status: Int32, result: URL, log: URL) {
        process = nil
        running = false
        if cancelled || status == 130 {
            statusLine = "Обработка отменена"
        } else if status == 0, let decoded = try? String(contentsOf: result, encoding: .utf8) {
            text = decoded
            progress = 1
            statusLine = "Готово"
        } else {
            statusLine = "Ошибка движка"
            let detail = (try? String(contentsOf: log, encoding: .utf8))?.suffix(1000)
            error = detail.map { String($0) } ?? "Движок завершился с кодом \(status)."
        }
    }

    private func receive(_ data: Data) {
        guard running, !cancelled else { return }
        outputBuffer.append(data)
        while let newline = outputBuffer.firstIndex(of: 10) {
            let line = Data(outputBuffer[..<newline])
            outputBuffer.removeSubrange(...newline)
            guard let object = try? JSONSerialization.jsonObject(with: line) as? [String: Any] else {
                continue
            }
            if let fraction = object["pct"] as? Double { progress = min(max(fraction, progress), 0.99) }
            if let stage = object["stage"] as? String { statusLine = stage }
        }
    }
}
