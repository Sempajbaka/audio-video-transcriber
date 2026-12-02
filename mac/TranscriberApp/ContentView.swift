// ContentView.swift — единственное окно приложения (план этапа 7).
// Элементы: drop zone / выбор файла, кнопка «Транскрибировать»/«Отменить»,
// прогресс, текст, «Скопировать», «Сохранить TXT». Никаких настроек.

import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var controller = WorkerController()
    @State private var fileName: String?
    @State private var isTargeted = false
    @State private var showPicker = false
    @State private var savePanelShown = false
    @State private var allowModelDownload = true

    var body: some View {
        VStack(spacing: 12) {
            // Зона перетаскивания / выбранный файл
            VStack(spacing: 8) {
                if let fileName {
                    Text(fileName).font(.headline)
                } else {
                    Text("Перетащите аудио или видео сюда")
                        .foregroundColor(.secondary)
                    Button("Выбрать файл…") { showPicker = true }
                }
            }
            .frame(maxWidth: .infinity, minHeight: 110)
            .background(
                RoundedRectangle(cornerRadius: 12)
                    .fill(isTargeted ? Color.accentColor.opacity(0.15) : Color(nsColor: .controlBackgroundColor))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 12)
                    .strokeBorder(style: StrokeStyle(lineWidth: 1, dash: [6]))
                    .foregroundColor(.secondary.opacity(0.6))
            )
            .onDrop(of: [UTType.fileURL], isTargeted: $isTargeted) { providers in
                guard let p = providers.first else { return false }
                _ = p.loadObject(ofClass: NSURL.self) { item, _ in
                    guard let url = item as? NSURL else { return }
                    DispatchQueue.main.async { setFile(url as URL) }
                }
                return true
            }

            // Прогресс
            ProgressView(value: controller.progress)
                .frame(maxWidth: .infinity)
            Text(controller.statusLine).font(.footnote).foregroundColor(.secondary)
            Toggle("Разрешить загрузку моделей", isOn: $allowModelDownload)
                .disabled(controller.running)

            // Кнопки
            HStack(spacing: 12) {
                if controller.running {
                    Button("Отменить", role: .destructive) { controller.cancel() }
                } else {
                    Button("Транскрибировать") { controller.start(allowDownload: allowModelDownload) }
                        .disabled(fileName == nil)
                }
                Spacer()
                Button("Скопировать") { controller.copyToPasteboard() }
                    .disabled(controller.text.isEmpty)
                Button("Сохранить TXT") { savePanelShown = true }
                    .disabled(controller.text.isEmpty)
            }
            .frame(maxWidth: .infinity)

            // Текст транскрипции
            ScrollView {
                Text(controller.text.isEmpty ? " " : controller.text)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
                    .padding(8)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color(nsColor: .textBackgroundColor))
            .cornerRadius(8)
        }
        .padding(16)
        .fileImporter(isPresented: $showPicker,
                      allowedContentTypes: [.audio, .movie, .mpeg4Audio, .wav, .mp3]) { result in
            if case .success(let url) = result { setFile(url) }
        }
        .sheet(isPresented: $savePanelShown) {
            SaveSheet(text: controller.text, suggestedName: suggestedTxtName)
        }
        .alert("Ошибка", isPresented: .init(get: { controller.error != nil },
                                          set: { if !$0 { controller.error = nil } })) {
            Button("Понятно", role: .cancel) {}
        } message: { Text(controller.error ?? "") }
    }

    private var suggestedTxtName: String {
        ((fileName as NSString?)?.deletingPathExtension ?? "transcript") + ".txt"
    }

    private func setFile(_ url: URL?) {
        guard let url, !controller.running else { return }
        controller.reset()
        fileName = url.lastPathComponent
        controller.pendingURL = url
    }
}

struct SaveSheet: View {
    let text: String
    let suggestedName: String
    @Environment(\.dismiss) private var dismiss
    @State private var savedMessage: String?

    var body: some View {
        VStack(spacing: 12) {
            Text("Сохранить TXT").font(.headline)
            if let savedMessage { Text(savedMessage).foregroundColor(.secondary) }
            HStack {
                Button("Отмена") { dismiss() }
                Button("Сохранить…") { save() }
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(20)
    }

    private func save() {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.plainText]
        panel.nameFieldStringValue = suggestedName
        if panel.runModal() == .OK, let url = panel.url {
            try? text.write(to: url, atomically: true, encoding: .utf8)
            savedMessage = "Сохранено: \(url.lastPathComponent)"
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.8) { dismiss() }
        }
    }
}
