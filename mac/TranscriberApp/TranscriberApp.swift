// TranscriberApp.swift — точка входа (macOS 14+, SwiftUI)
// Минимализм по плану: одно окно, без настроек.

import SwiftUI

@main
struct TranscriberApp: App {
    var body: some Scene {
        WindowGroup("Транскрибатор") {
            ContentView()
                .frame(minWidth: 560, minHeight: 480)
        }
    }
}
