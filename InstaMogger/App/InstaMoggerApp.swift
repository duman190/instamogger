import SwiftUI

@main
struct InstaMoggerApp: App {
    @State private var model = EditorModel()

    var body: some Scene {
        WindowGroup {
            EditorScreen(model: model)
                .preferredColorScheme(.dark)
        }
    }
}
