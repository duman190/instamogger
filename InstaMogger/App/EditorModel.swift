import CoreGraphics
import Observation
import Photos
import PhotosUI
import SwiftUI

@MainActor @Observable
final class EditorModel {
    enum Phase: Equatable { case empty, opening, ready }

    private(set) var phase = Phase.empty
    private(set) var original: CGImage?
    private(set) var edited: CGImage?
    private(set) var thumbnails: [String: CGImage] = [:]
    private(set) var saving = false
    /// Goes up with every photo, so the zoom starts over.
    private(set) var photoNumber = 0
    /// A short line over the photo, such as "Saved to Photos".
    private(set) var note: String?
    var problem: String?

    /// Kept from one photo to the next.
    var settings = Look.standard.settings { didSet { if settings != oldValue { render() } } }

    private let engine = PhotoEngine()
    private var rendering = false
    private var noteTimer: Task<Void, Never>?

    var look: Look? { Look.all.first { $0.settings == settings } }

    func open(_ item: PhotosPickerItem) async {
        let before = phase
        phase = .opening
        do {
            guard let data = try await item.loadTransferable(type: Data.self) else { throw EditError.unreadable }
            try await open(data)
        } catch {
            phase = before
            problem = error.localizedDescription
        }
    }

    func open(_ data: Data) async throws {
        phase = .opening
        let opened = try await engine.open(data)
        let first = try await engine.render(settings)
        original = opened.original
        edited = first
        thumbnails = [:]
        photoNumber += 1
        phase = .ready
        if !opened.foundPerson {
            show(opened.foundFace ? "No body found, so Definition does nothing." : "No person found, so Definition and Skin do nothing.", seconds: 5)
        } else if !opened.foundFace {
            show("No face found, so Definition treats all skin as body.", seconds: 5)
        }
        for look in Look.all { thumbnails[look.name] = try? await engine.thumbnail(look.settings) }
    }

    func save(beforeAndAfter: Bool) async {
        guard phase == .ready, !saving else { return }
        saving = true
        defer { saving = false }
        do {
            guard await PHPhotoLibrary.requestAuthorization(for: .addOnly) == .authorized else {
                problem = "InstaMogger can't add to Photos. Allow it in Settings → Apps → InstaMogger → Photos."
                return
            }
            let file = try await engine.export(settings, beforeAndAfter: beforeAndAfter)
            try await PHPhotoLibrary.shared().performChanges {
                PHAssetCreationRequest.forAsset().addResource(with: .photo, data: file, options: nil)
            }
            show("Saved to Photos", seconds: 2.5)
        } catch {
            problem = error.localizedDescription
        }
    }

    /// Draws the newest settings. While one frame is being made, only the latest change waits.
    private func render() {
        guard phase == .ready, !rendering else { return }
        rendering = true
        Task {
            defer { rendering = false }
            var drawn: EditSettings?
            while drawn != settings {
                let next = settings
                if let picture = try? await engine.render(next) { edited = picture }
                drawn = next
            }
        }
    }

    private func show(_ text: String, seconds: Double) {
        noteTimer?.cancel()
        note = text
        noteTimer = Task {
            try? await Task.sleep(for: .seconds(seconds))
            if !Task.isCancelled { note = nil }
        }
    }
}
