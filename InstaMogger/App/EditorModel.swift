import CoreGraphics
import Observation
import OSLog
import Photos
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

@MainActor @Observable
final class EditorModel {
    private static let log = Logger(subsystem: "InstaMogger", category: "Save")
    enum Phase: Equatable { case empty, opening, ready }

    private(set) var phase = Phase.empty
    private(set) var livePreview: LivePreview?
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
    var settings = Look.standard.settings {
        didSet {
            // When GPU live preview is active, ZoomView draws directly from the 4 baked Metal textures on VSync.
            // Only fall back to CPU CGImage rendering if Metal is unavailable.
            if settings != oldValue, livePreview == nil { renderFallback() }
        }
    }

    private let engine = PhotoEngine()
    private var rendering = false
    private var openGeneration = 0
    private var openTask: Task<Void, Never>?
    private var noteTimer: Task<Void, Never>?

    init() {
        // Pre-compile Metal/CI shaders and warm Vision neural nets in the background during launch & picker browsing.
        Task.detached(priority: .utility) { PhotoEngine.warmUp() }
    }

    var look: Look? { Look.all.first { $0.settings == settings } }

    func open(_ item: PhotosPickerItem) {
        openTask?.cancel()
        openGeneration += 1
        let gen = openGeneration
        let snapshot = (phase, livePreview, original, edited, thumbnails, photoNumber)
        phase = .opening

        openTask = Task {
            do {
                guard let data = try await item.loadTransferable(type: Data.self) else { throw EditError.unreadable }
                guard !Task.isCancelled, gen == openGeneration else { return }
                try await openData(data, generation: gen)
            } catch is CancellationError {
                return
            } catch {
                guard gen == openGeneration else { return }
                (phase, livePreview, original, edited, thumbnails, photoNumber) = snapshot
                problem = error.localizedDescription
            }
        }
    }

    func open(_ data: Data) async throws {
        openTask?.cancel()
        openGeneration += 1
        let gen = openGeneration
        phase = .opening
        try await openData(data, generation: gen)
    }

    private func openData(_ data: Data, generation gen: Int) async throws {
        // Stage 1: Fast hardware-subsampled decode + GPU upload so the new photo appears immediately (~25-80 ms).
        let decoded = try await Task.detached(priority: .userInitiated) {
            try PhotoEngine.decode(data)
        }.value
        guard !Task.isCancelled, gen == openGeneration else { return }

        livePreview = decoded.livePreview
        original = decoded.cgImage
        edited = decoded.livePreview == nil ? decoded.cgImage : nil
        thumbnails = [:]
        photoNumber += 1

        // Stage 2: Vision body/face/skin mapping + single-command-buffer Metal bake + batch 7-look thumbnails.
        let opened = try await engine.prepare(decoded)
        guard !Task.isCancelled, gen == openGeneration else { return }

        livePreview = opened.livePreview
        original = opened.original
        if opened.livePreview == nil {
            edited = try await engine.render(settings)
        } else {
            edited = nil
        }
        thumbnails = opened.thumbnails
        phase = .ready

        if !opened.foundPerson {
            show(opened.foundFace ? "No body found, so Definition does nothing." : "No person found, so Definition and Skin do nothing.", seconds: 5)
        } else if !opened.foundFace {
            show("No face found, so Definition treats all skin as body.", seconds: 5)
        }
    }

    func save(beforeAndAfter: Bool) async {
        guard phase == .ready, !saving else { return }
        saving = true
        defer { saving = false }
        do {
            let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
            guard status == .authorized || status == .limited else {
                problem = "InstaMogger can't add to Photos. Allow it in Settings → Apps → InstaMogger → Photos."
                return
            }
            let file = try await engine.export(settings, beforeAndAfter: beforeAndAfter)
            let tempURL = FileManager.default.temporaryDirectory
                .appendingPathComponent(UUID().uuidString)
                .appendingPathExtension("heic")
            try file.write(to: tempURL, options: .atomic)
            defer { try? FileManager.default.removeItem(at: tempURL) }

            var createdID: String?
            try await PHPhotoLibrary.shared().performChanges {
                let request = PHAssetCreationRequest.forAsset()
                let options = PHAssetResourceCreationOptions()
                options.uniformTypeIdentifier = UTType.heic.identifier
                options.shouldMoveFile = false
                request.addResource(with: .photo, fileURL: tempURL, options: options)
                createdID = request.placeholderForCreatedAsset?.localIdentifier
            }
            guard let createdID else { throw EditError.unwritable }
            Self.log.info("Saved photo to Photos: id=\(createdID, privacy: .public), bytes=\(file.count), pair=\(beforeAndAfter)")
            show("Saved to Photos", seconds: 2.5)
        } catch {
            Self.log.error("Save failed: \(error.localizedDescription, privacy: .public)")
            problem = error.localizedDescription
        }
    }

    /// Fallback CGImage renderer when Metal is unavailable.
    private func renderFallback() {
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
