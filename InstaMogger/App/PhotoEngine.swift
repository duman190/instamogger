import CoreGraphics
import CoreImage
import Dispatch
import ImageIO
import UniformTypeIdentifiers

/// Runs the editor off the main thread: GPU-baked preview maps for 120fps sliders and full-size tiled export for saving.
actor PhotoEngine {
    struct Decoded: @unchecked Sendable {
        let data: Data
        let cgImage: CGImage
        let livePreview: LivePreview?
    }

    struct Opened: @unchecked Sendable {
        let original: CGImage
        let livePreview: LivePreview?
        let thumbnails: [String: CGImage]
        let foundPerson: Bool
        let foundFace: Bool
    }

    private let context = PhotoEditor.makeContext()
    private var data: Data?
    private var preview: PhotoEditor?

    /// Pre-compiles Metal + Core Image shaders and pre-loads Vision neural networks in parallel during idle launch time.
    nonisolated static func warmUp() {
        let tasks: [() -> Void] = [
            { MetalRuntime.warmUp() },
            { Kernels.warmUp() },
            { BodyMapper.warmUp() },
        ]
        DispatchQueue.concurrentPerform(iterations: tasks.count) { tasks[$0]() }
    }

    /// Stage 1: Fast hardware-subsampled decode + immediate GPU upload so the photo appears on screen in ~25-80 ms.
    nonisolated static func decode(_ data: Data) throws -> Decoded {
        let cg = try PhotoEditor.readPreview(data, maxSide: 2000)
        let livePreview: LivePreview?
        if let runtime = MetalRuntime.shared, let tex = runtime.uploadCGImage(cg) {
            livePreview = LivePreview(runtime: runtime, size: CGSize(width: cg.width, height: cg.height), original: tex, baked: nil)
        } else {
            livePreview = nil
        }
        return Decoded(data: data, cgImage: cg, livePreview: livePreview)
    }

    /// Stage 2: Runs Vision body/face/skin mapping, single-command-buffer Metal baking, and batch 7-look thumbnails.
    func prepare(_ decoded: Decoded) throws -> Opened {
        let photo = CIImage(cgImage: decoded.cgImage)
        let map = try BodyMapper.map(photo, cgImage: decoded.cgImage, context: context)
        let editor = PhotoEditor(photo: photo, map: map, context: context, bake: true,
                                 originalTexture: decoded.livePreview?.original)
        self.data = decoded.data
        self.preview = editor

        let livePreview: LivePreview?
        let thumbnails: [String: CGImage]
        if let baked = editor.bakedMaps {
            livePreview = LivePreview(runtime: baked.runtime, size: baked.size, original: baked.original, baked: baked)
            thumbnails = baked.renderThumbnails(Look.all)
        } else {
            livePreview = nil
            var fallback: [String: CGImage] = [:]
            for look in Look.all {
                if let cg = try? picture(PhotoEditor.shrink(editor.edited(look.settings), to: 220)) {
                    fallback[look.name] = cg
                }
            }
            thumbnails = fallback
        }

        return Opened(original: decoded.cgImage, livePreview: livePreview, thumbnails: thumbnails,
                      foundPerson: map.foundPerson, foundFace: map.faceCount > 0)
    }

    func open(_ data: Data) throws -> Opened {
        try prepare(try Self.decode(data))
    }

    func render(_ settings: EditSettings) throws -> CGImage {
        guard let preview else { throw EditError.unreadable }
        return try picture(preview.edited(settings))
    }

    func thumbnail(_ settings: EditSettings) throws -> CGImage {
        guard let preview else { throw EditError.unreadable }
        if let baked = preview.bakedMaps,
           let cg = baked.renderThumbnails([Look(name: "t", settings: settings)])["t"] {
            return cg
        }
        return try picture(PhotoEditor.shrink(preview.edited(settings), to: 220))
    }

    /// The edited photo at full size as HEIC, with the original's date, place and camera data.
    func export(_ settings: EditSettings, beforeAndAfter: Bool) throws -> Data {
        guard let data, let preview else { throw EditError.unreadable }
        let photo = try PhotoEditor.read(data)
        let editor = PhotoEditor(photo: photo, map: preview.map.resized(to: photo.extent.size),
                                 context: context, bake: false,
                                 previewTexture: preview.bakedMaps?.original)
        var result = editor.edited(settings)
        if beforeAndAfter { result = Self.pair(photo, result) }

        var properties = CGImageSourceCreateWithData(data as CFData, nil)
            .flatMap { CGImageSourceCopyPropertiesAtIndex($0, 0, nil) as? [String: Any] } ?? [:]
        // Strip Apple Camera MakerNote (Live Photo UUID, HDR headroom, and native-capture tags that
        // cause iOS Photos to treat saved edits as raw camera captures and omit them from Recently Saved).
        properties.removeValue(forKey: kCGImagePropertyMakerAppleDictionary as String)
        properties.removeValue(forKey: kCGImagePropertyPixelWidth as String)
        properties.removeValue(forKey: kCGImagePropertyPixelHeight as String)
        // The pixels are upright now. The old rotation would turn them again.
        properties[kCGImagePropertyOrientation as String] = 1
        if var tiff = properties[kCGImagePropertyTIFFDictionary as String] as? [String: Any] {
            tiff[kCGImagePropertyTIFFOrientation as String] = 1
            tiff[kCGImagePropertyTIFFSoftware as String] = "InstaMogger"
            properties[kCGImagePropertyTIFFDictionary as String] = tiff
        }
        if var exif = properties[kCGImagePropertyExifDictionary as String] as? [String: Any] {
            exif[kCGImagePropertyExifPixelXDimension as String] = Int(result.extent.width)
            exif[kCGImagePropertyExifPixelYDimension as String] = Int(result.extent.height)
            properties[kCGImagePropertyExifDictionary as String] = exif
        }
        let quality = CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String)
        guard let file = context.heifRepresentation(of: result.settingProperties(properties), format: .RGBA8,
                                                    colorSpace: PhotoEditor.space, options: [quality: 0.92])
        else { throw EditError.unwritable }
        return file
    }

    /// Side by side, or one above the other for wide photos.
    static func pair(_ before: CIImage, _ after: CIImage) -> CIImage {
        let size = before.extent.size
        let wide = size.width > size.height
        let gap = (min(size.width, size.height) * 0.012).rounded()
        let canvas = wide ? CGRect(x: 0, y: 0, width: size.width, height: size.height * 2 + gap)
                          : CGRect(x: 0, y: 0, width: size.width * 2 + gap, height: size.height)
        // Core Image counts from the bottom, so "before" moves up in a stack.
        let first = before.transformed(by: CGAffineTransform(translationX: 0, y: wide ? size.height + gap : 0))
        let second = after.transformed(by: CGAffineTransform(translationX: wide ? 0 : size.width + gap, y: 0))
        return first.composited(over: second).composited(over: CIImage(color: .white)).cropped(to: canvas)
    }

    private func picture(_ image: CIImage) throws -> CGImage {
        guard let picture = context.createCGImage(image, from: image.extent, format: .RGBA8, colorSpace: PhotoEditor.space)
        else { throw EditError.unreadable }
        return picture
    }
}
