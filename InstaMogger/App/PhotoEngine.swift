import CoreImage
import ImageIO
import UniformTypeIdentifiers

/// Runs the editor off the main thread: a baked, screen-size copy for the sliders and the full-size photo for saving.
actor PhotoEngine {
    struct Opened {
        let original: CGImage
        let foundPerson: Bool
        let foundFace: Bool
    }

    private let context = PhotoEditor.makeContext()
    private var data: Data?
    private var preview: PhotoEditor?

    func open(_ data: Data) throws -> Opened {
        let photo = PhotoEditor.shrink(try PhotoEditor.read(data), to: 2000)
        let map = try BodyMapper.map(photo, context: context)
        let editor = PhotoEditor(photo: photo, map: map, context: context, bake: true)
        let original = try picture(photo)
        self.data = data
        preview = editor
        return Opened(original: original, foundPerson: map.foundPerson, foundFace: map.faceCount > 0)
    }

    func render(_ settings: EditSettings) throws -> CGImage {
        guard let preview else { throw EditError.unreadable }
        return try picture(preview.edited(settings))
    }

    func thumbnail(_ settings: EditSettings) throws -> CGImage {
        guard let preview else { throw EditError.unreadable }
        return try picture(PhotoEditor.shrink(preview.edited(settings), to: 260))
    }

    /// The edited photo at full size as HEIC, with the original's date, place and camera data.
    func export(_ settings: EditSettings, beforeAndAfter: Bool) throws -> Data {
        guard let data, let preview else { throw EditError.unreadable }
        let photo = try PhotoEditor.read(data)
        let editor = PhotoEditor(photo: photo, map: preview.map.resized(to: photo.extent.size), context: context, bake: false)
        var result = editor.edited(settings)
        if beforeAndAfter { result = Self.pair(photo, result) }

        var properties = CGImageSourceCreateWithData(data as CFData, nil)
            .flatMap { CGImageSourceCopyPropertiesAtIndex($0, 0, nil) as? [String: Any] } ?? [:]
        // The pixels are upright now. The old rotation would turn them again.
        properties[kCGImagePropertyOrientation as String] = 1
        if var tiff = properties[kCGImagePropertyTIFFDictionary as String] as? [String: Any] {
            tiff[kCGImagePropertyTIFFOrientation as String] = 1
            properties[kCGImagePropertyTIFFDictionary as String] = tiff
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
