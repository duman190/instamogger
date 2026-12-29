import CoreImage
import CoreVideo

enum EditError: LocalizedError {
    case unreadable, unwritable, notAnalyzed
    var errorDescription: String? {
        switch self {
        case .unreadable: "This photo can't be read."
        case .notAnalyzed: "The iPhone couldn't analyze this photo. Try again."
        case .unwritable: "The edited photo couldn't be written."
        }
    }
}

/// Turns a photo and slider settings into the edited photo. Everything runs on the device.
final class PhotoEditor {
    /// All math happens on display values rather than linear light, so equal steps look equal.
    static let space = CGColorSpace(name: CGColorSpace.displayP3)!

    static func makeContext() -> CIContext {
        CIContext(options: [.workingColorSpace: space, .workingFormat: CIFormat.RGBAh.rawValue, .cacheIntermediates: false])
    }

    /// Reads a photo upright, with its corner at (0, 0).
    static func read(_ data: Data) throws -> CIImage {
        guard let image = CIImage(data: data, options: [.applyOrientationProperty: true]), !image.extent.isInfinite, !image.extent.isEmpty
        else { throw EditError.unreadable }
        return image.transformed(by: CGAffineTransform(translationX: -image.extent.minX, y: -image.extent.minY))
    }

    /// A copy whose longer side is at most `side` pixels.
    static func shrink(_ image: CIImage, to side: Double) -> CIImage {
        let size = image.extent.size, scale = side / max(size.width, size.height)
        guard scale < 1 else { return image }
        let target = CGRect(x: 0, y: 0, width: (size.width * scale).rounded(), height: (size.height * scale).rounded())
        return image.clampedToExtent()
            .transformed(by: CGAffineTransform(scaleX: target.width / size.width, y: target.height / size.height), highQualityDownsample: true)
            .cropped(to: target)
    }

    let photo: CIImage
    let map: BodyMap
    let context: CIContext
    let layers: Layers

    /// The photo split by detail size.
    struct Layers {
        var photo, mask, traits, b1, b2, b3, b4, s1, s2: CIImage
    }

    /// `photo` must be upright. With `bake` the layers are computed once and kept, so a slider only runs the last step.
    /// That suits a screen-size preview. A full-size photo is better computed in tiles, once.
    init(photo: CIImage, map: BodyMap, context: CIContext, bake: Bool) {
        self.photo = photo
        self.map = map
        self.context = context
        var layers = Self.split(photo, map: map)
        if bake {
            func keep(_ image: CIImage) -> CIImage { Self.bake(image, extent: photo.extent, context: context) }
            layers.photo = keep(layers.photo); layers.mask = keep(layers.mask)
            layers.b1 = keep(layers.b1); layers.b2 = keep(layers.b2); layers.b3 = keep(layers.b3); layers.b4 = keep(layers.b4)
            layers.s1 = keep(layers.s1); layers.s2 = keep(layers.s2)
            layers.traits = keep(layers.traits)
        }
        self.layers = layers
    }

    func edited(_ settings: EditSettings) -> CIImage {
        guard settings != .original else { return photo }
        let s = settings
        let numbers = CIVector(x: s.definition, y: s.shadows, z: s.color, w: s.skin)
        return Kernels.compose.apply(extent: photo.extent, arguments: [
            layers.photo, layers.mask, layers.traits, layers.b1, layers.b2, layers.b3, layers.b4,
            layers.s1, layers.s2, numbers, CIVector(x: s.scene, y: s.warmth), skinShift,
            CIVector(x: map.skin.mean.x, y: map.skin.mean.y),
        ])!
    }

    /// For checking what the editor takes for body (red) and face (green).
    var maskImage: CIImage { layers.mask }

    /// Moves this person's skin part of the way to the color skin has in even daylight. Blue evening light drains it,
    /// a sunburn reddens it. That ratio of red to green to blue holds from light to dark skin, and brightness stays.
    private var skinShift: CIVector {
        let daylight = SIMD2(0.30, 0.20)  // log(red/green), log(green/blue)
        let part = 0.28
        let red = min(max((daylight.x - map.skin.mean.x) * part, -0.09), 0.09)
        let blue = -min(max((daylight.y - map.skin.mean.y) * part, -0.05), 0.13)
        let brightness = 0.23 * red + 0.08 * blue
        return CIVector(x: red - brightness, y: -brightness, z: blue - brightness)
    }

    static func split(_ photo: CIImage, map: BodyMap) -> Layers {
        let full = photo.extent
        let unit = map.shoulderWidth * full.width
        func blur(_ image: CIImage, _ share: Double, of unit: Double = unit) -> CIImage {
            image.clampedToExtent().applyingGaussianBlur(sigma: max(unit * share, 0.3)).cropped(to: full)
        }
        // Trees and rocks don't get smaller with the person in front of them.
        let sceneUnit = max(unit, min(full.width, full.height) * 0.12)
        let calm = blur(photo, 0.006)
        let skin = map.skin
        let mask = Kernels.skinMask.apply(extent: full, arguments: [
            calm, map.person, map.face, CIVector(x: skin.mean.x, y: skin.mean.y),
            CIVector(x: skin.inverse.x, y: skin.inverse.y, z: skin.inverse.z), 6.0,
        ])!
        let softMask = blur(mask, 0.006)
        // On the outline a pixel is half skin, half sky. Counting it as skin would draw a bright rim.
        let inner = mask.clampedToExtent()
            .applyingFilter("CIMorphologyMinimum", parameters: [kCIInputRadiusKey: max(unit * 0.012, 1)]).cropped(to: full)
        let weighed = Kernels.weigh.apply(extent: full, arguments: [photo, blur(inner, 0.004)])!
        let b1 = blur(weighed, 0.005)
        let rough = Kernels.texture.apply(extent: full, arguments: [blur(weighed, 0.0015), b1])!
        let step = max(unit * 0.012, 1)
        let line = Kernels.lines.apply(extent: full, roiCallback: { _, rect in rect.insetBy(dx: -step - 1, dy: -step - 1) },
                                       arguments: [blur(weighed, 0.009).clampedToExtent(), step])!
        let scene = Kernels.weighScene.apply(extent: full, arguments: [photo, softMask])!
        let traits = Kernels.pack.apply(extent: full, arguments: [blur(line, 0.006), blur(rough, 0.03), blur(inner, 0.012)])!
        return Layers(photo: photo, mask: softMask, traits: traits, b1: b1,
                      b2: blur(weighed, 0.018), b3: blur(weighed, 0.07), b4: blur(weighed, 0.2),
                      s1: blur(scene, 0.007, of: sceneUnit), s2: blur(scene, 0.05, of: sceneUnit))
    }

    private static func bake(_ image: CIImage, extent: CGRect, context: CIContext) -> CIImage {
        var buffer: CVPixelBuffer?
        let options = [kCVPixelBufferIOSurfacePropertiesKey: [:], kCVPixelBufferMetalCompatibilityKey: true] as CFDictionary
        CVPixelBufferCreate(nil, Int(extent.width), Int(extent.height), kCVPixelFormatType_64RGBAHalf, options, &buffer)
        guard let buffer else { return image }
        context.render(image, to: buffer, bounds: extent, colorSpace: space)
        return CIImage(cvPixelBuffer: buffer, options: [.colorSpace: space])
    }
}
