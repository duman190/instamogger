import CoreImage
import CoreVideo
import ImageIO
import Metal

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

    /// Hardware-subsampled decode directly at preview size, avoiding full 48 MP decompression.
    static func readPreview(_ data: Data, maxSide: Int = 2000) throws -> CGImage {
        if let source = CGImageSourceCreateWithData(data as CFData, nil) {
            let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
            let pw = (props?[kCGImagePropertyPixelWidth] as? Int) ?? 0
            let ph = (props?[kCGImagePropertyPixelHeight] as? Int) ?? 0
            let orientation = (props?[kCGImagePropertyOrientation] as? Int) ?? 1

            // Already upright and within target size: decode directly at exact fidelity.
            if pw > 0, ph > 0, max(pw, ph) <= maxSide, orientation == 1 {
                let options: [CFString: Any] = [kCGImageSourceShouldCacheImmediately: true]
                if let img = CGImageSourceCreateImageAtIndex(source, 0, options as CFDictionary) {
                    return img
                }
            }

            let target = pw > 0 && ph > 0 ? min(maxSide, max(pw, ph)) : maxSide
            if target > 0 {
                let options: [CFString: Any] = [
                    kCGImageSourceCreateThumbnailFromImageAlways: true,
                    kCGImageSourceShouldCacheImmediately: true,
                    kCGImageSourceCreateThumbnailWithTransform: true,
                    kCGImageSourceThumbnailMaxPixelSize: target,
                ]
                if let thumb = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) {
                    return thumb
                }
            }
        }
        // Fallback for unusual image formats where ImageIO thumbnailing isn't available.
        let image = shrink(try read(data), to: Double(maxSide))
        let ctx = makeContext()
        guard let cg = ctx.createCGImage(image, from: image.extent, format: .RGBA8, colorSpace: space)
        else { throw EditError.unreadable }
        return cg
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
    let bakedMaps: MetalBakedMaps?
    private let layers: Layers?

    /// The photo split by detail size.
    struct Layers {
        var photo, mask, traits, b1, b2, b3, b4, s1, s2: CIImage
    }

    /// `photo` must be upright. With `bake` the layers are computed once on the GPU and collapsed into 4 compact maps,
    /// so every slider move only runs a single fast pass. A full-size photo is computed in tiles, once.
    init(photo: CIImage, map: BodyMap, context: CIContext, bake: Bool,
         originalTexture: MTLTexture? = nil, previewTexture: MTLTexture? = nil) {
        self.photo = photo
        self.map = map
        self.context = context

        let shift = Self.skinShiftVector(for: map)
        if bake, let runtime = MetalRuntime.shared,
           let baked = runtime.bake(photo: photo, originalTexture: originalTexture, map: map,
                                    skinShift: SIMD3(Float(shift.x), Float(shift.y), Float(shift.z)),
                                    context: context) {
            self.bakedMaps = baked
            self.layers = nil
        } else {
            self.bakedMaps = nil
            let full = photo.extent
            // For large full-res exports (> 2048px), compute the low-frequency layers once on Metal at preview scale
            // (~25 ms), then keep fine detail (photo, b1, s1, compose) at full native resolution in tiles.
            if !bake, max(full.width, full.height) > 2048, let runtime = MetalRuntime.shared {
                let smallPhoto: CIImage
                let smallMap: BodyMap
                if let previewTexture {
                    let pSize = CGSize(width: previewTexture.width, height: previewTexture.height)
                    smallPhoto = CIImage(color: .black).cropped(to: CGRect(origin: .zero, size: pSize))
                    smallMap = map.resized(to: pSize)
                } else {
                    smallPhoto = Self.shrink(photo, to: 1600)
                    smallMap = map.resized(to: smallPhoto.extent.size)
                }
                if let coarse = runtime.bakeCoarseLayers(photo: smallPhoto, originalTexture: previewTexture,
                                                         map: smallMap, context: context) {
                    let scaled = coarse.scaled(to: full)
                    let unit = map.shoulderWidth * full.width
                    let sceneUnit = max(unit, min(full.width, full.height) * 0.12)
                    let weighed = Kernels.weigh.apply(extent: full, arguments: [photo, scaled.innerSoft])!
                    let b1 = Self.fastBlur(weighed, sigma: unit * 0.005, full: full)
                    let scene = Kernels.weighScene.apply(extent: full, arguments: [photo, scaled.softMask])!
                    let s1 = Self.fastBlur(scene, sigma: sceneUnit * 0.007, full: full)
                    self.layers = Layers(photo: photo, mask: scaled.softMask, traits: scaled.traits,
                                         b1: b1, b2: scaled.b2, b3: scaled.b3, b4: scaled.b4,
                                         s1: s1, s2: scaled.s2)
                    return
                }
            }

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
    }

    func edited(_ settings: EditSettings) -> CIImage {
        guard settings != .original else { return photo }
        let s = settings
        let numbers = CIVector(x: s.definition, y: s.shadows, z: s.color, w: s.skin)
        if let baked = bakedMaps {
            return Kernels.composeBaked.apply(extent: photo.extent, arguments: [
                baked.baseCI, baked.cleanLinCI, baked.defSceneCI, baked.extraCI,
                numbers, CIVector(x: s.scene, y: s.warmth), Double(baked.lilacTarget),
            ])!.cropped(to: photo.extent)
        }
        let layers = self.layers!
        return Kernels.compose.apply(extent: photo.extent, arguments: [
            layers.photo, layers.mask, layers.traits, layers.b1, layers.b2, layers.b3, layers.b4,
            layers.s1, layers.s2, numbers, CIVector(x: s.scene, y: s.warmth), skinShift,
            CIVector(x: map.skin.mean.x, y: map.skin.mean.y),
        ])!.cropped(to: photo.extent)
    }

    /// For checking what the editor takes for body (red) and face (green).
    var maskImage: CIImage {
        if let layers { return layers.mask }
        return Self.computeSoftMask(photo, map: map)
    }

    /// Moves this person's skin part of the way to the color skin has in even daylight. Blue evening light drains it,
    /// a sunburn reddens it. That ratio of red to green to blue holds from light to dark skin, and brightness stays.
    private var skinShift: CIVector { Self.skinShiftVector(for: map) }

    private static func skinShiftVector(for map: BodyMap) -> CIVector {
        let daylight = SIMD2(0.30, 0.20)  // log(red/green), log(green/blue)
        let part = 0.28
        let red = min(max((daylight.x - map.skin.mean.x) * part, -0.09), 0.09)
        let blue = -min(max((daylight.y - map.skin.mean.y) * part, -0.05), 0.13)
        let brightness = 0.23 * red + 0.08 * blue
        return CIVector(x: red - brightness, y: -brightness, z: blue - brightness)
    }

    private static func computeSoftMask(_ photo: CIImage, map: BodyMap) -> CIImage {
        let full = photo.extent
        let unit = map.shoulderWidth * full.width
        let calm = fastBlur(photo, sigma: unit * 0.006, full: full)
        let skin = map.skin
        let mask = Kernels.skinMask.apply(extent: full, arguments: [
            calm, map.person, map.face, CIVector(x: skin.mean.x, y: skin.mean.y),
            CIVector(x: skin.inverse.x, y: skin.inverse.y, z: skin.inverse.z), 6.0,
        ])!
        return fastBlur(mask, sigma: unit * 0.006, full: full)
    }

    /// Adaptive Gaussian blur: downsamples before blurring when sigma is large, keeping visual error negligible
    /// while avoiding massive full-resolution blur kernels.
    private static func fastBlur(_ image: CIImage, sigma rawSigma: Double, full: CGRect) -> CIImage {
        let sigma = max(rawSigma, 0.3)
        let minDim = min(full.width, full.height)
        var factor = 1.0
        while sigma / (factor * 2.0) >= 3.0, minDim / (factor * 2.0) >= 64.0 {
            factor *= 2.0
        }
        if factor == 1.0 {
            return image.clampedToExtent().applyingGaussianBlur(sigma: sigma).cropped(to: full)
        }
        let smallW = max(1, (full.width / factor).rounded())
        let smallH = max(1, (full.height / factor).rounded())
        let smallRect = CGRect(x: 0, y: 0, width: smallW, height: smallH)
        let down = image.clampedToExtent()
            .transformed(by: CGAffineTransform(scaleX: smallW / full.width, y: smallH / full.height), highQualityDownsample: true)
            .cropped(to: smallRect)
        let blurred = down.clampedToExtent()
            .applyingGaussianBlur(sigma: sigma / factor)
            .cropped(to: smallRect)
        return blurred.clampedToExtent()
            .transformed(by: CGAffineTransform(scaleX: full.width / smallW, y: full.height / smallH))
            .cropped(to: full)
    }

    private static func fastMorphMin(_ image: CIImage, radius rawRadius: Double, full: CGRect) -> CIImage {
        let radius = max(rawRadius, 1.0)
        let minDim = min(full.width, full.height)
        var factor = 1.0
        while radius / (factor * 2.0) >= 3.0, minDim / (factor * 2.0) >= 64.0 {
            factor *= 2.0
        }
        if factor == 1.0 {
            return image.clampedToExtent()
                .applyingFilter("CIMorphologyMinimum", parameters: [kCIInputRadiusKey: radius])
                .cropped(to: full)
        }
        let smallW = max(1, (full.width / factor).rounded())
        let smallH = max(1, (full.height / factor).rounded())
        let smallRect = CGRect(x: 0, y: 0, width: smallW, height: smallH)
        let down = image.clampedToExtent()
            .transformed(by: CGAffineTransform(scaleX: smallW / full.width, y: smallH / full.height), highQualityDownsample: true)
            .cropped(to: smallRect)
        let eroded = down.clampedToExtent()
            .applyingFilter("CIMorphologyMinimum", parameters: [kCIInputRadiusKey: radius / factor])
            .cropped(to: smallRect)
        return eroded.clampedToExtent()
            .transformed(by: CGAffineTransform(scaleX: full.width / smallW, y: full.height / smallH))
            .cropped(to: full)
    }

    static func split(_ photo: CIImage, map: BodyMap) -> Layers {
        let full = photo.extent
        let unit = map.shoulderWidth * full.width
        func blur(_ image: CIImage, _ share: Double, of unit: Double = unit) -> CIImage {
            fastBlur(image, sigma: unit * share, full: full)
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
        let inner = fastMorphMin(mask, radius: max(unit * 0.012, 1), full: full)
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
