import CoreGraphics
import CoreImage
import CoreVideo
import Foundation
import Metal
import simd

/// Immutable GPU-resident maps baked once per photo so slider updates only run a 4-texture shader.
final class MetalBakedMaps: @unchecked Sendable {
    let runtime: MetalRuntime
    let size: CGSize
    let original: MTLTexture
    let base: MTLTexture
    let cleanLin: MTLTexture
    let defScene: MTLTexture
    let extra: MTLTexture
    let lilacTarget: Float

    // Compact (~220px) copies of the 4 baked maps for instant Look thumbnail generation.
    let thumbSize: CGSize
    let thumbBase: MTLTexture
    let thumbCleanLin: MTLTexture
    let thumbDefScene: MTLTexture
    let thumbExtra: MTLTexture

    // Cached Core Image wrappers (bottom-left CI orientation) for tests and CLI export.
    lazy var baseCI: CIImage = MetalRuntime.wrapCI(base)
    lazy var cleanLinCI: CIImage = MetalRuntime.wrapCI(cleanLin)
    lazy var defSceneCI: CIImage = MetalRuntime.wrapCI(defScene)
    lazy var extraCI: CIImage = MetalRuntime.wrapCI(extra)

    init(runtime: MetalRuntime, size: CGSize, original: MTLTexture,
         base: MTLTexture, cleanLin: MTLTexture, defScene: MTLTexture, extra: MTLTexture,
         lilacTarget: Float,
         thumbSize: CGSize, thumbBase: MTLTexture, thumbCleanLin: MTLTexture,
         thumbDefScene: MTLTexture, thumbExtra: MTLTexture) {
        self.runtime = runtime
        self.size = size
        self.original = original
        self.base = base
        self.cleanLin = cleanLin
        self.defScene = defScene
        self.extra = extra
        self.lilacTarget = lilacTarget
        self.thumbSize = thumbSize
        self.thumbBase = thumbBase
        self.thumbCleanLin = thumbCleanLin
        self.thumbDefScene = thumbDefScene
        self.thumbExtra = thumbExtra
    }

    /// Renders all Look thumbnails in a single GPU command buffer from the compact 220px baked maps.
    func renderThumbnails(_ looks: [Look]) -> [String: CGImage] {
        runtime.renderThumbnails(self, looks: looks)
    }
}

/// Low-frequency layers precomputed once at preview resolution for fast full-size 12-48 MP export.
struct CoarseExportLayers {
    let softMask: CIImage
    let innerSoft: CIImage
    let traits: CIImage
    let b2: CIImage
    let b3: CIImage
    let b4: CIImage
    let s2: CIImage

    func scaled(to full: CGRect) -> CoarseExportLayers {
        func fit(_ img: CIImage) -> CIImage {
            let sx = full.width / img.extent.width, sy = full.height / img.extent.height
            return img.clampedToExtent().transformed(by: CGAffineTransform(scaleX: sx, y: sy)).cropped(to: full)
        }
        return CoarseExportLayers(
            softMask: fit(softMask), innerSoft: fit(innerSoft), traits: fit(traits),
            b2: fit(b2), b3: fit(b3), b4: fit(b4), s2: fit(s2)
        )
    }
}

/// GPU display payload handed directly to `ZoomView` for zero-readback 120fps rendering.
final class LivePreview: @unchecked Sendable {
    let runtime: MetalRuntime
    let size: CGSize
    let original: MTLTexture
    let baked: MetalBakedMaps?

    init(runtime: MetalRuntime, size: CGSize, original: MTLTexture, baked: MetalBakedMaps? = nil) {
        self.runtime = runtime
        self.size = size
        self.original = original
        self.baked = baked
    }
}

/// Reusable scratch textures within a single GPU command buffer to minimize allocations and peak VRAM.
private final class ScratchTexturePool {
    private struct Key: Hashable {
        let width: Int
        let height: Int
        let format: UInt
    }

    private let device: MTLDevice
    private var free: [Key: [MTLTexture]] = [:]

    init(device: MTLDevice) { self.device = device }

    func acquire(width: Int, height: Int, format: MTLPixelFormat) -> MTLTexture? {
        let w = max(1, width), h = max(1, height)
        let key = Key(width: w, height: h, format: format.rawValue)
        if var list = free[key], let tex = list.popLast() {
            free[key] = list
            return tex
        }
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
        desc.usage = [.shaderRead, .shaderWrite]
        desc.storageMode = .private
        return device.makeTexture(descriptor: desc)
    }

    func release(_ texture: MTLTexture) {
        let key = Key(width: texture.width, height: texture.height, format: texture.pixelFormat.rawValue)
        free[key, default: []].append(texture)
    }
}

/// Shared Metal device, command queue, and pre-compiled compute + render pipelines.
final class MetalRuntime: @unchecked Sendable {
    static let shared: MetalRuntime? = MetalRuntime()

    let device: MTLDevice
    let queue: MTLCommandQueue

    private let skinMaskPipe: MTLComputePipelineState
    private let skinMaskOvalsPipe: MTLComputePipelineState
    private let morphMinDiskPipe: MTLComputePipelineState
    private let weighBothPipe: MTLComputePipelineState
    private let textureDetailPipe: MTLComputePipelineState
    private let linesDetailPipe: MTLComputePipelineState
    private let packTraitsPipe: MTLComputePipelineState
    private let downsample2xPipe: MTLComputePipelineState
    private let downsampleAnyPipe: MTLComputePipelineState
    private let blurPipe: MTLComputePipelineState
    private let bakeMapsPipe: MTLComputePipelineState
    private let composeThumbPipe: MTLComputePipelineState

    let composeRenderPipe: MTLRenderPipelineState
    let originalRenderPipe: MTLRenderPipelineState

    static func warmUp() {
        _ = shared
    }

    static func wrapCI(_ texture: MTLTexture, colorSpace: CGColorSpace? = nil) -> CIImage {
        let cs: Any = colorSpace ?? NSNull()
        return CIImage(mtlTexture: texture, options: [.colorSpace: cs])!.oriented(.downMirrored)
    }

    private init?() {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let library = try? device.makeLibrary(source: Self.shaderSource, options: nil)
        else { return nil }

        func compute(_ name: String) -> MTLComputePipelineState? {
            guard let fn = library.makeFunction(name: name) else { return nil }
            return try? device.makeComputePipelineState(function: fn)
        }

        guard let skinMaskPipe = compute("skinMaskKernel"),
              let skinMaskOvalsPipe = compute("skinMaskOvalsKernel"),
              let morphMinDiskPipe = compute("morphMinDiskKernel"),
              let weighBothPipe = compute("weighBothKernel"),
              let textureDetailPipe = compute("textureDetailKernel"),
              let linesDetailPipe = compute("linesDetailKernel"),
              let packTraitsPipe = compute("packTraitsKernel"),
              let downsample2xPipe = compute("downsample2xKernel"),
              let downsampleAnyPipe = compute("downsampleAnyKernel"),
              let blurPipe = compute("separableBlurKernel"),
              let bakeMapsPipe = compute("bakeComposeMapsKernel"),
              let composeThumbPipe = compute("composeThumbKernel"),
              let vertFn = library.makeFunction(name: "fullscreenVertex"),
              let composeFragFn = library.makeFunction(name: "composeFragment"),
              let origFragFn = library.makeFunction(name: "originalFragment")
        else { return nil }

        let composeDesc = MTLRenderPipelineDescriptor()
        composeDesc.vertexFunction = vertFn
        composeDesc.fragmentFunction = composeFragFn
        composeDesc.colorAttachments[0].pixelFormat = .bgra8Unorm

        let origDesc = MTLRenderPipelineDescriptor()
        origDesc.vertexFunction = vertFn
        origDesc.fragmentFunction = origFragFn
        origDesc.colorAttachments[0].pixelFormat = .bgra8Unorm

        guard let composeRenderPipe = try? device.makeRenderPipelineState(descriptor: composeDesc),
              let originalRenderPipe = try? device.makeRenderPipelineState(descriptor: origDesc)
        else { return nil }

        self.device = device
        self.queue = queue
        self.skinMaskPipe = skinMaskPipe
        self.skinMaskOvalsPipe = skinMaskOvalsPipe
        self.morphMinDiskPipe = morphMinDiskPipe
        self.weighBothPipe = weighBothPipe
        self.textureDetailPipe = textureDetailPipe
        self.linesDetailPipe = linesDetailPipe
        self.packTraitsPipe = packTraitsPipe
        self.downsample2xPipe = downsample2xPipe
        self.downsampleAnyPipe = downsampleAnyPipe
        self.blurPipe = blurPipe
        self.bakeMapsPipe = bakeMapsPipe
        self.composeThumbPipe = composeThumbPipe
        self.composeRenderPipe = composeRenderPipe
        self.originalRenderPipe = originalRenderPipe
    }

    // MARK: - Texture helpers

    private func makeTexture(width: Int, height: Int, format: MTLPixelFormat,
                             usage: MTLTextureUsage = [.shaderRead, .shaderWrite],
                             shared: Bool = false) -> MTLTexture? {
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: max(1, width), height: max(1, height), mipmapped: false)
        desc.usage = usage
        desc.storageMode = shared ? .shared : .private
        return device.makeTexture(descriptor: desc)
    }

    /// Uploads a CGImage into a Display P3 8-bit Metal texture (top-left pixel order),
    /// using zero-redraw direct upload + hardware swizzle whenever already Display P3 8-bit.
    func uploadCGImage(_ cgImage: CGImage) -> MTLTexture? {
        let w = cgImage.width, h = cgImage.height
        guard w > 0, h > 0 else { return nil }

        // Fast direct upload path for Display P3 32bpp 8bpc images (standard iPhone HEIC/JPEG decode).
        if cgImage.bitsPerComponent == 8,
           cgImage.bitsPerPixel == 32,
           cgImage.colorSpace?.name == CGColorSpace.displayP3,
           let provider = cgImage.dataProvider,
           let cfData = provider.data,
           let ptr = CFDataGetBytePtr(cfData),
           CFDataGetLength(cfData) >= cgImage.bytesPerRow * h {
            let order = cgImage.byteOrderInfo
            let alpha = cgImage.alphaInfo
            let isLittle = (order == .order32Little)
            let isBig = (order == .order32Big || order == .orderDefault)

            if isBig && (alpha == .noneSkipLast || alpha == .premultipliedLast || alpha == .last) {
                if let tex = makeTexture(width: w, height: h, format: .rgba8Unorm, usage: [.shaderRead], shared: true) {
                    tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: ptr, bytesPerRow: cgImage.bytesPerRow)
                    return tex
                }
            } else if isLittle && (alpha == .noneSkipFirst || alpha == .premultipliedFirst || alpha == .first) {
                // Memory layout: [B, G, R, A/X] -> native .bgra8Unorm!
                if let tex = makeTexture(width: w, height: h, format: .bgra8Unorm, usage: [.shaderRead], shared: true) {
                    tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: ptr, bytesPerRow: cgImage.bytesPerRow)
                    return tex
                }
            } else if isBig && (alpha == .noneSkipFirst || alpha == .premultipliedFirst || alpha == .first) {
                // Memory layout: [X/A, R, G, B] -> upload as .rgba8Unorm and hardware-swizzle (G, B, A, 1)!
                if let raw = makeTexture(width: w, height: h, format: .rgba8Unorm, usage: [.shaderRead, .pixelFormatView], shared: true) {
                    raw.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: ptr, bytesPerRow: cgImage.bytesPerRow)
                    let swizzle = MTLTextureSwizzleChannels(red: .green, green: .blue, blue: .alpha, alpha: .one)
                    if let view = raw.makeTextureView(pixelFormat: .rgba8Unorm, textureType: .type2D,
                                                      levels: 0..<1, slices: 0..<1, swizzle: swizzle) {
                        return view
                    }
                }
            }
        }

        // General color-managed fallback for sRGB, AdobeRGB, Grayscale, 16-bit PNGs, etc.
        guard let tex = makeTexture(width: w, height: h, format: .rgba8Unorm, usage: [.shaderRead], shared: true) else { return nil }
        let bytesPerRow = w * 4
        var buffer = [UInt8](repeating: 0, count: bytesPerRow * h)
        let ok = buffer.withUnsafeMutableBytes { ptr -> Bool in
            guard let ctx = CGContext(
                data: ptr.baseAddress, width: w, height: h,
                bitsPerComponent: 8, bytesPerRow: bytesPerRow,
                space: PhotoEditor.space,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
            ) else { return false }
            ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard ok else { return nil }
        buffer.withUnsafeBytes { ptr in
            tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: ptr.baseAddress!, bytesPerRow: bytesPerRow)
        }
        return tex
    }

    private func uploadMaskBuffer(_ pb: CVPixelBuffer) -> MTLTexture? {
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
        guard w > 0, h > 0, let tex = makeTexture(width: w, height: h, format: .r8Unorm, usage: [.shaderRead], shared: true) else { return nil }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
        tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: base, bytesPerRow: CVPixelBufferGetBytesPerRow(pb))
        return tex
    }

    private func renderCI(_ image: CIImage, extent: CGRect, format: MTLPixelFormat,
                          colorSpace: CGColorSpace?, context: CIContext, commandBuffer: MTLCommandBuffer) -> MTLTexture? {
        let w = Int(extent.width), h = Int(extent.height)
        guard let tex = makeTexture(width: w, height: h, format: format, usage: [.shaderRead, .shaderWrite]) else { return nil }
        let flipped = image.transformed(by: CGAffineTransform(scaleX: 1, y: -1).translatedBy(x: 0, y: -extent.height))
        let dest = CIRenderDestination(mtlTexture: tex, commandBuffer: commandBuffer)
        dest.colorSpace = colorSpace
        dest.isFlipped = false
        _ = try? context.startTask(toRender: flipped, from: extent, to: dest, at: .zero)
        return tex
    }

    // MARK: - Dispatch helpers

    private func dispatch(_ encoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, width: Int, height: Int) {
        encoder.setComputePipelineState(pipeline)
        let tw = min(16, pipeline.threadExecutionWidth)
        let th = min(16, max(1, pipeline.maxTotalThreadsPerThreadgroup / tw))
        encoder.dispatchThreads(MTLSize(width: width, height: height, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
    }

    private struct BlurHeader {
        var axis: SIMD2<Float>
        var count: Int32
        var centerWeight: Float
    }

    private static func gaussianLinearTaps(sigma: Float) -> (center: Float, taps: [SIMD2<Float>]) {
        let s = max(sigma, 0.3)
        let radius = min(max(Int(ceil(3.0 * s)), 1), 62)
        var raw = [Float](repeating: 0, count: radius + 1)
        let inv2s2 = 1.0 / (2.0 * s * s)
        var sum: Float = 1.0
        raw[0] = 1.0
        for i in 1...radius {
            let w = exp(-Float(i * i) * inv2s2)
            raw[i] = w
            sum += 2.0 * w
        }
        let invSum = 1.0 / sum
        for i in 0...radius { raw[i] *= invSum }

        var taps: [SIMD2<Float>] = []
        taps.reserveCapacity((radius + 1) / 2)
        var i = 1
        while i <= radius {
            if i + 1 <= radius {
                let w1 = raw[i], w2 = raw[i + 1]
                let w = w1 + w2
                let offset = (Float(i) * w1 + Float(i + 1) * w2) / max(w, 1e-12)
                taps.append(SIMD2(offset, w))
                i += 2
            } else {
                taps.append(SIMD2(Float(i), raw[i]))
                i += 1
            }
        }
        return (raw[0], taps)
    }

    private func encodeDownsample2x(_ src: MTLTexture, commandBuffer: MTLCommandBuffer,
                                    pool: ScratchTexturePool, format: MTLPixelFormat? = nil) -> MTLTexture? {
        let w = max(1, src.width / 2), h = max(1, src.height / 2)
        guard let dst = pool.acquire(width: w, height: h, format: format ?? src.pixelFormat),
              let enc = commandBuffer.makeComputeCommandEncoder() else { return nil }
        enc.setTexture(src, index: 0)
        enc.setTexture(dst, index: 1)
        dispatch(enc, pipeline: downsample2xPipe, width: w, height: h)
        enc.endEncoding()
        return dst
    }

    private func encodeDownsample(_ src: MTLTexture, toWidth w: Int, height h: Int,
                                  commandBuffer: MTLCommandBuffer) -> MTLTexture? {
        guard let dst = makeTexture(width: w, height: h, format: src.pixelFormat),
              let enc = commandBuffer.makeComputeCommandEncoder() else { return nil }
        enc.setTexture(src, index: 0)
        enc.setTexture(dst, index: 1)
        dispatch(enc, pipeline: downsampleAnyPipe, width: w, height: h)
        enc.endEncoding()
        return dst
    }

    private func encodeSeparableBlur(_ src: MTLTexture, sigma: Float, commandBuffer: MTLCommandBuffer,
                                     pool: ScratchTexturePool, format: MTLPixelFormat? = nil) -> MTLTexture? {
        let w = src.width, h = src.height
        let fmt = format ?? src.pixelFormat
        guard let tmp = pool.acquire(width: w, height: h, format: fmt),
              let dst = pool.acquire(width: w, height: h, format: fmt) else { return nil }
        let (center, taps) = Self.gaussianLinearTaps(sigma: sigma)

        guard let enc = commandBuffer.makeComputeCommandEncoder() else { return nil }
        var hHeader = BlurHeader(axis: SIMD2(1.0 / Float(w), 0), count: Int32(taps.count), centerWeight: center)
        enc.setTexture(src, index: 0)
        enc.setTexture(tmp, index: 1)
        enc.setBytes(&hHeader, length: MemoryLayout<BlurHeader>.stride, index: 0)
        taps.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 1) }
        dispatch(enc, pipeline: blurPipe, width: w, height: h)

        var vHeader = BlurHeader(axis: SIMD2(0, 1.0 / Float(h)), count: Int32(taps.count), centerWeight: center)
        enc.setTexture(tmp, index: 0)
        enc.setTexture(dst, index: 1)
        enc.setBytes(&vHeader, length: MemoryLayout<BlurHeader>.stride, index: 0)
        taps.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 1) }
        dispatch(enc, pipeline: blurPipe, width: w, height: h)
        enc.endEncoding()
        pool.release(tmp)
        return dst
    }

    private func blurAdaptive(_ src: MTLTexture, fullWidth: Int, targetSigma: Float,
                              commandBuffer: MTLCommandBuffer, pool: ScratchTexturePool,
                              format: MTLPixelFormat? = nil) -> MTLTexture? {
        var cur = src
        var ownedCur = false
        var scale = Float(fullWidth) / Float(src.width)
        let target = max(targetSigma, 0.3)
        var accVar: Float = 0

        while target / (scale * 2.0) >= 2.2, min(cur.width, cur.height) >= 64 {
            guard let next = encodeDownsample2x(cur, commandBuffer: commandBuffer, pool: pool, format: format) else { return nil }
            if ownedCur { pool.release(cur) }
            accVar += 0.25 * scale * scale
            cur = next
            ownedCur = true
            scale = Float(fullWidth) / Float(cur.width)
        }
        let remFull = sqrt(max(0.09, target * target - accVar))
        let out = encodeSeparableBlur(cur, sigma: remFull / scale, commandBuffer: commandBuffer, pool: pool, format: format)
        if ownedCur { pool.release(cur) }
        return out
    }

    private func blurCascade(from src: MTLTexture, fullWidth: Int, currentSigma: Float, targetSigma: Float,
                             commandBuffer: MTLCommandBuffer, pool: ScratchTexturePool) -> MTLTexture? {
        var cur = src
        var ownedCur = false
        var scale = Float(fullWidth) / Float(src.width)
        var accVar = currentSigma * currentSigma
        let target = max(targetSigma, 0.3)

        while true {
            let remVar = target * target - accVar
            guard remVar > 0 else { return cur }
            let remFull = sqrt(remVar)
            let preSigma = sqrt(accVar) / scale
            if preSigma >= 1.0, remFull / (scale * 2.0) >= 1.8, min(cur.width, cur.height) >= 64 {
                guard let next = encodeDownsample2x(cur, commandBuffer: commandBuffer, pool: pool) else { return nil }
                if ownedCur { pool.release(cur) }
                accVar += 0.25 * scale * scale
                cur = next
                ownedCur = true
                scale = Float(fullWidth) / Float(cur.width)
            } else {
                break
            }
        }
        let remFull = sqrt(max(0.09, target * target - accVar))
        let out = encodeSeparableBlur(cur, sigma: remFull / scale, commandBuffer: commandBuffer, pool: pool)
        if ownedCur { pool.release(cur) }
        return out
    }

    private func encodeMorphMin(_ src: MTLTexture, fullWidth: Int, radius: Float,
                                commandBuffer: MTLCommandBuffer, pool: ScratchTexturePool) -> MTLTexture? {
        var cur = src
        var ownedCur = false
        var scale = Float(fullWidth) / Float(src.width)
        while radius / (scale * 2.0) >= 2.5, min(cur.width, cur.height) >= 64 {
            guard let next = encodeDownsample2x(cur, commandBuffer: commandBuffer, pool: pool) else { return nil }
            if ownedCur { pool.release(cur) }
            cur = next
            ownedCur = true
            scale = Float(fullWidth) / Float(cur.width)
        }
        var r = Int32(max(1, floor(radius / scale)))
        let w = cur.width, h = cur.height
        guard let dst = pool.acquire(width: w, height: h, format: cur.pixelFormat),
              let enc = commandBuffer.makeComputeCommandEncoder() else { return nil }

        enc.setTexture(cur, index: 0)
        enc.setTexture(dst, index: 1)
        enc.setBytes(&r, length: MemoryLayout<Int32>.stride, index: 0)
        dispatch(enc, pipeline: morphMinDiskPipe, width: w, height: h)
        enc.endEncoding()
        if ownedCur { pool.release(cur) }
        return dst
    }

    // MARK: - Single-Command-Buffer Baker

    private struct SkinMaskParams {
        var mean: SIMD2<Float>
        var reach: Float
        var pad: Float = 0
        var inverse: SIMD4<Float>
    }

    private struct FaceOvalGPU {
        var center: SIMD2<Float>
        var invHalfSize: SIMD2<Float>
        var cosSin: SIMD2<Float>
        var pad: SIMD2<Float> = .zero
    }

    private struct BakeParams {
        var skinShift: SIMD4<Float>
        var skinMean: SIMD2<Float>
        var pad: SIMD2<Float> = .zero
    }

    struct ComposeParams {
        var settings: SIMD4<Float>
        var sceneSettings: SIMD2<Float>
        var lilacTarget: Float
        var showOriginal: Int32
    }

    private struct SplitTextures {
        let photoTex: MTLTexture
        let softMask: MTLTexture
        let innerSoft: MTLTexture
        let lineBlur: MTLTexture
        let roughBlur: MTLTexture
        let coreBlur: MTLTexture
        let b1: MTLTexture
        let b2: MTLTexture
        let b3: MTLTexture
        let b4: MTLTexture
        let sc1: MTLTexture
        let sc2: MTLTexture
    }

    private func encodeSplit(photo: CIImage, originalTexture: MTLTexture?, map: BodyMap,
                             context: CIContext, commandBuffer cb: MTLCommandBuffer,
                             pool: ScratchTexturePool) -> SplitTextures? {
        let full = photo.extent
        let w = Int(full.width), h = Int(full.height)
        guard w > 0, h > 0 else { return nil }

        // 1. Source textures (photo, person, face)
        guard let photoTex = originalTexture ?? renderCI(photo, extent: full, format: .rgba16Float,
                                                         colorSpace: PhotoEditor.space, context: context, commandBuffer: cb)
        else { return nil }

        let personTex: MTLTexture
        if let pb = map.personBuffer, let uploaded = uploadMaskBuffer(pb) {
            personTex = uploaded
        } else if let rendered = renderCI(map.person, extent: full, format: .r8Unorm, colorSpace: nil, context: context, commandBuffer: cb) {
            personTex = rendered
        } else {
            return nil
        }

        let unit = Float(map.shoulderWidth * full.width)
        let sceneUnit = max(unit, Float(min(full.width, full.height)) * 0.12)

        // Smooth mask chain (calm -> skinMask -> softMask / morphMin -> innerSoft -> coreBlur):
        // When the mask blur sigma >= 1.2px on a large image, running the mask chain at half-res cuts
        // 11 passes by 4x with < 0.001 RMS difference (all fine detail stays at 100% full resolution).
        let halfMask = max(w, h) >= 1200 && (unit * 0.006) >= 1.2
        let maskSource: MTLTexture
        let maskW: Int, maskH: Int
        if halfMask, let down = encodeDownsample2x(photoTex, commandBuffer: cb, pool: pool, format: .rgba8Unorm) {
            maskSource = down; maskW = down.width; maskH = down.height
        } else {
            maskSource = photoTex; maskW = w; maskH = h
        }

        // 2. Calm blur + fused skinMask (fp16 to match Core Image RGBAh precision, half-res on large photos)
        guard let calm = blurAdaptive(maskSource, fullWidth: w, targetSigma: unit * 0.006, commandBuffer: cb, pool: pool, format: .rgba16Float),
              let maskTex = pool.acquire(width: maskW, height: maskH, format: .rgba16Float) else { return nil }
        if halfMask { pool.release(maskSource) }

        var skinParams = SkinMaskParams(
            mean: SIMD2(Float(map.skin.mean.x), Float(map.skin.mean.y)),
            reach: 6.0,
            inverse: SIMD4(Float(map.skin.inverse.x), Float(map.skin.inverse.y), Float(map.skin.inverse.z), 0)
        )
        if !map.ovals.isEmpty {
            let sx = Float(maskW) / Float(w), sy = Float(maskH) / Float(h)
            var gpuOvals = map.ovals.map { oval -> FaceOvalGPU in
                let metalY = (Float(h) - Float(oval.center.y)) * sy
                let t = Float(-oval.tilt)
                return FaceOvalGPU(
                    center: SIMD2(Float(oval.center.x) * sx, metalY),
                    invHalfSize: SIMD2(200.0 / Float(max(oval.width * Double(sx), 1e-4)),
                                       200.0 / Float(max(oval.height * Double(sy), 1e-4))),
                    cosSin: SIMD2(cos(t), sin(t))
                )
            }
            var count = Int32(gpuOvals.count)
            guard let enc = cb.makeComputeCommandEncoder() else { return nil }
            enc.setTexture(calm, index: 0)
            enc.setTexture(personTex, index: 1)
            enc.setTexture(maskTex, index: 2)
            enc.setBytes(&skinParams, length: MemoryLayout<SkinMaskParams>.stride, index: 0)
            enc.setBytes(&gpuOvals, length: MemoryLayout<FaceOvalGPU>.stride * gpuOvals.count, index: 1)
            enc.setBytes(&count, length: MemoryLayout<Int32>.stride, index: 2)
            dispatch(enc, pipeline: skinMaskOvalsPipe, width: maskW, height: maskH)
            enc.endEncoding()
        } else {
            let faceTex: MTLTexture
            if map.faceCount == 0 {
                guard let ft = makeTexture(width: 1, height: 1, format: .r8Unorm, usage: [.shaderRead], shared: true) else { return nil }
                var zero: UInt8 = 0
                ft.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &zero, bytesPerRow: 1)
                faceTex = ft
            } else if let rendered = renderCI(map.face, extent: full, format: .r8Unorm, colorSpace: nil, context: context, commandBuffer: cb) {
                faceTex = rendered
            } else {
                return nil
            }
            guard let enc = cb.makeComputeCommandEncoder() else { return nil }
            enc.setTexture(calm, index: 0)
            enc.setTexture(personTex, index: 1)
            enc.setTexture(faceTex, index: 2)
            enc.setTexture(maskTex, index: 3)
            enc.setBytes(&skinParams, length: MemoryLayout<SkinMaskParams>.stride, index: 0)
            dispatch(enc, pipeline: skinMaskPipe, width: maskW, height: maskH)
            enc.endEncoding()
        }
        pool.release(calm)

        // 3. Soft mask, eroded inner mask, innerSoft, core
        guard let softMask = blurAdaptive(maskTex, fullWidth: w, targetSigma: unit * 0.006, commandBuffer: cb, pool: pool),
              let inner = encodeMorphMin(maskTex, fullWidth: w, radius: max(unit * 0.012, 1.0), commandBuffer: cb, pool: pool)
        else { return nil }
        pool.release(maskTex)

        guard let innerSoft = blurAdaptive(inner, fullWidth: w, targetSigma: unit * 0.004, commandBuffer: cb, pool: pool) else { return nil }
        pool.release(inner)
        guard let coreBlur = blurCascade(from: innerSoft, fullWidth: w, currentSigma: max(unit * 0.004, 0.3),
                                         targetSigma: unit * 0.012, commandBuffer: cb, pool: pool)
        else { return nil }

        // 4. Fused weigh + weighScene (reads full-res photoTex ONCE!)
        guard let weighed = pool.acquire(width: w, height: h, format: .rgba16Float),
              let scene = pool.acquire(width: w, height: h, format: .rgba16Float) else { return nil }
        do {
            guard let enc = cb.makeComputeCommandEncoder() else { return nil }
            enc.setTexture(photoTex, index: 0)
            enc.setTexture(innerSoft, index: 1)
            enc.setTexture(softMask, index: 2)
            enc.setTexture(weighed, index: 3)
            enc.setTexture(scene, index: 4)
            dispatch(enc, pipeline: weighBothPipe, width: w, height: h)
            enc.endEncoding()
        }

        // 5. Cascaded skin pyramid: b0 -> b1 -> bLine -> b2 -> b3 -> b4
        let s0 = max(unit * 0.0015, 0.3)
        let s1Sigma = max(unit * 0.005, 0.3)
        let sLine = max(unit * 0.009, 0.3)
        let s2Sigma = max(unit * 0.018, 0.3)
        let s3Sigma = max(unit * 0.07, 0.3)
        let s4Sigma = max(unit * 0.20, 0.3)

        guard let b0 = encodeSeparableBlur(weighed, sigma: s0, commandBuffer: cb, pool: pool) else { return nil }

        let b1: MTLTexture
        let b1IsDistinct: Bool
        if s1Sigma <= s0 + 0.01 {
            b1 = b0; b1IsDistinct = false
        } else if s0 < 1.0 {
            // For tiny discrete s0 (< 1 px), blur directly from weighed to match continuous Gaussian variance exactly.
            guard let t = encodeSeparableBlur(weighed, sigma: s1Sigma, commandBuffer: cb, pool: pool) else { return nil }
            b1 = t; b1IsDistinct = true
        } else {
            guard let t = blurCascade(from: b0, fullWidth: w, currentSigma: s0, targetSigma: s1Sigma, commandBuffer: cb, pool: pool) else { return nil }
            b1 = t; b1IsDistinct = true
        }
        pool.release(weighed)

        // Texture (hair) uses b0 and b1; immediately release b0 afterwards!
        guard let rough = pool.acquire(width: b1.width, height: b1.height, format: .r16Float) else { return nil }
        do {
            guard let enc = cb.makeComputeCommandEncoder() else { return nil }
            enc.setTexture(b0, index: 0)
            enc.setTexture(b1, index: 1)
            enc.setTexture(rough, index: 2)
            dispatch(enc, pipeline: textureDetailPipe, width: rough.width, height: rough.height)
            enc.endEncoding()
        }
        if b1IsDistinct { pool.release(b0) }

        guard let roughBlur = blurAdaptive(rough, fullWidth: w, targetSigma: unit * 0.03, commandBuffer: cb, pool: pool) else { return nil }
        pool.release(rough)

        let bLine: MTLTexture
        let bLineIsDistinct: Bool
        if sLine <= s1Sigma + 0.01 {
            bLine = b1; bLineIsDistinct = false
        } else {
            guard let t = blurCascade(from: b1, fullWidth: w, currentSigma: s1Sigma, targetSigma: sLine, commandBuffer: cb, pool: pool) else { return nil }
            bLine = t; bLineIsDistinct = true
        }

        let step = max(unit * 0.012, 1.0)
        guard let line = pool.acquire(width: bLine.width, height: bLine.height, format: .r16Float) else { return nil }
        do {
            guard let enc = cb.makeComputeCommandEncoder() else { return nil }
            var uvStep = SIMD2<Float>(step / Float(w), step / Float(h))
            enc.setTexture(bLine, index: 0)
            enc.setTexture(line, index: 1)
            enc.setBytes(&uvStep, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
            dispatch(enc, pipeline: linesDetailPipe, width: line.width, height: line.height)
            enc.endEncoding()
        }
        guard let lineBlur = blurAdaptive(line, fullWidth: w, targetSigma: unit * 0.006, commandBuffer: cb, pool: pool) else { return nil }
        pool.release(line)

        guard let b2 = blurCascade(from: bLine, fullWidth: w, currentSigma: sLine, targetSigma: s2Sigma, commandBuffer: cb, pool: pool) else { return nil }
        if bLineIsDistinct { pool.release(bLine) }
        guard let b3 = blurCascade(from: b2, fullWidth: w, currentSigma: s2Sigma, targetSigma: s3Sigma, commandBuffer: cb, pool: pool),
              let b4 = blurCascade(from: b3, fullWidth: w, currentSigma: s3Sigma, targetSigma: s4Sigma, commandBuffer: cb, pool: pool)
        else { return nil }

        // 6. Scene pyramid: s1 -> s2
        let sc1Sigma = max(sceneUnit * 0.007, 0.3)
        let sc2Sigma = max(sceneUnit * 0.05, 0.3)
        guard let sc1 = blurAdaptive(scene, fullWidth: w, targetSigma: sc1Sigma, commandBuffer: cb, pool: pool) else { return nil }
        pool.release(scene)
        guard let sc2 = blurCascade(from: sc1, fullWidth: w, currentSigma: sc1Sigma, targetSigma: sc2Sigma, commandBuffer: cb, pool: pool)
        else { return nil }

        return SplitTextures(photoTex: photoTex, softMask: softMask, innerSoft: innerSoft,
                             lineBlur: lineBlur, roughBlur: roughBlur, coreBlur: coreBlur,
                             b1: b1, b2: b2, b3: b3, b4: b4, sc1: sc1, sc2: sc2)
    }

    /// Runs the entire multi-scale split and bakes the 4 compact compose maps in ONE GPU command buffer.
    func bake(photo: CIImage, originalTexture: MTLTexture?, map: BodyMap, skinShift: SIMD3<Float>,
              context: CIContext) -> MetalBakedMaps? {
        let full = photo.extent
        let w = Int(full.width), h = Int(full.height)
        guard w > 0, h > 0, let cb = queue.makeCommandBuffer() else { return nil }
        let pool = ScratchTexturePool(device: device)

        guard let split = encodeSplit(photo: photo, originalTexture: originalTexture, map: map,
                                      context: context, commandBuffer: cb, pool: pool)
        else { return nil }

        // Single-pass bake of all 4 compact compose maps (base, cleanLin, defScene, extra)!
        guard let baseTex = makeTexture(width: w, height: h, format: .rgba16Float),
              let cleanLinTex = makeTexture(width: w, height: h, format: .rgba16Float),
              let defSceneTex = makeTexture(width: w, height: h, format: .rgba16Float),
              let extraTex = makeTexture(width: w, height: h, format: .rgba16Float)
        else { return nil }

        do {
            guard let enc = cb.makeComputeCommandEncoder() else { return nil }
            var params = BakeParams(
                skinShift: SIMD4(skinShift.x, skinShift.y, skinShift.z, 0),
                skinMean: SIMD2(Float(map.skin.mean.x), Float(map.skin.mean.y))
            )
            enc.setTexture(split.photoTex, index: 0)
            enc.setTexture(split.softMask, index: 1)
            enc.setTexture(split.lineBlur, index: 2)
            enc.setTexture(split.roughBlur, index: 3)
            enc.setTexture(split.coreBlur, index: 4)
            enc.setTexture(split.b1, index: 5)
            enc.setTexture(split.b2, index: 6)
            enc.setTexture(split.b3, index: 7)
            enc.setTexture(split.b4, index: 8)
            enc.setTexture(split.sc1, index: 9)
            enc.setTexture(split.sc2, index: 10)
            enc.setTexture(baseTex, index: 11)
            enc.setTexture(cleanLinTex, index: 12)
            enc.setTexture(defSceneTex, index: 13)
            enc.setTexture(extraTex, index: 14)
            enc.setBytes(&params, length: MemoryLayout<BakeParams>.stride, index: 0)
            dispatch(enc, pipeline: bakeMapsPipe, width: w, height: h)
            enc.endEncoding()
        }

        // Compact (~220px) copies of the 4 baked maps for instant 7-look thumbnails in the SAME command buffer!
        let thumbScale = min(1.0, 220.0 / Double(max(w, h)))
        let tw = max(1, Int((Double(w) * thumbScale).rounded()))
        let th = max(1, Int((Double(h) * thumbScale).rounded()))
        guard let tBase = encodeDownsample(baseTex, toWidth: tw, height: th, commandBuffer: cb),
              let tClean = encodeDownsample(cleanLinTex, toWidth: tw, height: th, commandBuffer: cb),
              let tDef = encodeDownsample(defSceneTex, toWidth: tw, height: th, commandBuffer: cb),
              let tExtra = encodeDownsample(extraTex, toWidth: tw, height: th, commandBuffer: cb)
        else { return nil }

        cb.commit()
        cb.waitUntilCompleted()

        let lilacTarget = Float(map.skin.mean.y) + skinShift.y - skinShift.z
        return MetalBakedMaps(
            runtime: self, size: full.size, original: split.photoTex,
            base: baseTex, cleanLin: cleanLinTex, defScene: defSceneTex, extra: extraTex,
            lilacTarget: lilacTarget,
            thumbSize: CGSize(width: tw, height: th),
            thumbBase: tBase, thumbCleanLin: tClean, thumbDefScene: tDef, thumbExtra: tExtra
        )
    }

    /// Computes ONLY the coarse low-frequency layers on Metal at preview size so full-size 12-48 MP export
    /// skips all large-radius blurs and morphology at full resolution while keeping full-res crisp detail.
    func bakeCoarseLayers(photo: CIImage, originalTexture: MTLTexture?, map: BodyMap,
                          context: CIContext) -> CoarseExportLayers? {
        let full = photo.extent
        let w = Int(full.width), h = Int(full.height)
        guard w > 0, h > 0, let cb = queue.makeCommandBuffer() else { return nil }
        let pool = ScratchTexturePool(device: device)

        guard let split = encodeSplit(photo: photo, originalTexture: originalTexture, map: map,
                                      context: context, commandBuffer: cb, pool: pool)
        else { return nil }

        // Pack (lineBlur, roughBlur, coreBlur) into a single traits texture.
        let tw = max(split.lineBlur.width, split.coreBlur.width)
        let th = max(split.lineBlur.height, split.coreBlur.height)
        guard let traitsTex = makeTexture(width: tw, height: th, format: .rgba8Unorm),
              let enc = cb.makeComputeCommandEncoder() else { return nil }
        enc.setTexture(split.lineBlur, index: 0)
        enc.setTexture(split.roughBlur, index: 1)
        enc.setTexture(split.coreBlur, index: 2)
        enc.setTexture(traitsTex, index: 3)
        dispatch(enc, pipeline: packTraitsPipe, width: tw, height: th)
        enc.endEncoding()

        cb.commit()
        cb.waitUntilCompleted()

        return CoarseExportLayers(
            softMask: Self.wrapCI(split.softMask),
            innerSoft: Self.wrapCI(split.innerSoft),
            traits: Self.wrapCI(traitsTex),
            b2: Self.wrapCI(split.b2),
            b3: Self.wrapCI(split.b3),
            b4: Self.wrapCI(split.b4),
            s2: Self.wrapCI(split.sc2)
        )
    }

    /// Renders all Look thumbnails in ONE single GPU command buffer (~1 ms total).
    func renderThumbnails(_ maps: MetalBakedMaps, looks: [Look]) -> [String: CGImage] {
        let w = Int(maps.thumbSize.width), h = Int(maps.thumbSize.height)
        guard w > 0, h > 0, let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else { return [:] }

        var outputs: [(name: String, texture: MTLTexture)] = []
        outputs.reserveCapacity(looks.count)

        enc.setTexture(maps.thumbBase, index: 0)
        enc.setTexture(maps.thumbCleanLin, index: 1)
        enc.setTexture(maps.thumbDefScene, index: 2)
        enc.setTexture(maps.thumbExtra, index: 3)

        for look in looks {
            guard let dst = makeTexture(width: w, height: h, format: .rgba8Unorm,
                                        usage: [.shaderWrite], shared: true) else { continue }
            var params = makeComposeParams(look.settings, lilacTarget: maps.lilacTarget, showOriginal: false)
            enc.setTexture(dst, index: 4)
            enc.setBytes(&params, length: MemoryLayout<ComposeParams>.stride, index: 0)
            dispatch(enc, pipeline: composeThumbPipe, width: w, height: h)
            outputs.append((look.name, dst))
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        var result: [String: CGImage] = [:]
        result.reserveCapacity(outputs.count)
        let bytesPerRow = w * 4
        let byteCount = bytesPerRow * h
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)

        for (name, tex) in outputs {
            var data = Data(count: byteCount)
            data.withUnsafeMutableBytes { ptr in
                tex.getBytes(ptr.baseAddress!, bytesPerRow: bytesPerRow,
                             from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
            }
            if let provider = CGDataProvider(data: data as CFData),
               let cg = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32,
                                bytesPerRow: bytesPerRow, space: PhotoEditor.space,
                                bitmapInfo: bitmapInfo, provider: provider,
                                decode: nil, shouldInterpolate: true, intent: .defaultIntent) {
                result[name] = cg
            }
        }
        return result
    }

    func makeComposeParams(_ settings: EditSettings, lilacTarget: Float, showOriginal: Bool) -> ComposeParams {
        ComposeParams(
            settings: SIMD4(Float(settings.definition), Float(settings.shadows), Float(settings.color), Float(settings.skin)),
            sceneSettings: SIMD2(Float(settings.scene), Float(settings.warmth)),
            lilacTarget: lilacTarget,
            showOriginal: showOriginal ? 1 : 0
        )
    }

    /// Encodes a single-triangle full-screen draw directly into a drawable texture (zero CPU readback).
    func encodeDisplay(preview: LivePreview, settings: EditSettings, showOriginal: Bool,
                       to target: MTLTexture, commandBuffer: MTLCommandBuffer) {
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .dontCare
        pass.colorAttachments[0].storeAction = .store
        guard let enc = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else { return }

        if showOriginal || settings == .original || preview.baked == nil {
            enc.setRenderPipelineState(originalRenderPipe)
            enc.setFragmentTexture(preview.original, index: 0)
        } else if let baked = preview.baked {
            enc.setRenderPipelineState(composeRenderPipe)
            enc.setFragmentTexture(baked.base, index: 0)
            enc.setFragmentTexture(baked.cleanLin, index: 1)
            enc.setFragmentTexture(baked.defScene, index: 2)
            enc.setFragmentTexture(baked.extra, index: 3)
            var params = makeComposeParams(settings, lilacTarget: baked.lilacTarget, showOriginal: false)
            enc.setFragmentBytes(&params, length: MemoryLayout<ComposeParams>.stride, index: 0)
        }
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
    }

    // MARK: - Unified Metal Shaders (compiled once, no Xcode Metal toolchain required)

    private static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    constexpr sampler linClamp(coord::normalized, filter::linear, address::clamp_to_edge);

    static inline float3 logColor(float3 c) { return log(max(c, 0.0f) + 0.02f); }
    static inline float luma(float3 c) { return dot(c, float3(0.23f, 0.69f, 0.08f)); }
    static inline float shape(float3 band) { return dot(band, float3(0.72f, 0.28f, 0.0f)); }
    static inline float levelOff(float x, float limit) { return limit * tanh(x / limit); }
    static inline float faint(float x, float size) { return exp(-(x * x) / (size * size)); }

    struct SkinMaskParams {
        float2 mean;
        float reach;
        float pad;
        float4 inverse;
    };

    struct FaceOvalGPU {
        float2 center;
        float2 invHalfSize;
        float2 cosSin;
        float2 pad;
    };

    struct BlurHeader {
        float2 axis;
        int count;
        float centerWeight;
    };

    struct BakeParams {
        float4 skinShift;
        float2 skinMean;
        float2 pad;
    };

    struct ComposeParams {
        float4 settings;
        float2 sceneSettings;
        float lilacTarget;
        int showOriginal;
    };

    kernel void skinMaskOvalsKernel(texture2d<half, access::sample> calm [[texture(0)]],
                                    texture2d<half, access::sample> personTex [[texture(1)]],
                                    texture2d<half, access::write> dst [[texture(2)]],
                                    constant SkinMaskParams &p [[buffer(0)]],
                                    constant FaceOvalGPU *ovals [[buffer(1)]],
                                    constant int &count [[buffer(2)]],
                                    uint2 gid [[thread_position_in_grid]]) {
        uint w = dst.get_width(), h = dst.get_height();
        if (gid.x >= w || gid.y >= h) return;
        float2 uv = (float2(gid) + 0.5f) / float2(w, h);
        float3 color = float3(calm.sample(linClamp, uv).rgb);
        float person = float(personTex.sample(linClamp, uv).r);

        float2 pos = float2(gid) + 0.5f;
        float face = 0.0f;
        for (int i = 0; i < count; i++) {
            float2 d = pos - ovals[i].center;
            float c = ovals[i].cosSin.x, s = ovals[i].cosSin.y;
            float2 local = float2(d.x * c + d.y * s, -d.x * s + d.y * c) * ovals[i].invHalfSize;
            float v = 1.0f - smoothstep(78.0f, 112.0f, length(local));
            face = max(face, v);
        }

        float3 l = logColor(color);
        float2 d = float2(l.r - l.g, l.g - l.b) - p.mean;
        float dist = d.x * d.x * p.inverse.x + 2.0f * d.x * d.y * p.inverse.y + d.y * d.y * p.inverse.z;
        float likely = 1.0f - smoothstep(p.reach, p.reach * 2.5f, dist);
        likely *= smoothstep(0.03f, 0.10f, luma(color));
        float inside = smoothstep(0.35f, 0.9f, person);
        float skin = likely * inside;
        dst.write(half4(half(skin * (1.0f - face)), half(skin * face), half(inside), half(1.0)), gid);
    }

    kernel void skinMaskKernel(texture2d<half, access::sample> calm [[texture(0)]],
                               texture2d<half, access::sample> personTex [[texture(1)]],
                               texture2d<half, access::sample> faceTex [[texture(2)]],
                               texture2d<half, access::write> dst [[texture(3)]],
                               constant SkinMaskParams &p [[buffer(0)]],
                               uint2 gid [[thread_position_in_grid]]) {
        uint w = dst.get_width(), h = dst.get_height();
        if (gid.x >= w || gid.y >= h) return;
        float2 uv = (float2(gid) + 0.5f) / float2(w, h);
        float3 color = float3(calm.sample(linClamp, uv).rgb);
        float person = float(personTex.sample(linClamp, uv).r);
        float face = float(faceTex.sample(linClamp, uv).r);

        float3 l = logColor(color);
        float2 d = float2(l.r - l.g, l.g - l.b) - p.mean;
        float dist = d.x * d.x * p.inverse.x + 2.0f * d.x * d.y * p.inverse.y + d.y * d.y * p.inverse.z;
        float likely = 1.0f - smoothstep(p.reach, p.reach * 2.5f, dist);
        likely *= smoothstep(0.03f, 0.10f, luma(color));
        float inside = smoothstep(0.35f, 0.9f, person);
        float skin = likely * inside;
        dst.write(half4(half(skin * (1.0f - face)), half(skin * face), half(inside), half(1.0)), gid);
    }

    kernel void morphMinDiskKernel(texture2d<half, access::read> src [[texture(0)]],
                                   texture2d<half, access::write> dst [[texture(1)]],
                                   constant int &radius [[buffer(0)]],
                                   uint2 gid [[thread_position_in_grid]]) {
        int w = int(dst.get_width()), h = int(dst.get_height());
        int gx = int(gid.x), gy = int(gid.y);
        if (gx >= w || gy >= h) return;
        int r2 = radius * radius;
        half4 m = src.read(gid);
        for (int dy = -radius; dy <= radius; dy++) {
            int y = clamp(gy + dy, 0, h - 1);
            int maxDx2 = r2 - dy * dy;
            for (int dx = -radius; dx <= radius; dx++) {
                if (dx * dx <= maxDx2) {
                    int x = clamp(gx + dx, 0, w - 1);
                    m = min(m, src.read(uint2(x, y)));
                }
            }
        }
        dst.write(m, gid);
    }

    kernel void weighBothKernel(texture2d<half, access::read> photo [[texture(0)]],
                                texture2d<half, access::sample> innerSoft [[texture(1)]],
                                texture2d<half, access::sample> softMask [[texture(2)]],
                                texture2d<half, access::write> weighedDst [[texture(3)]],
                                texture2d<half, access::write> sceneDst [[texture(4)]],
                                uint2 gid [[thread_position_in_grid]]) {
        uint w = weighedDst.get_width(), h = weighedDst.get_height();
        if (gid.x >= w || gid.y >= h) return;
        float2 uv = (float2(gid) + 0.5f) / float2(w, h);
        half3 c = photo.read(gid).rgb;
        half4 im = innerSoft.sample(linClamp, uv);
        half wt = clamp(im.r + im.g, half(0.0), half(1.0));
        weighedDst.write(half4(c * wt, wt), gid);

        half4 sm = softMask.sample(linClamp, uv);
        half sw = half(1.0) - smoothstep(half(0.0), half(0.12), sm.b);
        sceneDst.write(half4(c * sw, sw), gid);
    }

    kernel void textureDetailKernel(texture2d<half, access::sample> b0 [[texture(0)]],
                                    texture2d<half, access::sample> b1 [[texture(1)]],
                                    texture2d<half, access::write> dst [[texture(2)]],
                                    uint2 gid [[thread_position_in_grid]]) {
        uint w = dst.get_width(), h = dst.get_height();
        if (gid.x >= w || gid.y >= h) return;
        float2 uv = (float2(gid) + 0.5f) / float2(w, h);
        float4 s0 = float4(b0.sample(linClamp, uv));
        float4 s1 = float4(b1.sample(linClamp, uv));
        float t = 0.0f;
        if (s0.a >= 0.02f && s1.a >= 0.02f) {
            t = abs(shape(logColor(s0.rgb / s0.a) - logColor(s1.rgb / s1.a))) * 8.0f;
        }
        half ht = half(t);
        dst.write(half4(ht, ht, ht, half(1.0)), gid);
    }

    kernel void linesDetailKernel(texture2d<half, access::sample> blurred [[texture(0)]],
                                  texture2d<half, access::write> dst [[texture(1)]],
                                  constant float2 &uvStep [[buffer(0)]],
                                  uint2 gid [[thread_position_in_grid]]) {
        uint w = dst.get_width(), h = dst.get_height();
        if (gid.x >= w || gid.y >= h) return;
        float2 uv = (float2(gid) + 0.5f) / float2(w, h);
        float v[9];
        int i = 0;
        for (int y = -1; y <= 1; y++) {
            for (int x = -1; x <= 1; x++) {
                float4 s = float4(blurred.sample(linClamp, uv + float2(x, y) * uvStep));
                v[i++] = shape(logColor(s.rgb / max(s.a, 0.02f)));
            }
        }
        float xx = v[3] - 2.0f * v[4] + v[5];
        float yy = v[1] - 2.0f * v[4] + v[7];
        float xy = (v[0] + v[8] - v[2] - v[6]) * 0.25f;
        float middle = (xx + yy) * 0.5f;
        float spread = sqrt((xx - yy) * (xx - yy) * 0.25f + xy * xy);
        float strong = max(abs(middle + spread), abs(middle - spread));
        float weak = min(abs(middle + spread), abs(middle - spread));
        half hl = half((strong - weak) / (strong + weak + 0.004f));
        dst.write(half4(hl, hl, hl, half(1.0)), gid);
    }

    kernel void packTraitsKernel(texture2d<half, access::sample> lineBlurTex [[texture(0)]],
                                 texture2d<half, access::sample> roughBlurTex [[texture(1)]],
                                 texture2d<half, access::sample> coreBlurTex [[texture(2)]],
                                 texture2d<half, access::write> dst [[texture(3)]],
                                 uint2 gid [[thread_position_in_grid]]) {
        uint w = dst.get_width(), h = dst.get_height();
        if (gid.x >= w || gid.y >= h) return;
        float2 uv = (float2(gid) + 0.5f) / float2(w, h);
        half l = smoothstep(half(0.30), half(0.85), lineBlurTex.sample(linClamp, uv).r);
        half r = smoothstep(half(0.10), half(0.30), roughBlurTex.sample(linClamp, uv).r);
        half c = coreBlurTex.sample(linClamp, uv).r;
        dst.write(half4(l, r, c, half(1.0)), gid);
    }

    kernel void downsample2xKernel(texture2d<half, access::sample> src [[texture(0)]],
                                   texture2d<half, access::write> dst [[texture(1)]],
                                   uint2 gid [[thread_position_in_grid]]) {
        uint w = dst.get_width(), h = dst.get_height();
        if (gid.x >= w || gid.y >= h) return;
        float2 invDst = 1.0f / float2(w, h);
        float2 uv = (float2(gid) + 0.5f) * invDst;
        float2 off = 0.25f * invDst;
        half4 c = half(0.25) * (src.sample(linClamp, uv + float2(-off.x, -off.y))
                              + src.sample(linClamp, uv + float2( off.x, -off.y))
                              + src.sample(linClamp, uv + float2(-off.x,  off.y))
                              + src.sample(linClamp, uv + float2( off.x,  off.y)));
        dst.write(c, gid);
    }

    kernel void downsampleAnyKernel(texture2d<half, access::sample> src [[texture(0)]],
                                    texture2d<half, access::write> dst [[texture(1)]],
                                    uint2 gid [[thread_position_in_grid]]) {
        uint w = dst.get_width(), h = dst.get_height();
        if (gid.x >= w || gid.y >= h) return;
        float2 invDst = 1.0f / float2(w, h);
        float2 uv = (float2(gid) + 0.5f) * invDst;
        float2 off = 0.25f * invDst;
        half4 c = half(0.25) * (src.sample(linClamp, uv + float2(-off.x, -off.y))
                              + src.sample(linClamp, uv + float2( off.x, -off.y))
                              + src.sample(linClamp, uv + float2(-off.x,  off.y))
                              + src.sample(linClamp, uv + float2( off.x,  off.y)));
        dst.write(c, gid);
    }

    kernel void separableBlurKernel(texture2d<half, access::sample> src [[texture(0)]],
                                    texture2d<half, access::write> dst [[texture(1)]],
                                    constant BlurHeader &h [[buffer(0)]],
                                    constant float2 *taps [[buffer(1)]],
                                    uint2 gid [[thread_position_in_grid]]) {
        uint w = dst.get_width(), ht = dst.get_height();
        if (gid.x >= w || gid.y >= ht) return;
        float2 uv = (float2(gid) + 0.5f) / float2(w, ht);
        half4 acc = src.sample(linClamp, uv) * half(h.centerWeight);
        for (int i = 0; i < h.count; i++) {
            float2 d = h.axis * taps[i].x;
            acc += (src.sample(linClamp, uv + d) + src.sample(linClamp, uv - d)) * half(taps[i].y);
        }
        dst.write(acc, gid);
    }

    kernel void bakeComposeMapsKernel(texture2d<half, access::read> photoTex [[texture(0)]],
                                      texture2d<half, access::sample> softMaskTex [[texture(1)]],
                                      texture2d<half, access::sample> lineBlurTex [[texture(2)]],
                                      texture2d<half, access::sample> roughBlurTex [[texture(3)]],
                                      texture2d<half, access::sample> coreBlurTex [[texture(4)]],
                                      texture2d<half, access::sample> b1Tex [[texture(5)]],
                                      texture2d<half, access::sample> b2Tex [[texture(6)]],
                                      texture2d<half, access::sample> b3Tex [[texture(7)]],
                                      texture2d<half, access::sample> b4Tex [[texture(8)]],
                                      texture2d<half, access::sample> s1Tex [[texture(9)]],
                                      texture2d<half, access::sample> s2Tex [[texture(10)]],
                                      texture2d<half, access::write> baseOut [[texture(11)]],
                                      texture2d<half, access::write> cleanLinOut [[texture(12)]],
                                      texture2d<half, access::write> defSceneOut [[texture(13)]],
                                      texture2d<half, access::write> extraOut [[texture(14)]],
                                      constant BakeParams &p [[buffer(0)]],
                                      uint2 gid [[thread_position_in_grid]]) {
        uint w = baseOut.get_width(), h = baseOut.get_height();
        if (gid.x >= w || gid.y >= h) return;
        float2 uv = (float2(gid) + 0.5f) / float2(w, h);

        float3 photo = float3(photoTex.read(gid).rgb);
        float4 mask = float4(softMaskTex.sample(linClamp, uv));
        float4 b1 = float4(b1Tex.sample(linClamp, uv));
        float4 b2 = float4(b2Tex.sample(linClamp, uv));
        float4 b3 = float4(b3Tex.sample(linClamp, uv));
        float4 b4 = float4(b4Tex.sample(linClamp, uv));
        float4 s1 = float4(s1Tex.sample(linClamp, uv));
        float4 s2 = float4(s2Tex.sample(linClamp, uv));

        float body = mask.r, face = mask.g;
        float skin = clamp(body + face, 0.0f, 1.0f);

        float3 l0 = logColor(photo);
        float3 l1 = mix(l0, logColor(b1.rgb / max(b1.a, 0.01f)), smoothstep(0.01f, 0.04f, b1.a));
        float3 l2 = mix(l1, logColor(b2.rgb / max(b2.a, 0.01f)), smoothstep(0.01f, 0.04f, b2.a));
        float3 l3 = mix(l2, logColor(b3.rgb / max(b3.a, 0.01f)), smoothstep(0.01f, 0.04f, b3.a));
        float3 l4 = mix(l3, logColor(b4.rgb / max(b4.a, 0.01f)), smoothstep(0.01f, 0.04f, b4.a));

        float3 fine = l0 - l1, vein = l1 - l2, gap = l2 - l3, form = l3 - l4;
        float fineShape = shape(fine), veinShape = shape(vein), gapShape = shape(gap), formShape = shape(form);

        float lineRaw = smoothstep(0.30f, 0.85f, float(lineBlurTex.sample(linClamp, uv).r));
        float hair = smoothstep(0.10f, 0.30f, float(roughBlurTex.sample(linClamp, uv).r));
        float core = float(coreBlurTex.sample(linClamp, uv).r);
        float line = lineRaw * (1.0f - 0.6f * face);

        float3 f1 = (float3(fineShape) - fine) * (skin * 0.8f);
        float c1 = skin * mix(0.15f, 0.45f, face) * faint(fineShape, 0.10f);
        float c2 = skin * body * hair * 0.35f;
        float3 fineLin = f1 - fine * (c1 + c2);
        float3 fineQuad = fine * (c1 * c2) - f1 * (c1 + c2);

        float veinColor = length(vein - veinShape);
        float gapColor = length(gap - gapShape);
        float3 veinLin = skin * ((float3(veinShape) - vein) * (0.95f * faint(veinColor, 0.30f))
                               - float3(0.75f * (1.0f - line) * veinShape * faint(veinShape, 0.16f))
                               - float3(body * hair * 0.45f * veinShape))
                       - float3(face * 0.35f * veinShape * faint(veinShape, 0.12f));
        float3 gapLin = skin * (float3(gapShape) - gap) * (0.75f * faint(gapColor, 0.16f))
                      - float3(face * 0.25f * gapShape * faint(gapShape, 0.12f));
        float3 formLin = skin * (float3(formShape) - form) * 0.65f;

        float deep = mask.b * (1.0f - skin) * (1.0f - face) * (1.0f - smoothstep(0.10f, 0.22f, luma(photo)))
                   * smoothstep(0.50f, 0.75f, b4.a);
        float reddish = smoothstep(p.skinMean.x * 0.5f, p.skinMean.x * 0.9f, l0.r - l0.g);
        float aroundBase = max(skin, max(deep, mask.b * reddish * smoothstep(0.35f, 0.60f, b3.a)));

        float3 aroundLin = p.skinShift.rgb * aroundBase;
        aroundLin.r -= aroundBase * 0.40f * clamp(l4.r - l4.g - p.skinMean.x, -0.12f, 0.12f);
        aroundLin.b += aroundBase * 0.40f * clamp(l4.g - l4.b - p.skinMean.y, -0.12f, 0.12f);

        float3 cleanLin = fineLin + veinLin + gapLin + formLin + aroundLin;

        float carve = 0.45f * fineShape * (1.0f - hair) * (1.0f - faint(fineShape, 0.020f))
                    + levelOff(2.6f * veinShape * mix(0.35f, 1.0f, line) * (1.0f - 0.9f * hair), 0.10f)
                    + levelOff(0.52f * gapShape, 0.16f);
        carve *= carve > 0.0f ? 0.85f : 1.0f;
        carve *= faint(gapColor, 0.14f);
        float3 shadeWarmth = float3(0.92f, 1.02f, 1.06f);
        float3 defDelta = core * carve * (carve < 0.0f ? shadeWarmth : float3(1.0f)) - float3(deep * 0.08f);

        float sceneWeight = (1.0f - smoothstep(0.0f, 0.12f, mask.b))
                          * smoothstep(0.50f, 0.85f, s2.a) * smoothstep(0.80f, 0.99f, s1.a);
        float sceneDelta = 0.0f;
        if (sceneWeight > 0.0f) {
            float y0 = luma(l0), y1 = luma(logColor(s1.rgb / s1.a)), y2 = luma(logColor(s2.rgb / s2.a));
            float small = y0 - y1, large = y1 - y2;
            sceneDelta = sceneWeight * (levelOff(1.0f * small, 0.30f) * (1.0f - faint(small, 0.020f))
                                      + levelOff(0.45f * large, 0.16f) * (1.0f - faint(large, 0.030f)));
        }

        baseOut.write(half4(half3(l0), half(face)), gid);
        cleanLinOut.write(half4(half3(cleanLin), half(skin)), gid);
        defSceneOut.write(half4(half3(defDelta), half(sceneDelta)), gid);
        extraOut.write(half4(half3(fineQuad), half(aroundBase * 0.80f * reddish)), gid);
    }

    static inline half4 evalCompose(half4 baseH, half4 cleanLinH, half4 defSceneH, half4 extraH, ComposeParams p) {
        float defRaw = p.settings.x;
        float definition = defRaw * (0.7f + 0.5f * defRaw * defRaw);
        float shadows = p.settings.y, saturation = p.settings.z, clean = p.settings.w;
        float face = float(baseH.a), skin = float(cleanLinH.a);

        float3 l = float3(baseH.rgb)
                 + clean * float3(cleanLinH.rgb)
                 + (clean * clean) * float3(extraH.rgb)
                 + definition * float3(defSceneH.rgb);
        float lilac = max(0.0f, p.lilacTarget - (l.g - l.b));
        l.b -= clean * float(extraH.a) * lilac;
        l += p.sceneSettings.x * float(defSceneH.a);

        float3 warm = float3(0.10f, 0.0f, -0.16f);
        l += p.sceneSettings.y * (warm - luma(warm));
        float3 c = max(exp(l) - 0.02f, 0.0f);

        float y = clamp(luma(c), 0.0f, 1.0f);
        float amount = shadows < 0.0f ? shadows * mix(1.0f, 0.5f, face) : shadows;
        float power = amount < 0.0f ? 1.0f - 0.75f * amount : 1.0f / (1.0f + 0.7f * amount);
        float target = pow(max(y, 1e-4f), power);
        c *= target / max(y, 1e-4f);

        float gray = luma(c);
        float most = max(c.r, max(c.g, c.b)), least = min(c.r, min(c.g, c.b));
        float vivid = (most - least) / max(most, 0.05f);
        float gain = saturation < 0.0f ? 1.0f + saturation
                                       : 1.0f + saturation * 0.9f * (1.0f - 0.6f * vivid) * (1.0f - 0.45f * skin);
        c = gray + (c - gray) * gain;
        return half4(half3(saturate(c)), half(1.0));
    }

    kernel void composeThumbKernel(texture2d<half, access::read> baseTex [[texture(0)]],
                                   texture2d<half, access::read> cleanLinTex [[texture(1)]],
                                   texture2d<half, access::read> defSceneTex [[texture(2)]],
                                   texture2d<half, access::read> extraTex [[texture(3)]],
                                   texture2d<half, access::write> dst [[texture(4)]],
                                   constant ComposeParams &p [[buffer(0)]],
                                   uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
        half4 c = evalCompose(baseTex.read(gid), cleanLinTex.read(gid),
                              defSceneTex.read(gid), extraTex.read(gid), p);
        dst.write(c, gid);
    }

    struct FullscreenOut {
        float4 position [[position]];
        float2 uv;
    };

    vertex FullscreenOut fullscreenVertex(uint vid [[vertex_id]]) {
        float2 pos[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };
        float2 uv[3]  = { float2(0.0f, 1.0f),   float2(2.0f, 1.0f),  float2(0.0f, -1.0f) };
        FullscreenOut out;
        out.position = float4(pos[vid], 0.0f, 1.0f);
        out.uv = uv[vid];
        return out;
    }

    fragment half4 originalFragment(FullscreenOut in [[stage_in]],
                                    texture2d<half, access::sample> originalTex [[texture(0)]]) {
        return half4(originalTex.sample(linClamp, in.uv).rgb, half(1.0));
    }

    fragment half4 composeFragment(FullscreenOut in [[stage_in]],
                                   texture2d<half, access::sample> baseTex [[texture(0)]],
                                   texture2d<half, access::sample> cleanLinTex [[texture(1)]],
                                   texture2d<half, access::sample> defSceneTex [[texture(2)]],
                                   texture2d<half, access::sample> extraTex [[texture(3)]],
                                   constant ComposeParams &p [[buffer(0)]]) {
        return evalCompose(baseTex.sample(linClamp, in.uv), cleanLinTex.sample(linClamp, in.uv),
                           defSceneTex.sample(linClamp, in.uv), extraTex.sample(linClamp, in.uv), p);
    }
    """
}
