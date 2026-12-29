import CoreImage
import OSLog
import Vision

/// Where the person, their face and their skin are, and how big they are in the photo.
struct BodyMap {
    /// Red is 1 on people. Stretched to the photo's size.
    var person: CIImage
    /// Red is 1 on faces, with soft edges.
    var face: CIImage
    var faceCount: Int
    /// Shoulder width as a share of the photo's width. The blurs are sized by it.
    var shoulderWidth: Double
    var skin: SkinColor
    var foundPerson: Bool
    /// Raw single-pass Vision person buffer when no close-up masks were composited (top-left pixel order).
    var personBuffer: CVPixelBuffer? = nil
    /// Detected face ovals in photo pixel coordinates (bottom-left origin).
    var ovals: [FaceOval] = []

    /// The same map for a larger or smaller copy of the photo.
    func resized(to size: CGSize) -> BodyMap {
        let sx = size.width / person.extent.width, sy = size.height / person.extent.height
        let scale = CGAffineTransform(scaleX: sx, y: sy)
        var copy = self
        let frame = CGRect(origin: .zero, size: size)
        copy.person = person.clampedToExtent().transformed(by: scale).cropped(to: frame)
        copy.face = face.clampedToExtent().transformed(by: scale).cropped(to: frame)
        copy.ovals = ovals.map {
            FaceOval(center: CGPoint(x: $0.center.x * sx, y: $0.center.y * sy),
                     width: $0.width * sx, height: $0.height * sy, tilt: $0.tilt)
        }
        return copy
    }
}

/// The person's own skin color, as two brightness-independent ratios: log(r/g) and log(g/b).
struct SkinColor: Equatable {
    var mean: SIMD2<Double>
    /// Inverse covariance: xx, xy, yy
    var inverse: SIMD3<Double>
}

enum BodyMapper {
    private static let warmLock = NSLock()
    private static var warmed = false

    /// Pre-loads Vision neural network models on a tiny image so the first real photo has zero cold-start delay.
    static func warmUp() {
        warmLock.lock()
        let already = warmed
        warmed = true
        warmLock.unlock()
        guard !already else { return }

        let size = 64
        var bytes = [UInt8](repeating: 128, count: size * size * 4)
        let cg = bytes.withUnsafeMutableBytes { ptr -> CGImage? in
            guard let ctx = CGContext(
                data: ptr.baseAddress, width: size, height: size,
                bitsPerComponent: 8, bytesPerRow: size * 4,
                space: PhotoEditor.space,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            ) else { return nil }
            return ctx.makeImage()
        }
        guard let cg else { return }
        let people = VNGeneratePersonSegmentationRequest()
        people.qualityLevel = .accurate
        people.outputPixelFormat = kCVPixelFormatType_OneComponent8
        let faces = VNDetectFaceRectanglesRequest()
        let pose = VNDetectHumanBodyPoseRequest()
        #if targetEnvironment(simulator)
        people.qualityLevel = .fast
        for request in [people, faces, pose] as [VNRequest] { Sighting.useCPU(request) }
        #endif
        try? VNImageRequestHandler(cgImage: cg).perform([people, faces, pose])
    }

    /// `photo` is upright and starts at (0, 0). Passing the decoded `cgImage` avoids extra GPU readbacks in Vision.
    static func map(_ photo: CIImage, cgImage: CGImage? = nil, context: CIContext) throws -> BodyMap {
        let full = photo.extent
        let whole = try Sighting(of: photo, cgImage: cgImage, in: full, context: context)
        var figures = whole.figures
        if figures.isEmpty, whole.coverage(of: full) < 0.005 {
            // Nobody in sight. Someone tiny only shows up from closer — check all 9 tiles concurrently.
            let tileRects = parts(of: full)
            var foundPerTile = [[Figure]](repeating: [], count: tileRects.count)
            let lock = NSLock()
            DispatchQueue.concurrentPerform(iterations: tileRects.count) { idx in
                let found = (try? Sighting(of: photo, cgImage: cgImage, in: tileRects[idx], outline: false, context: context))?.figures ?? []
                if !found.isEmpty {
                    lock.lock()
                    foundPerTile[idx] = found
                    lock.unlock()
                }
            }
            for tileFigures in foundPerTile {
                for figure in tileFigures where !figures.contains(where: { $0.isSame(as: figure) }) {
                    figures.append(figure)
                }
            }
        }
        // Far smaller people are passers-by.
        let biggest = figures.map(\.shoulder).max() ?? 0
        figures = Array(figures.filter { $0.shoulder > biggest * 0.4 }.sorted { $0.shoulder > $1.shoulder }.prefix(6))

        // Vision's outline misses people who are small in the photo, so they are outlined again from close up.
        let clear = CIImage(color: .black).cropped(to: full)
        var person = whole.outline ?? clear
        var personModified = false
        var ovals = whole.ovals
        var area = CGRect.null

        struct Refinement {
            var figure: Figure
            var placements: [(outline: CIImage, close: CGRect)] = []
            var nearOvals: [FaceOval] = []
            var closest: CGRect?
        }

        func refine(_ initial: Figure) -> Refinement {
            var result = Refinement(figure: initial)
            let seen = whole.coverage(of: initial.torso)
            // First with room for legs and arms the pose missed, then tighter: the outline can still miss them from further away.
            for room in [1.8, 1.25] {
                let close = result.figure.surroundings(in: full, room: room)
                guard max(close.width, close.height) < 0.6 * max(full.width, full.height) || seen < 0.25 else { break }
                guard let near = try? Sighting(of: photo, cgImage: cgImage, in: close, context: context), let outline = near.outline else { continue }
                // From close up the size is right, too. From afar a stray face can pass for a bigger person.
                let same = near.figures.filter { result.figure.box.contains($0.middle) && near.coverage(of: $0.torso) > 0.25 }
                if let same = same.max(by: { $0.shoulder < $1.shoulder }) { result.figure = same }
                guard near.coverage(of: result.figure.torso) > max(0.25, seen * 0.8) else { continue }
                result.placements.append((outline, close))
                result.nearOvals = near.ovals
                result.closest = close
            }
            return result
        }

        let refinements: [Refinement]
        if figures.count <= 1 {
            refinements = figures.map(refine)
        } else {
            var results = [Refinement?](repeating: nil, count: figures.count)
            let lock = NSLock()
            DispatchQueue.concurrentPerform(iterations: figures.count) { i in
                let r = refine(figures[i])
                lock.lock()
                results[i] = r
                lock.unlock()
            }
            refinements = results.compactMap { $0 }
        }

        for i in refinements.indices {
            let r = refinements[i]
            figures[i] = r.figure
            for p in r.placements {
                person = place(p.outline, in: p.close, over: person)
                personModified = true
            }
            if !r.nearOvals.isEmpty {
                ovals = r.nearOvals + ovals.filter { far in !r.nearOvals.contains { $0.overlaps(far) } }
            }
            area = area.union(r.closest ?? full)
        }
        if area.isNull { area = full }

        let face = ovals.reduce(clear) { $1.image(size: full.size).applyingFilter("CIMaximumCompositing", parameters: [kCIInputBackgroundImageKey: $0]) }
            .cropped(to: full)
        var rawPersonBuffer = personModified ? nil : whole.rawBuffer
        var pixels = SmallPicture(photo: photo, cgImage: cgImage, person: person, personBuffer: rawPersonBuffer,
                                  ovals: ovals, full: full, area: area, context: context)
        let foundPerson = pixels.personShare > 0.005
        if !foundPerson, !ovals.isEmpty {
            // A face without a body: still keep it smooth, and keep Scene off it.
            person = face
            rawPersonBuffer = nil
            pixels = SmallPicture(photo: photo, cgImage: cgImage, person: person, personBuffer: nil,
                                  ovals: ovals, full: full, area: area, context: context)
        }
        let shoulder = figures.map(\.shoulder).max() ?? pixels.personWidth * area.width * 0.6
        return BodyMap(person: person, face: face, faceCount: ovals.count,
                       shoulderWidth: min(max(shoulder / full.width, 0.015), 0.9),
                       skin: pixels.skinColor(), foundPerson: foundPerson,
                       personBuffer: rawPersonBuffer, ovals: ovals)
    }

    /// Nine overlapping parts, each half as wide and high as the photo.
    static func parts(of full: CGRect) -> [CGRect] {
        (0..<9).map { i in
            CGRect(x: full.minX + full.width * Double(i % 3) / 4, y: full.minY + full.height * Double(i / 3) / 4,
                   width: full.width / 2, height: full.height / 2).integral.intersection(full)
        }
    }

    /// Puts an outline made from one part of the photo into the outline of the whole photo.
    /// It fades in from the part's edges, so a reflection or a second person cut off there leaves no line.
    static func place(_ outline: CIImage, in area: CGRect, over whole: CIImage) -> CIImage {
        let full = whole.extent, fade = min(area.width, area.height) * 0.06
        var inner = area.insetBy(dx: fade, dy: fade)
        // Where the part ends with the photo there is nothing to fade into.
        let far = fade * 4
        if area.minX <= full.minX { inner = inner.union(inner.offsetBy(dx: -far, dy: 0)) }
        if area.maxX >= full.maxX { inner = inner.union(inner.offsetBy(dx: far, dy: 0)) }
        if area.minY <= full.minY { inner = inner.union(inner.offsetBy(dx: 0, dy: -far)) }
        if area.maxY >= full.maxY { inner = inner.union(inner.offsetBy(dx: 0, dy: far)) }
        let weight = CIImage(color: .white).cropped(to: inner)
            .composited(over: CIImage(color: .black)).applyingGaussianBlur(sigma: fade / 3).cropped(to: area)
        return outline.applyingFilter("CIBlendWithRedMask", parameters: [
            kCIInputBackgroundImageKey: whole, kCIInputMaskImageKey: weight,
        ]).cropped(to: full)
    }
}

/// Someone in the photo, in the photo's pixels.
struct Figure {
    var box: CGRect
    /// A spot that is surely body: the middle of the torso.
    var torso: CGRect
    var shoulder: Double

    init(face: FaceOval) {
        self.init(neck: CGPoint(x: face.center.x, y: face.center.y - face.height * 0.6), hip: nil, shoulder: face.width * 1.45, joints: [])
    }

    init?(body: VNHumanBodyPoseObservation, area: CGRect) {
        let joints = ((try? body.recognizedPoints(.all)) ?? [:]).compactMapValues { p in
            p.confidence > 0.3 ? CGPoint(x: area.minX + p.x * area.width, y: area.minY + p.y * area.height) : nil
        }
        var widths: [Double] = []
        if let l = joints[.leftShoulder], let r = joints[.rightShoulder] { widths.append(hypot(l.x - r.x, l.y - r.y)) }
        // From the side the shoulders overlap, but the torso keeps its length: about 1.3 shoulder widths.
        if let n = joints[.neck], let h = joints[.root] { widths.append(hypot(n.x - h.x, n.y - h.y) / 1.3) }
        guard let shoulder = widths.max(), shoulder > 4, let neck = joints[.neck] else { return nil }
        self.init(neck: neck, hip: joints[.root], shoulder: shoulder, joints: Array(joints.values))
    }

    init(neck: CGPoint, hip: CGPoint?, shoulder: Double, joints: [CGPoint]) {
        self.shoulder = shoulder
        let hip = hip ?? CGPoint(x: neck.x, y: neck.y - shoulder * 1.3)
        let middle = CGPoint(x: (neck.x + hip.x) / 2, y: (neck.y + hip.y) / 2)
        torso = CGRect(x: middle.x, y: middle.y, width: 0, height: 0).insetBy(dx: -shoulder * 0.25, dy: -shoulder * 0.25)
        // The joints end at the wrists, ankles and nose, so there is more around them.
        box = ([neck, hip] + joints).reduce(CGRect.null) { $0.union(CGRect(origin: $1, size: .zero)) }
            .insetBy(dx: -shoulder * 0.8, dy: -shoulder * 0.8)
    }

    /// The part of the photo to look at for a clean outline: the person with room on every side.
    func surroundings(in full: CGRect, room: Double) -> CGRect {
        let side = max(box.width, box.height) * room
        return CGRect(x: box.midX - side / 2, y: box.midY - side / 2, width: side, height: side).integral.intersection(full)
    }

    var middle: CGPoint { CGPoint(x: torso.midX, y: torso.midY) }

    func isSame(as other: Figure) -> Bool {
        hypot(middle.x - other.middle.x, middle.y - other.middle.y) < max(shoulder, other.shoulder) * 0.6
    }
}

/// What Vision finds in one part of the photo, in the photo's pixels.
private struct Sighting {
    private static let log = Logger(subsystem: "InstaMogger", category: "BodyMapper")

    let area: CGRect
    private let buffer: CVPixelBuffer?
    let ovals: [FaceOval]
    let figures: [Figure]

    var rawBuffer: CVPixelBuffer? { buffer }

    init(of photo: CIImage, cgImage: CGImage? = nil, in area: CGRect, outline: Bool = true, context: CIContext) throws {
        self.area = area
        let picture: CGImage
        if let base = cgImage,
           base.width == Int(photo.extent.width),
           base.height == Int(photo.extent.height),
           max(area.width, area.height) <= 2048 {
            if area == photo.extent {
                picture = base
            } else {
                let cgRect = CGRect(x: area.minX, y: Double(base.height) - area.maxY,
                                    width: area.width, height: area.height).integral
                guard let cropped = base.cropping(to: cgRect) else { throw EditError.unreadable }
                picture = cropped
            }
        } else {
            // Vision scales down anyway. 2048 is enough for clean outlines and keeps 48 MP photos fast.
            let scale = min(1, 2048 / max(area.width, area.height))
            let small = photo.cropped(to: area).transformed(by: CGAffineTransform(translationX: -area.minX, y: -area.minY))
                .transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            guard let rendered = context.createCGImage(small, from: small.extent.integral) else { throw EditError.unreadable }
            picture = rendered
        }

        let people = VNGeneratePersonSegmentationRequest()
        people.qualityLevel = .accurate
        people.outputPixelFormat = kCVPixelFormatType_OneComponent8
        let faces = VNDetectFaceRectanglesRequest()
        let pose = VNDetectHumanBodyPoseRequest()
        #if targetEnvironment(simulator)
        // The simulator only finds faces. The fast outline runs but comes back empty; the accurate one fails.
        people.qualityLevel = .fast
        for request in [people, faces, pose] as [VNRequest] { Self.useCPU(request) }
        #endif

        let handler = VNImageRequestHandler(cgImage: picture)
        let batch: [VNRequest] = outline ? [people, faces, pose] : [faces, pose]
        do {
            try handler.perform(batch)
        } catch {
            // Fall back to independent requests so a face/pose error never blocks person segmentation.
            if outline {
                do { try handler.perform([people]) } catch {
                    Self.log.error("Finding the person failed: \(error, privacy: .public)")
                    throw EditError.notAnalyzed
                }
            }
            for request in [faces, pose] as [VNRequest] {
                do { try handler.perform([request]) } catch { Self.log.error("\(type(of: request), privacy: .public) failed: \(error, privacy: .public)") }
            }
        }
        buffer = outline ? people.results?.first?.pixelBuffer : nil

        let bodies = pose.results ?? []
        var ovals = (faces.results ?? []).map { FaceOval(face: $0, area: area) }
        var figures = bodies.compactMap { Figure(body: $0, area: area) }
        for figure in ovals.map(Figure.init(face:)) where !figures.contains(where: { $0.isSame(as: figure) }) { figures.append(figure) }
        // Sunglasses and profiles can hide a face from the detector. The head's joints still place it.
        for body in bodies {
            if let oval = FaceOval(body: body, area: area), !ovals.contains(where: { $0.overlaps(oval) }) { ovals.append(oval) }
        }
        self.ovals = ovals
        self.figures = figures
    }

    /// Red is 1 on people. Covers `area`.
    var outline: CIImage? {
        guard let buffer else { return nil }
        let image = CIImage(cvPixelBuffer: buffer, options: [.colorSpace: NSNull()])
        return image.clampedToExtent()
            .transformed(by: CGAffineTransform(scaleX: area.width / image.extent.width, y: area.height / image.extent.height))
            .transformed(by: CGAffineTransform(translationX: area.minX, y: area.minY))
            .cropped(to: area)
    }

    /// How much of a rectangle the outline fills, 0...1.
    func coverage(of rect: CGRect) -> Double {
        guard let buffer else { return 0 }
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer)?.assumingMemoryBound(to: UInt8.self) else { return 0 }
        let width = CVPixelBufferGetWidth(buffer), height = CVPixelBufferGetHeight(buffer), row = CVPixelBufferGetBytesPerRow(buffer)
        var filled = 0
        let steps = 40
        for i in 0..<steps {
            for j in 0..<steps {
                let x = (rect.minX + rect.width * (Double(i) + 0.5) / Double(steps) - area.minX) / area.width
                let y = 1 - (rect.minY + rect.height * (Double(j) + 0.5) / Double(steps) - area.minY) / area.height
                guard (0..<1).contains(x), (0..<1).contains(y) else { continue }
                if base[Int(y * Double(height)) * row + Int(x * Double(width))] > 127 { filled += 1 }
            }
        }
        return Double(filled) / Double(steps * steps)
    }

    #if targetEnvironment(simulator)
    static func useCPU(_ request: VNRequest) {
        guard let stages = try? request.supportedComputeStageDevices else { return }
        for (stage, devices) in stages {
            if let cpu = devices.first(where: { if case .cpu = $0 { true } else { false } }) { request.setComputeDevice(cpu, for: stage) }
        }
    }
    #endif
}

/// A soft oval over a face, from the chin to the hairline and ear to ear.
struct FaceOval {
    var center: CGPoint
    var width: Double
    var height: Double
    /// Radians, counterclockwise.
    var tilt: Double

    init(center: CGPoint, width: Double, height: Double, tilt: Double) {
        self.center = center
        self.width = width
        self.height = height
        self.tilt = tilt
    }

    /// `area` is the part of the photo Vision looked at.
    init(face: VNFaceObservation, area: CGRect) {
        let box = face.boundingBox
        width = box.width * area.width * 1.45
        height = box.height * area.height * 1.36
        tilt = face.roll?.doubleValue ?? 0
        // Vision's box runs from the brows to the chin. The forehead is above it.
        center = CGPoint(x: area.minX + box.midX * area.width, y: area.minY + (box.midY + box.height * 0.10) * area.height)
    }

    init?(body: VNHumanBodyPoseObservation, area: CGRect) {
        func point(_ joint: VNHumanBodyPoseObservation.JointName) -> CGPoint? {
            guard let p = try? body.recognizedPoint(joint), p.confidence > 0.3 else { return nil }
            return CGPoint(x: area.minX + p.x * area.width, y: area.minY + p.y * area.height)
        }
        guard let nose = point(.nose), let neck = point(.neck) else { return nil }
        let reach = hypot(nose.x - neck.x, nose.y - neck.y)
        guard reach > 4 else { return nil }
        tilt = atan2(nose.y - neck.y, nose.x - neck.x) - .pi / 2
        width = reach * 1.15
        height = reach * 1.6
        center = CGPoint(x: nose.x + (nose.x - neck.x) * 0.1, y: nose.y + (nose.y - neck.y) * 0.1)
    }

    func overlaps(_ other: FaceOval) -> Bool {
        hypot(center.x - other.center.x, center.y - other.center.y) < max(width, other.width) * 0.7
    }

    /// Evaluates the same soft radial oval (radius 78...112 in local 200x200 space) at a CI bottom-left point.
    func value(at point: CGPoint) -> Double {
        guard width > 0, height > 0 else { return 0 }
        let dx = point.x - center.x, dy = point.y - center.y
        let c = cos(tilt), s = sin(tilt)
        let u = (dx * c + dy * s) * (200.0 / width)
        let v = (-dx * s + dy * c) * (200.0 / height)
        let r = hypot(u, v)
        if r <= 78 { return 1 }
        if r >= 112 { return 0 }
        let t = (r - 78) / 34
        return 1 - t * t * (3 - 2 * t)
    }

    func image(size: CGSize) -> CIImage {
        let gradient = CIFilter(name: "CIRadialGradient", parameters: [
            kCIInputCenterKey: CIVector(x: 0, y: 0), "inputRadius0": 78, "inputRadius1": 112,
            "inputColor0": CIColor.white, "inputColor1": CIColor.black,
        ])!.outputImage!
        let place = CGAffineTransform(translationX: center.x, y: center.y).rotated(by: tilt)
            .scaledBy(x: width / 200, y: height / 200)
        return gradient.transformed(by: place).cropped(to: CGRect(origin: .zero, size: size))
    }
}

/// Part of the photo at thumbnail size, read back to measure the skin.
private struct SmallPicture {
    private var rgbBytes: [UInt8] = []
    private var personBytes: [UInt8] = []
    private var faceMask: [Bool] = []
    var width = 0, height = 0

    init(photo: CIImage, cgImage: CGImage?, person: CIImage, personBuffer: CVPixelBuffer?,
         ovals: [FaceOval], full: CGRect, area: CGRect, context: CIContext) {
        let scale = 320 / max(area.width, area.height)
        width = max(1, Int(area.width * scale)); height = max(1, Int(area.height * scale))
        let count = width * height
        rgbBytes = [UInt8](repeating: 0, count: count * 4)

        // Fast CPU downsample when we already have the decoded CGImage, avoiding a GPU flush.
        var drewPhotoOnCPU = false
        if let base = cgImage, base.width == Int(full.width), base.height == Int(full.height) {
            let source: CGImage?
            if area == full {
                source = base
            } else {
                let cgRect = CGRect(x: area.minX, y: Double(base.height) - area.maxY,
                                    width: area.width, height: area.height).integral
                source = base.cropping(to: cgRect)
            }
            if let source {
                rgbBytes.withUnsafeMutableBytes { ptr in
                    if let cgCtx = CGContext(
                        data: ptr.baseAddress, width: width, height: height,
                        bitsPerComponent: 8, bytesPerRow: width * 4,
                        space: PhotoEditor.space,
                        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                    ) {
                        cgCtx.interpolationQuality = .medium
                        cgCtx.draw(source, in: CGRect(x: 0, y: 0, width: width, height: height))
                        drewPhotoOnCPU = true
                    }
                }
            }
        }
        if !drewPhotoOnCPU {
            let shrink = CGAffineTransform(translationX: -area.minX, y: -area.minY)
                .concatenating(CGAffineTransform(scaleX: Double(width) / area.width, y: Double(height) / area.height))
            let small = photo.cropped(to: area).clampedToExtent().transformed(by: shrink, highQualityDownsample: true)
            rgbBytes.withUnsafeMutableBytes {
                context.render(small, toBitmap: $0.baseAddress!, rowBytes: width * 4,
                               bounds: CGRect(x: 0, y: 0, width: width, height: height), format: .RGBA8,
                               colorSpace: PhotoEditor.space)
            }
        }

        // Sample the raw Vision person buffer directly on CPU when available; otherwise render 1-byte R8.
        personBytes = [UInt8](repeating: 0, count: count)
        if let buf = personBuffer {
            CVPixelBufferLockBaseAddress(buf, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(buf, .readOnly) }
            if let base = CVPixelBufferGetBaseAddress(buf)?.assumingMemoryBound(to: UInt8.self) {
                let bw = CVPixelBufferGetWidth(buf), bh = CVPixelBufferGetHeight(buf), stride = CVPixelBufferGetBytesPerRow(buf)
                let invW = 1.0 / Double(width), invH = 1.0 / Double(height)
                for row in 0..<height {
                    let ciY = area.maxY - (Double(row) + 0.5) * invH * area.height
                    let v = min(max(1.0 - (ciY - full.minY) / full.height, 0), 0.999999)
                    let by = Int(v * Double(bh)) * stride
                    let dstRow = row * width
                    for col in 0..<width {
                        let ciX = area.minX + (Double(col) + 0.5) * invW * area.width
                        let u = min(max((ciX - full.minX) / full.width, 0), 0.999999)
                        personBytes[dstRow + col] = base[by + Int(u * Double(bw))]
                    }
                }
            }
        } else {
            let shrink = CGAffineTransform(translationX: -area.minX, y: -area.minY)
                .concatenating(CGAffineTransform(scaleX: Double(width) / area.width, y: Double(height) / area.height))
            let small = person.cropped(to: area).clampedToExtent().transformed(by: shrink, highQualityDownsample: true)
            personBytes.withUnsafeMutableBytes {
                context.render(small, toBitmap: $0.baseAddress!, rowBytes: width,
                               bounds: CGRect(x: 0, y: 0, width: width, height: height), format: .R8,
                               colorSpace: nil)
            }
        }

        // Evaluate face ovals directly on CPU — zero GPU flush.
        faceMask = [Bool](repeating: false, count: count)
        if !ovals.isEmpty {
            let invW = 1.0 / Double(width), invH = 1.0 / Double(height)
            for row in 0..<height {
                let ciY = area.maxY - (Double(row) + 0.5) * invH * area.height
                let dstRow = row * width
                for col in 0..<width {
                    let ciX = area.minX + (Double(col) + 0.5) * invW * area.width
                    let pt = CGPoint(x: ciX, y: ciY)
                    for oval in ovals where oval.value(at: pt) > 0.8 {
                        faceMask[dstRow + col] = true
                        break
                    }
                }
            }
        }
    }

    var personShare: Double {
        var hits = 0
        for b in personBytes where b > 127 { hits += 1 }
        return Double(hits) / Double(max(personBytes.count, 1))
    }

    var personWidth: Double {
        var first = -1, last = -1
        for x in 0..<width {
            var any = false
            for y in 0..<height where personBytes[y * width + x] > 127 {
                any = true; break
            }
            if any {
                if first < 0 { first = x }
                last = x
            }
        }
        guard first >= 0 else { return 0.5 }
        return Double(last - first + 1) / Double(width)
    }

    /// Starts from the face, or from any skin-like color, and settles on the skin this person shows.
    func skinColor() -> SkinColor {
        let inv255 = 1.0 / 255.0
        var body: [SIMD2<Double>] = [], head: [SIMD2<Double>] = []
        body.reserveCapacity(personBytes.count / 4)
        for i in 0..<(width * height) where personBytes[i] > 204 {
            let o = i * 4
            let r = Double(rgbBytes[o]) * inv255
            let g = Double(rgbBytes[o + 1]) * inv255
            let b = Double(rgbBytes[o + 2]) * inv255
            let y = 0.23 * r + 0.69 * g + 0.08 * b
            guard y > 0.10 && y < 0.97 else { continue }
            let lr = log(r + 0.02), lg = log(g + 0.02), lb = log(b + 0.02)
            let d = SIMD2(lr - lg, lg - lb)
            guard d.x > 0.04 && d.x < 0.95 && d.y > -0.12 && d.y < 0.9 else { continue }
            body.append(d)
            if faceMask[i] { head.append(d) }
        }
        let start = head.count > 30 ? head : body
        guard start.count > 30 else { return SkinColor(mean: SIMD2(0.28, 0.2), inverse: SIMD3(60, 0, 60)) }
        var mean = SIMD2(median(start.map(\.x)), median(start.map(\.y)))
        var color = SkinColor(mean: mean, inverse: SIMD3(70, 0, 70))
        for _ in 0..<4 {
            var sum = SIMD2<Double>(0, 0)
            var count = 0
            for d in body where distance(d, color) < 3 {
                sum += d; count += 1
            }
            guard count > 30 else { break }
            mean = sum / Double(count)
            var xx = 0.0, xy = 0.0, yy = 0.0
            for d in body where distance(d, color) < 3 {
                let e = d - mean; xx += e.x * e.x; xy += e.x * e.y; yy += e.y * e.y
            }
            let n = Double(count)
            // A floor on the spread, so a very even skin doesn't lose its blushes and shadows.
            xx = xx / n + 0.0022; xy /= n; yy = yy / n + 0.0022
            let det = xx * yy - xy * xy
            color = SkinColor(mean: mean, inverse: SIMD3(yy / det, -xy / det, xx / det))
        }
        return color
    }

    private func distance(_ d: SIMD2<Double>, _ c: SkinColor) -> Double {
        let e = d - c.mean
        return e.x * e.x * c.inverse.x + 2 * e.x * e.y * c.inverse.y + e.y * e.y * c.inverse.z
    }

    private func median(_ values: [Double]) -> Double { values.sorted()[values.count / 2] }
}
