import CoreImage
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import InstaMogger

/// Runs the editor on a drawn body: skin with soft bands of shade as muscles, an oval face, a blue wall behind.
final class InstaMoggerTests: XCTestCase {
    private let context = PhotoEditor.makeContext()
    private let size = CGSize(width: 600, height: 800)
    private let bodyArea = CGRect(x: 200, y: 200, width: 200, height: 220)
    private let faceArea = CGRect(x: 265, y: 610, width: 70, height: 80)
    private let wall = CGRect(x: 10, y: 10, width: 60, height: 700)

    private func draw(_ size: CGSize? = nil, spot: CGPoint? = nil, spotColor: SIMD3<Double> = SIMD3(0.74, 0.42, 0.36)) -> CIImage {
        let size = size ?? self.size
        let w = Int(size.width), h = Int(size.height), scale = size.width / self.size.width
        var bytes = [UInt8](repeating: 255, count: w * h * 4)
        for row in 0..<h {
            for x in 0..<w {
                let p = CGPoint(x: Double(x) / scale, y: Double(h - 1 - row) / scale)
                var c = SIMD3(0.35, 0.5, 0.75)
                if isBody(p) || isFace(p) {
                    let shade = 1 + 0.06 * sin(p.y / 45 * 2 * .pi)
                    c = SIMD3(0.76, 0.57, 0.47) * shade
                    if let spot, hypot(p.x - spot.x, p.y - spot.y) < 3 { c = spotColor }
                }
                let i = (row * w + x) * 4
                bytes[i] = UInt8(c.x * 255); bytes[i + 1] = UInt8(c.y * 255); bytes[i + 2] = UInt8(c.z * 255)
            }
        }
        return CIImage(bitmapData: Data(bytes), bytesPerRow: w * 4, size: size, format: .RGBA8, colorSpace: PhotoEditor.space)
    }

    private func isBody(_ p: CGPoint) -> Bool { p.x > 120 && p.x < 480 && p.y < 560 }
    private func isFace(_ p: CGPoint) -> Bool { hypot((p.x - 300) / 70, (p.y - 650) / 95) < 1 }

    private var map: BodyMap {
        let frame = CGRect(origin: .zero, size: size), white = CIImage(color: .white)
        let black = CIImage(color: .black).cropped(to: frame)
        let person = white.cropped(to: CGRect(x: 120, y: 0, width: 360, height: 560)).composited(over: black)
        let face = white.cropped(to: CGRect(x: 225, y: 565, width: 150, height: 190)).composited(over: black)
        let whole = face.applyingFilter("CIMaximumCompositing", parameters: [kCIInputBackgroundImageKey: person])
        let skin = SkinColor(mean: SIMD2(log(0.78 / 0.59), log(0.59 / 0.49)), inverse: SIMD3(400, 0, 400))
        return BodyMap(person: whole, face: face, faceCount: 1, shoulderWidth: 0.6, skin: skin, foundPerson: true)
    }

    private func editor(_ photo: CIImage, bake: Bool = false) -> PhotoEditor {
        PhotoEditor(photo: photo, map: map.resized(to: photo.extent.size), context: context, bake: bake)
    }

    private func pixels(_ image: CIImage, _ area: CGRect) -> [SIMD3<Double>] {
        let w = Int(area.width), h = Int(area.height)
        var values = [Float](repeating: 0, count: w * h * 4)
        values.withUnsafeMutableBytes {
            context.render(image, toBitmap: $0.baseAddress!, rowBytes: w * 16, bounds: area, format: .RGBAf, colorSpace: PhotoEditor.space)
        }
        return (0..<(w * h)).map { SIMD3(Double(values[$0 * 4]), Double(values[$0 * 4 + 1]), Double(values[$0 * 4 + 2])) }
    }

    private func contrast(_ image: CIImage, _ area: CGRect) -> Double {
        let red = pixels(image, area).map(\.x), mean = red.reduce(0, +) / Double(red.count)
        return (red.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(red.count)).squareRoot() / mean
    }

    private func brightness(_ image: CIImage, _ area: CGRect) -> Double {
        let all = pixels(image, area)
        return all.reduce(0) { $0 + $1.x * 0.23 + $1.y * 0.69 + $1.z * 0.08 } / Double(all.count)
    }

    func testDefinitionDeepensMusclesAndLeavesTheFace() {
        let photo = draw(), result = editor(photo).edited(EditSettings(definition: 1))
        XCTAssertGreaterThan(contrast(result, bodyArea) / contrast(photo, bodyArea), 1.25)
        XCTAssertEqual(contrast(result, faceArea) / contrast(photo, faceArea), 1, accuracy: 0.04)
    }

    /// Too much broad shading looks airbrushed. On two real photos this setting raises it 1.1 and 1.3 times (Instagram's
    /// Structure: 1.2). The drawn body's shading is far fainter, and faint shading grows most, so the limit is higher here.
    /// Definition alone: Shadows adds contrast too.
    func testDefinitionStaysBelievableInTheDefaultLook() {
        let photo = draw(), result = editor(photo).edited(EditSettings(definition: Look.standard.settings.definition))
        let gain = contrast(result, bodyArea) / contrast(photo, bodyArea)
        XCTAssertGreaterThan(gain, 1.08)
        XCTAssertLessThan(gain, 2)
    }

    func testDefinitionAndSkinLeaveTheBackground() {
        let photo = draw(), result = editor(photo).edited(EditSettings(definition: 1, skin: 1))
        for (a, b) in zip(pixels(photo, wall), pixels(result, wall)) {
            XCTAssertLessThan(max(abs(a.x - b.x), abs(a.y - b.y), abs(a.z - b.z)), 0.01)
        }
    }

    func testSkinClearsARedSpotButKeepsAMole() {
        let point = CGPoint(x: 300, y: 300), middle = CGRect(x: 299, y: 299, width: 2, height: 2)
        func redness(_ image: CIImage) -> Double { let c = pixels(image, middle)[0]; return log(c.x / c.y) }
        let clear = redness(draw())
        let photo = draw(spot: point), result = editor(photo).edited(EditSettings(skin: 1))
        XCTAssertLessThan(redness(result) - redness(editor(draw()).edited(EditSettings(skin: 1))), (redness(photo) - clear) * 0.45)

        let mole = draw(spot: point, spotColor: SIMD3(0.36, 0.25, 0.20))
        let kept = editor(mole).edited(EditSettings(skin: 1))
        XCTAssertLessThan(brightness(kept, middle), brightness(photo, bodyArea) * 0.8)
    }

    func testShadowsAndColor() {
        let photo = draw(), edit = editor(photo)
        XCTAssertLessThan(brightness(edit.edited(EditSettings(shadows: -0.6)), bodyArea), brightness(photo, bodyArea) - 0.05)
        XCTAssertGreaterThan(brightness(edit.edited(EditSettings(shadows: 0.6)), bodyArea), brightness(photo, bodyArea) + 0.05)
        // The face darkens less than the body.
        let dark = edit.edited(EditSettings(shadows: -0.6))
        XCTAssertGreaterThan(brightness(dark, faceArea) / brightness(photo, faceArea), brightness(dark, bodyArea) / brightness(photo, bodyArea) + 0.03)
        for c in pixels(edit.edited(EditSettings(color: -1)), wall) { XCTAssertEqual(c.x, c.z, accuracy: 0.01) }
    }

    /// What you save must look like what you saw.
    func testFullSizeMatchesThePreview() {
        let settings = Look.all[2].settings
        let small = editor(draw()).edited(settings)
        let large = editor(draw(CGSize(width: 1800, height: 2400))).edited(settings)
        let shrunk = PhotoEditor.shrink(large, to: 800)
        XCTAssertEqual(contrast(small, bodyArea), contrast(shrunk, bodyArea), accuracy: 0.01)
        XCTAssertEqual(brightness(small, bodyArea), brightness(shrunk, bodyArea), accuracy: 0.01)
    }

    /// The preview keeps its layers, the saved photo computes them in one go. Both must give the same picture.
    /// Core Image once mixed up two kernels here, and only one of the two was wrong.
    func testPreviewAndSavedPhotoAgree() {
        let photo = draw(), frame = CGRect(origin: .zero, size: size)
        let preview = editor(photo, bake: true), saved = editor(photo)
        for settings in Look.all.map(\.settings) + [EditSettings(definition: 1, skin: 1, scene: 1, warmth: 1)] {
            let worst = zip(pixels(preview.edited(settings), frame), pixels(saved.edited(settings), frame))
                .map { max(abs($0.x - $1.x), abs($0.y - $1.y), abs($0.z - $1.z)) }.max()!
            XCTAssertLessThan(worst, 0.02)
        }
    }

    func testSceneSharpensTheSurroundingsOnly() {
        // Rocks: a pattern on the wall, well away from the body.
        let rocks = CIFilter(name: "CICheckerboardGenerator", parameters: ["inputWidth": 6, "inputColor0": CIColor(red: 0.45, green: 0.45, blue: 0.45), "inputColor1": CIColor(red: 0.55, green: 0.55, blue: 0.55)])!
            .outputImage!.cropped(to: wall)
        let photo = rocks.composited(over: draw())
        let middle = wall.insetBy(dx: 15, dy: 200)
        let before = contrast(photo, middle)
        for bake in [false, true] {
            let result = editor(photo, bake: bake).edited(EditSettings(scene: 1))
            XCTAssertGreaterThan(contrast(result, middle) / before, 1.3)
            for (a, b) in zip(pixels(photo, bodyArea), pixels(result, bodyArea)) { XCTAssertEqual(a.x, b.x, accuracy: 0.01) }
        }
    }

    func testWarmthTradesBlueForRed() {
        let photo = draw(), warm = editor(photo).edited(EditSettings(warmth: 0.5))
        let a = pixels(photo, wall)[0], b = pixels(warm, wall)[0]
        XCTAssertGreaterThan(b.x, a.x); XCTAssertLessThan(b.z, a.z)
        XCTAssertEqual(brightness(warm, wall), brightness(photo, wall), accuracy: 0.02)
    }

    func testCloseUpOutlineLandsWhereItWasSeen() {
        let whole = CIImage(color: .black).cropped(to: CGRect(origin: .zero, size: size))
        func red(_ image: CIImage, _ x: Double, _ y: Double) -> Double { pixels(image, CGRect(x: x, y: y, width: 1, height: 1))[0].x }
        // In the middle of the photo: solid inside, fading at the edges, nothing outside.
        let middle = CGRect(x: 200, y: 300, width: 200, height: 200)
        let inside = BodyMapper.place(CIImage(color: .white).cropped(to: middle), in: middle, over: whole)
        XCTAssertEqual(inside.extent, whole.extent)
        XCTAssertGreaterThan(red(inside, 300, 400), 0.98)
        XCTAssertGreaterThan(red(inside, 225, 400), 0.9)
        XCTAssertLessThan(red(inside, 201, 400), 0.1)
        XCTAssertLessThan(red(inside, 190, 400), 0.01)
        // In the photo's corner there is no fade along the photo's own edges.
        let corner = CGRect(x: 0, y: 0, width: 200, height: 200)
        let cut = BodyMapper.place(CIImage(color: .white).cropped(to: corner), in: corner, over: whole)
        XCTAssertGreaterThan(red(cut, 0, 100), 0.98)
        XCTAssertGreaterThan(red(cut, 100, 0), 0.98)
        XCTAssertLessThan(red(cut, 198, 100), 0.1)
    }

    func testCloseUpHoldsTheWholePersonAndStaysInThePhoto() {
        let full = CGRect(x: 0, y: 0, width: 1125, height: 2000)
        let person = Figure(neck: CGPoint(x: 570, y: 680), hip: nil, shoulder: 148, joints: [CGPoint(x: 480, y: 480), CGPoint(x: 660, y: 480)])
        XCTAssertTrue(person.box.contains(person.torso))
        XCTAssertTrue(person.surroundings(in: full, room: 1.25).contains(person.box))
        let edge = Figure(neck: CGPoint(x: 20, y: 200), hip: nil, shoulder: 100, joints: [])
        XCTAssertTrue(full.contains(edge.surroundings(in: full, room: 1.8)))
        XCTAssertTrue(person.isSame(as: Figure(neck: CGPoint(x: 590, y: 690), hip: nil, shoulder: 140, joints: [])))
        XCTAssertFalse(person.isSame(as: edge))
    }

    func testCloserLookCoversThePhoto() {
        let full = CGRect(x: 0, y: 0, width: 1125, height: 2000), parts = BodyMapper.parts(of: full)
        XCTAssertEqual(parts.reduce(CGRect.null) { $0.union($1) }, full)
        // Anyone up to a quarter of the photo is whole in at least one part.
        for x in stride(from: 0.0, through: 843, by: 50) {
            for y in stride(from: 0.0, through: 1500, by: 50) {
                XCTAssertTrue(parts.contains { $0.contains(CGRect(x: x, y: y, width: 280, height: 498)) }, "\(x), \(y)")
            }
        }
    }

    func testExportKeepsSizeDateAndTurnsUpright() async throws {
        let data = NSMutableData()
        let out = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil)!
        // Stored sideways, as an iPhone does.
        let sideways = context.createCGImage(draw().oriented(.left), from: draw().oriented(.left).extent)!
        CGImageDestinationAddImage(out, sideways, [
            kCGImagePropertyOrientation: 6,
            kCGImagePropertyExifDictionary: [kCGImagePropertyExifDateTimeOriginal: "2026:01:02 03:04:05"],
            kCGImagePropertyMakerAppleDictionary: ["17": "LIVE-PHOTO-UUID-TEST"],
        ] as CFDictionary)
        CGImageDestinationFinalize(out)

        let engine = PhotoEngine()
        _ = try await engine.open(data as Data)
        for pair in [false, true] {
            let file = try await engine.export(Look.standard.settings, beforeAndAfter: pair)
            let saved = CGImageSourceCreateWithData(file as CFData, nil)!
            let info = CGImageSourceCopyPropertiesAtIndex(saved, 0, nil) as! [CFString: Any]
            XCTAssertEqual(info[kCGImagePropertyPixelHeight] as? Int, 800)
            XCTAssertEqual(info[kCGImagePropertyPixelWidth] as? Int, pair ? 1207 : 600)
            XCTAssertEqual(info[kCGImagePropertyOrientation] as? Int ?? 1, 1)
            XCTAssertNil(info[kCGImagePropertyMakerAppleDictionary])
            let exif = info[kCGImagePropertyExifDictionary] as? [CFString: Any]
            XCTAssertEqual(exif?[kCGImagePropertyExifDateTimeOriginal] as? String, "2026:01:02 03:04:05")
        }
    }

    func testUnreadableFileIsReported() async {
        do { _ = try await PhotoEngine().open(Data([1, 2, 3])); XCTFail("should throw") } catch { XCTAssertEqual(error as? EditError, .unreadable) }
    }

    func testReadPreviewRespectsOrientationAndMaxSide() throws {
        let data = NSMutableData()
        let out = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil)!
        let sideways = context.createCGImage(draw().oriented(.left), from: draw().oriented(.left).extent)!
        CGImageDestinationAddImage(out, sideways, [kCGImagePropertyOrientation: 6] as CFDictionary)
        CGImageDestinationFinalize(out)

        // Should rotate upright without upscaling beyond 600x800.
        let full = try PhotoEditor.readPreview(data as Data, maxSide: 2000)
        XCTAssertEqual(full.width, 600)
        XCTAssertEqual(full.height, 800)

        // Should cap longer side at maxSide while keeping upright orientation.
        let small = try PhotoEditor.readPreview(data as Data, maxSide: 400)
        XCTAssertEqual(small.width, 300)
        XCTAssertEqual(small.height, 400)
    }

    func testMetalBakedThumbnailsAndLivePreview() async throws {
        let data = NSMutableData()
        let out = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil)!
        let cg = context.createCGImage(draw(), from: CGRect(origin: .zero, size: size))!
        CGImageDestinationAddImage(out, cg, nil)
        CGImageDestinationFinalize(out)

        let decoded = try PhotoEngine.decode(data as Data)
        XCTAssertEqual(decoded.cgImage.width, 600)
        XCTAssertEqual(decoded.cgImage.height, 800)
        XCTAssertNotNil(decoded.livePreview)
        XCTAssertNil(decoded.livePreview?.baked)

        let opened = try await PhotoEngine().prepare(decoded)
        XCTAssertNotNil(opened.livePreview?.baked)
        XCTAssertEqual(opened.thumbnails.count, Look.all.count)
        for look in Look.all {
            let thumb = try XCTUnwrap(opened.thumbnails[look.name])
            XCTAssertLessThanOrEqual(max(thumb.width, thumb.height), 220)
            XCTAssertGreaterThan(min(thumb.width, thumb.height), 100)
        }
    }

    /// Exercises the fast Metal coarse-layer export path (> 2048px) and ensures it matches the preview.
    func testLargeFullSizeExportMatchesPreview() {
        let settings = Look.all[2].settings
        let small = editor(draw(), bake: true).edited(settings)
        let large = editor(draw(CGSize(width: 2100, height: 2800)), bake: false).edited(settings)
        let shrunk = PhotoEditor.shrink(large, to: 800)
        XCTAssertEqual(contrast(small, bodyArea), contrast(shrunk, bodyArea), accuracy: 0.015)
        XCTAssertEqual(brightness(small, bodyArea), brightness(shrunk, bodyArea), accuracy: 0.015)
    }

    /// Exercises PhotoEngine open + HEIC export on a 12MP rotated iPhone-sized HEIC (the coarse Metal export path).
    func testLargeHEICExportThroughEngine() async throws {
        let large = draw(CGSize(width: 3024, height: 4032))
        let data = NSMutableData()
        let out = CGImageDestinationCreateWithData(data, UTType.heic.identifier as CFString, 1, nil)!
        let sideways = context.createCGImage(large.oriented(.left), from: large.oriented(.left).extent)!
        CGImageDestinationAddImage(out, sideways, [
            kCGImagePropertyOrientation: 6,
            kCGImagePropertyExifDictionary: [kCGImagePropertyExifDateTimeOriginal: "2026:01:02 03:04:05"],
        ] as CFDictionary)
        XCTAssertTrue(CGImageDestinationFinalize(out))

        let engine = PhotoEngine()
        let decoded = try PhotoEngine.decode(data as Data)
        _ = try await engine.prepare(decoded)
        let file = try await engine.export(Look.standard.settings, beforeAndAfter: false)
        let saved = try XCTUnwrap(CGImageSourceCreateWithData(file as CFData, nil))
        let info = try XCTUnwrap(CGImageSourceCopyPropertiesAtIndex(saved, 0, nil) as? [CFString: Any])
        XCTAssertEqual(info[kCGImagePropertyPixelWidth] as? Int, 3024)
        XCTAssertEqual(info[kCGImagePropertyPixelHeight] as? Int, 4032)
        XCTAssertEqual(info[kCGImagePropertyOrientation] as? Int ?? 1, 1)

        // Verify pixels are not blank/corrupted.
        let decodedOut = try XCTUnwrap(CGImageSourceCreateImageAtIndex(saved, 0, nil))
        let outCI = CIImage(cgImage: decodedOut)
        let bodyB = brightness(outCI, CGRect(x: 1000, y: 1000, width: 200, height: 200))
        XCTAssertGreaterThan(bodyB, 0.2, "Exported HEIC should not be black!")

        let pairFile = try await engine.export(Look.standard.settings, beforeAndAfter: true)
        let pairSaved = try XCTUnwrap(CGImageSourceCreateWithData(pairFile as CFData, nil))
        let pairInfo = try XCTUnwrap(CGImageSourceCopyPropertiesAtIndex(pairSaved, 0, nil) as? [CFString: Any])
        XCTAssertEqual(pairInfo[kCGImagePropertyPixelWidth] as? Int, 6084)
        XCTAssertEqual(pairInfo[kCGImagePropertyPixelHeight] as? Int, 4032)
    }
}
