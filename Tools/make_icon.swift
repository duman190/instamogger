// Draws the app icon. Run from the project folder: swift Tools/make_icon.swift
import AppKit

let space = CGColorSpace(name: CGColorSpace.sRGB)!
let context = CGContext(data: nil, width: 1024, height: 1024, bitsPerComponent: 8, bytesPerRow: 0, space: space,
                        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
func color(_ r: Double, _ g: Double, _ b: Double, _ a: Double = 1) -> CGColor { CGColor(srgbRed: r, green: g, blue: b, alpha: a) }
func gradient(_ colors: [CGColor]) -> CGGradient { CGGradient(colorsSpace: space, colors: colors as CFArray, locations: nil)! }

context.drawLinearGradient(gradient([color(0.16, 0.13, 0.15), color(0.05, 0.04, 0.06)]),
                           start: CGPoint(x: 512, y: 1024), end: CGPoint(x: 512, y: 0), options: [])

// Six blocks, lit from the upper left, with the light falling off toward the bottom.
let width = 238.0, heights = [190.0, 190.0, 214.0], gap = 34.0
var top = 1024 - 178.0
for (row, height) in heights.enumerated() {
    for column in 0..<2 {
        let inset = Double(row) * 14
        let x = column == 0 ? 512 - gap / 2 - width + inset : 512 + gap / 2
        let block = CGRect(x: x, y: top - height, width: width - inset, height: height)
        let path = CGPath(roundedRect: block, cornerWidth: 64, cornerHeight: 64, transform: nil)
        let dim = 1 - Double(row) * 0.10 - Double(column) * 0.06
        context.saveGState()
        context.addPath(path); context.clip()
        context.drawLinearGradient(gradient([color(1.0 * dim, 0.80 * dim, 0.55 * dim), color(0.93 * dim, 0.50 * dim, 0.27 * dim), color(0.50 * dim, 0.19 * dim, 0.13 * dim)]),
                                   start: CGPoint(x: block.minX + 20, y: block.maxY), end: CGPoint(x: block.maxX - 30, y: block.minY - 10), options: [.drawsAfterEndLocation, .drawsBeforeStartLocation])
        context.restoreGState()
    }
    top -= height + gap
}
let png = NSBitmapImageRep(cgImage: context.makeImage()!).representation(using: .png, properties: [:])!
try png.write(to: URL(fileURLWithPath: "InstaMogger/Resources/Assets.xcassets/AppIcon.appiconset/icon.png"))
