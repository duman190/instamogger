// Renders looks on the Mac with the app's own engine. See Tools/looks.sh.
import CoreImage
import Foundation
import ImageIO
import UniformTypeIdentifiers

@main struct Looks {
    static func main() throws {
        let arguments = CommandLine.arguments
        guard arguments.count >= 3 else { print("usage: looks <photo> <output folder> [name=definition,shadows,color,skin,scene,warmth ...]"); return }
        let input = URL(fileURLWithPath: arguments[1]), output = URL(fileURLWithPath: arguments[2])
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let photo = PhotoEditor.shrink(try PhotoEditor.read(Data(contentsOf: input)), to: 2400)
        let context = PhotoEditor.makeContext()
        let start = Date()
        let map = try BodyMapper.map(photo, context: context)
        print("person \(map.foundPerson), faces \(map.faceCount), shoulders \(map.shoulderWidth), skin \(map.skin.mean), \(Date().timeIntervalSince(start)) s")
        let editor = PhotoEditor(photo: photo, map: map, context: context, bake: true)

        var looks = Look.all
        if arguments.count > 3 {
            looks = arguments.dropFirst(3).map { text in
                let parts = text.split(separator: "="), v = parts[1].split(separator: ",").map { Double($0)! }
                return Look(name: String(parts[0]), settings: EditSettings(definition: v[0], shadows: v[1], color: v[2], skin: v[3],
                                                                          scene: v.count > 4 ? v[4] : 0, warmth: v.count > 5 ? v[5] : 0))
            }
        }
        func write(_ image: CIImage, _ name: String) throws {
            try context.writeJPEGRepresentation(of: image, to: output.appendingPathComponent(name + ".jpg"), colorSpace: PhotoEditor.space,
                                                options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.95])
        }
        try write(photo, "Original")
        try write(editor.maskImage, "mask")
        for look in looks {
            let start = Date()
            try write(editor.edited(look.settings), look.name)
            print(look.name, Date().timeIntervalSince(start))
        }
    }
}
