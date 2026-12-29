import Foundation

/// What the sliders control. Zero everywhere is the untouched photo.
struct EditSettings: Equatable, Codable, Sendable {
    /// Muscle separation and veins, on body skin only. 0...1
    var definition: Double = 0
    /// Darker (-1) to lighter (1), the whole photo. The face darkens less.
    var shadows: Double = 0
    /// Black and white (-1) to vivid (1), the whole photo.
    var color: Double = 0
    /// Clears red spots, evens the tone and softens the face. 0...1
    var skin: Double = 0
    /// Crisper surroundings, everything but people. 0...1
    var scene: Double = 0
    /// Cooler (-1) to warmer (1), the whole photo.
    var warmth: Double = 0

    static let original = EditSettings()
}

/// Starting points for the sliders.
struct Look: Identifiable, Equatable, Sendable {
    let name: String
    let settings: EditSettings
    var id: String { name }

    static let all: [Look] = [
        // Measured from a hand-made edit, but with the skin kept clean.
        Look(name: "Rugged", settings: EditSettings(definition: 0.8, shadows: -0.3, color: -0.28, skin: 0.5, scene: 0.5, warmth: 0.2)),
        Look(name: "Natural", settings: EditSettings(definition: 0.35, shadows: 0, color: 0, skin: 0.4)),
        Look(name: "Defined", settings: EditSettings(definition: 0.6, shadows: 0, color: 0, skin: 0.5)),
        Look(name: "Shredded", settings: EditSettings(definition: 0.9, shadows: -0.08, color: -0.08, skin: 0.5)),
        Look(name: "Golden", settings: EditSettings(definition: 0.5, shadows: 0.08, color: 0.3, skin: 0.7)),
        Look(name: "Moody", settings: EditSettings(definition: 0.65, shadows: -0.4, color: -0.35, skin: 0.5)),
        Look(name: "Mono", settings: EditSettings(definition: 0.7, shadows: -0.15, color: -1, skin: 0.5)),
    ]

    static let standard = all[0]
}
