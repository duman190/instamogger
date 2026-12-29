import SwiftUI

/// A slider that fills from zero, so a two-way control shows which way it leans. Double-tap for zero.
struct EditSlider: View {
    let name: String
    @Binding var value: Double
    let range: ClosedRange<Double>
    var low = ""
    var high = ""
    @State private var start: Double?
    @Environment(\.isEnabled) private var enabled

    private var dragging: Bool { start != nil }
    private var number: Int { Int((value * 100).rounded()) }
    private var words: String {
        let side = value < 0 ? low : high
        return number == 0 || side.isEmpty ? "\(number)" : "\(abs(number)) \(side)"
    }

    var body: some View {
        HStack(spacing: 12) {
            Text(name).font(.subheadline).frame(width: 74, alignment: .leading)
            GeometryReader { space in
                let knob = 22.0, travel = max(1, space.size.width - knob)
                let position = share(value) * travel, zero = share(0) * travel
                ZStack(alignment: .leading) {
                    Capsule().fill(.white.opacity(0.16)).frame(height: 4)
                    Capsule().fill(Color.accent).frame(width: abs(position - zero), height: 4)
                        .offset(x: min(position, zero) + knob / 2)
                    if range.lowerBound < 0 {
                        Capsule().fill(.white.opacity(0.5)).frame(width: 2, height: 10).offset(x: zero + knob / 2 - 1)
                    }
                    Circle().fill(.white).frame(width: knob, height: knob)
                        .scaleEffect(dragging ? 1.18 : 1.0)
                        .animation(.snappy(duration: 0.12), value: dragging)
                        .offset(x: position)
                }
                .frame(maxHeight: .infinity)
                .contentShape(.rect)
                .gesture(
                    DragGesture(minimumDistance: 2)
                        .onChanged { drag in
                            let from = start ?? value
                            if start == nil { start = from }
                            move(to: from + drag.translation.width / travel * (range.upperBound - range.lowerBound))
                        }
                        .onEnded { _ in start = nil }
                )
                .onTapGesture(count: 2) { if value != 0 { value = 0 } }
            }
            .frame(height: 35)
            Text("\(number)").font(.subheadline.monospacedDigit()).foregroundStyle(.secondary).frame(width: 40, alignment: .trailing)
        }
        .opacity(enabled ? 1 : 0.4)
        .sensoryFeedback(.selection, trigger: value == 0)
        .accessibilityElement()
        .accessibilityLabel(name)
        .accessibilityValue(words)
        .accessibilityAdjustableAction { direction in
            switch direction {
            case .increment: move(to: value + 0.1)
            case .decrement: move(to: value - 0.1)
            @unknown default: break
            }
        }
    }

    private func share(_ v: Double) -> Double { (v - range.lowerBound) / (range.upperBound - range.lowerBound) }

    private func move(to v: Double) {
        let rounded = (min(max(v, range.lowerBound), range.upperBound) * 100).rounded() / 100
        // Two-way sliders catch at zero.
        let next = range.lowerBound < 0 && abs(rounded) < 0.04 ? 0 : rounded
        if next != value { value = next }
    }
}
