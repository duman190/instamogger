import PhotosUI
import SwiftUI

struct EditorScreen: View {
    @Bindable var model: EditorModel
    @State private var picked: PhotosPickerItem?

    var body: some View {
        VStack(spacing: 0) {
            if model.phase == .empty {
                welcome
            } else {
                TopBarView(model: model, picked: $picked)
                PhotoViewportView(model: model)
                ControlsPanelView(model: model)
            }
        }
        .background(Color.black.ignoresSafeArea())
        .tint(.accent)
        .onChange(of: picked) { _, item in
            guard let item else { return }
            picked = nil  // so the same photo can be picked again
            model.open(item)
        }
        .alert("Something went wrong", isPresented: Binding(get: { model.problem != nil }, set: { if !$0 { model.problem = nil } })) {
            Button("OK") {}
        } message: { Text(model.problem ?? "") }
        .sensoryFeedback(.success, trigger: model.note) { _, note in note == "Saved to Photos" }
    }

    private var welcome: some View {
        VStack(spacing: 14) {
            Spacer()
            Text("InstaMogger").font(.largeTitle.bold())
            Text("Brings out muscle definition.\nLeaves your face alone.")
                .multilineTextAlignment(.center).foregroundStyle(.secondary)
            PhotosPicker(selection: $picked, matching: .images, preferredItemEncoding: .current) {
                Label("Choose a photo", systemImage: "photo").font(.headline)
                    .foregroundStyle(.black).padding(.horizontal, 24).padding(.vertical, 14)
                    .background(Color.accent, in: .capsule)
            }
            .padding(.top, 14)
            Spacer()
            Text("Photos are edited on your iPhone and never leave it.")
                .font(.footnote).foregroundStyle(.secondary).padding(.bottom, 12)
        }
        .frame(maxWidth: .infinity)
    }
}

/// Isolated top bar so 120Hz slider drags never re-evaluate PhotosPicker or Menu.
private struct TopBarView: View {
    let model: EditorModel
    @Binding var picked: PhotosPickerItem?

    var body: some View {
        HStack {
            PhotosPicker(selection: $picked, matching: .images, preferredItemEncoding: .current) {
                Label("Photos", systemImage: "photo.on.rectangle").frame(minHeight: 44)
            }
            Spacer()
            if model.saving {
                ProgressView().frame(width: 44, height: 44).accessibilityLabel("Saving")
            } else {
                Menu {
                    Button("Save photo", systemImage: "square.and.arrow.down") { save(beforeAndAfter: false) }
                    Button("Save before and after", systemImage: "rectangle.split.2x1") { save(beforeAndAfter: true) }
                } label: {
                    Text("Save").fontWeight(.semibold).foregroundStyle(.black)
                        .padding(.horizontal, 18).padding(.vertical, 8)
                        .background(Color.accent, in: .capsule).frame(minHeight: 44)
                }
                .disabled(model.phase != .ready)
            }
        }
        .padding(.horizontal, 16)
    }

    private func save(beforeAndAfter: Bool) { Task { await model.save(beforeAndAfter: beforeAndAfter) } }
}

/// Isolated GPU photo viewport with immediate Stage-1 display and zero-latency hold-to-compare.
private struct PhotoViewportView: View {
    let model: EditorModel
    @State private var comparing = false

    var body: some View {
        let hasPhoto = model.livePreview != nil || model.original != nil || model.edited != nil
        ZStack {
            if hasPhoto {
                ZoomView(
                    preview: model.livePreview,
                    fallback: comparing ? model.original : (model.edited ?? model.original),
                    settings: model.settings,
                    photoNumber: model.photoNumber,
                    comparing: $comparing
                )
                .accessibilityElement()
                .accessibilityLabel(comparing ? "Original photo" : "Edited photo")
                .accessibilityHint("Hold to see the original")
            }
            if model.phase == .opening && !hasPhoto {
                ProgressView("Finding face and muscles").padding(20).background(.ultraThinMaterial, in: .rect(cornerRadius: 14))
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .clipped()
        .overlay(alignment: .bottom) {
            if comparing {
                statusPill(text: "Original", spinning: false)
            } else if model.phase == .opening && hasPhoto {
                statusPill(text: "Finding face and muscles", spinning: true)
            } else if let text = model.note {
                statusPill(text: text, spinning: false)
            }
        }
    }

    private func statusPill(text: String, spinning: Bool) -> some View {
        HStack(spacing: 8) {
            if spinning { ProgressView().controlSize(.small) }
            Text(text).font(.footnote.weight(.semibold))
        }
        .padding(.horizontal, 12).padding(.vertical, 7)
        .background(.ultraThinMaterial, in: .capsule)
        .padding(10)
        .allowsHitTesting(false)
    }
}

/// Isolated controls container separating Look strip and Sliders.
private struct ControlsPanelView: View {
    @Bindable var model: EditorModel

    var body: some View {
        VStack(spacing: 10) {
            LookStripView(
                thumbnails: model.thumbnails,
                selectedLookName: model.look?.name,
                onSelect: { model.settings = $0.settings }
            )
            VStack(spacing: 0) {
                EditSlider(name: "Definition", value: $model.settings.definition, range: 0...1)
                EditSlider(name: "Shadows", value: $model.settings.shadows, range: -1...1, low: "darker", high: "lighter")
                EditSlider(name: "Color", value: $model.settings.color, range: -1...1, low: "muted", high: "vivid")
                EditSlider(name: "Warmth", value: $model.settings.warmth, range: -1...1, low: "cooler", high: "warmer")
                EditSlider(name: "Skin", value: $model.settings.skin, range: 0...1)
                EditSlider(name: "Scene", value: $model.settings.scene, range: 0...1)
            }
            .padding(.horizontal, 16)
        }
        .padding(.top, 12).padding(.bottom, 4)
        .disabled(model.phase != .ready)
    }
}

private struct LookStripView: View {
    let thumbnails: [String: CGImage]
    let selectedLookName: String?
    let onSelect: (Look) -> Void

    var body: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 10) {
                ForEach(Look.all) { look in
                    LookButton(
                        look: look,
                        picture: thumbnails[look.name],
                        selected: selectedLookName == look.name,
                        action: { onSelect(look) }
                    )
                    .equatable()
                }
            }
            .padding(.horizontal, 16)
        }
        .sensoryFeedback(.selection, trigger: selectedLookName) { _, name in name != nil }
    }
}

private struct LookButton: View, Equatable {
    let look: Look
    let picture: CGImage?
    let selected: Bool
    let action: () -> Void

    static func == (lhs: LookButton, rhs: LookButton) -> Bool {
        lhs.look == rhs.look &&
        lhs.selected == rhs.selected &&
        lhs.picture.map(ObjectIdentifier.init) == rhs.picture.map(ObjectIdentifier.init)
    }

    var body: some View {
        Button(action: action) {
            VStack(spacing: 5) {
                ZStack {
                    Color.white.opacity(0.08)
                    if let picture { Image(decorative: picture, scale: 1).resizable().scaledToFill() }
                }
                .frame(width: 62, height: 62).clipShape(.rect(cornerRadius: 10))
                .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(selected ? Color.accent : .clear, lineWidth: 2.5) }
                Text(look.name).font(.caption).foregroundStyle(selected ? Color.accent : .secondary)
            }
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

extension Color {
    static let accent = Color(red: 1, green: 0.72, blue: 0.42)
}

extension ShapeStyle where Self == Color {
    static var accent: Color { Color.accent }
}
