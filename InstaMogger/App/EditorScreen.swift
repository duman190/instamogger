import PhotosUI
import SwiftUI

struct EditorScreen: View {
    @Bindable var model: EditorModel
    @State private var picked: PhotosPickerItem?
    @State private var comparing = false

    var body: some View {
        VStack(spacing: 0) {
            if model.phase == .empty {
                welcome
            } else {
                topBar
                photo
                controls
            }
        }
        .background(Color.black.ignoresSafeArea())
        .tint(.accent)
        .onChange(of: picked) { _, item in
            guard let item else { return }
            picked = nil  // so the same photo can be picked again
            Task { await model.open(item) }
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

    private var topBar: some View {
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

    private var photo: some View {
        ZStack {
            if let picture = comparing ? model.original : model.edited {
                ZoomView(picture: picture, photoNumber: model.photoNumber, comparing: $comparing)
                    .accessibilityElement()
                    .accessibilityLabel(comparing ? "Original photo" : "Edited photo")
                    .accessibilityHint("Hold to see the original")
            }
            if model.phase == .opening {
                ProgressView("Finding face and muscles").padding(20).background(.ultraThinMaterial, in: .rect(cornerRadius: 14))
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .clipped()
        .overlay(alignment: .bottom) {
            if let text = comparing ? "Original" : model.note {
                Text(text).font(.footnote.weight(.semibold)).padding(.horizontal, 12).padding(.vertical, 7)
                    .background(.ultraThinMaterial, in: .capsule).padding(10).allowsHitTesting(false)
            }
        }
    }

    private var controls: some View {
        VStack(spacing: 10) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 10) {
                    ForEach(Look.all) { look in
                        LookButton(look: look, picture: model.thumbnails[look.name], selected: model.look == look) {
                            model.settings = look.settings
                        }
                    }
                }
                .padding(.horizontal, 16)
            }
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

    private func save(beforeAndAfter: Bool) { Task { await model.save(beforeAndAfter: beforeAndAfter) } }
}

private struct LookButton: View {
    let look: Look
    let picture: CGImage?
    let selected: Bool
    let action: () -> Void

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
