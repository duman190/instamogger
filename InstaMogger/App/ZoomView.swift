import Metal
import QuartzCore
import SwiftUI
import UIKit

/// The photo, rendered directly on the GPU via CAMetalLayer with zero CPU readback.
/// Pinch or double-tap to zoom, hold to see the original.
struct ZoomView: UIViewRepresentable {
    let preview: LivePreview?
    let fallback: CGImage?
    let settings: EditSettings
    let photoNumber: Int
    @Binding var comparing: Bool

    func makeUIView(context: Context) -> ZoomScrollView {
        let view = ZoomScrollView()
        view.delegate = context.coordinator
        let hold = UILongPressGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.hold))
        hold.minimumPressDuration = 0.14
        view.addGestureRecognizer(hold)
        let double = UITapGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.zoom))
        double.numberOfTapsRequired = 2
        view.addGestureRecognizer(double)
        return view
    }

    func updateUIView(_ view: ZoomScrollView, context: Context) {
        context.coordinator.parent = self
        let size = preview?.size ?? fallback.map { CGSize(width: $0.width, height: $0.height) } ?? .zero
        view.updateContent(preview: preview, fallback: fallback, size: size,
                           settings: settings, showOriginal: comparing)
        if context.coordinator.photoNumber != photoNumber {
            context.coordinator.photoNumber = photoNumber
            view.resetZoom()
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator(parent: self) }

    final class Coordinator: NSObject, UIScrollViewDelegate {
        var parent: ZoomView
        var photoNumber = -1

        init(parent: ZoomView) { self.parent = parent }

        func viewForZooming(in view: UIScrollView) -> UIView? { (view as? ZoomScrollView)?.photoView }
        func scrollViewDidZoom(_ view: UIScrollView) { (view as? ZoomScrollView)?.center() }

        @objc func hold(_ gesture: UILongPressGestureRecognizer) {
            guard let view = gesture.view as? ZoomScrollView else { return }
            switch gesture.state {
            case .began:
                // Flip the GPU frame immediately inside the gesture callback for zero-latency compare.
                view.photoView.setShowOriginal(true)
                parent.comparing = true
            case .ended, .cancelled, .failed:
                view.photoView.setShowOriginal(false)
                parent.comparing = false
            default: break
            }
        }

        @objc func zoom(_ gesture: UITapGestureRecognizer) {
            guard let view = gesture.view as? ZoomScrollView else { return }
            guard view.zoomScale == 1 else { return view.setZoomScale(1, animated: true) }
            let point = gesture.location(in: view.photoView)
            let size = CGSize(width: view.bounds.width / 2.5, height: view.bounds.height / 2.5)
            view.zoom(to: CGRect(x: point.x - size.width / 2, y: point.y - size.height / 2,
                                 width: size.width, height: size.height), animated: true)
        }
    }
}

/// Hosts a CAMetalLayer that draws directly from the 4 GPU-resident baked maps at 120fps.
final class MetalPhotoView: UIView {
    override class var layerClass: AnyClass { CAMetalLayer.self }
    private var metalLayer: CAMetalLayer { layer as! CAMetalLayer }

    private var fallbackView: UIImageView?
    private var preview: LivePreview?
    private var settings: EditSettings = .original
    private var showOriginal = false

    private struct RenderKey: Equatable {
        let previewID: ObjectIdentifier
        let settings: EditSettings
        let showOriginal: Bool
        let width: Int
        let height: Int
    }

    private var lastRendered: RenderKey?
    private var inFlight = 0
    private var needsRedraw = false
    private var foregroundObserver: NSObjectProtocol?

    override init(frame: CGRect) {
        super.init(frame: frame)
        isOpaque = true
        backgroundColor = .black
        metalLayer.pixelFormat = .bgra8Unorm
        metalLayer.colorspace = PhotoEditor.space
        metalLayer.framebufferOnly = true
        metalLayer.presentsWithTransaction = false
        metalLayer.maximumDrawableCount = 3

        foregroundObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.willEnterForegroundNotification, object: nil, queue: .main
        ) { [weak self] _ in
            self?.lastRendered = nil
            self?.renderIfNeeded()
        }
    }

    required init?(coder: NSCoder) { fatalError("not used") }

    deinit {
        if let foregroundObserver { NotificationCenter.default.removeObserver(foregroundObserver) }
    }

    func update(preview: LivePreview?, fallback: CGImage?, settings: EditSettings, showOriginal: Bool) {
        self.preview = preview
        self.settings = settings
        self.showOriginal = showOriginal

        if let preview {
            fallbackView?.isHidden = true
            if metalLayer.device == nil { metalLayer.device = preview.runtime.device }
            if metalLayer.drawableSize != preview.size { metalLayer.drawableSize = preview.size }
            renderIfNeeded()
        } else if let fallback {
            let iv = fallbackView ?? {
                let v = UIImageView(frame: bounds)
                v.autoresizingMask = [.flexibleWidth, .flexibleHeight]
                v.contentMode = .scaleToFill
                addSubview(v)
                fallbackView = v
                return v
            }()
            iv.isHidden = false
            iv.image = UIImage(cgImage: fallback)
        }
    }

    func setShowOriginal(_ value: Bool) {
        guard showOriginal != value else { return }
        showOriginal = value
        renderIfNeeded()
    }

    override func didMoveToWindow() {
        super.didMoveToWindow()
        if window != nil { renderIfNeeded() }
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        if window != nil && bounds.width > 0 && bounds.height > 0 && (needsRedraw || lastRendered == nil) {
            renderIfNeeded()
        }
    }

    private func renderIfNeeded() {
        guard let preview else { return }
        let w = Int(preview.size.width), h = Int(preview.size.height)
        guard w > 0, h > 0 else { return }
        let key = RenderKey(previewID: ObjectIdentifier(preview), settings: settings,
                            showOriginal: showOriginal, width: w, height: h)
        if key == lastRendered && !needsRedraw { return }
        guard window != nil, bounds.width > 0, bounds.height > 0 else {
            needsRedraw = true
            return
        }
        // Keep at most 2 command buffers in flight so nextDrawable() never stalls the main thread.
        guard inFlight < 2 else {
            needsRedraw = true
            return
        }
        guard let drawable = metalLayer.nextDrawable(),
              let cb = preview.runtime.queue.makeCommandBuffer() else {
            needsRedraw = true
            return
        }

        lastRendered = key
        needsRedraw = false
        inFlight += 1

        preview.runtime.encodeDisplay(preview: preview, settings: settings,
                                      showOriginal: showOriginal,
                                      to: drawable.texture, commandBuffer: cb)
        cb.present(drawable)
        cb.addCompletedHandler { [weak self] _ in
            DispatchQueue.main.async { self?.onFrameComplete() }
        }
        cb.commit()
    }

    private func onFrameComplete() {
        inFlight = max(0, inFlight - 1)
        if needsRedraw { renderIfNeeded() }
    }
}

final class ZoomScrollView: UIScrollView {
    let photoView = MetalPhotoView()
    private var contentPixelSize = CGSize.zero
    private var laidOut = CGSize.zero

    override init(frame: CGRect) {
        super.init(frame: frame)
        maximumZoomScale = 5
        showsVerticalScrollIndicator = false
        showsHorizontalScrollIndicator = false
        contentInsetAdjustmentBehavior = .never
        addSubview(photoView)
    }

    required init?(coder: NSCoder) { fatalError("not used") }

    func updateContent(preview: LivePreview?, fallback: CGImage?, size: CGSize,
                       settings: EditSettings, showOriginal: Bool) {
        let sizeChanged = contentPixelSize != size
        if sizeChanged {
            contentPixelSize = size
            laidOut = .zero
            setNeedsLayout()
            layoutIfNeeded()
        }
        photoView.update(preview: preview, fallback: fallback, settings: settings, showOriginal: showOriginal)
    }

    func resetZoom() {
        if zoomScale != 1 { zoomScale = 1 }
        laidOut = .zero
        setNeedsLayout()
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        let size = contentPixelSize
        guard (zoomScale == 1 || laidOut != bounds.size), size.width > 0, size.height > 0, bounds.width > 0, bounds.height > 0 else { return }
        if zoomScale != 1 { zoomScale = 1 }
        laidOut = bounds.size
        let scale = min(bounds.width / size.width, bounds.height / size.height)
        photoView.frame = CGRect(x: 0, y: 0, width: size.width * scale, height: size.height * scale)
        contentSize = photoView.frame.size
        center()
    }

    /// Keeps a photo smaller than the screen in the middle.
    func center() {
        photoView.center = CGPoint(x: max(contentSize.width, bounds.width) / 2, y: max(contentSize.height, bounds.height) / 2)
    }
}
