import SwiftUI
import UIKit

/// The photo. Pinch or double-tap to zoom, hold to see the original.
struct ZoomView: UIViewRepresentable {
    let picture: CGImage
    let photoNumber: Int
    @Binding var comparing: Bool

    func makeUIView(context: Context) -> ZoomScrollView {
        let view = ZoomScrollView()
        view.delegate = context.coordinator
        let hold = UILongPressGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.hold))
        hold.minimumPressDuration = 0.18
        view.addGestureRecognizer(hold)
        let double = UITapGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.zoom))
        double.numberOfTapsRequired = 2
        view.addGestureRecognizer(double)
        return view
    }

    func updateUIView(_ view: ZoomScrollView, context: Context) {
        context.coordinator.parent = self
        view.photo.image = UIImage(cgImage: picture)
        if context.coordinator.photoNumber != photoNumber {
            context.coordinator.photoNumber = photoNumber
            view.zoomScale = 1
            view.setNeedsLayout()
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator(parent: self) }

    final class Coordinator: NSObject, UIScrollViewDelegate {
        var parent: ZoomView
        var photoNumber = -1

        init(parent: ZoomView) { self.parent = parent }

        func viewForZooming(in view: UIScrollView) -> UIView? { (view as? ZoomScrollView)?.photo }
        func scrollViewDidZoom(_ view: UIScrollView) { (view as? ZoomScrollView)?.center() }

        @objc func hold(_ gesture: UILongPressGestureRecognizer) {
            switch gesture.state {
            case .began: parent.comparing = true
            case .ended, .cancelled, .failed: parent.comparing = false
            default: break
            }
        }

        @objc func zoom(_ gesture: UITapGestureRecognizer) {
            guard let view = gesture.view as? ZoomScrollView else { return }
            guard view.zoomScale == 1 else { return view.setZoomScale(1, animated: true) }
            let point = gesture.location(in: view.photo), size = CGSize(width: view.bounds.width / 2.5, height: view.bounds.height / 2.5)
            view.zoom(to: CGRect(x: point.x - size.width / 2, y: point.y - size.height / 2, width: size.width, height: size.height), animated: true)
        }
    }
}

final class ZoomScrollView: UIScrollView {
    let photo = UIImageView()
    private var laidOut = CGSize.zero

    override init(frame: CGRect) {
        super.init(frame: frame)
        maximumZoomScale = 5
        showsVerticalScrollIndicator = false
        showsHorizontalScrollIndicator = false
        contentInsetAdjustmentBehavior = .never
        addSubview(photo)
    }

    required init?(coder: NSCoder) { fatalError("not used") }

    override func layoutSubviews() {
        super.layoutSubviews()
        guard zoomScale == 1 || laidOut != bounds.size, let size = photo.image?.size, size.width > 0, bounds.width > 0 else { return }
        if zoomScale != 1 { zoomScale = 1 }
        laidOut = bounds.size
        let scale = min(bounds.width / size.width, bounds.height / size.height)
        photo.frame = CGRect(x: 0, y: 0, width: size.width * scale, height: size.height * scale)
        contentSize = photo.frame.size
        center()
    }

    /// Keeps a photo smaller than the screen in the middle.
    func center() {
        photo.center = CGPoint(x: max(contentSize.width, bounds.width) / 2, y: max(contentSize.height, bounds.height) / 2)
    }
}
