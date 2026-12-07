import CoreImage
import CoreVideo
import Foundation
import ImageIO
import QuartzCore
import RealityKit
import UIKit
import simd

/// 「玩」的那一段录下来的东西（Documents/session）：相机画面 + 每张的位姿、手指的每一次操作、隔两秒一张屏幕上实际看到的样子。
/// 和 Documents/scan 那次扫描配套：两样一起拉回电脑（tools/device.sh pull），模拟器里先重跑建模，
/// 再按原来的时间把画面、位姿、操作原样放一遍（`-replay 扫描目录 -session 这个目录`），就能看到手机上当时看到的东西。
enum SessionStore {
    static var defaultURL: URL { FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("session") }

    struct Meta: Codable {
        struct Frame: Codable {
            var t: Double
            var cam: [Float]
            var fx: Float, fy: Float, cx: Float, cy: Float
            var w: Int, h: Int
            var uiTurns: Int
        }
        struct Event: Codable {
            var t: Double
            /// tap / swipe / restore / reselect
            var kind: String
            /// 屏幕上的点（x, y, x, y…）。
            var points: [Float]
            /// 同样的点，换成世界坐标（沿视线半米远处）：回放的窗口大小不一样也能投回对的位置。
            var world: [Float]
        }
        var viewW: Float
        var viewH: Float
        /// 2 = 选中之后要点「重新选择」才能换一样（之前的录像没有这个字段：那时候点别的东西直接就换了）。
        var version: Int?
        var frames: [Frame] = []
        var events: [Event] = []
        /// 屏幕截图（shotN.jpg）各自的时间。
        var shots: [Double] = []
    }

    static func load(_ dir: URL) -> Meta? {
        guard let data = try? Data(contentsOf: dir.appendingPathComponent("meta.json")) else { return nil }
        return try? JSONDecoder().decode(Meta.self, from: data)
    }
}

/// 录。画面每秒 5 张、最多 90 秒（缩到 640 宽），屏幕截图两秒一张；都在后台线程压图写盘，忙不过来就丢帧，不拖累画面。
@MainActor
final class SessionRecorder {
    static let frameGap = 0.2
    static let shotGap = 2.0
    static let maxFrames = 450
    static let maxShots = 60

    private let dir: URL
    private let start = CACurrentMediaTime()
    private let queue = DispatchQueue(label: "yidao.record", qos: .utility)
    private let ci = CIContext(options: [.cacheIntermediates: false])
    private var meta: SessionStore.Meta
    private var lastFrame = -1.0
    private var lastShot = 0.0
    private var lastFlush = 0.0
    private var busy = 0
    private var dirty = false

    init(viewSize: CGSize, to dir: URL = SessionStore.defaultURL) {
        self.dir = dir
        meta = SessionStore.Meta(viewW: Float(viewSize.width), viewH: Float(viewSize.height), version: 2)
        try? FileManager.default.removeItem(at: dir)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        log("开始录这一段（\(dir.lastPathComponent)）")
    }

    private var now: Double { CACurrentMediaTime() - start }

    /// 最近到的一帧和它到的时间（不一定存了）。
    private var latest: (frame: CameraFrame, t: Double)?

    /// 相机来了一帧。
    func frame(_ f: CameraFrame) {
        let t = now
        latest = (f, t)
        guard meta.frames.count < Self.maxFrames, t - lastFrame >= Self.frameGap, busy < 2 else { return }
        save(f, at: t)
    }

    private func save(_ f: CameraFrame, at t: Double) {
        latest = nil
        lastFrame = t
        let sw = CVPixelBufferGetWidth(f.pixels), sh = CVPixelBufferGetHeight(f.pixels)
        let k = min(1, 640 / CGFloat(max(sw, 1)))
        let w = Int((CGFloat(sw) * k).rounded()), h = Int((CGFloat(sh) * k).rounded())
        let lens = f.lens.scaled(to: w, h)
        let c = lens.cam
        let index = meta.frames.count
        meta.frames.append(.init(t: t, cam: (0..<4).flatMap { col in (0..<4).map { c[col][$0] } }, fx: lens.fx, fy: lens.fy, cx: lens.cx, cy: lens.cy,
                                 w: w, h: h, uiTurns: f.uiTurns))
        dirty = true
        let pixels = f.pixels, url = dir.appendingPathComponent("f\(index).jpg"), ci = self.ci
        busy += 1
        queue.async {
            var image = CIImage(cvPixelBuffer: pixels)
            if k < 1 { image = image.transformed(by: CGAffineTransform(scaleX: CGFloat(w) / CGFloat(sw), y: CGFloat(h) / CGFloat(sh))) }
            let data = ci.jpegRepresentation(of: image, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!,
                                             options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.6])
            try? data?.write(to: url)
            Task { @MainActor in self.busy -= 1 }
        }
        if t - lastFlush > 2 { flush() }
    }

    /// 手指做了一件事。`points` 是屏幕上的点。
    func event(_ kind: String, _ points: [CGPoint], stage: Stage) {
        // 手指动的那一刻屏幕上是哪一帧，那一帧一定要存下来：回放时要用它的位姿把手指的位置投回去，
        // 差一帧就可能点到旁边的东西上。
        if let l = latest, meta.frames.count < Self.maxFrames + 150 { save(l.frame, at: l.t) }
        var world: [Float] = []
        for p in points {
            let r = stage.ray(through: p)
            let q = r.origin + r.direction * 0.5
            world += [q.x, q.y, q.z]
        }
        meta.events.append(.init(t: now, kind: kind, points: points.flatMap { [Float($0.x), Float($0.y)] }, world: world))
        flush()
    }

    /// 每帧调：到点了就把屏幕上实际画出来的样子存一张（不含按钮和提示文字）。
    func shotIfDue(_ view: ARView) {
        let t = now
        guard meta.shots.count < Self.maxShots, t - lastShot >= Self.shotGap else { return }
        lastShot = t
        let index = meta.shots.count
        meta.shots.append(t)
        dirty = true
        let url = dir.appendingPathComponent("shot\(index).jpg"), queue = self.queue
        view.snapshot(saveToHDR: false) { image in
            guard let image else { return }
            queue.async {
                // 缩到 540 宽。
                let k = min(1, 540 / max(image.size.width * image.scale, 1))
                let size = CGSize(width: image.size.width * image.scale * k, height: image.size.height * image.scale * k)
                let format = UIGraphicsImageRendererFormat()
                format.scale = 1
                format.opaque = true
                let small = UIGraphicsImageRenderer(size: size, format: format).image { _ in image.draw(in: CGRect(origin: .zero, size: size)) }
                try? small.jpegData(compressionQuality: 0.6)?.write(to: url)
            }
        }
    }

    /// 把目录写盘（操作一来就写，画面每两秒写一次：应用被杀掉也只丢最后两秒）。
    func flush() {
        guard dirty || lastFlush == 0 else { return }
        dirty = false
        lastFlush = now
        let meta = self.meta, url = dir.appendingPathComponent("meta.json")
        queue.async { if let data = try? JSONEncoder().encode(meta) { try? data.write(to: url, options: .atomic) } }
    }

    func finish() {
        dirty = true
        flush()
        log(String(format: "这一段录了 %.0f 秒：%d 张画面，%d 次操作，%d 张截图", now, meta.frames.count, meta.events.count, meta.shots.count))
    }
}

/// 放。按录的时间一张张给出相机画面。
final class SessionPlayer {
    let meta: SessionStore.Meta
    private let dir: URL
    private var start: Double = 0
    private var served = -1
    private(set) var running = false
    /// 从录像的第几秒开始放（`-sessionFrom`），以及放到第几秒停住不动（`-sessionStop`，截图对比用）。
    private let from = Double(Args.float("-sessionFrom") ?? 0)
    private let stopAt = Args.float("-sessionStop").map(Double.init)

    init?(dir: URL) {
        guard let m = SessionStore.load(dir), !m.frames.isEmpty else { return nil }
        meta = m
        self.dir = dir
    }

    func begin() {
        start = CACurrentMediaTime()
        running = true
        log(String(format: "回放录像：%d 张画面（%.0f 秒），%d 次操作", meta.frames.count, meta.frames.last?.t ?? 0, meta.events.count))
    }

    /// 屏幕上现在这一帧是按录像的第几秒取的（操作按这个时间放，保证操作发生时的那一帧已经在屏幕上）。
    private(set) var shown: Double = 0

    /// 录像里现在是第几秒。
    var time: Double {
        let t = CACurrentMediaTime() - start + from
        return stopAt.map { min(t, $0) } ?? t
    }

    /// 到点了的新画面（没有新的返回 nil）。
    func takeFrame(table: TablePlane) -> CameraFrame? {
        guard running else { return nil }
        let t = time
        shown = t
        var i = max(served, 0)
        while i + 1 < meta.frames.count, meta.frames[i + 1].t <= t { i += 1 }
        if i == served { return nil }
        let f = meta.frames[i]
        guard let src = CGImageSourceCreateWithURL(dir.appendingPathComponent("f\(i).jpg") as CFURL, nil),
              let img = CGImageSourceCreateImageAtIndex(src, 0, nil), let pb = Self.buffer(img, f.w, f.h) else { served = i; return nil }
        served = i
        var cam = matrix_identity_float4x4
        for col in 0..<4 { for row in 0..<4 { cam[col][row] = f.cam[col * 4 + row] } }
        let lens = Pinhole(cam: cam, fx: f.fx, fy: f.fy, cx: f.cx, cy: f.cy, w: f.w, h: f.h)
        return CameraFrame(pixels: pb, time: CACurrentMediaTime(), lens: lens, uiTurns: f.uiTurns, planes: [table], points: [], tracking: true, truth: nil)
    }

    static func buffer(_ img: CGImage, _ w: Int, _ h: Int) -> CVPixelBuffer? {
        var pb: CVPixelBuffer?
        let attrs: [CFString: Any] = [kCVPixelBufferMetalCompatibilityKey: true, kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary]
        CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb)
        guard let pb else { return nil }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let ctx = CGContext(data: CVPixelBufferGetBaseAddress(pb), width: w, height: h, bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(pb),
                                  space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                  bitmapInfo: CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.noneSkipFirst.rawValue) else { return nil }
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
        return pb
    }
}
