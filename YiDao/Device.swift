import ARKit
import AVFoundation
import CoreImage
import CoreML
import Foundation
import ImageIO
import UIKit
import UniformTypeIdentifiers
import Vision
import simd

// MARK: - 单目深度

/// Depth Anything V2 Small：一张照片 → 相对逆深度图。没有激光雷达的手机，深度靠它。
final class MonoDepthEstimator {
    static let shared = MonoDepthEstimator()
    private let request: VNCoreMLRequest
    private let lock = NSLock()

    init?() {
        guard let url = Bundle.main.url(forResource: "DepthAnythingV2SmallF16", withExtension: "mlmodelc") else { return nil }
        let cfg = MLModelConfiguration()
        #if targetEnvironment(simulator)
        // 模拟器里走 GPU 的话输出全是 0。
        cfg.computeUnits = .cpuOnly
        #else
        cfg.computeUnits = .all
        #endif
        guard let model = try? MLModel(contentsOf: url, configuration: cfg), let vn = try? VNCoreMLModel(for: model) else { return nil }
        request = VNCoreMLRequest(model: vn)
        // 整张图直接缩到模型输入尺寸，输出和原图是线性对应的。
        request.imageCropAndScaleOption = .scaleFill
    }

    func run(_ image: CVPixelBuffer) -> Disparity? {
        lock.lock()
        defer { lock.unlock() }
        let handler = VNImageRequestHandler(cvPixelBuffer: image, orientation: .up)
        guard (try? handler.perform([request])) != nil, let obs = request.results?.first as? VNPixelBufferObservation else { return nil }
        let pb = obs.pixelBuffer
        guard CVPixelBufferGetPixelFormatType(pb) == kCVPixelFormatType_OneComponent16Half else { return nil }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), stride = CVPixelBufferGetBytesPerRow(pb)
        var out = [Float](repeating: 0, count: w * h)
        for v in 0..<h {
            let row = (base + v * stride).assumingMemoryBound(to: Float16.self)
            for u in 0..<w { out[v * w + u] = Float(row[u]) }
        }
        return Disparity(w: w, h: h, d: out)
    }
}

// MARK: - 系统抠图

/// 系统的「抠出主体」：给出画面里一个个物体的轮廓（比深度图的边清楚得多）。
enum SubjectMasks {
    /// 返回 width×height 的标签图：0 = 背景，1… = 第几个物体。认不出东西或者系统不支持时返回 nil。
    /// `turns` = 这一帧的界面方向（`CameraFrame.uiTurns`）：传感器的图是横躺的，要告诉它哪边朝上才认得准。
    static func run(_ image: CVPixelBuffer, width: Int, height: Int, turns: Int) -> [UInt8]? {
        let request = VNGenerateForegroundInstanceMaskRequest()
        let orientation: CGImagePropertyOrientation = [.right, .down, .left, .up][((turns % 4) + 4) % 4]
        let handler = VNImageRequestHandler(cvPixelBuffer: image, orientation: orientation)
        guard (try? handler.perform([request])) != nil, let obs = request.results?.first else { return nil }
        let pb = obs.instanceMask
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb)?.assumingMemoryBound(to: UInt8.self) else { return nil }
        let mw = CVPixelBufferGetWidth(pb), mh = CVPixelBufferGetHeight(pb), stride = CVPixelBufferGetBytesPerRow(pb)
        // 结果是按「摆正以后」的方向给的，而且尺寸是模型自己的（实测 512×512 的方图），
        // 所以不能看长宽比猜，要按刚才告诉它的方向把每个像素转回去。
        // （第一版就是看长宽比猜的：真机上每张抠图都歪了 90°，等于没用。）
        var out = [UInt8](repeating: 0, count: width * height)
        var any = false
        for v in 0..<height {
            for u in 0..<width {
                let fu = (Float(u) + 0.5) / Float(width), fv = (Float(v) + 0.5) / Float(height)
                let mx: Float, my: Float
                switch orientation {
                case .right: mx = 1 - fv; my = fu       // 顺时针转 90° 才正
                case .down: mx = 1 - fu; my = 1 - fv    // 转 180°
                case .left: mx = fv; my = 1 - fu        // 逆时针转 90°
                default: mx = fu; my = fv
                }
                let x = min(mw - 1, Int(mx * Float(mw))), y = min(mh - 1, Int(my * Float(mh)))
                let l = base[y * stride + x]
                if l > 0 { out[v * width + u] = l; any = true }
            }
        }
        return any ? out : nil
    }
}

// MARK: - 真机相机

/// 真机：ARKit 给相机画面、位姿、桌面和特征点。画面自己贴到镜头前面去画（见 Stage），不用系统的 AR 画面。
final class DeviceSource: NSObject, FrameSource, ARSessionDelegate {
    private let session = ARSession()
    private let queue = DispatchQueue(label: "arkit", qos: .userInteractive)
    private let lock = NSLock()
    private var latest: CameraFrame?
    private var planes: [UUID: TablePlane] = [:]
    private let ci = CIContext(options: [.workingColorSpace: NSNull(), .cacheIntermediates: false])
    private var pool: CVPixelBufferPool?
    private var poolSize = (w: 0, h: 0)
    private var status = "启动中"
    /// 这台手机有没有激光雷达（`-lidar off` 可以装作没有，对比两条路用）。
    let hasLidar = ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) && Args.string("-lidar") != "off"
    /// 没有激光雷达才用得上单目深度模型，用到时再加载。
    private lazy var depth = MonoDepthEstimator.shared
    /// 界面相对「传感器的图顺时针转 90° 才正」（普通 iPhone 竖着拿）又转了几个 90°，见 `CameraFrame.uiTurns`。拿着 `lock` 读写。
    /// 不能写死成 0：Duo 的内屏不管应用声明的「只竖屏」，展开以后手机一转界面就跟着转。
    /// 传感器的图要转多少才正，问系统（RotationCoordinator）：它知道镜头是怎么装的、界面现在朝哪。
    private var uiTurns = 0
    private var rotation: AVCaptureDevice.RotationCoordinator?
    private var rotationObserver: NSKeyValueObservation?
    /// 画面缩到多宽（原始是 1920×1440，这里省一点）。
    private let targetWidth = 1440
    /// 扫描时每一帧带上没缩过的原图（裁主物件的特写用）。拿着 `lock` 读写。
    private var wantsRaw = false

    override init() {
        super.init()
        session.delegate = self
        session.delegateQueue = queue
    }

    var statusLine: String { lock.lock(); defer { lock.unlock() }; return status }

    func start() {
        let cfg = ARWorldTrackingConfiguration()
        cfg.planeDetection = [.horizontal]
        cfg.isAutoFocusEnabled = true
        cfg.environmentTexturing = .none
        if hasLidar { cfg.frameSemantics.insert(.sceneDepth) }
        log("深度：" + (hasLidar ? "这台手机有激光雷达，用它量" : "没有激光雷达，用单目深度模型估"))
        // 高清静帧（照片建模用，见 Photos.swift）：系统推荐的那个视频格式要是和现在用的一样大，就换上它——
        // 视频画面不变，只是多了「随时另拍一张高清的」这个能力。不一样大的不换（免得动到跟踪和每帧的开销）。`-stills off` 不用。
        if Args.string("-stills") != "off", let hi = ARWorldTrackingConfiguration.recommendedVideoFormatForHighResolutionFrameCapturing {
            let now = cfg.videoFormat.imageResolution
            if hi.imageResolution == now || Args.string("-stills") == "force" {
                cfg.videoFormat = hi
                canStill = true
            }
            log("高清静帧：" + (canStill ? "能拍" : "不用（要换成 \(Int(hi.imageResolution.width))×\(Int(hi.imageResolution.height)) 的视频格式，现在是 \(Int(now.width))×\(Int(now.height))）"))
        } else {
            log("高清静帧：这台手机不支持，照片建模用视频画面")
        }
        session.run(cfg, options: [])
    }

    /// 能不能另拍高清静帧，和现在是不是正拍着一张。拿着 `lock` 读写。
    private var canStill = false
    private var stillBusy = false
    private var stillLogged = 0

    func captureStill(_ done: @escaping @Sendable (StillFrame?) -> Void) -> Bool {
        lock.lock()
        let ok = canStill && !stillBusy
        if ok { stillBusy = true }
        lock.unlock()
        guard ok else { return false }
        session.captureHighResolutionFrame { [weak self] frame, error in
            guard let self else { done(nil); return }
            self.lock.lock()
            self.stillBusy = false
            let n = self.stillLogged
            self.stillLogged += 1
            self.lock.unlock()
            guard let frame else {
                if n < 3 { log("高清静帧没拍成：\(error?.localizedDescription ?? "不知道为什么")") }
                done(nil)
                return
            }
            let src = frame.capturedImage
            let w = CVPixelBufferGetWidth(src), h = CVPixelBufferGetHeight(src)
            let k = frame.camera.intrinsics
            // 内参是按这张图自己的分辨率给的。
            let r = frame.camera.imageResolution
            let sx = Float(w) / Float(max(r.width, 1)), sy = Float(h) / Float(max(r.height, 1))
            if n == 0 { log("高清静帧：\(w)×\(h)") }
            done(StillFrame(pixels: src, lens: Pinhole(cam: frame.camera.transform, fx: k[0][0] * sx, fy: k[1][1] * sy, cx: k[2][0] * sx, cy: k[2][1] * sy, w: w, h: h)))
        }
        return true
    }

    func stop() { session.pause() }

    /// 画面进了窗口之后调一次（主线程）：从这以后跟着界面的方向走。
    func attach(previewLayer layer: CALayer) {
        guard rotation == nil else { return }
        guard let device = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera
            ?? AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            log("方向：找不到相机设备，按竖屏算")
            return
        }
        let c = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: layer)
        rotation = c
        rotationObserver = c.observe(\.videoRotationAngleForHorizonLevelPreview, options: [.initial, .new]) { [weak self] c, _ in
            self?.rotationChanged(c.videoRotationAngleForHorizonLevelPreview)
        }
    }

    private func rotationChanged(_ angle: CGFloat) {
        // 系统给的是「画面顺时针转多少度才正」：90° 就是普通的竖屏，对应 uiTurns 0。
        let turns = ((Int((angle / 90).rounded()) - 1) % 4 + 4) % 4
        lock.lock()
        let changed = turns != uiTurns
        uiTurns = turns
        lock.unlock()
        log(String(format: "方向：画面要转 %.0f°，界面转了 %d 个 90°%@", angle, turns, changed ? "" : "（没变）"))
    }

    func takeFrame() -> CameraFrame? { lock.lock(); defer { latest = nil; lock.unlock() }; return latest }

    func disparity(for frame: CameraFrame) -> Disparity? { depth?.run(frame.pixels) }


    func subjects(for frame: CameraFrame, width: Int, height: Int) -> [UInt8]? {
        SubjectMasks.run(frame.pixels, width: width, height: height, turns: frame.uiTurns)
    }

    func subjects(for frame: CameraFrame, detail: DetailCrop.Shot) -> [UInt8]? {
        SubjectMasks.run(detail.pixels, width: detail.w, height: detail.h, turns: frame.uiTurns)
    }

    func keepRaw(_ on: Bool) { lock.lock(); wantsRaw = on; lock.unlock() }

    /// 扫描开始时把曝光和白平衡定住：之后贴回去的颜色才和画面一直对得上。
    func lockExposure(_ locked: Bool) {
        guard let device = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera else { return }
        do {
            try device.lockForConfiguration()
            if locked {
                if device.isExposureModeSupported(.locked) { device.exposureMode = .locked }
                if device.isWhiteBalanceModeSupported(.locked) { device.whiteBalanceMode = .locked }
            } else {
                if device.isExposureModeSupported(.continuousAutoExposure) { device.exposureMode = .continuousAutoExposure }
                if device.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) { device.whiteBalanceMode = .continuousAutoWhiteBalance }
            }
            device.unlockForConfiguration()
        } catch {
            log("曝光锁不了：\(error.localizedDescription)")
        }
    }

    // MARK: ARSessionDelegate

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let src = frame.capturedImage
        let sw = CVPixelBufferGetWidth(src), sh = CVPixelBufferGetHeight(src)
        let w = min(targetWidth, sw), h = Int((Float(sh) * Float(w) / Float(sw)).rounded())
        if pool == nil || poolSize.w != w || poolSize.h != h {
            let attrs: [CFString: Any] = [
                kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey: w, kCVPixelBufferHeightKey: h,
                kCVPixelBufferMetalCompatibilityKey: true,
                kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
            ]
            CVPixelBufferPoolCreate(nil, nil, attrs as CFDictionary, &pool)
            poolSize = (w, h)
        }
        guard let pool else { return }
        var out: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, pool, &out)
        guard let out else { return }
        // YCbCr → sRGB 的 BGRA，顺便缩小。
        var image = CIImage(cvPixelBuffer: src)
        let s = CGFloat(w) / CGFloat(sw)
        if s < 0.999 { image = image.transformed(by: CGAffineTransform(scaleX: s, y: s)) }
        ci.render(image, to: out, bounds: CGRect(x: 0, y: 0, width: w, height: h), colorSpace: CGColorSpace(name: CGColorSpace.sRGB))

        let k = frame.camera.intrinsics
        let scale = Float(w) / Float(sw)
        let lens = Pinhole(cam: frame.camera.transform, fx: k[0][0] * scale, fy: k[1][1] * scale, cx: k[2][0] * scale, cy: k[2][1] * scale, w: w, h: h)
        var tracking = false
        var text = "正在定位"
        switch frame.camera.trackingState {
        case .normal: tracking = true; text = "跟踪正常"
        case .limited(let reason):
            switch reason {
            case .excessiveMotion: text = "动得太快"
            case .insufficientFeatures: text = "画面太单调或太暗"
            case .initializing: text = "正在定位"
            case .relocalizing: text = "正在重新定位"
            @unknown default: text = "跟踪受限"
            }
        case .notAvailable: text = "跟踪不可用"
        }
        let points = frame.rawFeaturePoints?.points ?? []
        let lidar = hasLidar ? frame.sceneDepth.flatMap(Self.copyDepth) : nil
        lock.lock()
        let turns = uiTurns
        let planeList = Array(planes.values)
        status = text
        latest = CameraFrame(pixels: out, time: frame.timestamp, lens: lens, uiTurns: turns, planes: planeList, points: points, tracking: tracking, lidar: lidar, truth: nil)
        if wantsRaw, sw > w { latest?.raw = src }
        lock.unlock()
    }

    /// 激光雷达的深度图抄出来。系统给每个像素标了可信度，标「低」的（物体轮廓、反光、太远）记成 0 = 没量准。
    private static func copyDepth(_ d: ARDepthData) -> MetricDepth? {
        let map = d.depthMap
        guard CVPixelBufferGetPixelFormatType(map) == kCVPixelFormatType_DepthFloat32 else { return nil }
        CVPixelBufferLockBaseAddress(map, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(map) else { return nil }
        let w = CVPixelBufferGetWidth(map), h = CVPixelBufferGetHeight(map), stride = CVPixelBufferGetBytesPerRow(map)
        var out = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            let row = (base + y * stride).assumingMemoryBound(to: Float32.self)
            for x in 0..<w {
                let z = row[x]
                out[y * w + x] = z.isFinite && z > 0.05 && z < 6 ? z : 0
            }
        }
        if let conf = d.confidenceMap, CVPixelBufferGetWidth(conf) == w, CVPixelBufferGetHeight(conf) == h {
            CVPixelBufferLockBaseAddress(conf, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(conf, .readOnly) }
            if let cb = CVPixelBufferGetBaseAddress(conf) {
                let cs = CVPixelBufferGetBytesPerRow(conf)
                for y in 0..<h {
                    let row = (cb + y * cs).assumingMemoryBound(to: UInt8.self)
                    for x in 0..<w where row[x] == 0 { out[y * w + x] = 0 }
                }
            }
        }
        return MetricDepth(w: w, h: h, d: out)
    }

    private func update(_ anchors: [ARAnchor]) {
        lock.lock()
        defer { lock.unlock() }
        for a in anchors {
            guard let p = a as? ARPlaneAnchor, p.alignment == .horizontal else { continue }
            let center = p.transform.point(p.center)
            let e = p.planeExtent
            // 平面在自己的坐标里可以是斜着的：这里用一个轴对齐的框把它包住（只用来判断「镜头是不是对着它」）。
            let rot = simd_quatf(angle: e.rotationOnYAxis, axis: V3(0, 1, 0))
            let ax = p.transform.direction(rot.act(V3(e.width / 2, 0, 0))), az = p.transform.direction(rot.act(V3(0, 0, e.height / 2)))
            let half = V2(abs(ax.x) + abs(az.x), abs(ax.z) + abs(az.z))
            planes[p.identifier] = TablePlane(y: center.y, center: center, half: half)
        }
    }

    func session(_ session: ARSession, didAdd anchors: [ARAnchor]) { update(anchors) }
    func session(_ session: ARSession, didUpdate anchors: [ARAnchor]) { update(anchors) }
    func session(_ session: ARSession, didRemove anchors: [ARAnchor]) {
        lock.lock()
        for a in anchors { planes[a.identifier] = nil }
        lock.unlock()
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        log("ARKit 出错：\(error.localizedDescription)")
        lock.lock()
        status = tr("相机用不了：%@", error.localizedDescription)
        lock.unlock()
    }
}

// MARK: - 扫描存盘 / 回放

/// 把一次扫描的关键帧存到 Documents/scan（真机上每次扫完自动存），之后可以拉回电脑在模拟器里原样重跑后面的处理。
enum ScanStore {
    static var defaultURL: URL { FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("scan") }

    struct Meta: Codable {
        struct Frame: Codable {
            var cam: [Float]
            var fx: Float, fy: Float, cx: Float, cy: Float
            var w: Int, h: Int, dw: Int, dh: Int
            var hasSubject: Bool
            /// 旧存档没有这一项，按 0（竖屏）算。
            var uiTurns: Int?
            /// 主物件的特写（kfN.detail.jpg）：x, y, k, 宽, 高，最后一项 1 = 有抠图（kfN.detail.subject）。没有特写就没有这一项。
            var detail: [Float]?
        }
        var tableY: Float
        var tableCenter: [Float]
        var tableHalf: [Float]
        var focus: [Float]
        /// 扫之前用户定的范围（米）。旧存档和「自动」没有这一项。
        var scale: Float?
        var frames: [Frame]
        /// 这次扫描在本机算的照片建模任务目录名（Documents/photos/<名字>）。App 被关掉以后「继续上次」用。
        var photoJob: String?
    }

    static func save(_ kfs: [Keyframe], table: TablePlane, focus: V3, scale: Float? = nil, photoJob: String? = nil, to dir: URL = defaultURL) {
        let fm = FileManager.default
        try? fm.removeItem(at: dir)
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        // 上一次「玩」的录像是配上一次扫描的，对不上这一次了。
        if dir == defaultURL { try? fm.removeItem(at: SessionStore.defaultURL) }
        var meta = Meta(tableY: table.y, tableCenter: [table.center.x, table.center.y, table.center.z], tableHalf: [table.half.x, table.half.y],
                        focus: [focus.x, focus.y, focus.z], scale: scale, frames: [], photoJob: photoJob)
        for (i, kf) in kfs.enumerated() {
            let c = kf.lens.cam
            meta.frames.append(.init(cam: (0..<4).flatMap { col in (0..<4).map { c[col][$0] } }, fx: kf.lens.fx, fy: kf.lens.fy, cx: kf.lens.cx, cy: kf.lens.cy,
                                     w: kf.w, h: kf.h, dw: kf.dw, dh: kf.dh, hasSubject: !kf.subject.isEmpty, uiTurns: kf.uiTurns,
                                     detail: kf.detail.map { [$0.x, $0.y, $0.k, Float($0.w), Float($0.h), $0.subject.isEmpty ? 0 : 1] }))
            if let d = kf.detail {
                var b = Bitmap(w: d.w, h: d.h)
                b.px = d.rgba
                for j in 0..<d.w * d.h { b.px[j * 4 + 3] = 255 }
                if let img = b.cgImage(), let dst = CGImageDestinationCreateWithURL(dir.appendingPathComponent("kf\(i).detail.jpg") as CFURL, UTType.jpeg.identifier as CFString, 1, nil) {
                    CGImageDestinationAddImage(dst, img, [kCGImageDestinationLossyCompressionQuality: 0.92] as CFDictionary)
                    CGImageDestinationFinalize(dst)
                }
                if !d.subject.isEmpty { try? Data(d.subject).write(to: dir.appendingPathComponent("kf\(i).detail.subject")) }
            }
            var b = Bitmap(w: kf.w, h: kf.h)
            b.px = kf.rgba
            for j in 0..<kf.w * kf.h { b.px[j * 4 + 3] = 255 }
            if let img = b.cgImage(), let dst = CGImageDestinationCreateWithURL(dir.appendingPathComponent("kf\(i).jpg") as CFURL, UTType.jpeg.identifier as CFString, 1, nil) {
                CGImageDestinationAddImage(dst, img, [kCGImageDestinationLossyCompressionQuality: 0.92] as CFDictionary)
                CGImageDestinationFinalize(dst)
            }
            kf.depth.withUnsafeBytes { try? Data($0).write(to: dir.appendingPathComponent("kf\(i).depth")) }
            if !kf.subject.isEmpty { try? Data(kf.subject).write(to: dir.appendingPathComponent("kf\(i).subject")) }
        }
        if let data = try? JSONEncoder().encode(meta) { try? data.write(to: dir.appendingPathComponent("meta.json")) }
        log("扫描已存到 \(dir.path)（\(kfs.count) 张）")
    }

    private static func loadRGBA(_ url: URL, _ w: Int, _ h: Int) -> [UInt8]? {
        guard w > 0, h > 0, let src = CGImageSourceCreateWithURL(url as CFURL, nil), let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
        var rgba = [UInt8](repeating: 255, count: w * h * 4)
        rgba.withUnsafeMutableBytes { raw in
            let ctx = CGContext(data: raw.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
            ctx?.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        return rgba
    }

    /// 只读存档的说明（不读照片，几毫秒）：有没有、照片建模的任务目录叫什么。
    static func peek(_ dir: URL = defaultURL) -> Meta? {
        (try? Data(contentsOf: dir.appendingPathComponent("meta.json"))).flatMap { try? JSONDecoder().decode(Meta.self, from: $0) }
    }

    static func load(_ dir: URL) -> (kfs: [Keyframe], table: TablePlane, focus: V3, scale: Float?)? {
        guard let data = try? Data(contentsOf: dir.appendingPathComponent("meta.json")), let meta = try? JSONDecoder().decode(Meta.self, from: data) else { return nil }
        var kfs: [Keyframe] = []
        for (i, f) in meta.frames.enumerated() {
            guard let src = CGImageSourceCreateWithURL(dir.appendingPathComponent("kf\(i).jpg") as CFURL, nil), let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { continue }
            var rgba = [UInt8](repeating: 255, count: f.w * f.h * 4)
            rgba.withUnsafeMutableBytes { raw in
                let ctx = CGContext(data: raw.baseAddress, width: f.w, height: f.h, bitsPerComponent: 8, bytesPerRow: f.w * 4,
                                    space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
                ctx?.draw(img, in: CGRect(x: 0, y: 0, width: f.w, height: f.h))
            }
            var cam = matrix_identity_float4x4
            for col in 0..<4 { for row in 0..<4 { cam[col][row] = f.cam[col * 4 + row] } }
            var kf = Keyframe(lens: Pinhole(cam: cam, fx: f.fx, fy: f.fy, cx: f.cx, cy: f.cy, w: f.w, h: f.h), inverse: cam.inverse, rgba: rgba)
            kf.dw = f.dw
            kf.dh = f.dh
            kf.uiTurns = f.uiTurns ?? 0
            if let d = try? Data(contentsOf: dir.appendingPathComponent("kf\(i).depth")) {
                kf.depth = d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            }
            if f.hasSubject, let d = try? Data(contentsOf: dir.appendingPathComponent("kf\(i).subject")) { kf.subject = [UInt8](d) }
            if DetailCrop.enabled, let m = f.detail, m.count >= 6, let rgba = Self.loadRGBA(dir.appendingPathComponent("kf\(i).detail.jpg"), Int(m[3]), Int(m[4])) {
                var d = Detail(x: m[0], y: m[1], k: m[2], w: Int(m[3]), h: Int(m[4]), rgba: rgba)
                if m[5] > 0, let sub = try? Data(contentsOf: dir.appendingPathComponent("kf\(i).detail.subject")), sub.count == d.w * d.h { d.subject = [UInt8](sub) }
                kf.detail = d
            }
            if kf.depth.count == f.dw * f.dh { kfs.append(kf) }
        }
        let table = TablePlane(y: meta.tableY, center: V3(meta.tableCenter[0], meta.tableCenter[1], meta.tableCenter[2]), half: V2(meta.tableHalf[0], meta.tableHalf[1]))
        return (kfs, table, V3(meta.focus[0], meta.focus[1], meta.focus[2]), meta.scale)
    }
}

/// 回放一次存下来的扫描：把关键帧当相机画面一张张放（每张停一会儿），位姿就是那张的位姿。
final class ReplaySource: FrameSource {
    let kfs: [Keyframe]
    let table: TablePlane
    let focus: V3
    /// 扫的时候用户定的范围（米）；nil = 自动。`-range 米` 可以在回放时另定。
    let scale: Float?
    private var buffers: [CVPixelBuffer] = []
    private var index = 0
    private var lastSwitch: Double = 0
    private var served = -1
    /// 每张停几秒。
    var hold: Double = Double(Args.float("-replayHold") ?? 2.5)
    /// 「玩」的那一段的录像（`-session 目录`）：建模完之后接着放它，而不是停在关键帧上。
    let session: SessionPlayer? = Args.string("-session").flatMap { SessionPlayer(dir: URL(fileURLWithPath: $0)) }

    init?(dir: URL) {
        guard let loaded = ScanStore.load(dir), !loaded.kfs.isEmpty else { return nil }
        kfs = loaded.kfs
        table = loaded.table
        focus = loaded.focus
        scale = Args.float("-range") ?? loaded.scale
        index = min(kfs.count - 1, Int(Args.float("-replayStart") ?? 0))
        for kf in kfs {
            var pb: CVPixelBuffer?
            let attrs: [CFString: Any] = [kCVPixelBufferMetalCompatibilityKey: true, kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary]
            CVPixelBufferCreate(nil, kf.w, kf.h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb)
            guard let pb else { continue }
            CVPixelBufferLockBaseAddress(pb, [])
            if let base = CVPixelBufferGetBaseAddress(pb) {
                let stride = CVPixelBufferGetBytesPerRow(pb)
                for y in 0..<kf.h {
                    let row = (base + y * stride).assumingMemoryBound(to: UInt8.self)
                    for x in 0..<kf.w {
                        let i = (y * kf.w + x) * 4
                        row[x * 4] = kf.rgba[i + 2]; row[x * 4 + 1] = kf.rgba[i + 1]; row[x * 4 + 2] = kf.rgba[i]; row[x * 4 + 3] = 255
                    }
                }
            }
            CVPixelBufferUnlockBaseAddress(pb, [])
            buffers.append(pb)
        }
    }

    var statusLine: String { tr("回放 %ld/%ld", index + 1, kfs.count) }
    func start() { lastSwitch = CACurrentMediaTime() }
    func stop() {}
    func disparity(for frame: CameraFrame) -> Disparity? { nil }

    func takeFrame() -> CameraFrame? {
        if let session, session.running { return session.takeFrame(table: table) }
        let now = CACurrentMediaTime()
        if now - lastSwitch > hold, kfs.count > 1, !Args.flag("-replayStill") {
            lastSwitch = now
            index = (index + 1) % kfs.count
        }
        guard index < buffers.count else { return nil }
        // 同一张不用每帧重发，但刚换的那一下要发。
        if served == index { return nil }
        served = index
        let kf = kfs[index]
        return CameraFrame(pixels: buffers[index], time: now, lens: kf.lens, uiTurns: kf.uiTurns, planes: [table], points: [], tracking: true, truth: nil)
    }
}
