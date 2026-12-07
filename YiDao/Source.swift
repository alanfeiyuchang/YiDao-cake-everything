import CoreVideo
import Foundation
import QuartzCore
import simd

/// 一个水平面（桌面候选）。世界坐标是重力对齐的，所以只要高度和一个矩形范围。
struct TablePlane {
    var y: Float
    var center: V3
    /// x、z 方向的半宽（世界轴对齐的包围盒）。
    var half: V2

    func contains(_ p: V3, margin: Float = 0) -> Bool {
        abs(p.x - center.x) <= half.x + margin && abs(p.z - center.z) <= half.y + margin
    }
}

/// 针孔相机：世界 ← 相机，相机坐标是 ARKit 的习惯（+x 图像右、+y 图像上、朝 -z 看），图像是传感器的横向图。
struct Pinhole {
    var cam: simd_float4x4
    var fx: Float
    var fy: Float
    var cx: Float
    var cy: Float
    var w: Int
    var h: Int

    private var inv: simd_float4x4 { cam.inverse }

    /// 世界点 → 像素和深度（沿光轴）。在相机后面返回 nil。
    func project(_ p: V3, inverse: simd_float4x4) -> (u: Float, v: Float, z: Float)? {
        let c = inverse * SIMD4(p.x, p.y, p.z, 1)
        let z = -c.z
        if z < 0.02 { return nil }
        return (cx + fx * c.x / z, cy - fy * c.y / z, z)
    }

    /// 像素 → 世界里的视线方向，光轴分量是 1（乘上深度就是点）。
    func ray(_ u: Float, _ v: Float) -> V3 {
        cam.direction(V3((u - cx) / fx, -(v - cy) / fy, -1))
    }

    func scaled(to nw: Int, _ nh: Int) -> Pinhole {
        let sx = Float(nw) / Float(w), sy = Float(nh) / Float(h)
        return Pinhole(cam: cam, fx: fx * sx, fy: fy * sy, cx: cx * sx, cy: cy * sy, w: nw, h: nh)
    }
}

/// 相机来的一帧。
struct CameraFrame {
    /// BGRA，传感器自己的横向排布。
    var pixels: CVPixelBuffer
    var time: Double
    var lens: Pinhole
    /// 界面相对竖屏转了几个 90°（0 = 竖屏，3 = 传感器原图正好是正的）。
    var uiTurns: Int = 0
    var planes: [TablePlane] = []
    /// 跟踪用的特征点（世界坐标），给深度对齐当对照。
    var points: [V3] = []
    var tracking = true
    /// 激光雷达量到的深度（有激光雷达的手机才有）。有它就不用单目模型猜了。
    var lidar: MetricDepth?
    /// 模拟器专用：这一帧的真实深度和「这个像素是谁」。
    var truth: SimTruth?
    /// 相机的原图（`pixels` 是缩过的；没有更大的就是 nil）。只用来裁主物件的特写，用完就放，不要留着。
    var raw: CVPixelBuffer?

    /// 界面看出去的相机（x 屏幕右、y 屏幕上、朝 -z 看）。
    var view: simd_float4x4 {
        lens.cam * simd_float4x4(simd_quatf(angle: Float(1 + uiTurns) * .pi / 2, axis: V3(0, 0, 1)))
    }
}

final class SimTruth {
    let w: Int
    let h: Int
    var depth: [Float]
    var ids: [UInt8]
    init(w: Int, h: Int) {
        self.w = w
        self.h = h
        depth = [Float](repeating: 0, count: w * h)
        ids = [UInt8](repeating: 0, count: w * h)
    }
}

/// 相对逆深度图（单目深度模型的输出那种）：越近越大，差一个未知的缩放和偏移。
struct Disparity {
    var w: Int
    var h: Int
    var d: [Float]
}

/// 真实的深度图（激光雷达）：沿光轴的米数，0 = 这个像素没量准。和照片是同一个取景，分辨率低得多（256×192）。
struct MetricDepth {
    var w: Int
    var h: Int
    var d: [Float]
}

/// 画面从哪来：真机是 ARKit，模拟器是程序生成的桌面场景，回放是存下来的扫描。
protocol FrameSource: AnyObject {
    func start()
    func stop()
    /// 上次取过之后新到的画面（没有新的返回 nil）。主线程调。
    func takeFrame() -> CameraFrame?
    /// 给一帧估相对逆深度。会在后台线程调，可能要几十毫秒。
    func disparity(for frame: CameraFrame) -> Disparity?
    /// 画面里一个个物体的轮廓（标签图，0 = 背景）。没有这个能力的返回 nil。
    func subjects(for frame: CameraFrame, width: Int, height: Int) -> [UInt8]?
    /// 同上，只看主物件的特写那一块（标签图和特写一样大）。
    func subjects(for frame: CameraFrame, detail: DetailCrop.Shot) -> [UInt8]?
    /// 扫描开始时调：能锁曝光的话锁住，之后的颜色才对得上。
    func lockExposure(_ locked: Bool)
    /// 扫描时开着：每一帧带上相机的原图（`CameraFrame.raw`），裁主物件的特写用。
    func keepRaw(_ on: Bool)
    /// 另拍一张高清静帧（比视频画面大好几倍），拍好了在后台线程回调（没拍成给 nil）。
    /// 不支持、或者上一张还没拍完，直接返回 false，不回调。
    func captureStill(_ done: @escaping @Sendable (StillFrame?) -> Void) -> Bool
    var statusLine: String { get }
}

extension FrameSource {
    func lockExposure(_ locked: Bool) {}
    func keepRaw(_ on: Bool) {}
    func captureStill(_ done: @escaping @Sendable (StillFrame?) -> Void) -> Bool { false }
    func subjects(for frame: CameraFrame, width: Int, height: Int) -> [UInt8]? { nil }
    func subjects(for frame: CameraFrame, detail: DetailCrop.Shot) -> [UInt8]? { nil }
}

// MARK: - 模拟器

/// 模拟器里的相机：绕着桌子走一圈（扫描），然后停在一侧慢慢晃（玩）。
final class SimSource: FrameSource {
    let world: SimWorld
    private let queue = DispatchQueue(label: "sim", qos: .userInteractive)
    private var timer: DispatchSourceTimer?
    private let lock = NSLock()
    private var latest: CameraFrame?
    private var start0 = CACurrentMediaTime()
    private var frameIndex = 0
    /// `-simRes 2`：相机画面出 1280×960（关键帧还是 640 宽），像真机那样「原图比存下来的照片大」，试主物件特写用。
    static let res = max(1, Int(Args.float("-simRes") ?? 1))
    let w = 640 * SimSource.res, h = 480 * SimSource.res
    /// `-simPoseNoise 厘米`：报出去的相机位置慢慢漂这么多（画面还是按真的位置画的），像真机手持时位姿前后对不齐。
    private let poseNoise = (Args.float("-simPoseNoise") ?? 0) / 100
    /// 调试：整张画面一个颜色 (128, 77, 51)，核对显示出来的颜色有没有被改。
    static let flat = Args.flag("-simFlat")
    private let f: Float = 483 * Float(SimSource.res)
    private var pool: CVPixelBufferPool?

    /// 绕一圈用几秒。
    let orbitSeconds: Double
    static let orbitStart: Double = 1.0
    /// 只扫这么大一段弧（度）。360 = 整圈；小于 360 用来试「没绕到背面」的情况。
    private let arc: Float
    /// 深度给得多准：`mono` = 像单目模型那样带缩放、偏移、起伏和边缘发糊；`true` = 准的；`lidar` = 装成有激光雷达。
    private let depthModel: String
    private let uiTurns: Int
    /// 画面的亮度慢慢变（试颜色对齐）。
    private let exposureDrift: Bool
    private let stillAfter: Bool

    init() {
        world = SimWorld(count: Args.float("-simObjects").map { Int($0) })
        orbitSeconds = Double(Args.float("-simOrbit") ?? 9)
        arc = Args.float("-simArc") ?? 360
        depthModel = Args.string("-depthModel") ?? "mono"
        uiTurns = ((Int(Args.float("-uiTurns") ?? 0) % 4) + 4) % 4
        exposureDrift = Args.flag("-simExposure")
        stillAfter = Args.flag("-simStill")
        let attrs: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey: w, kCVPixelBufferHeightKey: h,
            kCVPixelBufferMetalCompatibilityKey: true,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
        ]
        CVPixelBufferPoolCreate(nil, nil, attrs as CFDictionary, &pool)
    }

    var statusLine: String { "模拟" }
    var scanEnd: Double { Self.orbitStart + orbitSeconds }

    func start() {
        start0 = CACurrentMediaTime()
        let t = DispatchSource.makeTimerSource(queue: queue)
        t.schedule(deadline: .now(), repeating: 1.0 / 30)
        t.setEventHandler { [weak self] in self?.tick() }
        t.resume()
        timer = t
    }

    func stop() { timer?.cancel(); timer = nil }

    func takeFrame() -> CameraFrame? { lock.lock(); defer { latest = nil; lock.unlock() }; return latest }

    /// 界面相机（竖屏）在 t 秒时的位姿。
    func viewCamera(at t: Double) -> simd_float4x4 {
        let c = SimWorld.tableCenter
        var theta: Float = 0
        var radius: Float = 0.58
        var height: Float = 0.36
        let u = Float((t - Self.orbitStart) / orbitSeconds)
        if u < 1 {
            let s = clamp01(u)
            theta = arc * .pi / 180 * s
            // 走的时候高低、远近有点起伏，像人手拿着。
            height += 0.05 * sin(s * 9)
            radius += 0.04 * sin(s * 13 + 1)
        } else {
            let tt = Float(t - scanEnd)
            let settle = smoothstep(0, 1.5, tt)
            let sway: Float = stillAfter ? 0 : 0.38 * sin(max(tt - 6, 0) * 0.5)
            theta = arc * .pi / 180 * (1 - settle) + (0.25 + sway) * settle
            if arc < 359 { theta = arc * .pi / 180 * (1 - settle) + (arc * .pi / 360 + sway * 0.5) * settle }
            height += 0.06 * settle * sin(max(tt - 6, 0) * 0.31)
        }
        let pos = c + V3(radius * sin(theta), height, radius * cos(theta))
        let target = c + V3(0, 0.04, -0.03)
        let fwd = simd_normalize(target - pos)
        let right = simd_normalize(simd_cross(fwd, V3(0, 1, 0)))
        let up = simd_cross(right, fwd)
        return simd_float4x4(columns: (
            SIMD4(right.x, right.y, right.z, 0), SIMD4(up.x, up.y, up.z, 0),
            SIMD4(-fwd.x, -fwd.y, -fwd.z, 0), SIMD4(pos.x, pos.y, pos.z, 1)))
    }

    private func tick() {
        let now = CACurrentMediaTime()
        let t = now - start0
        let view = viewCamera(at: t)
        // 传感器相机 = 界面相机绕视线转回 -90°（竖着拿手机，传感器的图是横的）。
        // `-uiTurns N`：装成界面又转了 N 个 90°（Duo 展开后转着拿），传感器的图跟着多转这么多。
        let sensor = view * simd_float4x4(simd_quatf(angle: -Float(1 + uiTurns) * .pi / 2, axis: V3(0, 0, 1)))
        frameIndex += 1
        let lens = Pinhole(cam: sensor, fx: f, fy: f, cx: Float(w) / 2, cy: Float(h) / 2, w: w, h: h)
        guard let frame = render(lens, time: now, t: t) else { return }
        lock.lock()
        latest = frame
        lock.unlock()
    }

    private func render(_ lens: Pinhole, time: Double, t: Double) -> CameraFrame? {
        guard let pool else { return nil }
        var pbOut: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pbOut)
        guard let pb = pbOut else { return nil }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
        let rowBytes = CVPixelBufferGetBytesPerRow(pb)
        let truth = SimTruth(w: w, h: h)
        let o = lens.cam.position
        let world = self.world
        let w = self.w
        let gain: Float = exposureDrift ? 1 + 0.18 * sin(Float(t) * 0.6) : 1
        let basePtr = UnsafeMutableRawPointer(base)
        truth.depth.withUnsafeMutableBufferPointer { depth in
            truth.ids.withUnsafeMutableBufferPointer { ids in
                let dp = depth.baseAddress!, ip = ids.baseAddress!
                DispatchQueue.concurrentPerform(iterations: h) { y in
                    let row = basePtr.advanced(by: y * rowBytes).assumingMemoryBound(to: UInt8.self)
                    for x in 0..<w {
                        let d = lens.ray(Float(x) + 0.5, Float(y) + 0.5)
                        let hit = world.trace(o, d)
                        var c = hit.color * gain
                        if SimSource.flat {
                            // 四个象限四种颜色：(128,77,51) (40,90,200) (230,230,225) (25,30,28)
                            let q: [V3] = [V3(128, 77, 51), V3(40, 90, 200), V3(230, 230, 225), V3(25, 30, 28)]
                            let k = q[(x < w / 2 ? 0 : 1) + (y < h / 2 ? 0 : 2)] / 255
                            c = V3(powf(k.x, 2.2), powf(k.y, 2.2), powf(k.z, 2.2))
                        }
                        // 贴图按 sRGB 读，这里给的是线性值，转一下。
                        row[x * 4 + 0] = UInt8(min(max(powf(c.z, 1 / 2.2), 0), 1) * 255)
                        row[x * 4 + 1] = UInt8(min(max(powf(c.y, 1 / 2.2), 0), 1) * 255)
                        row[x * 4 + 2] = UInt8(min(max(powf(c.x, 1 / 2.2), 0), 1) * 255)
                        row[x * 4 + 3] = 255
                        dp[y * w + x] = hit.t
                        ip[y * w + x] = UInt8(hit.id)
                    }
                }
            }
        }
        // 特征点：画面上撒一些点，取它们的真实位置（ARKit 的特征点就是这种东西，只是更稀、更挑纹理）。
        var rng = Rand(UInt64(frameIndex) &+ 77)
        var points: [V3] = []
        for _ in 0..<60 {
            let x = Int(rng.range(20, Float(w - 20))), y = Int(rng.range(20, Float(h - 20)))
            let z = truth.depth[y * w + x]
            if z < 4 { points.append(o + lens.ray(Float(x) + 0.5, Float(y) + 0.5) * z) }
        }
        let plane = TablePlane(y: SimWorld.tableY, center: SimWorld.tableCenter, half: SimWorld.tableHalf)
        var reported = lens
        if poseNoise > 0 {
            let s = Float(t)
            reported.cam.columns.3 += SIMD4(sin(s * 0.9), 0.6 * sin(s * 1.3 + 1), sin(s * 0.7 + 2), 0) * poseNoise
        }
        var frame = CameraFrame(pixels: pb, time: time, lens: reported, uiTurns: uiTurns, planes: [plane], points: points, truth: truth)
        if depthModel == "lidar" { frame.lidar = fakeLidar(truth) }
        return frame
    }

    /// `-depthModel lidar`：装成有激光雷达的手机。256×192，带一点噪声；
    /// 物体轮廓那一圈（前后深度差得多的地方）像真的一样标成「没量准」。
    private func fakeLidar(_ truth: SimTruth) -> MetricDepth {
        let lw = 256, lh = 192
        var d = [Float](repeating: 0, count: lw * lh)
        var rng = Rand(UInt64(frameIndex) &* 31 &+ 5)
        for y in 0..<lh {
            for x in 0..<lw {
                let sx = min(w - 1, Int((Float(x) + 0.5) * Float(w) / Float(lw))), sy = min(h - 1, Int((Float(y) + 0.5) * Float(h) / Float(lh)))
                let z = truth.depth[sy * w + sx]
                d[y * lw + x] = z < 5 ? z * (1 + rng.range(-0.004, 0.004)) + 0.003 : 0
            }
        }
        var out = d
        for y in 1..<lh - 1 {
            for x in 1..<lw - 1 {
                let z = d[y * lw + x]
                if z <= 0 { continue }
                var lo = z, hi = z
                for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                    let q = d[(y + dy) * lw + x + dx]
                    if q > 0 { lo = min(lo, q); hi = max(hi, q) }
                }
                if hi - lo > 0.04 * z { out[y * lw + x] = 0 }
            }
        }
        return MetricDepth(w: lw, h: lh, d: out)
    }

    /// `-simSubjects YES`：模拟器里也试试系统抠图（核对那段代码走得通）。
    /// `-simSubjects truth`：拿标准答案装成系统抠图的结果——和真的一样只有 512×512 的分辨率，一样东西一个编号。
    private static let subjectMode = Args.string("-simSubjects") ?? ""

    func subjects(for frame: CameraFrame, width: Int, height: Int) -> [UInt8]? {
        if Self.subjectMode == "truth", let t = frame.truth {
            return Self.fakeSubjects(t, rect: SIMD4(0, 0, Float(t.w), Float(t.h)), width: width, height: height)
        }
        return Args.flag("-simSubjects") ? SubjectMasks.run(frame.pixels, width: width, height: height, turns: frame.uiTurns) : nil
    }

    func subjects(for frame: CameraFrame, detail: DetailCrop.Shot) -> [UInt8]? {
        if Self.subjectMode == "truth", let t = frame.truth { return Self.fakeSubjects(t, rect: detail.rect, width: detail.w, height: detail.h) }
        return Args.flag("-simSubjects") ? SubjectMasks.run(detail.pixels, width: detail.w, height: detail.h, turns: frame.uiTurns) : nil
    }

    /// 画面里 `rect` 那一块（x, y, 宽, 高）的「抠图」：先落到 512×512 的格子上（系统抠图就这么粗），再放到要的大小。
    private static func fakeSubjects(_ t: SimTruth, rect: SIMD4<Float>, width: Int, height: Int) -> [UInt8]? {
        let g = 512
        var grid = [UInt8](repeating: 0, count: g * g)
        var any = false
        for gy in 0..<g {
            for gx in 0..<g {
                let x = min(t.w - 1, max(0, Int(rect.x + (Float(gx) + 0.5) / Float(g) * rect.z)))
                let y = min(t.h - 1, max(0, Int(rect.y + (Float(gy) + 0.5) / Float(g) * rect.w)))
                let id = t.ids[y * t.w + x]
                if id >= 2 { grid[gy * g + gx] = id - 1; any = true }
            }
        }
        guard any else { return nil }
        var out = [UInt8](repeating: 0, count: width * height)
        for v in 0..<height {
            let gy = min(g - 1, Int((Float(v) + 0.5) / Float(height) * Float(g)))
            for u in 0..<width { out[v * width + u] = grid[gy * g + min(g - 1, Int((Float(u) + 0.5) / Float(width) * Float(g)))] }
        }
        return out
    }

    func disparity(for frame: CameraFrame) -> Disparity? {
        // `-depthModel net`：真的跑单目深度模型（和真机同一条路，只是画面是合成的）。
        if depthModel == "net" { return MonoDepthEstimator.shared?.run(frame.pixels) }
        guard let truth = frame.truth else { return nil }
        let dw = 320, dh = 240, step = w / dw
        var d = [Float](repeating: 0, count: dw * dh)
        for y in 0..<dh {
            for x in 0..<dw { d[y * dw + x] = 1 / max(truth.depth[(y * step) * w + x * step], 0.05) }
        }
        guard depthModel == "mono" else { return Disparity(w: dw, h: dh, d: d) }
        // 像单目模型那样弄脏：边缘发糊（3×3 抹两遍），整体起伏几个百分点，再套一个它自己的缩放和偏移。
        var tmp = d
        for _ in 0..<2 {
            for y in 1..<dh - 1 {
                for x in 1..<dw - 1 {
                    var s: Float = 0
                    for dy in -1...1 { for dx in -1...1 { s += d[(y + dy) * dw + x + dx] } }
                    tmp[y * dw + x] = s / 9
                }
            }
            d = tmp
        }
        let seed = Float(Int(frame.time * 1000) % 977)
        let a = 0.6 + 0.3 * Noise.value(V3(seed, 0.5, 0.5)), b = 0.15 * Noise.value(V3(0.5, seed, 0.5))
        for y in 0..<dh {
            for x in 0..<dw {
                let ripple = 1 + 0.05 * (Noise.value(V3(Float(x) / 70, Float(y) / 70, seed)) - 0.5)
                d[y * dw + x] = (d[y * dw + x] * ripple - b) / a
            }
        }
        return Disparity(w: dw, h: dh, d: d)
    }
}
