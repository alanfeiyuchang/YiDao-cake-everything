import CoreVideo
import Foundation
import QuartzCore
import simd

/// 镜头对模型：玩的时候隔一会儿拿相机画面去对扫描时的照片（对准地图，见 MVS/MVSReloc.swift），
/// 算出 ARKit 这段时间漂了多少（绕竖直轴转一点 + 平移一点），之后每一帧的相机、桌面、特征点都按它挪回去。
///
/// 为什么要：ARKit 的世界会慢慢漂，精细模型一等就是几十秒到几分钟，等回来模型和真东西就错开了；
/// App 切到后台再回来，ARKit 甚至可能重新定了原点。对上地图以后这两种都能拉回来（后一种走整张图找）。
///
/// 修正的意思：真的相机 = fix × ARKit 给的相机（fix 作用在世界坐标上：p ↦ Ry(yaw)·p + t）。
@MainActor
final class Relocalizer {
    nonisolated static let enabled = Args.string("-reloc") != "off"

    /// 扫描时的照片对齐出来的地图（新扫描开始就清掉，新的建模对齐完再给）。
    private(set) var map: MVS.RelocMap?
    /// 玩 / 等建模的时候才对（扫描时世界是扫描自己定的，不能动）。
    var active = false
    /// 正在用的修正（往 `target` 慢慢靠，免得画面一跳）和最近一次估出来的。
    private(set) var fix = Relocalizer.identity
    private var target = Relocalizer.identity
    /// 大跳（> 3 厘米或 > 1.5°）先记着，下一次估的和它对得上才信。
    private var pending: MVS.RelocResult?
    private var busy = false
    private var lastTry = 0.0
    private var lastTime = 0.0
    /// 刚给了地图 / 刚从后台回来：先密一点对，几次以后放慢。
    private var eager = 0
    /// 上一次的结果（日志和右下角小字用）。
    private(set) var note = ""
    private var tries = 0, hits = 0
    /// 刚回到前台：ARKit 可能整个换了原点，先整张图找。
    private var lost = false
    /// 还没对上（重开 App「继续上次」时，对上之前东西摆在哪都是错的）。
    var isLost: Bool { lost }

    nonisolated static let identity = MVS.RelocResult(yaw: 0, t: .zero, inliers: 0, matches: 0, error: 0, note: "")

    func setMap(_ m: MVS.RelocMap?) {
        map = m
        pending = nil
        eager = m == nil ? 0 : 4
        if let m { log("镜头对模型：拿到地图（\(m.count) 个点），开始对") }
    }

    /// App 回到前台（ARKit 重启过）：先整张图找，快一点对。
    func resumed() {
        guard map != nil else { return }
        lost = true
        eager = 6
        pending = nil
    }

    /// 修正一帧（每帧调，主线程）。顺便让正在用的修正往目标靠一点。
    func correct(_ f: CameraFrame) -> CameraFrame {
        let dt = lastTime > 0 ? max(0, min(f.time - lastTime, 0.2)) : 0
        lastTime = f.time
        let a = 1 - exp(-dt / 0.25)
        fix.yaw += (target.yaw - fix.yaw) * a
        fix.t += (target.t - fix.t) * a
        if fix.yaw == 0 && fix.t == .zero { return f }
        return Self.apply(fix, to: f)
    }

    nonisolated static func apply(_ d: MVS.RelocResult, to f: CameraFrame) -> CameraFrame {
        var g = f
        let m = d.matrix
        g.lens.cam = m * f.lens.cam
        g.points = f.points.map { m.point($0) }
        g.planes = f.planes.map { p in
            var q = p
            q.center = m.point(p.center)
            q.y = q.center.y
            return q
        }
        return g
    }

    /// 看一帧没修正过的画面（主线程）：到点了就拿去后台对一次。
    func observe(_ raw: CameraFrame) {
        guard Self.enabled, active, let map, !busy, raw.tracking else { return }
        let now = CACurrentMediaTime()
        guard now - lastTry > (eager > 0 ? 0.35 : 1.0) else { return }
        lastTry = now
        busy = true
        let guess = target, global = lost
        let pixels = raw.pixels, lens = raw.lens
        Task.detached(priority: .utility) {
            let t0 = CACurrentMediaTime()
            let result: MVS.RelocResult? = {
                guard let g = Self.gray(pixels) else { return nil }
                let cam = guess.apply(Self.camera(lens, w: g.w, h: g.h))
                // 回到前台时 ARKit 的原点可能全变了：不信给的位置，整张图找（再收紧）。
                return global ? MVS.relocate(map, image: g, cam: cam, coarse: nil) : MVS.relocate(map, image: g, cam: cam)
            }()
            let ms = (CACurrentMediaTime() - t0) * 1000
            await MainActor.run { self.finish(result, guess: guess, ms: ms) }
        }
    }

    private func finish(_ r: MVS.RelocResult?, guess: MVS.RelocResult, ms: Double) {
        busy = false
        tries += 1
        if eager > 0 { eager -= 1 }
        // 整张图找的（重开 / 回前台）没有「下一次确认」这道关，门槛高一点。
        guard let r, r.inliers >= (lost ? 35 : 25), r.error < 3.5 else {
            if tries <= 3 || tries % 20 == 0 { log(String(format: "镜头对模型：这次没对上（%.0f 毫秒；共对上 %d/%d 次）", ms, hits, tries)) }
            return
        }
        let next = MVS.RelocResult.then(guess, r)
        let jump = simd_length(next.t - target.t), turn = abs(next.yaw - target.yaw) * 180 / .pi
        if !lost && (jump > 0.03 || turn > 1.5) {
            // 大跳：要连着两次说法一致才信（偶尔会有看着像、其实对错了的）。
            if let p = pending, simd_length(p.t - next.t) < 0.01, abs(p.yaw - next.yaw) * 180 / .pi < 0.5 {
                pending = nil
            } else {
                pending = next
                log(String(format: "镜头对模型：估出来跳了 %.0f 毫米 / %.1f°，等下一次确认", jump * 1000, turn))
                return
            }
        }
        pending = nil
        if lost {
            // 回到前台第一次对上：直接跳过去（这时候画面本来就是错的，慢慢靠反而难看）。
            fix = next
            lost = false
        }
        target = next
        hits += 1
        note = String(format: "转 %+.2f° 挪 %.0f 毫米", next.yaw * 180 / .pi, simd_length(next.t) * 1000)
        if hits <= 3 || hits % 15 == 0 || jump > 0.005 {
            log(String(format: "镜头对模型：修正 转 %+.2f° 挪 (%+.1f, %+.1f, %+.1f) 毫米，%d 内点，误差 %.1f 像素，%.0f 毫秒（对上 %d/%d 次）",
                       next.yaw * 180 / .pi, next.t.x * 1000, next.t.y * 1000, next.t.z * 1000, r.inliers, r.error, ms, hits, tries))
        }
    }

    /// 新扫描开始：地图作废；已经在用的修正留着（之后扫描拍的东西都在修正过的世界里，跟着它走才一致）。
    func reset() {
        map = nil
        pending = nil
        lost = false
    }

    // MARK: 转换

    nonisolated static func camera(_ l: Pinhole, w: Int, h: Int) -> MVS.Camera {
        let c = l.cam
        let r = simd_double3x3(columns: (SIMD3<Double>(c.columns.0.xyz), SIMD3<Double>(c.columns.1.xyz), SIMD3<Double>(c.columns.2.xyz)))
        let cam = MVS.Camera(r: MVS.orthonormalized(r), c: SIMD3<Double>(c.columns.3.xyz), fx: Double(l.fx), fy: Double(l.fy), cx: Double(l.cx), cy: Double(l.cy), w: l.w, h: l.h)
        return w == l.w ? cam : cam.scaled(Double(w) / Double(l.w))
    }

    /// BGRA 画面 → 亮度图（0…1）。
    nonisolated static func gray(_ pb: CVPixelBuffer) -> MVS.Gray? {
        guard CVPixelBufferGetPixelFormatType(pb) == kCVPixelFormatType_32BGRA else { return nil }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), stride = CVPixelBufferGetBytesPerRow(pb)
        var g = MVS.Gray(w: w, h: h)
        g.px.withUnsafeMutableBufferPointer { out in
            for y in 0..<h {
                let row = (base + y * stride).assumingMemoryBound(to: UInt8.self)
                for x in 0..<w {
                    out[y * w + x] = (0.114 * Float(row[x * 4]) + 0.587 * Float(row[x * 4 + 1]) + 0.299 * Float(row[x * 4 + 2])) * (1 / 255)
                }
            }
        }
        return g
    }
}

/// 把修正套在任何画面来源外面：Game 拿到的每一帧、扫描时另拍的高清静帧都已经修正过，后面的代码不用管漂移。
/// 模拟器测试用 `-relocDrift 度每分钟,毫米每分钟`：给原始画面加一个越来越大的假漂移（玩的阶段开始算），看能不能拉回来。
/// 不标主线程：`disparity` 这些会在后台线程调，直接转给里面那个；`takeFrame` / `captureStill` 只在主线程调。
final class RelocSource: FrameSource, @unchecked Sendable {
    let inner: FrameSource
    let reloc: Relocalizer
    private let drift: (deg: Double, mm: Double)? = Args.string("-relocDrift").flatMap { s in
        let p = s.split(separator: ",").compactMap { Double($0) }
        return p.count == 2 ? (p[0], p[1]) : nil
    }
    private var driftStart: Double?
    /// 模拟器测试「App 重开、ARKit 换了一个世界」：`-relocOffset 度,毫米` 一开始就给原始画面加一个固定的偏差。
    private let offset: MVS.RelocResult? = Args.string("-relocOffset").flatMap { s in
        let p = s.split(separator: ",").compactMap { Double($0) }
        guard p.count == 2 else { return nil }
        return MVS.RelocResult(yaw: -p[0] * .pi / 180, t: SIMD3(-p[1], -p[1] * 0.2, p[1] * 0.5) / 1000, inliers: 0, matches: 0, error: 0, note: "")
    }

    init(_ inner: FrameSource, reloc: Relocalizer) {
        self.inner = inner
        self.reloc = reloc
    }

    /// 假漂移从现在开始算。
    @MainActor func startDrift() { if drift != nil, driftStart == nil { driftStart = CACurrentMediaTime(); log("镜头对模型：开始加假漂移 \(drift!)") } }

    func start() { inner.start() }
    func stop() { inner.stop() }
    var statusLine: String { inner.statusLine }

    func takeFrame() -> CameraFrame? {
        guard var f = inner.takeFrame() else { return nil }
        if let offset { f = Relocalizer.apply(offset, to: f) }
        if let drift, let t0 = driftStart {
            let m = (CACurrentMediaTime() - t0) / 60
            let d = MVS.RelocResult(yaw: -drift.deg * m * .pi / 180, t: SIMD3(drift.mm, drift.mm * 0.3, -drift.mm * 0.6) * (-m / 1000), inliers: 0, matches: 0, error: 0, note: "")
            f = Relocalizer.apply(d, to: f)
        }
        let frame = f
        return MainActor.assumeIsolated {
            reloc.observe(frame)
            return reloc.correct(frame)
        }
    }

    func disparity(for frame: CameraFrame) -> Disparity? { inner.disparity(for: frame) }
    func subjects(for frame: CameraFrame, width: Int, height: Int) -> [UInt8]? { inner.subjects(for: frame, width: width, height: height) }
    func subjects(for frame: CameraFrame, detail: DetailCrop.Shot) -> [UInt8]? { inner.subjects(for: frame, detail: detail) }
    func lockExposure(_ locked: Bool) { inner.lockExposure(locked) }
    func keepRaw(_ on: Bool) { inner.keepRaw(on) }

    func captureStill(_ done: @escaping @Sendable (StillFrame?) -> Void) -> Bool {
        let fix = MainActor.assumeIsolated { reloc.fix }
        return inner.captureStill { still in
            guard var still else { done(nil); return }
            still.lens.cam = fix.matrix * still.lens.cam
            done(still)
        }
    }
}
