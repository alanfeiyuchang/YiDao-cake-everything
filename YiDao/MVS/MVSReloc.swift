import Foundation
import simd

/// 「镜头对模型」：扫描时的照片里认得出的特征点（带 3D 位置，就是对齐相机时三角化出来的那些）存成一张地图，
/// 之后拿现在镜头的画面去和它对，算出现在的相机在「扫描时的世界」里到底在哪。
///
/// 用处：ARKit 跑久了会漂（等照片建模那一两分钟，手机放下又拿起来），模型和真东西就错开了；
/// App 关掉再打开，ARKit 的世界整个换了一个。两种情况都是差一个「绕竖直轴转一下 + 平移」（重力方向 ARKit 一直是准的），
/// 所以只解 4 个数：转角 ψ 和平移 t。修正 D 的意思是：真正的相机 = D × 现在以为的相机。
extension MVS {
    struct RelocMap {
        static let fileName = "reloc.map"
        struct Obs {
            /// 拍到它的那张照片的相机位置（扫描时的世界）。
            var c: SIMD3<Float>
            /// 那张照片的焦距（像素，和描述子取样时的分辨率一致）。
            var f: Float
            /// 64 个数，×127 存成字节（取样时按重力摆正，见 `describe`）。
            var desc: [Int8]
        }
        var points: [SIMD3<Float>] = []
        /// 每个点 1～3 个观测（挑视线方向拉得最开的）。
        var obs: [[Obs]] = []
        var count: Int { points.count }

        /// 从对齐结果里取：观测越多的点越可靠，最多留 `maxPoints` 个。
        init(_ aligned: AlignResult, views: [View], maxPoints: Int = 5000, exclude: Set<Int> = []) {
            let order = aligned.tracks.indices.sorted { aligned.tracks[$0].obs.count > aligned.tracks[$1].obs.count }
            for ti in order.prefix(maxPoints * 2) {
                let t = aligned.tracks[ti]
                let x = t.x
                // 挑观测：先拿第一个，再挑和已选的方向差最大的，最多 3 个。
                var cands: [(dir: SIMD3<Double>, o: Obs)] = []
                for o in t.obs where !exclude.contains(o.view) {
                    let v = views[o.view], fe = aligned.feats.indices.contains(o.view) ? aligned.feats[o.view] : Features()
                    guard let k = fe.nearest(SIMD2<Float>(o.uv), within: 0.01) else { continue }
                    let d = fe.desc[(k * Features.dim)..<((k + 1) * Features.dim)].map { Int8(clamping: Int(($0 * 127).rounded())) }
                    cands.append((simd_normalize(v.cam.c - x), Obs(c: SIMD3<Float>(v.cam.c), f: Float(v.cam.fx), desc: d)))
                }
                guard cands.count >= 2 else { continue }
                var pick = [cands[0]]
                while pick.count < min(3, cands.count) {
                    var best = -1, bestCos = 2.0
                    for (i, c) in cands.enumerated() {
                        let m = pick.map { simd_dot($0.dir, c.dir) }.max() ?? 1
                        if m < bestCos { bestCos = m; best = i }
                    }
                    if best < 0 || bestCos > 0.995 { break }
                    pick.append(cands[best])
                }
                points.append(SIMD3<Float>(x))
                obs.append(pick.map { $0.o })
                if points.count >= maxPoints { break }
            }
        }

        // MARK: 存盘
        // "YDRM" 点数 u32，每点：xyz f32×3、观测数 u8，每个观测：c f32×3、f f32、描述子 64 字节。

        func data() -> Data {
            var d = Data("YDRM".utf8)
            func u32(_ v: Int) { var x = UInt32(v).littleEndian; d.append(Data(bytes: &x, count: 4)) }
            func f32(_ v: Float) { var x = v.bitPattern.littleEndian; d.append(Data(bytes: &x, count: 4)) }
            u32(points.count)
            for (p, os) in zip(points, obs) {
                f32(p.x); f32(p.y); f32(p.z)
                d.append(UInt8(os.count))
                for o in os {
                    f32(o.c.x); f32(o.c.y); f32(o.c.z); f32(o.f)
                    o.desc.withUnsafeBytes { d.append(contentsOf: $0) }
                }
            }
            return d
        }

        init?(data: Data) {
            guard data.count >= 8, data.prefix(4) == Data("YDRM".utf8) else { return nil }
            let bytes = [UInt8](data)
            var o = 4
            func u32() -> Int? {
                guard o + 4 <= bytes.count else { return nil }
                defer { o += 4 }
                return Int(UInt32(bytes[o]) | UInt32(bytes[o + 1]) << 8 | UInt32(bytes[o + 2]) << 16 | UInt32(bytes[o + 3]) << 24)
            }
            func f32() -> Float? { u32().map { Float(bitPattern: UInt32($0)) } }
            guard let n = u32(), n < 1_000_000 else { return nil }
            for _ in 0..<n {
                guard let x = f32(), let y = f32(), let z = f32(), o < bytes.count else { return nil }
                let k = Int(bytes[o]); o += 1
                var os: [Obs] = []
                for _ in 0..<k {
                    guard let cx = f32(), let cy = f32(), let cz = f32(), let f = f32(), o + 64 <= bytes.count else { return nil }
                    os.append(Obs(c: SIMD3(cx, cy, cz), f: f, desc: bytes[o..<(o + 64)].map { Int8(bitPattern: $0) }))
                    o += 64
                }
                points.append(SIMD3(x, y, z)); obs.append(os)
            }
        }
    }

    /// 对准的结果：修正 D（真正的相机 = D × 给的相机）。
    struct RelocResult {
        /// 绕竖直轴转的角度（弧度）和平移（米）。
        var yaw: Double
        var t: SIMD3<Double>
        var inliers: Int
        var matches: Int
        /// 内点的重投影误差中位数（像素）。
        var error: Double
        var note: String

        /// 作用在世界坐标上：p → Ry(yaw) p + t。
        func apply(_ p: SIMD3<Double>) -> SIMD3<Double> { rotY(yaw) * p + t }
        var matrix: simd_float4x4 {
            let r = rotY(yaw)
            var m = matrix_identity_float4x4
            m.columns.0 = SIMD4(Float(r.columns.0.x), Float(r.columns.0.y), Float(r.columns.0.z), 0)
            m.columns.1 = SIMD4(Float(r.columns.1.x), Float(r.columns.1.y), Float(r.columns.1.z), 0)
            m.columns.2 = SIMD4(Float(r.columns.2.x), Float(r.columns.2.y), Float(r.columns.2.z), 0)
            m.columns.3 = SIMD4(Float(t.x), Float(t.y), Float(t.z), 1)
            return m
        }
        /// 把相机挪过去。
        func apply(_ cam: Camera) -> Camera {
            var c = cam
            c.r = rotY(yaw) * cam.r
            c.c = apply(cam.c)
            return c
        }
        /// 先 a 后 b。
        static func then(_ a: RelocResult, _ b: RelocResult) -> RelocResult {
            var r = b
            r.yaw = a.yaw + b.yaw
            r.t = rotY(b.yaw) * a.t + b.t
            return r
        }
    }

    @inline(__always) static func rotY(_ a: Double) -> simd_double3x3 {
        let c = cos(a), s = sin(a)
        return simd_double3x3(columns: (SIMD3(c, 0, -s), SIMD3(0, 1, 0), SIMD3(s, 0, c)))
    }

    /// 现在这张画面（亮度图 + 大概的相机，已经在「扫描时的世界」里，只差一点）对地图。
    /// `radius`：预测位置周围多少像素里找（nil = 整张图里找，不信给的相机位置，App 重开、ARKit 没认回原来的世界时用）。
    static func relocate(_ map: RelocMap, image g: Gray, cam: Camera, radius: Double?) -> RelocResult? {
        let t0 = Date()
        let d = cam.r.transpose * SIMD3<Double>(0, 1, 0)
        let up = SIMD2<Float>(Float(d.x), Float(-d.y))
        var f = detect(g, up: up, maxPoints: 3000)
        if f.pts.count < 30 { return nil }
        f.index(w: g.w, h: g.h)
        let b2 = blur(blur(blur(g)))
        var vAxis = -up
        if simd_length(vAxis) < 1e-3 { vAxis = SIMD2(0, 1) }
        vAxis = simd_normalize(vAxis)
        let uAxis = SIMD2(vAxis.y, -vAxis.x)
        // 角点的描述子按取样间隔分档、用到再算（同一档的点共用）。
        var cache: [Int: [Float]] = [:]
        var valid: [Int: [Bool]] = [:]
        func descs(_ bucket: Int) -> ([Float], [Bool]) {
            if let c = cache[bucket], let v = valid[bucket] { return (c, v) }
            let sp = Float(2.5 * pow(2, Double(bucket) / 4))
            var out = [Float](repeating: 0, count: f.pts.count * 64), ok = [Bool](repeating: false, count: f.pts.count)
            var tmp = [Float](repeating: 0, count: 64)
            for (k, p) in f.pts.enumerated() where describe(b2, p, uAxis, vAxis, spacing: sp, into: &tmp) {
                ok[k] = true
                for i in 0..<64 { out[k * 64 + i] = tmp[i] }
            }
            cache[bucket] = out; valid[bucket] = ok
            return (out, ok)
        }
        // 1. 每个地图点找一个对应的角点。
        var matches: [(x: SIMD3<Double>, uv: SIMD2<Double>, point: Int)] = []
        let margin = 12.0
        for (pi, x32) in map.points.enumerated() {
            let x = SIMD3<Double>(x32)
            let toCam = cam.c - x
            let dist = simd_length(toCam)
            var q: (u: Double, v: Double, z: Double)?
            if radius != nil {
                let pr = cam.project(x)
                guard pr.z > 0.05, pr.u > margin, pr.v > margin, pr.u < Double(g.w) - margin, pr.v < Double(g.h) - margin else { continue }
                q = pr
            }
            // 每个观测一档（整张图找时三个观测都试；在附近找时只用方向最像的那个）。
            var tries: [(o: RelocMap.Obs, bucket: Int)] = []
            let os = map.obs[pi]
            if radius != nil {
                let dir = simd_normalize(toCam)
                guard let best = os.max(by: { simd_dot(simd_normalize(SIMD3<Double>($0.c) - x), dir) < simd_dot(simd_normalize(SIMD3<Double>($1.c) - x), dir) }),
                      simd_dot(simd_normalize(SIMD3<Double>(best.c) - x), dir) > cos(55 * Double.pi / 180) else { continue }
                // 同一块东西在这张画面里多大：(那张的距离 / 焦距) × (这张的焦距 / 距离)
                let s = 2.5 * (simd_length(SIMD3<Double>(best.c) - x) / Double(best.f)) * (cam.fx / dist)
                guard s > 1.0, s < 7 else { continue }
                tries = [(best, Int((log2(s / 2.5) * 4).rounded()))]
            } else {
                // 不知道站在哪：当作和拍照时差不多远。
                tries = os.map { ($0, Int((log2(cam.fx / Double($0.f)) * 4).rounded())) }
            }
            var best: (k: Int, s: Float) = (-1, -2), second: Float = -2
            for (o, bucket) in tries {
                let (dd, ok) = descs(bucket)
                func score(_ k: Int) -> Float {
                    var s: Float = 0
                    let base = k * 64
                    for i in 0..<64 { s += Float(o.desc[i]) * dd[base + i] }
                    return s / 127
                }
                func consider(_ k: Int) {
                    guard ok[k] else { return }
                    let s = score(k)
                    if s > best.s { second = max(second, best.s); best = (k, s) } else if s > second { second = s }
                }
                if let q, let r = radius {
                    let c = Features.cell
                    let x0 = max(0, Int((q.u - r) / Double(c))), x1 = min(f.gw - 1, Int((q.u + r) / Double(c)))
                    let y0 = max(0, Int((q.v - r) / Double(c))), y1 = min(f.gh - 1, Int((q.v + r) / Double(c)))
                    guard x0 <= x1, y0 <= y1 else { continue }
                    for cy in y0...y1 { for cx in x0...x1 { for k in f.cells[cy * f.gw + cx] {
                        let p = f.pts[Int(k)]
                        if (Double(p.x) - q.u) * (Double(p.x) - q.u) + (Double(p.y) - q.v) * (Double(p.y) - q.v) <= r * r { consider(Int(k)) }
                    } } }
                } else {
                    for k in 0..<f.pts.count { consider(k) }
                }
            }
            guard best.k >= 0, best.s > 0.75, (1 - best.s) < 0.75 * (1 - second) else { continue }
            matches.append((x, SIMD2<Double>(f.pts[best.k]), pi))
        }
        let dbg = ProcessInfo.processInfo.environment["RELOC_DEBUG"] != nil
        if dbg { print("    [r=\(radius ?? -1)] 角点 \(f.pts.count) 匹配 \(matches.count)") }
        guard matches.count >= 8 else { return nil }
        // 2. RANSAC：两对就能定一个（转角 + 平移）。
        let thr = radius == nil ? 8.0 : 5.0
        func errors(_ h: RelocResult) -> [Double] {
            // 世界点按修正的反方向挪回「给的相机」的世界，再投影。
            let rinv = rotY(-h.yaw)
            return matches.map { m in
                let p = cam.project(rinv * (m.x - h.t))
                return p.z > 0.02 ? simd_length(SIMD2(p.u, p.v) - m.uv) : 1e9
            }
        }
        let rays = matches.map { simd_normalize(cam.ray($0.uv.x, $0.uv.y)) }
        var rng = SystemRandomNumberGenerator()
        var bestH: RelocResult?, bestIn = 0
        let iters = radius == nil ? 1500 : 400
        for _ in 0..<iters {
            let i = Int.random(in: 0..<matches.count, using: &rng), j = Int.random(in: 0..<matches.count, using: &rng)
            if i == j { continue }
            for h in solve2(matches[i].x, rays[i], matches[j].x, rays[j], c: cam.c) {
                let n = errors(h).filter { $0 < thr }.count
                if n > bestIn { bestIn = n; bestH = h }
            }
        }
        if dbg { print("    [r=\(radius ?? -1)] 最多内点 \(bestIn)") }
        guard var h = bestH, bestIn >= 12 else { return nil }
        // 3. 内点上加鲁棒核再精修几轮（数值求导的高斯-牛顿，4 个未知数）。
        for _ in 0..<8 {
            let e = errors(h)
            let idx = e.indices.filter { e[$0] < thr * 2 }
            if idx.count < 8 { break }
            func resid(_ x: SIMD4<Double>) -> [Double] {
                let r = rotY(-x.w), t = SIMD3(x.x, x.y, x.z)
                var out: [Double] = []
                for k in idx {
                    let p = cam.project(r * (matches[k].x - t))
                    var du = p.u - matches[k].uv.x, dv = p.v - matches[k].uv.y
                    let n = (du * du + dv * dv).squareRoot()
                    if n > thr { let s = (thr / n).squareRoot(); du *= s; dv *= s }  // Huber
                    out.append(du); out.append(dv)
                }
                return out
            }
            let x0 = SIMD4(h.t.x, h.t.y, h.t.z, h.yaw)
            let r0 = resid(x0)
            var jtj = simd_double4x4(0), jtr = SIMD4<Double>(repeating: 0)
            var cols: [[Double]] = []
            for a in 0..<4 {
                var dx = SIMD4<Double>(repeating: 0); dx[a] = a == 3 ? 1e-5 : 1e-5
                let r1 = resid(x0 + dx)
                cols.append(zip(r1, r0).map { ($0 - $1) / 1e-5 })
            }
            for a in 0..<4 {
                for b in 0..<4 { jtj[a][b] = zip(cols[a], cols[b]).reduce(0) { $0 + $1.0 * $1.1 } }
                jtr[a] = zip(cols[a], r0).reduce(0) { $0 + $1.0 * $1.1 }
            }
            for a in 0..<4 { jtj[a][a] *= 1.001; jtj[a][a] += 1e-9 }
            let step = jtj.inverse * jtr
            let x1 = x0 - step
            h.t = SIMD3(x1.x, x1.y, x1.z); h.yaw = x1.w
            if simd_length(step) < 1e-7 { break }
        }
        // 合理性：内点在画面里要铺得开（挤在一小块里解出来的位置不可靠），离相机的远近要和拍照时差不多（错解常常是退到几十米外）。
        let e0 = errors(h)
        let ins = e0.indices.filter { e0[$0] < thr }
        guard ins.count >= 12 else { return nil }
        var lo = SIMD2<Double>(repeating: .infinity), hi = -lo
        var ratios: [Double] = []
        let fixed = h.apply(cam)
        for k in ins {
            lo = simd_min(lo, matches[k].uv); hi = simd_max(hi, matches[k].uv)
            let now = simd_length(fixed.c - matches[k].x)
            if let o = map.obs[matches[k].point].min(by: { simd_length(SIMD3<Double>($0.c) - matches[k].x) < simd_length(SIMD3<Double>($1.c) - matches[k].x) }) {
                ratios.append(now / max(simd_length(SIMD3<Double>(o.c) - matches[k].x), 1e-3))
            }
        }
        ratios.sort()
        let spread = (hi - lo) / SIMD2(Double(g.w), Double(g.h))
        let ratio = ratios.isEmpty ? 1 : ratios[ratios.count / 2]
        if dbg { print(String(format: "    铺开 %.2f×%.2f，远近比 %.2f", spread.x, spread.y, ratio)) }
        guard spread.x > 0.2, spread.y > 0.2, ratio > 0.33, ratio < 3 else { return nil }
        let e = e0.sorted()
        let inl = e.filter { $0 < thr }
        h.inliers = inl.count
        h.matches = matches.count
        h.error = inl.isEmpty ? 99 : inl[inl.count / 2]
        h.note = String(format: "%d 个角点，%d 对匹配，%d 个内点，误差中位 %.1f 像素，修正 转 %.2f° 挪 %.1f 毫米（%.0f 毫秒）", f.pts.count, matches.count, h.inliers, h.error,
                        h.yaw * 180 / .pi, simd_length(h.t) * 1000, Date().timeIntervalSince(t0) * 1000)
        return h
    }

    /// 先在预测位置附近找；找不到（偏得太多）就整张图找；最后在小范围里收紧。
    static func relocate(_ map: RelocMap, image g: Gray, cam: Camera, coarse: Double? = 160) -> RelocResult? {
        var a = coarse.flatMap { relocate(map, image: g, cam: cam, radius: $0) }
        if a == nil || a!.inliers < 30 {
            if let w = relocate(map, image: g, cam: cam, radius: nil), w.inliers >= 20, w.inliers > (a?.inliers ?? 0) { a = w }
        }
        guard let a, a.inliers >= 15 else { return nil }
        guard let b = relocate(map, image: g, cam: a.apply(cam), radius: 10), b.inliers >= 15 else { return a }
        var r = RelocResult.then(a, b)
        r.inliers = b.inliers; r.matches = b.matches; r.error = b.error
        r.note = a.note + "；收紧：" + b.note
        return r
    }

    /// 两对「世界点 ↔ 视线」定修正（重力方向已知）：Xi − t = Ry(ψ)(c + λi bi)。
    /// 竖直方向和水平距离各给一个方程解出 λ1、λ2（一个一次、一个二次），再定 ψ 和 t。最多两个解。
    static func solve2(_ x1: SIMD3<Double>, _ b1: SIMD3<Double>, _ x2: SIMD3<Double>, _ b2: SIMD3<Double>, c: SIMD3<Double>) -> [RelocResult] {
        var (x1, b1, x2, b2) = (x1, b1, x2, b2)
        if abs(b1.y) < abs(b2.y) { swap(&x1, &x2); swap(&b1, &b2) }
        guard abs(b1.y) > 0.03 else { return [] }
        let D = x1 - x2
        // λ1 = α + β λ2
        let alpha = D.y / b1.y, beta = b2.y / b1.y
        let p = SIMD2(alpha * b1.x, alpha * b1.z)
        let q = SIMD2(beta * b1.x - b2.x, beta * b1.z - b2.z)
        let A = simd_dot(q, q), B = 2 * simd_dot(p, q), C = simd_dot(p, p) - (D.x * D.x + D.z * D.z)
        guard A > 1e-12 else { return [] }
        let disc = B * B - 4 * A * C
        guard disc >= 0 else { return [] }
        var out: [RelocResult] = []
        for l2 in [(-B + disc.squareRoot()) / (2 * A), (-B - disc.squareRoot()) / (2 * A)] {
            let l1 = alpha + beta * l2
            guard l1 > 0.02, l2 > 0.02 else { continue }
            let e = l1 * b1 - l2 * b2
            let yaw = atan2(e.z * D.x - e.x * D.z, e.x * D.x + e.z * D.z)
            let t = x1 - rotY(yaw) * (c + l1 * b1)
            out.append(RelocResult(yaw: yaw, t: t, inliers: 0, matches: 0, error: 0, note: ""))
        }
        return out
    }
}

extension MVS.Features {
    /// 离 p 最近、且在 `within` 像素以内的角点。
    func nearest(_ p: SIMD2<Float>, within r: Float) -> Int? {
        guard gw > 0 else { return nil }
        let cx = min(max(Int(p.x) / Self.cell, 0), gw - 1), cy = min(max(Int(p.y) / Self.cell, 0), gh - 1)
        var best: Int?, bd = r * r
        for y in max(0, cy - 1)...min(gh - 1, cy + 1) {
            for x in max(0, cx - 1)...min(gw - 1, cx + 1) {
                for k in cells[y * gw + x] {
                    let d = simd_length_squared(pts[Int(k)] - p)
                    if d <= bd { bd = d; best = Int(k) }
                }
            }
        }
        return best
    }
}

extension MVS {
    /// 亮度图缩放到 w×h（面积平均），还是浮点。
    static func resampleGray(_ g: Gray, _ w: Int, _ h: Int) -> Gray {
        let b = resample(g, w, h)
        return Gray(w: w, h: h, px: b.map { Float($0) / 255 })
    }
}
