import Foundation
import simd

/// 对齐相机的第一步：每张照片找角点、算描述子，在相邻照片之间按 ARKit 给的相机位置沿极线找对应点，连成「轨迹」。
///
/// 没用 SIFT 那种转不变、缩放不变的描述子：手机给了重力方向，每张照片的角点都按重力方向摆正了再取样；
/// 又知道大概的相机位置，只在极线附近、主物件周围那个球里找，描述子不用那么挑。
extension MVS {
    struct Features {
        var pts: [SIMD2<Float>] = []
        /// 每个点 64 个数（8×8 取样，减均值、归一化）。
        var desc: [Float] = []
        /// 按 32 像素的格子索引：cell → 点的下标。
        var cells: [[Int32]] = []
        var gw = 0, gh = 0
        static let cell = 32
        static let dim = 64
    }

    struct Track {
        var obs: [(view: Int, uv: SIMD2<Double>)]
        var x: SIMD3<Double>
    }

    // MARK: 角点

    /// 5 抽头的二项式模糊（σ≈1），横竖各一遍。
    static func blur(_ g: Gray) -> Gray {
        let w = g.w, h = g.h
        var tmp = [Float](repeating: 0, count: w * h), out = [Float](repeating: 0, count: w * h)
        g.px.withUnsafeBufferPointer { s in
            tmp.withUnsafeMutableBufferPointer { t in
                for y in 0..<h {
                    let r = y * w
                    for x in 0..<w {
                        let a = s[r + max(x - 2, 0)], b = s[r + max(x - 1, 0)], c = s[r + x], d = s[r + min(x + 1, w - 1)], e = s[r + min(x + 2, w - 1)]
                        t[r + x] = (a + e + 4 * (b + d) + 6 * c) * (1 / 16)
                    }
                }
            }
        }
        tmp.withUnsafeBufferPointer { s in
            out.withUnsafeMutableBufferPointer { t in
                for y in 0..<h {
                    let ra = max(y - 2, 0) * w, rb = max(y - 1, 0) * w, rc = y * w, rd = min(y + 1, h - 1) * w, re = min(y + 2, h - 1) * w
                    for x in 0..<w {
                        t[rc + x] = (s[ra + x] + s[re + x] + 4 * (s[rb + x] + s[rd + x]) + 6 * s[rc + x]) * (1 / 16)
                    }
                }
            }
        }
        return Gray(w: w, h: h, px: out)
    }

    /// 找角点（Shi-Tomasi，最小特征值）+ 描述子。`up` = 重力「上」在这张图里的方向（像素坐标，v 朝下）。
    static func detect(_ g: Gray, up: SIMD2<Float>, maxPoints: Int = 2500, mask: ((Float, Float) -> Bool)? = nil) -> Features {
        let w = g.w, h = g.h
        let b1 = blur(g)
        // 结构张量
        var ixx = [Float](repeating: 0, count: w * h), iyy = ixx, ixy = ixx
        b1.px.withUnsafeBufferPointer { s in
            for y in 1..<(h - 1) {
                for x in 1..<(w - 1) {
                    let i = y * w + x
                    let gx = (s[i + 1] - s[i - 1]) * 0.5, gy = (s[i + w] - s[i - w]) * 0.5
                    ixx[i] = gx * gx; iyy[i] = gy * gy; ixy[i] = gx * gy
                }
            }
        }
        let sxx = blur(Gray(w: w, h: h, px: ixx)), syy = blur(Gray(w: w, h: h, px: iyy)), sxy = blur(Gray(w: w, h: h, px: ixy))
        var resp = [Float](repeating: 0, count: w * h)
        var top: Float = 0
        for i in 0..<(w * h) {
            let a = sxx.px[i], c = syy.px[i], b = sxy.px[i]
            let m = (a + c) * 0.5, d = ((a - c) * 0.5) * ((a - c) * 0.5) + b * b
            let r = m - d.squareRoot()
            resp[i] = r
            if r > top { top = r }
        }
        let thresh = max(top * 0.004, 2e-6)
        // 分格子挑：每格最多几个，保证铺得开。
        let cellSide = 40
        let cw = (w + cellSide - 1) / cellSide, ch = (h + cellSide - 1) / cellSide
        let perCell = max(2, maxPoints / max(cw * ch, 1) + 1)
        var buckets = [[(Float, Int)]](repeating: [], count: cw * ch)
        let border = 14
        resp.withUnsafeBufferPointer { r in
            for y in border..<(h - border) {
                for x in border..<(w - border) {
                    let i = y * w + x
                    let v = r[i]
                    if v < thresh { continue }
                    var peak = true
                    outer: for dy in -2...2 {
                        for dx in -2...2 where dx != 0 || dy != 0 {
                            if r[i + dy * w + dx] >= v { peak = false; break outer }
                        }
                    }
                    if !peak { continue }
                    if let mask, !mask(Float(x), Float(y)) { continue }
                    buckets[(y / cellSide) * cw + x / cellSide].append((v, i))
                }
            }
        }
        var picked: [Int] = []
        for var b in buckets where !b.isEmpty {
            b.sort { $0.0 > $1.0 }
            picked += b.prefix(perCell).map { $0.1 }
        }
        if picked.count > maxPoints {
            picked.sort { resp[$0] > resp[$1] }
            picked = Array(picked.prefix(maxPoints))
        }
        // 描述子取样用更糊一点的图。
        let b2 = blur(blur(b1))
        var vAxis = -up
        if simd_length(vAxis) < 1e-3 { vAxis = SIMD2(0, 1) }
        vAxis = simd_normalize(vAxis)
        let uAxis = SIMD2(vAxis.y, -vAxis.x)
        var f = Features()
        f.pts.reserveCapacity(picked.count)
        f.desc.reserveCapacity(picked.count * Features.dim)
        var d = [Float](repeating: 0, count: Features.dim)
        for i in picked {
            let x = i % w, y = i / w
            // 二次拟合到亚像素。
            let c = resp[i], l = resp[i - 1], rr = resp[i + 1], u = resp[i - w], dn = resp[i + w]
            let ox = (l - rr) / (2 * (l - 2 * c + rr) - 1e-12), oy = (u - dn) / (2 * (u - 2 * c + dn) - 1e-12)
            let p = SIMD2(Float(x) + min(max(ox, -0.5), 0.5), Float(y) + min(max(oy, -0.5), 0.5))
            if describe(b2, p, uAxis, vAxis, into: &d) {
                f.pts.append(p)
                f.desc += d
            }
        }
        f.index(w: w, h: h)
        return f
    }

    /// 8×8 取样（间隔 2.5 像素，按重力摆正），减均值、归一化。太平的（没纹理）不要。
    @inline(__always) static func describe(_ g: Gray, _ p: SIMD2<Float>, _ ua: SIMD2<Float>, _ va: SIMD2<Float>, into d: inout [Float]) -> Bool {
        describe(g, p, ua, va, spacing: 2.5, into: &d)
    }

    /// 同上，取样间隔可以改（另一张照片里同一块东西大小不一样时，按比例放大缩小）。
    @inline(__always) static func describe(_ g: Gray, _ p: SIMD2<Float>, _ ua: SIMD2<Float>, _ va: SIMD2<Float>, spacing: Float, into d: inout [Float]) -> Bool {
        var mean: Float = 0
        for j in 0..<8 {
            for i in 0..<8 {
                let o = ua * ((Float(i) - 3.5) * spacing) + va * ((Float(j) - 3.5) * spacing)
                let v = g.sample(p.x + o.x, p.y + o.y)
                d[j * 8 + i] = v
                mean += v
            }
        }
        mean /= 64
        var ss: Float = 0
        for k in 0..<64 { d[k] -= mean; ss += d[k] * d[k] }
        if ss < 64 * 0.004 * 0.004 { return false }
        let inv = 1 / ss.squareRoot()
        for k in 0..<64 { d[k] *= inv }
        return true
    }

    // MARK: 配对

    /// 每张照片挑一些「看同一样东西、角度差不多」的照片配对。
    static func pairs(_ views: [View], scene: Scene, maxAngle: Double = 40, perView: Int = 10) -> [(Int, Int)] {
        let center = scene.center
        let dirs = views.map { simd_normalize($0.cam.c - center) }
        let dist = views.map { simd_length($0.cam.c - center) }
        var set = Set<Int>()
        let n = views.count
        for i in 0..<n {
            var cand: [(Double, Int)] = []
            for j in 0..<n where j != i {
                let a = acos(min(max(simd_dot(dirs[i], dirs[j]), -1), 1)) * 180 / .pi
                let ratio = dist[i] / dist[j]
                if a < maxAngle, ratio > 0.6, ratio < 1.67 { cand.append((a, j)) }
            }
            cand.sort { $0.0 < $1.0 }
            for (_, j) in cand.prefix(perView) { set.insert(min(i, j) * 100_000 + max(i, j)) }
        }
        return set.sorted().map { ($0 / 100_000, $0 % 100_000) }
    }

    /// 在 j 里沿 i 的点的极线找对应点。只在「主物件周围的球」里找（球外的点不配）。band = 离极线多远还算（像素）。
    /// 返回 (i 里的下标, j 里的下标, 分数)，互相都是对方最好的那个才留。
    static func match(_ vi: View, _ fi: Features, _ vj: View, _ fj: Features, sphere: (c: SIMD3<Double>, r: Double), band: Double,
                      minScore: Float = 0.78) -> [(Int32, Int32, Float)] {
        let ab = bestAlong(vi, fi, vj, fj, sphere: sphere, band: band, minScore: minScore)
        let ba = bestAlong(vj, fj, vi, fi, sphere: sphere, band: band, minScore: minScore)
        var out: [(Int32, Int32, Float)] = []
        for (a, m) in ab.enumerated() where m.0 >= 0 {
            if ba[Int(m.0)].0 == Int32(a) { out.append((Int32(a), m.0, m.1)) }
        }
        return out
    }

    private static func bestAlong(_ vi: View, _ fi: Features, _ vj: View, _ fj: Features, sphere: (c: SIMD3<Double>, r: Double), band: Double,
                                  minScore: Float) -> [(Int32, Float)] {
        var best = [(Int32, Float)](repeating: (-1, 0), count: fi.pts.count)
        let ci = vi.cam, cj = vj.cam
        let dim = Features.dim
        let cell = Double(Features.cell)
        let reach = Int((band / cell).rounded(.up))
        var seen = [Int32](repeating: -1, count: fj.gw * fj.gh)
        fi.desc.withUnsafeBufferPointer { da in
            fj.desc.withUnsafeBufferPointer { db in
                for a in 0..<fi.pts.count {
                    let p = fi.pts[a]
                    let d = simd_normalize(ci.ray(Double(p.x), Double(p.y)))
                    // 视线和球的交段
                    let oc = ci.c - sphere.c
                    let bq = simd_dot(oc, d), cq = simd_length_squared(oc) - sphere.r * sphere.r
                    let disc = bq * bq - cq
                    if disc <= 0 { continue }
                    let s = disc.squareRoot()
                    let t0 = max(-bq - s, 0.03), t1 = -bq + s
                    if t1 <= t0 { continue }
                    // 交段投到 j 上（要都在 j 前面）
                    var q0 = cj.project(ci.c + d * t0), q1 = cj.project(ci.c + d * t1)
                    if q0.z <= 0.02 && q1.z <= 0.02 { continue }
                    if q0.z <= 0.02 || q1.z <= 0.02 {
                        // 一头在镜头后面：截到镜头前面一点。
                        var lo = t0, hi = t1
                        let front = q0.z > 0.02
                        for _ in 0..<30 {
                            let m = (lo + hi) / 2
                            if (cj.project(ci.c + d * m).z > 0.02) == front { if front { lo = m } else { hi = m } } else { if front { hi = m } else { lo = m } }
                        }
                        if front { q1 = cj.project(ci.c + d * lo) } else { q0 = cj.project(ci.c + d * hi) }
                    }
                    let e0 = SIMD2(q0.u, q0.v), e1 = SIMD2(q1.u, q1.v)
                    let seg = e1 - e0
                    let len = simd_length(seg)
                    let dir = len > 1e-9 ? seg / len : SIMD2(1, 0)
                    let steps = Int(len / (cell * 0.75)) + 1
                    var bestS: Float = -2, second: Float = -2, bestB: Int32 = -1
                    let base = a * dim
                    let stamp = Int32(a)
                    for s in 0...steps {
                        let q = e0 + seg * (Double(s) / Double(max(steps, 1)))
                        let cx = Int(floor(q.x / cell)), cy = Int(floor(q.y / cell))
                        for gy in (cy - reach)...(cy + reach) where gy >= 0 && gy < fj.gh {
                            for gx in (cx - reach)...(cx + reach) where gx >= 0 && gx < fj.gw {
                                let ci2 = gy * fj.gw + gx
                                if seen[ci2] == stamp { continue }
                                seen[ci2] = stamp
                                for b32 in fj.cells[ci2] {
                                    let b = Int(b32)
                                    let pb = SIMD2<Double>(fj.pts[b])
                                    // 到极线段的距离
                                    let r = pb - e0
                                    let along = simd_dot(r, dir)
                                    if along < -band || along > len + band { continue }
                                    let off = abs(r.x * dir.y - r.y * dir.x)
                                    if off > band { continue }
                                    var dot: Float = 0
                                    let bb = b * dim
                                    for k in 0..<dim { dot += da[base + k] * db[bb + k] }
                                    if dot > bestS { second = bestS; bestS = dot; bestB = Int32(b) } else if dot > second { second = dot }
                                }
                            }
                        }
                    }
                    if bestB >= 0, bestS >= minScore, (1 - bestS) < 0.75 * (1 - second) {
                        best[a] = (bestB, bestS)
                    }
                }
            }
        }
        return best
    }

    /// 两两配上的点连成轨迹（并查集）；同一张照片里出现两个点的轨迹（配乱了）拆掉不要。
    static func tracks(_ feats: [Features], _ matches: [((Int, Int), [(Int32, Int32, Float)])]) -> [[(view: Int, idx: Int32)]] {
        var offset = [Int](repeating: 0, count: feats.count + 1)
        for (k, f) in feats.enumerated() { offset[k + 1] = offset[k] + f.pts.count }
        var parent = [Int32](repeating: -1, count: offset[feats.count])
        func find(_ x: Int) -> Int {
            var r = x
            while parent[r] >= 0 { r = Int(parent[r]) }
            var y = x
            while parent[y] >= 0 { let n = Int(parent[y]); parent[y] = Int32(r); y = n }
            return r
        }
        for ((i, j), ms) in matches {
            for m in ms {
                let a = find(offset[i] + Int(m.0)), b = find(offset[j] + Int(m.1))
                if a != b { parent[a] = Int32(b) }
            }
        }
        var groups: [Int: [(view: Int, idx: Int32)]] = [:]
        var v = 0
        for g in 0..<parent.count {
            while g >= offset[v + 1] { v += 1 }
            let r = find(g)
            // 没配上的单点不进来：自己是根且没有孩子的，最后按长度筛掉。
            groups[r, default: []].append((v, Int32(g - offset[v])))
        }
        var out: [[(view: Int, idx: Int32)]] = []
        for (_, g) in groups where g.count >= 2 {
            var views = Set<Int>()
            var ok = true
            for o in g { if !views.insert(o.view).inserted { ok = false; break } }
            if ok { out.append(g) }
        }
        return out
    }
}

extension MVS.Features {
    mutating func index(w: Int, h: Int) {
        gw = (w + Self.cell - 1) / Self.cell
        gh = (h + Self.cell - 1) / Self.cell
        cells = [[Int32]](repeating: [], count: gw * gh)
        for (k, p) in pts.enumerated() {
            let cx = min(max(Int(p.x) / Self.cell, 0), gw - 1), cy = min(max(Int(p.y) / Self.cell, 0), gh - 1)
            cells[cy * gw + cx].append(Int32(k))
        }
    }
}
