import CoreGraphics
import Foundation
import ImageIO
import simd

/// 贴图：每个三角形挑一张拍得最正、最近、没被挡住的照片；相邻三角形尽量挑同一张（接缝少）；
/// 同一张照片连成片的三角形是一块「贴片」，把照片上对应那块方框原样搬进贴图集；照片之间亮度不一样的，按重叠处对齐。
extension MVS {
    struct Textured {
        var positions: [SIMD3<Float>]
        var tris: [SIMD3<Int32>]
        /// 每个三角形三个角的贴图坐标，原点在左上。
        var uvs: [SIMD2<Float>]
        var jpeg: Data
        var width: Int, height: Int
        var note: String
    }

    static func texture(_ mesh: Mesh, views: [View], maxSide: Int = 4096, say: (String) -> Void) throws -> Textured {
        let t0 = Date()
        let nt = mesh.tris.count, nv = views.count
        guard nt > 0, nv > 0 else { throw Failure("没有网格或照片") }
        let P = mesh.positions.map { SIMD3<Double>($0) }

        // 1. 每张照片画一张小深度图（判断挡没挡住）。
        let zs = 4.0
        var zbufs = [[Float]](repeating: [], count: nv)
        let lock = NSLock()
        DispatchQueue.concurrentPerform(iterations: nv) { k in
            let c = views[k].cam.scaled(1 / zs)
            let w = c.w, h = c.h
            var z = [Float](repeating: .infinity, count: w * h)
            for t in mesh.tris {
                let a = c.project(P[Int(t.x)]), b = c.project(P[Int(t.y)]), d = c.project(P[Int(t.z)])
                if a.z <= 0.01 || b.z <= 0.01 || d.z <= 0.01 { continue }
                let x0 = max(0, Int(min(a.u, b.u, d.u).rounded(.down))), x1 = min(w - 1, Int(max(a.u, b.u, d.u).rounded(.up)))
                let y0 = max(0, Int(min(a.v, b.v, d.v).rounded(.down))), y1 = min(h - 1, Int(max(a.v, b.v, d.v).rounded(.up)))
                if x0 > x1 || y0 > y1 { continue }
                let area = (b.u - a.u) * (d.v - a.v) - (d.u - a.u) * (b.v - a.v)
                if abs(area) < 1e-9 { continue }
                for y in y0...y1 {
                    for x in x0...x1 {
                        let px = Double(x), py = Double(y)
                        let w0 = ((b.u - px) * (d.v - py) - (d.u - px) * (b.v - py)) / area
                        let w1 = ((d.u - px) * (a.v - py) - (a.u - px) * (d.v - py)) / area
                        let w2 = 1 - w0 - w1
                        if w0 < -0.01 || w1 < -0.01 || w2 < -0.01 { continue }
                        let zz = Float(w0 * a.z + w1 * b.z + w2 * d.z)
                        if zz < z[y * w + x] { z[y * w + x] = zz }
                    }
                }
            }
            lock.lock(); zbufs[k] = z; lock.unlock()
        }

        // 网格朝向（面朝外还是朝里）：抽一部分三角形，在没被挡住的照片里看法线是不是朝着相机，投票。
        // （带符号体积不行：地面是开口的一大片，体积的正负说明不了什么。）
        var facingVotes = 0.0
        for f in Swift.stride(from: 0, to: nt, by: max(1, nt / 3000)) {
            let t = mesh.tris[f]
            let cen = (P[Int(t.x)] + P[Int(t.y)] + P[Int(t.z)]) / 3
            let nrm = simd_cross(P[Int(t.y)] - P[Int(t.x)], P[Int(t.z)] - P[Int(t.x)])
            guard simd_length(nrm) > 1e-12 else { continue }
            for k in Swift.stride(from: 0, to: nv, by: max(1, nv / 12)) {
                let zc = views[k].cam.scaled(1 / zs)
                let q = zc.project(cen)
                let x = Int(q.u.rounded()), y = Int(q.v.rounded())
                guard q.z > 0.01, x >= 0, y >= 0, x < zc.w, y < zc.h else { continue }
                if q.z > Double(zbufs[k][y * zc.w + x]) + max(0.005 * q.z, 0.002) { continue }
                facingVotes += simd_dot(simd_normalize(nrm), simd_normalize(views[k].cam.c - cen)) > 0 ? 1 : -1
            }
        }
        let facing: Double = facingVotes >= 0 ? 1 : -1

        // 2. 每个三角形在每张照片里的分数：投影面积（越近越正越大），没被挡、整个在画面里才算。
        var score = [Float](repeating: 0, count: nt * nv)
        score.withUnsafeMutableBufferPointer { sc in
            DispatchQueue.concurrentPerform(iterations: nv) { k in
                let c = views[k].cam
                let zc = c.scaled(1 / zs)
                let z = zbufs[k]
                let margin = 3.0
                for (f, t) in mesh.tris.enumerated() {
                    let a = c.project(P[Int(t.x)]), b = c.project(P[Int(t.y)]), d = c.project(P[Int(t.z)])
                    if a.z <= 0.01 || b.z <= 0.01 || d.z <= 0.01 { continue }
                    if min(a.u, b.u, d.u) < margin || min(a.v, b.v, d.v) < margin || max(a.u, b.u, d.u) > Double(c.w) - margin || max(a.v, b.v, d.v) > Double(c.h) - margin { continue }
                    let area = abs((b.u - a.u) * (d.v - a.v) - (d.u - a.u) * (b.v - a.v)) / 2
                    // 挡没挡：重心和三个角在小深度图里看
                    var vis = 0
                    let pts = [(P[Int(t.x)] + P[Int(t.y)] + P[Int(t.z)]) / 3, P[Int(t.x)] * 0.7 + (P[Int(t.y)] + P[Int(t.z)]) * 0.15,
                               P[Int(t.y)] * 0.7 + (P[Int(t.x)] + P[Int(t.z)]) * 0.15, P[Int(t.z)] * 0.7 + (P[Int(t.x)] + P[Int(t.y)]) * 0.15]
                    for p in pts {
                        let q = zc.project(p)
                        let x = Int(q.u.rounded()), y = Int(q.v.rounded())
                        guard x >= 0, y >= 0, x < zc.w, y < zc.h else { continue }
                        let zz = Double(z[y * zc.w + x])
                        if q.z <= zz + max(0.01 * q.z, 0.004) { vis += 1 }
                    }
                    if vis < 3 { continue }
                    // 正对程度另外再算一次（面积已经含了余弦，这里让斜着的再少一点）
                    let n = facing * simd_normalize(simd_cross(P[Int(t.y)] - P[Int(t.x)], P[Int(t.z)] - P[Int(t.x)]))
                    let cosv = simd_dot(n, simd_normalize(c.c - pts[0]))
                    if cosv < 0.15 { continue }
                    sc[f * nv + k] = Float(area * cosv)
                }
            }
        }

        // 3. 三角形之间的邻接（共边）。
        var adj = [[Int32]](repeating: [], count: nt)
        do {
            var edgeTri: [UInt64: Int32] = [:]
            edgeTri.reserveCapacity(nt * 2)
            for (f, t) in mesh.tris.enumerated() {
                for (a, b) in [(t.x, t.y), (t.y, t.z), (t.z, t.x)] {
                    let key = a < b ? UInt64(UInt32(a)) << 32 | UInt64(UInt32(b)) : UInt64(UInt32(b)) << 32 | UInt64(UInt32(a))
                    if let g = edgeTri[key] { adj[f].append(g); adj[Int(g)].append(Int32(f)) } else { edgeTri[key] = Int32(f) }
                }
            }
        }

        var best = [Float](repeating: 0, count: nt)
        func refreshBest() {
            for f in 0..<nt {
                var bs: Float = 0
                for k in 0..<nv where score[f * nv + k] > bs { bs = score[f * nv + k] }
                best[f] = bs
            }
        }
        refreshBest()

        // 4. 照片之间的亮度：每个三角形在所有看得到它的照片里的颜色取中位当基准，每张照片求一个 RGB 增益。
        var gain = [SIMD3<Float>](repeating: SIMD3(1, 1, 1), count: nv)
        do {
            var num = [SIMD3<Double>](repeating: .zero, count: nv), den = num
            let stride = max(1, nt / 20000)
            for f in Swift.stride(from: 0, to: nt, by: stride) where best[f] > 0 {
                let t = mesh.tris[f]
                let cen = (P[Int(t.x)] + P[Int(t.y)] + P[Int(t.z)]) / 3
                var cols: [(Int, SIMD3<Double>)] = []
                for k in 0..<nv where score[f * nv + k] > 0.3 * best[f] {
                    let q = views[k].cam.project(cen)
                    cols.append((k, sampleSmall(views[k], q.u, q.v)))
                }
                if cols.count < 2 { continue }
                var ref = SIMD3<Double>.zero
                for ch in 0..<3 { let s = cols.map { $0.1[ch] }.sorted(); ref[ch] = s[s.count / 2] }
                for (k, c) in cols { num[k] += ref; den[k] += c }
            }
            for k in 0..<nv where den[k].x > 0 {
                let g = num[k] / max(den[k], SIMD3(repeating: 1e-6))
                gain[k] = SIMD3<Float>(simd_clamp(g, SIMD3(repeating: 0.6), SIMD3(repeating: 1.6)))
            }
        }

        // 5. 颜色对不上的不用：三角形在某张照片里的颜色（对过亮度）和别的照片的中位差很多，
        //    多半是那张照片里有东西挡在前面（手、别的物件），网格里没有它，深度图查不出来。
        var rejected = 0
        score.withUnsafeMutableBufferPointer { sc in
            let chunk = 2048
            let lock = NSLock()
            DispatchQueue.concurrentPerform(iterations: (nt + chunk - 1) / chunk) { ci in
                var local = 0
                for f in (ci * chunk)..<min(nt, (ci + 1) * chunk) where best[f] > 0 {
                    let t = mesh.tris[f]
                    let pts = [(P[Int(t.x)] + P[Int(t.y)] + P[Int(t.z)]) / 3]
                    var cols: [(Int, SIMD3<Double>)] = []
                    for k in 0..<nv where sc[f * nv + k] > 0.2 * best[f] {
                        let q = views[k].cam.project(pts[0])
                        cols.append((k, sampleSmall(views[k], q.u, q.v) * SIMD3<Double>(gain[k])))
                    }
                    if cols.count < 3 { continue }
                    var med = SIMD3<Double>.zero
                    for ch in 0..<3 { let s = cols.map { $0.1[ch] }.sorted(); med[ch] = s[s.count / 2] }
                    for (k, c) in cols where simd_length(c - med) > 55 { sc[f * nv + k] = 0; local += 1 }
                }
                lock.lock(); rejected += local; lock.unlock()
            }
        }
        refreshBest()

        // 6. 选照片：先各挑最好的，再让邻居尽量一致（分数不差太多就跟邻居走）。
        var label = [Int32](repeating: -1, count: nt)
        for f in 0..<nt {
            var bk = -1, bs: Float = 0
            for k in 0..<nv where score[f * nv + k] > bs { bs = score[f * nv + k]; bk = k }
            label[f] = Int32(bk)
        }
        for _ in 0..<6 {
            let old = label
            for f in 0..<nt where best[f] > 0 {
                var votes: [Int32: Int] = [:]
                for g in adj[f] where old[Int(g)] >= 0 { votes[old[Int(g)], default: 0] += 1 }
                var bl = old[f], bv: Float = -1
                for (l, cnt) in votes.merging([old[f]: 0], uniquingKeysWith: { a, _ in a }) {
                    let s = score[f * nv + Int(l)] / best[f]
                    if s < 0.35 { continue }
                    let v = s + 0.45 * Float(cnt)
                    if v > bv { bv = v; bl = l }
                }
                label[f] = bl
            }
        }
        // 哪张照片都看不到的（被压在底下的、缝里的）：跟邻居用同一张，硬投过去。
        var unseen = 0
        do {
            var queue = (0..<nt).filter { label[$0] >= 0 }
            var head = 0
            while head < queue.count {
                let f = queue[head]; head += 1
                for g in adj[f] where label[Int(g)] < 0 { label[Int(g)] = label[f]; queue.append(Int(g)); unseen += 1 }
            }
        }

        // 7. 连成片：同一张照片、共边的三角形是一块。
        var parent = Array(0..<nt)
        func find(_ x: Int) -> Int { var r = x; while parent[r] != r { r = parent[r] }; var y = x; while parent[y] != r { let n = parent[y]; parent[y] = r; y = n }; return r }
        for f in 0..<nt { for g in adj[f] where label[Int(g)] == label[f] { let a = find(f), b = find(Int(g)); if a != b { parent[a] = b } } }
        var chartOf = [Int](repeating: -1, count: nt)
        var charts: [(view: Int, tris: [Int], lo: SIMD2<Double>, hi: SIMD2<Double>)] = []
        var rootChart: [Int: Int] = [:]
        var grayTris: [Int] = []
        for f in 0..<nt {
            guard label[f] >= 0 else { grayTris.append(f); continue }
            let r = find(f)
            let ci: Int
            if let c = rootChart[r] { ci = c } else { ci = charts.count; rootChart[r] = ci; charts.append((Int(label[f]), [], SIMD2(repeating: .infinity), SIMD2(repeating: -.infinity))) }
            chartOf[f] = ci
            charts[ci].tris.append(f)
            let c = views[Int(label[f])].cam
            let t = mesh.tris[f]
            for v in [t.x, t.y, t.z] {
                let q = c.project(P[Int(v)])
                let uv = SIMD2(q.u, q.v)
                charts[ci].lo = simd_min(charts[ci].lo, uv); charts[ci].hi = simd_max(charts[ci].hi, uv)
            }
        }

        // 8. 排进贴图集（按高度排序的一行一行摆）。太大就整体缩小。
        let pad = 2.0, gap = 1
        var scale = 1.0
        var placed: [(x: Int, y: Int)] = []
        var W = 0, H = 0
        let order = charts.indices.sorted { charts[$0].hi.y - charts[$0].lo.y > charts[$1].hi.y - charts[$1].lo.y }
        var total = 0.0
        for c in charts { let s = c.hi - c.lo + 2 * pad; total += (s.x + Double(gap)) * (s.y + Double(gap)) }
        for _ in 0..<12 {
            W = min(maxSide, max(256, Int((total * scale * scale * 1.15).squareRoot())))
            placed = [(x: Int, y: Int)](repeating: (0, 0), count: charts.count)
            var x = 4, y = 0, rowH = 0     // 左上角留 4 像素放灰色（看不到的三角形用）
            var ok = true
            for ci in order {
                let s = (charts[ci].hi - charts[ci].lo) * scale + 2 * pad
                let w = Int(s.x.rounded(.up)) + 1, h = Int(s.y.rounded(.up)) + 1
                if w > W { ok = false; break }
                if x + w > W { x = 0; y += rowH + gap; rowH = 0 }
                placed[ci] = (x, y)
                x += w + gap; rowH = max(rowH, h)
            }
            H = y + rowH
            if ok && H <= maxSide { break }
            scale *= ok ? (Double(maxSide) / Double(H)).squareRoot() * 0.97 : 0.85
        }
        H = max(H, 4)
        // 高宽都取 4 的倍数
        W = (W + 3) / 4 * 4; H = (H + 3) / 4 * 4

        // 9. 画贴图集：按照片分组，一次只解码一张原图（省内存），画完就扔。
        var atlas = [UInt8](repeating: 128, count: W * H * 4)
        var byView = [Int: [Int]]()
        for ci in 0..<charts.count { byView[charts[ci].view, default: []].append(ci) }
        let used = Array(byView.keys)
        let maxConcurrent = DispatchSemaphore(value: 3)
        atlas.withUnsafeMutableBufferPointer { out in
            DispatchQueue.concurrentPerform(iterations: used.count) { ui in
                let k = used[ui]
                let v = views[k]
                maxConcurrent.wait(); defer { maxConcurrent.signal() }
                guard let (rgba, pw, ph) = decodeRGBA(v.file, side: max(v.gray.w, v.gray.h)) else { return }
                // 解码尺寸和对齐时用的尺寸应该一样；万一不一样按比例换算。
                let fx = Double(pw) / Double(v.gray.w), fy = Double(ph) / Double(v.gray.h)
                let g = gain[k]
                rgba.withUnsafeBufferPointer { img in
                    for ci in byView[k]! {
                        let c = charts[ci]
                        let s = (c.hi - c.lo) * scale + 2 * pad
                        let w = Int(s.x.rounded(.up)) + 1, h = Int(s.y.rounded(.up)) + 1
                        let (ax, ay) = placed[ci]
                        for yy in 0..<h where ay + yy < H {
                            for xx in 0..<w where ax + xx < W {
                                // 贴图集像素 → 照片坐标
                                let pu = c.lo.x + (Double(xx) - pad) / scale, pv = c.lo.y + (Double(yy) - pad) / scale
                                let col = sampleRGB(img, pw, ph, pu * fx, pv * fy)
                                let o = ((ay + yy) * W + ax + xx) * 4
                                out[o] = UInt8(min(255, max(0, col.x * Double(g.x)).rounded()))
                                out[o + 1] = UInt8(min(255, max(0, col.y * Double(g.y)).rounded()))
                                out[o + 2] = UInt8(min(255, max(0, col.z * Double(g.z)).rounded()))
                                out[o + 3] = 255
                            }
                        }
                    }
                }
            }
        }

        // 10. 贴图坐标。
        var uvs = [SIMD2<Float>](repeating: SIMD2(2 / Float(W), 2 / Float(H)), count: nt * 3)
        for f in 0..<nt where chartOf[f] >= 0 {
            let c = charts[chartOf[f]]
            let cam = views[c.view].cam
            let (ax, ay) = placed[chartOf[f]]
            let t = mesh.tris[f]
            for (j, vi) in [t.x, t.y, t.z].enumerated() {
                let q = cam.project(P[Int(vi)])
                let x = Double(ax) + pad + (q.u - c.lo.x) * scale + 0.5
                let y = Double(ay) + pad + (q.v - c.lo.y) * scale + 0.5
                uvs[f * 3 + j] = SIMD2(Float(x / Double(W)), Float(y / Double(H)))
            }
        }
        guard let jpeg = encodeJPEG(atlas, W, H, quality: 0.88) else { throw Failure("贴图存不下来") }
        let note = String(format: "贴图 %d×%d，%d 块（缩放 %.2f），%d 个三角形没有正面照片、跟着邻居贴，%d 处颜色对不上没用", W, H, charts.count, scale, unseen, rejected)
        say(note + String(format: "（%.1f 秒）", Date().timeIntervalSince(t0)))
        return Textured(positions: mesh.positions, tris: mesh.tris, uvs: uvs, jpeg: jpeg, width: W, height: H, note: note)
    }

    /// 小彩图上取 RGB；u、v 是对齐尺寸（gray.w×gray.h）下的像素坐标。
    @inline(__always) static func sampleSmall(_ v: View, _ u: Double, _ vv: Double) -> SIMD3<Double> {
        let f = Double(v.sw) / Double(v.gray.w)
        return v.small.withUnsafeBufferPointer { sampleRGB($0, v.sw, v.sh, (u + 0.5) * f - 0.5, (vv + 0.5) * f - 0.5) }
    }

    /// RGBA8 图上双线性取 RGB（0…255）。
    @inline(__always) static func sampleRGB(_ img: UnsafeBufferPointer<UInt8>, _ w: Int, _ h: Int, _ u: Double, _ vv: Double) -> SIMD3<Double> {
        let x = min(max(u, 0), Double(w - 1) - 0.001), y = min(max(vv, 0), Double(h - 1) - 0.001)
        let x0 = Int(x), y0 = Int(y)
        let ax = x - Double(x0), ay = y - Double(y0)
        @inline(__always) func px(_ i: Int) -> SIMD3<Double> { SIMD3(Double(img[i * 4]), Double(img[i * 4 + 1]), Double(img[i * 4 + 2])) }
        let i = y0 * w + x0
        let a = px(i), b = px(i + 1), c = px(i + w), d = px(i + w + 1)
        return (a * (1 - ax) + b * ax) * (1 - ay) + (c * (1 - ax) + d * ax) * ay
    }

    static func encodeJPEG(_ rgba: [UInt8], _ w: Int, _ h: Int, quality: Double) -> Data? {
        guard let img = cgImage(rgba, w, h) else { return nil }
        let data = NSMutableData()
        guard let dst = CGImageDestinationCreateWithData(data as CFMutableData, "public.jpeg" as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(dst, img, [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        guard CGImageDestinationFinalize(dst) else { return nil }
        return data as Data
    }
}
