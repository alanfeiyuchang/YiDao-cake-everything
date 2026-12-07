import Foundation
import simd

/// 平面多的东西（盒子、书、罐头的顶）：把大平面找出来，面压平、棱收尖。
///
/// 模型是从照片的轮廓里「雕」出来再抹平的，天生有两个毛病：平面上带着几毫米的起伏，棱和角是圆的。
/// 对苹果、瓶子无所谓；但一个方盒子，人一眼就看得出面不平、棱不直，贴图投上去也跟着歪。
/// 这里在建好的网格上找「够大、够平」的面，把挨着它的顶点挪到面上；圆掉的棱上的顶点挪到最近的那个面上
/// （离两个面差不多远的挪到两个面的交线上），棱就尖了。圆的东西找不出够大够平的面，原样不动。
enum PlaneSnap {
    static let enabled = !Args.flag("-noPlanes")

    struct Plane {
        var n: V3
        var d: Float
        /// 占整个表面的多少。
        var share: Float
        /// 面上的三角形离这个平面有多远（均方根，米）。
        var rms: Float
    }

    /// 按照片图案对过位置的平面：sure = 前后挪开 8 毫米图案相似度掉多少（越大越拿得准），score = 相似度。
    struct Refined {
        var plane: Plane
        var sure: Float
        var score: Float
    }

    struct Result {
        var planes: [Plane] = []
        /// 按照片图案重新对过位置的平面有几个。
        var refined = 0
        var moved = 0
        var maxMove: Float = 0
        var meanMove: Float = 0
    }

    @discardableResult
    static func run(positions: inout [V3], tris: [SIMD3<Int32>], floorY: Float, refine: ((Plane, [V3], V3?) -> Refined?)? = nil) -> Result {
        var result = Result()
        let nv = positions.count, nt = tris.count
        guard nt > 200 else { return result }
        var lo = V3(repeating: .infinity), hi = V3(repeating: -.infinity)
        for p in positions { lo = simd_min(lo, p); hi = simd_max(hi, p) }
        let extent = simd_reduce_max(hi - lo)
        // 算「在面上」的容差，和挪顶点时最多挪多远：小东西按比例收紧。
        let tolIn = min(max(0.025 * extent, 0.002), 0.004)
        let tolSnap = min(max(0.04 * extent, 0.003), 0.007)

        // 三角形的朝向、面积、中心。朝向抹平两遍（先摊到顶点上再收回来），去掉表面细小起伏带来的抖动。
        var normal = [V3](repeating: .zero, count: nt), area = [Float](repeating: 0, count: nt), centroid = [V3](repeating: .zero, count: nt)
        var total: Float = 0
        var edgeSum: Float = 0
        for (i, t) in tris.enumerated() {
            let a = positions[Int(t.x)], b = positions[Int(t.y)], c = positions[Int(t.z)]
            let x = simd_cross(b - a, c - a)
            let l = simd_length(x)
            area[i] = l / 2
            normal[i] = l > 1e-12 ? x / l : V3(0, 1, 0)
            centroid[i] = (a + b + c) / 3
            total += area[i]
            edgeSum += simd_distance(a, b)
        }
        guard total > 1e-6 else { return result }
        let edge = edgeSum / Float(nt)
        for _ in 0..<2 {
            var vn = [V3](repeating: .zero, count: nv)
            for (i, t) in tris.enumerated() {
                let w = normal[i] * area[i]
                vn[Int(t.x)] += w; vn[Int(t.y)] += w; vn[Int(t.z)] += w
            }
            for (i, t) in tris.enumerated() { normal[i] = safeNormalize(vn[Int(t.x)] + vn[Int(t.y)] + vn[Int(t.z)]) }
        }

        // 一个个找平面：朝向最集中的方向 → 这个方向上面积最集中的那一层 → 够大够平就收下。
        var owner = [Int8](repeating: -1, count: nt)
        var tried = [Bool](repeating: false, count: nt)
        let res = 12
        func bin(_ n: V3) -> Int {
            let a = simd_abs(n)
            var axis = 0, u: Float, v: Float
            if a.x >= a.y, a.x >= a.z { axis = n.x > 0 ? 0 : 1; u = n.y / a.x; v = n.z / a.x }
            else if a.y >= a.z { axis = n.y > 0 ? 2 : 3; u = n.x / a.y; v = n.z / a.y }
            else { axis = n.z > 0 ? 4 : 5; u = n.x / a.z; v = n.y / a.z }
            let iu = min(res - 1, max(0, Int((u * 0.5 + 0.5) * Float(res)))), iv = min(res - 1, max(0, Int((v * 0.5 + 0.5) * Float(res))))
            return (axis * res + iv) * res + iu
        }
        var planes: [Plane] = []
        // 两档门槛。确凿的平面：占表面 5% 以上、六成以上的面积朝向一致、窄边够宽，直接收。
        // 差一点的（占 4%、三成五朝向一致、窄一些）先留着：盒子的侧面和顶面又窄又小，雕出来还是鼓的，过不了上面那一档；
        // 可它要是和某个确凿的平面垂直、或者正好是它的对面，那就是盒子的另一个面，回头补收。
        // 只放宽门槛不行：方瓶子的圆角会被当成平面压扁。
        let minShare = Args.float("-planeShare") ?? 0.04, minTight = Args.float("-planeTight") ?? 0.35, minNarrow = Args.float("-planeNarrow") ?? 0.03
        var pending: [(plane: Plane, inliers: [Int])] = []
        for _ in 0..<16 where planes.count < 8 {
            var hist = [Float](repeating: 0, count: 6 * res * res)
            var sums = [V3](repeating: .zero, count: 6 * res * res)
            for i in 0..<nt where owner[i] < 0 && !tried[i] {
                let b = bin(normal[i])
                hist[b] += area[i]
                sums[b] += normal[i] * area[i]
            }
            guard let b = hist.indices.max(by: { hist[$0] < hist[$1] }), hist[b] > 0.01 * total else { break }
            var n = safeNormalize(sums[b])
            for _ in 0..<2 {
                var s = V3.zero
                for i in 0..<nt where owner[i] < 0 && simd_dot(normal[i], n) > 0.978 { s += normal[i] * area[i] }   // 12°
                if simd_length(s) > 0 { n = simd_normalize(s) }
            }
            // 朝这个方向的三角形里，哪一层（沿这个方向的位置）面积最集中。
            let cand = (0..<nt).filter { owner[$0] < 0 && simd_dot(normal[$0], n) > 0.951 }   // 18°
            for i in cand { tried[i] = true }
            guard !cand.isEmpty else { continue }
            var omin = Float.infinity, omax = -Float.infinity
            for i in cand { let o = simd_dot(n, centroid[i]); omin = min(omin, o); omax = max(omax, o) }
            let step: Float = 0.002
            let nb = Int((omax - omin) / step) + 2
            var layers = [Float](repeating: 0, count: nb)
            for i in cand { layers[Int((simd_dot(n, centroid[i]) - omin) / step)] += area[i] }
            var peak = 0
            var peakArea: Float = 0
            for k in 0..<nb - 1 where layers[k] + layers[k + 1] > peakArea { peakArea = layers[k] + layers[k + 1]; peak = k }
            var d = omin + (Float(peak) + 1) * step
            var inliers: [Int] = []
            for _ in 0..<2 {
                inliers = cand.filter { abs(simd_dot(n, centroid[$0]) - d) < tolIn }
                var s: Float = 0, w: Float = 0
                for i in inliers { s += simd_dot(n, centroid[i]) * area[i]; w += area[i] }
                if w > 0 { d = s / w }
            }
            var inArea: Float = 0, tight: Float = 0, sq: Float = 0
            var mean = V3.zero
            for i in inliers {
                inArea += area[i]
                if simd_dot(normal[i], n) > 0.9925 { tight += area[i] }   // 7°
                let r = simd_dot(n, centroid[i]) - d
                sq += r * r * area[i]
                mean += centroid[i] * area[i]
            }
            guard inArea > 0 else { continue }
            mean /= inArea
            // 这一片在面内有多宽（窄的那个方向）：圆柱侧面上朝向差不多的那一条又细又长，不算平面。
            let u = safeNormalize(simd_cross(n, abs(n.y) < 0.9 ? V3(0, 1, 0) : V3(1, 0, 0))), v = simd_cross(n, u)
            var cuu: Float = 0, cuv: Float = 0, cvv: Float = 0
            for i in inliers {
                let q = centroid[i] - mean
                let x = simd_dot(q, u), y = simd_dot(q, v)
                cuu += x * x * area[i]; cuv += x * y * area[i]; cvv += y * y * area[i]
            }
            cuu /= inArea; cuv /= inArea; cvv /= inArea
            let tr = cuu + cvv, det = cuu * cvv - cuv * cuv
            let narrow = max(0, tr / 2 - max(0, tr * tr / 4 - det).squareRoot()).squareRoot()
            let share = inArea / total
            let ok = share >= 0.05 && tight / inArea >= 0.6 && narrow >= max(0.006, 0.05 * extent)
            if Args.flag("-planeLog") {
                log(String(format: "  平面候选 朝向(%.2f, %.2f, %.2f)：占表面 %.1f%%，朝向一致的占 %.0f%%，窄边 %.1f 厘米，起伏 %.1f 毫米 → %@",
                           n.x, n.y, n.z, share * 100, tight / inArea * 100, narrow * 3.46 * 100, (sq / inArea).squareRoot() * 1000, ok ? "收" : "不收"))
            }
            if !ok, share >= minShare, tight / inArea >= minTight, narrow >= max(0.006, minNarrow * extent) {
                pending.append((Plane(n: n, d: d, share: share, rms: (sq / inArea).squareRoot()), inliers))
            }
            guard ok else { continue }
            for i in inliers { owner[i] = Int8(planes.count) }
            planes.append(Plane(n: n, d: d, share: share, rms: (sq / inArea).squareRoot()))
        }
        let sure = planes
        for c in pending where planes.count < 8 {
            // 只认竖着的确凿平面（盒子的正面、背面）当参照。底面和顶面不算：竖着的面全都和它们垂直，
            // 圆杯子有个平的杯口，杯壁上朝向差不多的那一条就会被当成「和顶面垂直的面」压扁（实测压出了翻边）。
            // 垂直要卡严（差不到 10°）：方瓶子圆角上那些歪十几度的「面」不能收。
            guard sure.contains(where: { abs($0.n.y) < 0.5 && (simd_dot($0.n, c.plane.n) < -0.95 || abs(simd_dot($0.n, c.plane.n)) < 0.17) }) else { continue }
            let free = c.inliers.filter { owner[$0] < 0 }
            guard free.count * 2 >= c.inliers.count else { continue }
            if Args.flag("-planeLog") { log(String(format: "  朝向(%.2f, %.2f, %.2f) 的候选和一个确凿的平面垂直或正对，补收", c.plane.n.x, c.plane.n.y, c.plane.n.z)) }
            for i in free { owner[i] = Int8(planes.count) }
            planes.append(c.plane)
        }
        guard !planes.isEmpty else { return result }
        // 轮廓雕出来的面只会偏外不会偏里（两三张贴着面看的照片夹不出一个准平面），所以再拿照片上的图案对一遍：
        // 平面摆对了，从不同角度拍的几张照片投到这个面上的图案才对得上。对得出来的就用对出来的位置。
        // shift = 这个面上原来的点离新平面最远多少（挪顶点时的上限跟着放宽）。
        var shift = [Float](repeating: 0, count: planes.count)
        if let refine {
            let pts = planes.indices.map { p in (0..<nt).filter { owner[$0] == Int8(p) }.map { centroid[$0] } }
            var got = planes.indices.map { refine(planes[$0], pts[$0], nil) }
            // 盒子的两个对面是平行的。两个面差不多背对背（差不到 15°）、其中一个拿得准：另一个也按这个朝向来，只对前后。
            // 按这个朝向图案明显对不上（比它自己找的差一截）就说明这东西真不是平行的，各用各的。
            for p in planes.indices {
                for q in planes.indices where q > p {
                    let np = got[p]?.plane.n ?? planes[p].n, nq = got[q]?.plane.n ?? planes[q].n
                    guard simd_dot(np, nq) < -0.966, got[p] != nil || got[q] != nil else { continue }
                    let strong = (got[p]?.sure ?? -1) >= (got[q]?.sure ?? -1) ? p : q, weak = p + q - strong
                    let target = -got[strong]!.plane.n
                    if let r = refine(planes[weak], pts[weak], target) {
                        if r.score >= (got[weak]?.score ?? 0) - 0.03 { got[weak] = r }
                    } else if got[weak] == nil, !pts[weak].isEmpty {
                        // 这个面没图案、对不出来：朝向照着对面摆平行，位置不动（绕面的中心转过去）。
                        var c = V3.zero
                        for x in pts[weak] { c += x }
                        c /= Float(pts[weak].count)
                        c -= planes[weak].n * (simd_dot(planes[weak].n, c) - planes[weak].d)
                        got[weak] = Refined(plane: Plane(n: target, d: simd_dot(target, c), share: planes[weak].share, rms: planes[weak].rms), sure: 0, score: 0)
                    }
                }
            }
            for p in planes.indices {
                guard let r = got[p] else { continue }
                for x in pts[p] { shift[p] = max(shift[p], abs(simd_dot(r.plane.n, x) - r.plane.d)) }
                planes[p] = r.plane
                result.refined += 1
            }
        }
        result.planes = planes

        // 顶点挨着谁（压缩成一条数组）。
        var degree = [Int32](repeating: 0, count: nv + 1)
        for t in tris { degree[Int(t.x) + 1] += 2; degree[Int(t.y) + 1] += 2; degree[Int(t.z) + 1] += 2 }
        for i in 0..<nv { degree[i + 1] += degree[i] }
        var fill = Array(degree.prefix(nv))
        var adj = [Int32](repeating: 0, count: Int(degree[nv]))
        for t in tris {
            for (a, b) in [(t.x, t.y), (t.y, t.z), (t.z, t.x)] {
                adj[Int(fill[Int(a)])] = b; fill[Int(a)] += 1
                adj[Int(fill[Int(b)])] = a; fill[Int(b)] += 1
            }
        }
        // 每个平面：自己的顶点（面上三角形的角），和离这些顶点几圈以内的顶点（圆掉的棱、面上的小鼓包都在这几圈里）。
        let np = planes.count
        let rings = 6
        var ring = [UInt8](repeating: 255, count: nv * np)
        for p in 0..<np {
            var frontier: [Int32] = []
            for (i, t) in tris.enumerated() where owner[i] == Int8(p) {
                for v in [t.x, t.y, t.z] where ring[Int(v) * np + p] != 0 { ring[Int(v) * np + p] = 0; frontier.append(v) }
            }
            for r in 1...rings {
                var next: [Int32] = []
                for v in frontier {
                    for k in Int(degree[Int(v)])..<Int(degree[Int(v) + 1]) {
                        let w = adj[k]
                        if ring[Int(w) * np + p] == 255 { ring[Int(w) * np + p] = UInt8(r); next.append(w) }
                    }
                }
                frontier = next
            }
        }
        // 平面往里收了以后，原来在面外侧的那一圈（圆掉的棱、棱下面那一截侧壁）现在都在新平面的外面：
        // 从面上的顶点出发，沿着「还在新平面外面」的顶点一路找过去，找到的都压到新平面上（等于拿这个平面把模型削掉一层）。
        var beyond = [Bool](repeating: false, count: nv * np)
        for p in 0..<np where shift[p] > 0 {
            let limit = shift[p] + 2.5 * tolSnap
            var frontier: [Int32] = []
            for v in 0..<nv where ring[v * np + p] == 0 { frontier.append(Int32(v)) }
            while !frontier.isEmpty {
                var next: [Int32] = []
                for v in frontier {
                    for k in Int(degree[Int(v)])..<Int(degree[Int(v) + 1]) {
                        let w = Int(adj[k])
                        guard !beyond[w * np + p], ring[w * np + p] != 0 else { continue }
                        let s = simd_dot(planes[p].n, positions[w]) - planes[p].d
                        if s > 0.0005, s < limit { beyond[w * np + p] = true; next.append(Int32(w)) }
                    }
                }
                frontier = next
            }
        }
        var moveSum: Float = 0
        for v in 0..<nv {
            let p0 = positions[v]
            // 自己就在某个面上的：挪到那个面上。不在任何面上的（棱、鼓包）：挪到最近的面上；
            // 离第二个面也差不多远（差不到大半条边长）就挪到两个面的交线上，三个面就是角。
            var own: [Int] = [], near: [(p: Int, dist: Float)] = []
            for p in 0..<np {
                let r = ring[v * np + p]
                if r == 0 { own.append(p) } else if r != 255 {
                    let dist = abs(simd_dot(planes[p].n, p0) - planes[p].d)
                    if dist < tolSnap { near.append((p, dist)) }
                }
            }
            var use = own
            for p in 0..<np where beyond[v * np + p] { use.append(p) }
            var cap = 2.5 * tolSnap
            for p in use { cap = max(cap, 2.5 * tolSnap + shift[p]) }
            if use.isEmpty, !near.isEmpty {
                near.sort { $0.dist < $1.dist }
                use = [near[0].p]
                for k in 1..<min(near.count, 3) where near[k].dist - near[0].dist < 0.7 * edge { use.append(near[k].p) }
            }
            guard !use.isEmpty else { continue }
            var q = p0
            if use.count == 1 {
                let pl = planes[use[0]]
                q -= pl.n * (simd_dot(pl.n, q) - pl.d)
            } else {
                // 同时落在几个面上、又离原来的位置最近的点：轮流往各个面上投，几轮就收敛（面之间不平行）。
                for _ in 0..<12 { for p in use { q -= planes[p].n * (simd_dot(planes[p].n, q) - planes[p].d) } }
                // 两个面几乎平行的时候交线在天边：挪得离谱就只认最近的那个面。
                if simd_distance(q, p0) > cap {
                    let pl = planes[use[0]]
                    q = p0 - pl.n * (simd_dot(pl.n, p0) - pl.d)
                }
            }
            if simd_distance(q, p0) > cap { continue }
            q.y = max(q.y, floorY)
            let m = simd_distance(q, p0)
            if m > 1e-6 { result.moved += 1; result.maxMove = max(result.maxMove, m); moveSum += m }
            positions[v] = q
        }
        result.meanMove = result.moved > 0 ? moveSum / Float(result.moved) : 0
        return result
    }
}

/// 平面的位置再对准一步：拿照片上的图案来对。
///
/// 轮廓只能告诉我们「东西不超出这里」，所以雕出来的平面总是偏外、还可能歪几度（盒子正面只有两三张贴着面看的照片夹得到）。
/// 可平面上要是有图案，位置摆对的时候，从不同角度拍的几张照片投到平面上是同一幅图；摆得偏外一厘米，
/// 左边拍的和右边拍的就错开一厘米多。所以在原来位置附近试一遍（往里 3 厘米到往外 8 毫米，再试歪几度），
/// 取几张照片最对得上的那个位置。面上没图案（白盒子）就对不出来，原样不动。
enum PlaneRefine {
    static let enabled = !Args.flag("-noRefine")

    /// 缩一半再抹一下的黑白照片（位姿差几个像素也还对得上）。
    struct Gray {
        var w = 0, h = 0
        var px: [Float] = []

        init(_ kf: Keyframe) {
            let W = kf.w
            w = kf.w / 2; h = kf.h / 2
            var a = [Float](repeating: 0, count: w * h)
            kf.rgba.withUnsafeBufferPointer { s in
                for y in 0..<h {
                    for x in 0..<w {
                        var sum: Float = 0
                        for d in 0..<4 {
                            let i = ((y * 2 + d / 2) * W + x * 2 + d % 2) * 4
                            sum += 0.299 * Float(s[i]) + 0.587 * Float(s[i + 1]) + 0.114 * Float(s[i + 2])
                        }
                        a[y * w + x] = sum / (4 * 255)
                    }
                }
            }
            var b = a
            for y in 1..<h - 1 {
                for x in 1..<w - 1 {
                    let i = y * w + x
                    b[i] = (a[i] * 4 + (a[i - 1] + a[i + 1] + a[i - w] + a[i + w]) * 2 + a[i - w - 1] + a[i - w + 1] + a[i + w - 1] + a[i + w + 1]) / 16
                }
            }
            px = b
        }

        /// u、v 是原照片的像素坐标。
        func at(_ u: Float, _ v: Float) -> Float {
            let x = u / 2 - 0.5, y = v / 2 - 0.5
            let x0 = max(0, min(w - 2, Int(x.rounded(.down)))), y0 = max(0, min(h - 2, Int(y.rounded(.down))))
            let tx = clamp01(x - Float(x0)), ty = clamp01(y - Float(y0))
            let i = y0 * w + x0
            return (px[i] * (1 - tx) + px[i + 1] * tx) * (1 - ty) + (px[i + w] * (1 - tx) + px[i + w + 1] * tx) * ty
        }
    }

    /// fixed：朝向已经定了（照着对面那个面来），只对前后。
    static func run(_ plane: PlaneSnap.Plane, points: [V3], kfs: [Keyframe], fixed: V3? = nil, note: (String) -> Void) -> PlaneSnap.Refined? {
        let n = plane.n
        guard points.count >= 200 else { return nil }
        var o = V3.zero
        for p in points { o += p }
        o /= Float(points.count)
        o -= n * (simd_dot(n, o) - plane.d)
        let u = safeNormalize(simd_cross(n, abs(n.y) < 0.9 ? V3(0, 1, 0) : V3(1, 0, 0))), v = simd_cross(n, u)
        // 这个面占了哪一片：铺成小格子，再往里缩 8 毫米（平面挪动以后这些点也还落在面上，不会滑到棱外面去）。
        var umin = Float.infinity, umax = -Float.infinity, vmin = Float.infinity, vmax = -Float.infinity
        for p in points {
            let q = p - o
            let x = simd_dot(q, u), y = simd_dot(q, v)
            umin = min(umin, x); umax = max(umax, x); vmin = min(vmin, y); vmax = max(vmax, y)
        }
        let g = min(max(max(umax - umin, vmax - vmin) / 80, 0.002), 0.004)
        let gw = Int((umax - umin) / g) + 3, gh = Int((vmax - vmin) / g) + 3
        var occ = [Bool](repeating: false, count: gw * gh)
        for p in points {
            let q = p - o
            let x = Int((simd_dot(q, u) - umin) / g) + 1, y = Int((simd_dot(q, v) - vmin) / g) + 1
            for dy in -1...1 { for dx in -1...1 { occ[(y + dy) * gw + x + dx] = true } }
        }
        let margin = max(2, Int((0.008 / g).rounded(.up))) + 1
        for _ in 0..<margin {
            var next = occ
            for y in 0..<gh {
                for x in 0..<gw where occ[y * gw + x] {
                    if x == 0 || y == 0 || x == gw - 1 || y == gh - 1 || !occ[y * gw + x - 1] || !occ[y * gw + x + 1] || !occ[(y - 1) * gw + x] || !occ[(y + 1) * gw + x] {
                        next[y * gw + x] = false
                    }
                }
            }
            occ = next
        }
        var grid: [V3] = []
        for y in 0..<gh {
            for x in 0..<gw where occ[y * gw + x] {
                grid.append(o + u * (umin + (Float(x) - 0.5) * g) + v * (vmin + (Float(y) - 0.5) * g))
            }
        }
        guard grid.count >= 150 else { return nil }
        if grid.count > 3000 {
            let step = (grid.count + 2999) / 3000
            grid = stride(from: 0, to: grid.count, by: step).map { grid[$0] }
        }
        let inward: Float = 0.03, outward: Float = 0.008

        // 用哪几张照片：正对着这个面（偏不超过 66°）、整片都拍进去了、没被别的东西挡住的；挑角度拉得最开的 8 张。
        var cands: [(k: Int, dir: V3, cos: Float)] = []
        for (k, kf) in kfs.enumerated() {
            let dir = safeNormalize(kf.position - o)
            let c = simd_dot(dir, n)
            guard c >= 0.4, kf.mask.count == kf.w * kf.h else { continue }
            var inside = true, seen = 0, count = 0
            for i in stride(from: 0, to: grid.count, by: 5) {
                count += 1
                for off in [-inward, outward] {
                    guard let q = kf.project(grid[i] + n * off), q.u >= 6, q.v >= 6, q.u < Float(kf.w - 6), q.v < Float(kf.h - 6) else { inside = false; break }
                    if off > 0, kf.mask[Int(q.v) * kf.w + Int(q.u)] >= 128 { seen += 1 }
                }
                if !inside { break }
            }
            if inside, seen * 100 >= count * 97 { cands.append((k, dir, c)) }
        }
        guard cands.count >= 3 else { return nil }
        var sel: [Int] = [cands.indices.max { cands[$0].cos < cands[$1].cos }!]
        while sel.count < min(8, cands.count) {
            var best = -1
            var bestGap: Float = -1
            for i in cands.indices where !sel.contains(i) {
                var gap = Float.infinity
                for j in sel { gap = min(gap, 1 - simd_dot(cands[i].dir, cands[j].dir)) }
                if gap > bestGap { bestGap = gap; best = i }
            }
            guard best >= 0 else { break }
            sel.append(best)
        }
        var spread: Float = 1
        for i in sel { for j in sel { spread = min(spread, simd_dot(cands[i].dir, cands[j].dir)) } }
        // 角度拉不开（不到 25°）就量不出前后。
        guard spread < 0.906 else { return nil }
        let photos = sel.map { cands[$0].k }
        let grays = photos.map { Gray(kfs[$0]) }

        /// 平面摆在 (nn, dd) 时，几张照片投上来的图案两两有多像（-1…1）。
        func score(_ nn: V3, _ dd: Float) -> Float {
            let denom = simd_dot(nn, n)
            guard denom > 0.5 else { return -1 }
            let count = grid.count
            var mean = [Float](repeating: 0, count: count), z = [Float](repeating: 0, count: count)
            for k in photos.indices {
                var s: Float = 0, s2: Float = 0
                for i in 0..<count {
                    let p0 = grid[i]
                    let p = p0 - n * ((simd_dot(nn, p0) - dd) / denom)
                    var value: Float = 0
                    if let q = kfs[photos[k]].project(p) { value = grays[k].at(q.u, q.v) }
                    z[i] = value; s += value; s2 += value * value
                }
                let m = s / Float(count), sd = max(0, s2 / Float(count) - m * m).squareRoot()
                guard sd > 0.02 else { return -1 }
                for i in 0..<count { mean[i] += (z[i] - m) / sd }
            }
            let K = Float(photos.count)
            var mm: Float = 0
            for i in 0..<count { let a = mean[i] / K; mm += a * a }
            mm /= Float(count)
            return (K * mm - 1) / (K - 1)
        }
        func sweep(_ list: [(n: V3, d: Float)]) -> [Float] {
            var out = [Float](repeating: -1, count: list.count)
            out.withUnsafeMutableBufferPointer { op in
                let o = op
                DispatchQueue.concurrentPerform(iterations: list.count) { i in o[i] = score(list[i].n, list[i].d) }
            }
            return out
        }
        // 先只前后挪（1 毫米一档）。
        let steps = Int((inward + outward) / 0.001) + 1
        let offsets = (0..<steps).map { -inward + Float($0) * 0.001 }
        let base = fixed ?? n
        let profile = sweep(offsets.map { (base, simd_dot(base, o) + $0) })
        guard let a = profile.indices.max(by: { profile[$0] < profile[$1] }), profile[a] > 0 else { return nil }
        let start = fixed == nil ? profile[Int((inward / 0.001).rounded())] : score(n, plane.d)
        // 再连着歪带挪一起试：先粗（2° 一档、±6°），后细（0.5° 一档）。绕着面的中心转。
        var bestN = base, bestD = simd_dot(base, o) + offsets[a], best = profile[a]
        // 粗的那一档要是最好的落在边上（歪了 6° 还在变好），就以它为中心再来一轮，最多四轮：
        // 从上往下拍的时候，东西的顶面雕出来是个斜的尖顶，离真的平顶能差十几度。
        // 竖着的面不这么放开：四周一圈照片把它的朝向夹得挺准，图案要它歪 7° 以上多半是图案在骗人
        // （透明瓶子里看到的是对面的标签），这种不用。
        let coarse = (3, Float(2), 2, Float(0.001))
        let upward = abs(n.y) >= 0.5
        var again = true, rounds = 0
        for (range, step, dr, ds) in fixed != nil ? [(0, Float(0), 3, Float(0.00025))] : [coarse, coarse, coarse, coarse, (3, Float(0.5), 2, Float(0.0005))] {
            if step == 2 {
                if !again || (!upward && rounds >= 1) { continue }
                rounds += 1
            }
            let centre = o - n * ((simd_dot(bestN, o) - bestD) / simd_dot(bestN, n))
            let ub = safeNormalize(simd_cross(bestN, abs(bestN.y) < 0.9 ? V3(0, 1, 0) : V3(1, 0, 0))), vb = simd_cross(bestN, ub)
            var list: [(n: V3, d: Float)] = []
            for i in -range...range {
                for j in -range...range {
                    let nn = simd_normalize(bestN + ub * tan(Float(i) * step * .pi / 180) + vb * tan(Float(j) * step * .pi / 180))
                    for e in -dr...dr { list.append((nn, simd_dot(nn, centre) + Float(e) * ds)) }
                }
            }
            let r = sweep(list)
            again = false
            if let b = r.indices.max(by: { r[$0] < r[$1] }), r[b] > best {
                best = r[b]; bestN = list[b].n; bestD = list[b].d
                let side = 2 * range + 1, ij = b / (2 * dr + 1)
                again = abs(ij / side - range) == range || abs(ij % side - range) == range
            }
        }
        // 信不信：图案得真对得上（相似度够高），比原来的位置明显好，而且前后各挪 8 毫米都明显变差（不然就是这个面没图案、位置定不出来）。
        // 歪得越多要求越高：没图案的面（罐头顶）会一路歪到侧面的花纹上去，相似度却上不去。
        let side = sweep([(bestN, bestD + 0.008), (bestN, bestD - 0.008)])
        let moved = simd_dot(bestN, o) - bestD
        let tilt = acos(min(1, simd_dot(bestN, n))) * 180 / .pi
        let sure = best - max(side[0], side[1])
        let ok = best >= 0.4 && (fixed != nil || best - start >= 0.02) && sure >= 0.04 && moved < inward - 0.0015 && tilt <= (fixed != nil || upward ? 25 : 7) && best >= 0.4 + 0.02 * tilt
        note(String(format: "朝向(%.2f, %.2f, %.2f) 的面" + (fixed != nil ? "（朝向照着对面摆平行）" : "") + "：%d 张照片（角度拉开 %.0f°）的图案对了一下，原位置相似度 %.2f，最像的位置是往里 %.1f 毫米、歪 %.1f°（相似度 %.2f，前后再挪 8 毫米掉到 %.2f / %.2f）→ %@",
                    n.x, n.y, n.z, photos.count, acos(max(-1, spread)) * 180 / .pi, start, moved * 1000, tilt, best, side[0], side[1], ok ? "用" : "不用"))
        guard ok else { return nil }
        return PlaneSnap.Refined(plane: PlaneSnap.Plane(n: bestN, d: bestD, share: plane.share, rms: plane.rms), sure: sure, score: best)
    }
}
