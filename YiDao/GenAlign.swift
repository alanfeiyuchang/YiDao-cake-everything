import Foundation
import QuartzCore
import simd

/// 把生成的形状摆到照片上：它自己的坐标里大小、位置、朝向都是随便的，要找一个摆法，让它在每张照片里的影子都和抠图对上。
///（照着 tools/server/refine.py 的 Pose / silhouette_loss / align 写的；服务器上还比颜色，这里的生成模型不带颜色，只比轮廓，
///   朝向就只在「正面朝着拍那张照片的方向」左右 45° 里找。）
enum GenAlign {
    /// 一张缩小过的照片：相机 + 主物件的抠图 + 每个像素离抠图多远。
    struct View {
        var k: Int
        var inv: simd_float4x4
        var position: V3
        var fx: Float, fy: Float, cx: Float, cy: Float
        var w: Int, h: Int
        var mask: [UInt8]           // 0/1
        var dout: [Float] = []      // 离抠图多少个像素，封顶 cap
        var area = 1
        var box = (y0: 0, y1: 0, x0: 0, x1: 0)
        var cap: Float = 6
        var whole = true

        /// 从整张照片的遮罩（0/255）缩 `down` 倍。
        init?(_ kf: Keyframe, k: Int, mask full: [UInt8], whole: Bool, down: Int) {
            self.k = k
            inv = kf.inverse
            position = kf.position
            let d = Float(down)
            fx = kf.lens.fx / d; fy = kf.lens.fy / d; cx = kf.lens.cx / d; cy = kf.lens.cy / d
            w = kf.w / down; h = kf.h / down
            self.whole = whole
            var m = [UInt8](repeating: 0, count: w * h)
            var n = 0
            for y in 0..<h { for x in 0..<w {
                var c = 0
                for dy in 0..<down { for dx in 0..<down where full[(y * down + dy) * kf.w + x * down + dx] > 0 { c += 1 } }
                if c * 2 >= down * down { m[y * w + x] = 1; n += 1 }
            } }
            guard n > 50 else { return nil }
            mask = m
        }

        mutating func prepare() {
            dout = FineModel.distanceOutside(mask.map { $0 > 0 ? 255 : 0 }, w, h).map { min(Float($0), cap) }
            var n = 0, x0 = w, x1 = -1, y0 = h, y1 = -1
            for y in 0..<h { for x in 0..<w where mask[y * w + x] > 0 {
                n += 1
                x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y)
            } }
            area = max(n, 1)
            let pad = Int(cap.rounded(.up)) + 4
            box = n > 0 ? (max(y0 - pad, 0), min(y1 + pad + 1, h), max(x0 - pad, 0), min(x1 + pad + 1, w)) : (0, h, 0, w)
        }

        /// 同一张照片再缩一半（对齐的前半程用：算得快四倍）。
        func shrunk() -> View {
            var v = self
            v.fx = fx / 2; v.fy = fy / 2; v.cx = cx / 2; v.cy = cy / 2
            v.w = w / 2; v.h = h / 2
            var m = [UInt8](repeating: 0, count: v.w * v.h)
            for y in 0..<v.h { for x in 0..<v.w {
                let i = y * 2 * w + x * 2
                if Int(mask[i]) + Int(mask[i + 1]) + Int(mask[i + w]) + Int(mask[i + w + 1]) >= 2 { m[y * v.w + x] = 1 }
            } }
            v.mask = m
            v.cap = cap / 2
            v.prepare()
            return v
        }

        @inline(__always) func project(_ p: V3) -> (x: Int, y: Int)? {
            let c = inv * SIMD4(p.x, p.y, p.z, 1)
            let z = -c.z
            if z <= 0.02 { return nil }
            let x = Int((cx + fx * c.x / z).rounded()), y = Int((cy - fy * c.y / z).rounded())
            if x < 0 || y < 0 || x >= w || y >= h { return nil }
            return (x, y)
        }

        func direction(_ focus: V3) -> V3 { simd_normalize(position - focus) }
    }

    /// 摆法 p = [转角, 倾x, 倾z, ln 缩放x/y/z, 平移x/y/z, 透视]（10 个数）。缩放沿生成模型自己的轴，绕 centre 转。
    /// 透视：生成模型是照着一张近距离拍的照片做的，离镜头近的部分在照片里显得大，它就真把那部分做大了。
    /// 它心里的拍摄距离（1/p[9]）和真实距离 d0 不一样时，按到镜头的远近把横向尺寸缩放回来；p[9] = 1/d0 时不动。
    struct Pose {
        var centre: V3
        var d0: Float
        var n: V3

        init(centre: V3, cam: V3) {
            self.centre = centre
            let d = cam - centre
            d0 = simd_length(d)
            n = d / d0
        }

        func start(_ scale: Float) -> [Double] {
            let s = Double(Foundation.log(scale))
            return [0, 0, 0, s, s, s, 0, 0, 0, Double(1 / d0)]
        }

        struct Fixed {
            var r: simd_float3x3
            var scale: V3
            var t: V3
            var q: Float
        }

        func fix(_ p: [Double]) -> Fixed {
            let cy = Float(cos(p[0])), sy = Float(sin(p[0])), cx = Float(cos(p[1])), sx = Float(sin(p[1])), cz = Float(cos(p[2])), sz = Float(sin(p[2]))
            let ry = simd_float3x3(rows: [V3(cy, 0, sy), V3(0, 1, 0), V3(-sy, 0, cy)])
            let rx = simd_float3x3(rows: [V3(1, 0, 0), V3(0, cx, -sx), V3(0, sx, cx)])
            let rz = simd_float3x3(rows: [V3(cz, -sz, 0), V3(sz, cz, 0), V3(0, 0, 1)])
            return Fixed(r: rz * rx * ry, scale: V3(Float(exp(p[3])), Float(exp(p[4])), Float(exp(p[5]))), t: V3(Float(p[6]), Float(p[7]), Float(p[8])),
                         q: min(max(Float(p[9]), 0), 3 / d0))
        }

        /// 生成模型自己的坐标（已经挪到它的中心）→ 世界。
        @inline(__always) func apply(_ P: V3, _ f: Fixed) -> V3 {
            let Q = f.r * (P * f.scale) + f.t
            let depth = simd_dot(Q, n)
            let k = (1 - depth / d0) / max(1 - depth * f.q, 0.3)
            return centre + n * depth + (Q - n * depth) * k
        }

        /// 世界 → 生成模型自己的坐标（`apply` 反过来）。
        @inline(__always) func invert(_ W: V3, _ f: Fixed) -> V3 {
            let w = W - centre
            let depth = simd_dot(w, n)
            let k = (1 - depth / d0) / max(1 - depth * f.q, 0.3)
            let Q = n * depth + (w - n * depth) / max(k, 1e-4)
            return (f.r.transpose * (Q - f.t)) / f.scale
        }
    }

    /// 点落在抠图外面要罚（它应该在轮廓里面）；抠图里没被点盖到的地方也要罚（它应该把轮廓填满）。
    /// 两项都封顶：生成模型编出来的多余部分只算有限的一笔，不会把整个摆法带歪。
    static func silhouetteLoss(_ pts: [V3], stride: Int, views: ArraySlice<View>) -> Float {
        var total: Float = 0
        for v in views {
            let cap = v.cap
            let bw = v.box.x1 - v.box.x0, bh = v.box.y1 - v.box.y0
            var cov = [UInt8](repeating: 0, count: max(bw * bh, 1))
            var sum: Float = 0
            var n = 0
            var i = 0
            while i < pts.count {
                if let q = v.project(pts[i]) {
                    sum += v.dout[q.y * v.w + q.x]
                    if q.y >= v.box.y0, q.y < v.box.y1, q.x >= v.box.x0, q.x < v.box.x1 { cov[(q.y - v.box.y0) * bw + q.x - v.box.x0] = 1 }
                } else {
                    sum += cap
                }
                n += 1
                i += stride
            }
            let out = sum / Float(max(n, 1)) / cap
            // 点是稀的，往外长一两圈才连成片；然后量抠图里每个没盖到的像素离最近的「盖到了」有多远。
            for _ in 0..<(cap > 4 ? 2 : 1) {
                var t = cov
                for y in 0..<bh { for x in 0..<bw where cov[y * bw + x] == 0 {
                    let j = y * bw + x
                    if (x > 0 && cov[j - 1] > 0) || (x < bw - 1 && cov[j + 1] > 0) || (y > 0 && cov[j - bw] > 0) || (y < bh - 1 && cov[j + bw] > 0) { t[j] = 1 }
                } }
                cov = t
            }
            var hole: Float = 0
            var miss = false
            for y in 0..<bh where !miss { for x in 0..<bw where v.mask[(y + v.box.y0) * v.w + x + v.box.x0] > 0 && cov[y * bw + x] == 0 { miss = true; break } }
            if miss {
                let far: Int32 = 30000
                var d = [Int32](repeating: 0, count: bw * bh)
                for j in 0..<bw * bh { d[j] = cov[j] > 0 ? 0 : far }
                for y in 0..<bh { for x in 0..<bw {
                    let j = y * bw + x
                    var a = d[j]
                    if a == 0 { continue }
                    if x > 0 { a = min(a, d[j - 1] + 3) }
                    if y > 0 {
                        a = min(a, d[j - bw] + 3)
                        if x > 0 { a = min(a, d[j - bw - 1] + 4) }
                        if x < bw - 1 { a = min(a, d[j - bw + 1] + 4) }
                    }
                    d[j] = a
                } }
                for y in Swift.stride(from: bh - 1, through: 0, by: -1) { for x in Swift.stride(from: bw - 1, through: 0, by: -1) {
                    let j = y * bw + x
                    var a = d[j]
                    if a == 0 { continue }
                    if x < bw - 1 { a = min(a, d[j + 1] + 3) }
                    if y < bh - 1 {
                        a = min(a, d[j + bw] + 3)
                        if x < bw - 1 { a = min(a, d[j + bw + 1] + 4) }
                        if x > 0 { a = min(a, d[j + bw - 1] + 4) }
                    }
                    d[j] = a
                } }
                var s: Float = 0
                for y in 0..<bh { for x in 0..<bw where v.mask[(y + v.box.y0) * v.w + x + v.box.x0] > 0 {
                    s += min(Float(d[y * bw + x]) / 3, cap)
                } }
                hole = s / cap / Float(v.area)
            }
            total += out + hole
        }
        return total / Float(max(views.count, 1))
    }

    /// 单纯形下山（Nelder-Mead），和 scipy 的做法、参数一致。`simplex` 的第一行是起点。返回（最低的值，那一点）。
    static func nelderMead(_ simplex: [[Double]], xatol: Double, fatol: Double, maxfev: Int, _ f: ([Double]) -> Double) -> (Double, [Double]) {
        let n = simplex[0].count
        var sim = simplex
        var fs = sim.map(f)
        var calls = fs.count
        func order() {
            let idx = fs.indices.sorted { fs[$0] < fs[$1] }
            sim = idx.map { sim[$0] }
            fs = idx.map { fs[$0] }
        }
        order()
        while calls < maxfev {
            var dx = 0.0, df = 0.0
            for i in 1...n {
                df = max(df, abs(fs[i] - fs[0]))
                for j in 0..<n { dx = max(dx, abs(sim[i][j] - sim[0][j])) }
            }
            if dx <= xatol, df <= fatol { break }
            var bar = [Double](repeating: 0, count: n)
            for i in 0..<n { for j in 0..<n { bar[j] += sim[i][j] / Double(n) } }
            func along(_ t: Double) -> [Double] { (0..<n).map { bar[$0] + t * (sim[n][$0] - bar[$0]) } }
            let xr = along(-1)
            let fr = f(xr); calls += 1
            var shrink = false
            if fr < fs[0] {
                let xe = along(-2)
                let fe = f(xe); calls += 1
                if fe < fr { sim[n] = xe; fs[n] = fe } else { sim[n] = xr; fs[n] = fr }
            } else if fr < fs[n - 1] {
                sim[n] = xr; fs[n] = fr
            } else if fr < fs[n] {
                let xc = along(-0.5)
                let fc = f(xc); calls += 1
                if fc <= fr { sim[n] = xc; fs[n] = fc } else { shrink = true }
            } else {
                let xc = along(0.5)
                let fc = f(xc); calls += 1
                if fc < fs[n] { sim[n] = xc; fs[n] = fc } else { shrink = true }
            }
            if shrink {
                for i in 1...n {
                    sim[i] = (0..<n).map { sim[0][$0] + 0.5 * (sim[i][$0] - sim[0][$0]) }
                    fs[i] = f(sim[i]); calls += 1
                }
            }
            order()
        }
        return (fs[0], sim[0])
    }

    struct Result {
        var pose: Pose
        var p: [Double]
        /// 生成模型自己坐标里的中心（对齐前先减掉它）。
        var gc: V3
        /// 轮廓对得怎么样（越小越好）；`hullLoss` 是手机自己的模型拿同样的办法量出来的。
        var loss: Float
        var hullLoss: Float
        /// 对齐出来的正面，和拍那张照片的方向差多少度。
        var turn: Float
        var fits: Bool
        var good: Bool
        /// 所有圈出了主物件的照片（缩一半），合成时用。
        var views: [View]
        /// 对齐用的那十几张的编号。
        var used: [Int]

        func world(_ canonical: V3) -> V3 { pose.apply(canonical - gc, pose.fix(p)) }
    }

    /// 轮廓对得上的门槛：生成的模型比手机的模型差出这么多，就是对不上（多半生成的不是这个东西）。
    static func fitLimit(_ hullLoss: Float) -> Float { max(1.6 * hullLoss, hullLoss + 0.03) }

    /// `surface` = 生成模型表面上的点（它自己的坐标），`hull` = 手机模型表面上的点（世界），`cond` = 生成用的是第几张照片。
    static func run(surface: [V3], hull: [V3], kfs: [Keyframe], cond: Int, cell: Float) -> Result? {
        let t0 = CACurrentMediaTime()
        guard surface.count >= 500, hull.count >= 100 else { return nil }
        // 每张照片里圈出主物件（这回用手机建好的模型的影子圈，比粗外形准）。
        var all = [View?](repeating: nil, count: kfs.count)
        all.withUnsafeMutableBufferPointer { ap in
            let a = ap
            DispatchQueue.concurrentPerform(iterations: kfs.count) { k in
                guard let m = GenPick.restrict(kfs[k], points: hull, cell: cell) else { return }
                a[k] = View(kfs[k], k: k, mask: m.mask, whole: m.whole, down: 2)
            }
        }
        var views = all.compactMap { $0 }
        guard views.count >= 3 else { return nil }
        var h0 = hull[0], h1 = hull[0]
        for p in hull { h0 = simd_min(h0, p); h1 = simd_max(h1, p) }
        let centre = (h0 + h1) / 2
        // 对齐只用拍全了的（加上生成用的那张），挑 14 张方向尽量分散的，生成用的那张排第一。
        var full = views.filter { $0.whole || $0.k == cond }
        if full.count < 6 { full = views }
        let first = full.firstIndex { $0.k == cond } ?? 0
        let dirs = full.map { $0.direction(centre) }
        var chosen = [first]
        var far = dirs.map { 1 - simd_dot($0, dirs[first]) }
        while chosen.count < min(14, full.count) {
            let i = far.indices.max { far[$0] < far[$1] }!
            chosen.append(i)
            for j in far.indices { far[j] = min(far[j], 1 - simd_dot(dirs[j], dirs[i])) }
        }
        var use = chosen.map { full[$0] }
        for i in use.indices { use[i].prepare() }
        for i in views.indices { views[i].prepare() }
        let lo = use.map { $0.shrunk() }
        // 手机模型自己的得分（表面的点取两万个以内）。
        let hs = max(1, hull.count / 20000)
        let hullLoss = silhouetteLoss(hull, stride: hs, views: use[...])
        let pose = Pose(centre: centre, cam: use[0].position)
        let azimuth = atan2(pose.n.x, pose.n.z)

        // 生成模型的点挪到它自己的中心。
        var g0 = surface[0], g1 = surface[0]
        for p in surface { g0 = simd_min(g0, p); g1 = simd_max(g1, p) }
        let xs = surface.map { $0.x }.sorted(), zs = surface.map { $0.z }.sorted()
        let gc = V3(xs[xs.count / 2], (g0.y + g1.y) / 2, zs[zs.count / 2])
        let G = surface.map { $0 - gc }
        let base = pose.start((h1.y - h0.y) / max(g1.y - g0.y, 1e-4))

        func loss(_ p: [Double], stride: Int, _ vs: ArraySlice<View>) -> Double {
            let f = pose.fix(p)
            var Q = [V3](repeating: .zero, count: (G.count + stride - 1) / stride)
            var j = 0, i = 0
            while i < G.count { Q[j] = pose.apply(G[i], f); j += 1; i += stride }
            return Double(silhouetteLoss(Q, stride: 1, views: vs))
        }

        // 1. 粗找转角：整圈每 15° 一个起点，各自把统一缩放和位置凑一凑（小图、少取点）。
        //    生成模型把东西摆在它自己认的正面上，和拍照方向差多少由照片定、和随机种子无关
        //    （真机上同一个带把手的杯子：一张照片五个种子都偏 +15°～+19°，另一次扫描三个种子都偏 +38°～+40°），所以不能只在拍照方向附近找。
        let degs: [Float] = Args.flag("-genNear") ? [-45, -30, -15, 0, 15, 30, 45] : (0..<24).map { Float($0) * 15 - 180 }
        func apart(_ a: Float, _ b: Float) -> Float { let d = abs(a - b).truncatingRemainder(dividingBy: 360); return min(d, 360 - d) }
        let cs = max(1, G.count / 5000)
        var coarse = [(Double, Float, [Double])](repeating: (0, 0, []), count: degs.count)
        coarse.withUnsafeMutableBufferPointer { cp in
            let c = cp
            DispatchQueue.concurrentPerform(iterations: degs.count) { i in
                var p = base
                p[0] = Double(azimuth + degs[i] * .pi / 180)
                func expand(_ q: [Double]) -> [Double] {
                    var r = p
                    r[0] = q[0]; r[3] = q[1]; r[4] = q[1]; r[5] = q[1]; r[6] = q[2]; r[7] = q[3]; r[8] = q[4]
                    return r
                }
                let q0 = [p[0], p[3], 0, 0, 0]
                let step = [0.06, 0.05, 0.005, 0.005, 0.005]
                let sim = [q0] + (0..<5).map { j in var q = q0; q[j] += step[j]; return q }
                let r = nelderMead(sim, xatol: 1e-3, fatol: 1e-4, maxfev: 70) { loss(expand($0), stride: cs, lo.prefix(8)) }
                c[i] = (r.0, degs[i], expand(r.1))
            }
        }
        coarse.sort { $0.0 < $1.0 }
        var starts: [(Float, [Double])] = []
        for c in coarse {
            if starts.allSatisfy({ apart($0.0, c.1) >= 40 }) { starts.append((c.1, c.2)) }
            if starts.count == (Args.flag("-genNear") ? 2 : 3) { break }
        }
        // 2. 十个参数全放开，先在小图上走大半程；分不出高下（差不到一成）的两个都到大图上收尾。
        func descend(_ p: [Double], scale: Double, maxfev: Int, tol: Double, stride: Int, _ vs: ArraySlice<View>) -> (Double, [Double]) {
            let step = [0.05, 0.03, 0.03, 0.03, 0.03, 0.03, 0.003, 0.003, 0.003, 0.3 / Double(pose.d0)].map { $0 * scale }
            let sim = [p] + (0..<10).map { j in var q = p; q[j] += step[j]; return q }
            return nelderMead(sim, xatol: 1e-4 * tol, fatol: 1e-6 * tol, maxfev: maxfev) { loss($0, stride: stride, vs) }
        }
        let fs = max(1, G.count / 8000), ps = max(1, G.count / 24000)
        var fine = [(Double, [Double])](repeating: (0, []), count: starts.count)
        fine.withUnsafeMutableBufferPointer { fp in
            let f = fp
            DispatchQueue.concurrentPerform(iterations: starts.count) { i in
                f[i] = descend(starts[i].1, scale: 1, maxfev: 300, tol: 5, stride: fs, lo.prefix(10))
            }
        }
        let bestFine = fine.map { $0.0 }.min()!
        let keep = fine.indices.filter { fine[$0].0 <= 1.1 * bestFine }
        var done = [(Double, [Double])](repeating: (0, []), count: keep.count)
        done.withUnsafeMutableBufferPointer { dp in
            let d = dp
            DispatchQueue.concurrentPerform(iterations: keep.count) { i in
                d[i] = descend(fine[keep[i]].1, scale: 0.2, maxfev: 60, tol: 1, stride: ps, use[...])
            }
        }
        func turnOf(_ p: [Double]) -> Float {
            var t = (Float(p[0]) - azimuth) * 180 / .pi
            t = (t + 180).truncatingRemainder(dividingBy: 360)
            if t < 0 { t += 360 }
            return t - 180
        }
        // 分不出高下的时候偏向离拍照方向近的（转得越远多算一点，转半圈多一成）：圆的东西转哪儿轮廓都差不多。
        func score(_ d: (Double, [Double])) -> Double { d.0 * (1 + 0.1 * Double(abs(turnOf(d.1))) / 180) }
        guard let best = done.min(by: { score($0) < score($1) }) else { return nil }
        let p = best.1
        let final = Float(loss(p, stride: ps, use[...]))
        let turn = turnOf(p)
        let fits = final <= fitLimit(hullLoss)
        // 朝向不再当门槛（见上），`-genTurn 度数` 可以加回来试。
        let good = fits && abs(turn) <= (Args.float("-genTurn") ?? 180)
        log(String(format: "手机生成：对齐用了 %d 张照片 %@；轮廓 %.4f（手机自己的模型 %.4f），朝向偏 %+.0f°（另外几个起点收尾后：%@），倾 %.1f°/%.1f°，缩放 %.3f/%.3f/%.3f，它以为的拍摄距离 %.0f 厘米（真实 %.0f）；%@，%.2f 秒",
                   use.count, "\(use.map { $0.k })", final, hullLoss, turn,
                   done.filter { $0.1 != p }.map { String(format: "%+.0f° %.4f", turnOf($0.1), $0.0) }.joined(separator: "、"), p[1] * 180 / .pi, p[2] * 180 / .pi, exp(p[3]), exp(p[4]), exp(p[5]),
                   1 / max(p[9], 1e-6) * 100, pose.d0 * 100, good ? "合格" : "不合格", CACurrentMediaTime() - t0))
        return Result(pose: pose, p: p, gc: gc, loss: final, hullLoss: hullLoss, turn: turn, fits: fits, good: good, views: views, used: use.map { $0.k })
    }
}
