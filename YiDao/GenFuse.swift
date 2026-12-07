import Foundation
import QuartzCore
import simd

/// 生成的形状和手机自己的模型合成：手机的模型 ∩（生成的形状放大一点点），再把「削掉之后照片里的抠图盖不住了」的地方补回来。
/// 这样合成结果在每张照片里的影子和手机的模型一样大，差别只剩照片影子看不出来的凹陷（杯口、浮雕的沟）。
///（照着 tools/server/refine.py 的 fuse 写的。不一样的地方：生成的形状这里是个能随便问的场，不是一层破皮，里外直接问得到；
///   另外生成模型不认杯子里的水，敞口容器生成出来是空的——里面装到多高，这里拿深度图量出来填上。）
enum GenFuse {
    struct Stats {
        var hullCC: Float = 0, genCC: Float = 0, cutCC: Float = 0, restoredCC: Float = 0, fusedCC: Float = 0
        var voxel: Float = 0
        var queries = 0
        /// 敞口容器里装到多高（离桌面，米）；没有敞口 / 是空的就是 nil。
        var level: Float?
        var lostP90: Float = 0
        /// 削掉的里面真凹进去的那部分（离手机模型表面超过它大小的 6%）。
        var deepCC: Float = 0
        /// 手机模型外面补上的。
        var addedCC: Float = 0
        var tris = 0
    }

    struct Grid {
        var nx: Int, ny: Int, nz: Int
        var origin: V3
        var cell: Float
        var count: Int { nx * ny * nz }
        @inline(__always) func index(_ i: Int, _ j: Int, _ k: Int) -> Int { (k * ny + j) * nx + i }
        @inline(__always) func point(_ i: Int, _ j: Int, _ k: Int) -> V3 { origin + V3(Float(i), Float(j), Float(k)) * cell }
    }

    static let far: Float = 1e12

    // MARK: 距离

    /// 一维的「带初值的平方距离」：d[q] = min_p (q - p)² + f[p]。f ≥ far/10 的当没有。
    @inline(__always) private static func envelope(_ f: UnsafeMutablePointer<Float>, _ n: Int, _ step: Int,
                                                   _ v: UnsafeMutablePointer<Int32>, _ z: UnsafeMutablePointer<Float>, _ tmp: UnsafeMutablePointer<Float>) {
        var k = -1
        for q in 0..<n {
            let fq = f[q * step]
            if fq >= far / 10 { continue }
            let c = fq + Float(q * q)
            while true {
                if k < 0 { k = 0; v[0] = Int32(q); z[0] = -.infinity; z[1] = .infinity; break }
                let p = Int(v[k])
                let s = (c - (f[p * step] + Float(p * p))) / Float(2 * (q - p))
                if s <= z[k] { k -= 1; continue }
                k += 1; v[k] = Int32(q); z[k] = s; z[k + 1] = .infinity
                break
            }
        }
        if k < 0 { return }
        var j = 0
        for q in 0..<n {
            while z[j + 1] < Float(q) { j += 1 }
            let p = Int(v[j])
            tmp[q] = Float((q - p) * (q - p)) + f[p * step]
        }
        for q in 0..<n { f[q * step] = tmp[q] }
    }

    /// 三维：每格到最近的「种子」有多远（平方，单位格）。种子格子里放它自己离表面的距离的平方，别的放 far。
    static func spread(_ f: inout [Float], _ g: Grid) {
        let nx = g.nx, ny = g.ny, nz = g.nz
        f.withUnsafeMutableBufferPointer { fp in
            let base = fp.baseAddress!
            for pass in 0..<3 {
                let (n, step, outer) = pass == 0 ? (nx, 1, ny * nz) : pass == 1 ? (ny, nx, nx * nz) : (nz, nx * ny, nx * ny)
                let chunk = 64
                DispatchQueue.concurrentPerform(iterations: (outer + chunk - 1) / chunk) { c in
                    let v = UnsafeMutablePointer<Int32>.allocate(capacity: n + 1), z = UnsafeMutablePointer<Float>.allocate(capacity: n + 2)
                    let tmp = UnsafeMutablePointer<Float>.allocate(capacity: n)
                    defer { v.deallocate(); z.deallocate(); tmp.deallocate() }
                    for o in c * chunk..<min((c + 1) * chunk, outer) {
                        let start: Int
                        switch pass {
                        case 0: start = o * nx
                        case 1: start = (o / nx) * nx * ny + o % nx          // o = k·nx + i
                        default: start = o
                        }
                        envelope(base + start, n, step, v, z, tmp)
                    }
                }
            }
        }
    }

    /// 点到三角形的距离的平方。
    @inline(__always) private static func distSq(_ p: V3, _ a: V3, _ b: V3, _ c: V3) -> Float {
        let ab = b - a, ac = c - a, ap = p - a
        let d1 = simd_dot(ab, ap), d2 = simd_dot(ac, ap)
        if d1 <= 0, d2 <= 0 { return simd_length_squared(ap) }
        let bp = p - b
        let d3 = simd_dot(ab, bp), d4 = simd_dot(ac, bp)
        if d3 >= 0, d4 <= d3 { return simd_length_squared(bp) }
        let vc = d1 * d4 - d3 * d2
        if vc <= 0, d1 >= 0, d3 <= 0 { return simd_length_squared(ap - ab * (d1 / (d1 - d3))) }
        let cp = p - c
        let d5 = simd_dot(ab, cp), d6 = simd_dot(ac, cp)
        if d6 >= 0, d5 <= d6 { return simd_length_squared(cp) }
        let vb = d5 * d2 - d1 * d6
        if vb <= 0, d2 >= 0, d6 <= 0 { return simd_length_squared(ap - ac * (d2 / (d2 - d6))) }
        let va = d3 * d6 - d5 * d4
        if va <= 0, d4 - d3 >= 0, d5 - d6 >= 0 {
            let w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
            return simd_length_squared(p - (b + (c - b) * w))
        }
        let den = 1 / (va + vb + vc)
        return simd_length_squared(p - (a + ab * (vb * den) + ac * (vc * den)))
    }

    /// 封闭网格的带符号距离（米，里面为负）。里外：每一行沿 x 数穿过表面几次；表面附近一格半以内量到三角形的精确距离，更远的从这一带往外推。
    static func signedDistance(_ mesh: Refined.Mesh, _ g: Grid) -> [Float] {
        let nx = g.nx, ny = g.ny, nz = g.nz
        let P = mesh.positions.map { ($0 - g.origin) / g.cell }
        // 1. 里外。射线稍微错开一点点，免得正好擦着顶点和棱。
        let ey: Float = 0.000731, ez: Float = 0.000519
        var rows = [[Float]](repeating: [], count: ny * nz)
        for t in mesh.tris {
            let a = P[Int(t.x)], b = P[Int(t.y)], c = P[Int(t.z)]
            let j0 = max(0, Int((min(a.y, min(b.y, c.y)) - ey).rounded(.up))), j1 = min(ny - 1, Int((max(a.y, max(b.y, c.y)) - ey).rounded(.down)))
            let k0 = max(0, Int((min(a.z, min(b.z, c.z)) - ez).rounded(.up))), k1 = min(nz - 1, Int((max(a.z, max(b.z, c.z)) - ez).rounded(.down)))
            if j0 > j1 || k0 > k1 { continue }
            let den = (b.y - a.y) * (c.z - a.z) - (c.y - a.y) * (b.z - a.z)
            if abs(den) < 1e-12 { continue }
            for k in k0...k1 { for j in j0...j1 {
                let y = Float(j) + ey, z = Float(k) + ez
                let u = ((y - a.y) * (c.z - a.z) - (c.y - a.y) * (z - a.z)) / den
                let v = ((b.y - a.y) * (z - a.z) - (y - a.y) * (b.z - a.z)) / den
                if u < 0 || v < 0 || u + v > 1 { continue }
                rows[k * ny + j].append(a.x + u * (b.x - a.x) + v * (c.x - a.x))
            } }
        }
        var inside = [UInt8](repeating: 0, count: g.count)
        inside.withUnsafeMutableBufferPointer { ip in
            let o = ip
            DispatchQueue.concurrentPerform(iterations: nz) { k in
                for j in 0..<ny {
                    let xs = rows[k * ny + j].sorted()
                    if xs.isEmpty || xs.count % 2 == 1 { continue }
                    var n = 0
                    for i in 0..<nx {
                        while n < xs.count, xs[n] < Float(i) { n += 1 }
                        if n % 2 == 1 { o[(k * ny + j) * nx + i] = 1 }
                    }
                }
            }
        }
        // 2. 表面附近的精确距离。按 z 分成几段，各段只管自己那几层，可以一起算。
        let reach: Float = 1.5
        var d = [Float](repeating: far, count: g.count)
        let slab = 8, slabs = (nz + slab - 1) / slab
        var bins = [[Int32]](repeating: [], count: slabs)
        for (ti, t) in mesh.tris.enumerated() {
            let a = P[Int(t.x)].z, b = P[Int(t.y)].z, c = P[Int(t.z)].z
            let k0 = max(0, Int((min(a, min(b, c)) - reach).rounded(.up))), k1 = min(nz - 1, Int((max(a, max(b, c)) + reach).rounded(.down)))
            if k0 > k1 { continue }
            for s in k0 / slab...k1 / slab { bins[s].append(Int32(ti)) }
        }
        d.withUnsafeMutableBufferPointer { dp in
            let o = dp
            DispatchQueue.concurrentPerform(iterations: slabs) { s in
                let ka = s * slab, kb = min(nz, ka + slab) - 1
                for ti in bins[s] {
                    let t = mesh.tris[Int(ti)]
                    let a = P[Int(t.x)], b = P[Int(t.y)], c = P[Int(t.z)]
                    let lo = simd_min(a, simd_min(b, c)) - V3(repeating: reach), hi = simd_max(a, simd_max(b, c)) + V3(repeating: reach)
                    let i0 = max(0, Int(lo.x.rounded(.up))), i1 = min(nx - 1, Int(hi.x.rounded(.down)))
                    let j0 = max(0, Int(lo.y.rounded(.up))), j1 = min(ny - 1, Int(hi.y.rounded(.down)))
                    let k0 = max(ka, Int(lo.z.rounded(.up))), k1 = min(kb, Int(hi.z.rounded(.down)))
                    if i0 > i1 || j0 > j1 || k0 > k1 { continue }
                    for k in k0...k1 { for j in j0...j1 { for i in i0...i1 {
                        let q = distSq(V3(Float(i), Float(j), Float(k)), a, b, c)
                        let idx = (k * ny + j) * nx + i
                        if q < o[idx] { o[idx] = q }
                    } } }
                }
            }
        }
        for i in 0..<d.count where d[i] > reach * reach { d[i] = far }
        spread(&d, g)
        for i in 0..<d.count {
            let m = min(d[i], 1e8).squareRoot() * g.cell
            d[i] = inside[i] > 0 ? -m : m
        }
        return d
    }

    // MARK: 合成

    /// `hull` = 手机的模型（封闭网格，世界坐标）。返回合成后的网格。
    static func run(hull: Refined.Mesh, shape: Gen.Shape, align: GenAlign.Result, kfs: [Keyframe], floor: Float, slack: Float = 0.0012) -> (mesh: Refined.Mesh, stats: Stats)? {
        var laps: [String] = []
        var mark = CACurrentMediaTime()
        func lap(_ name: String) {
            let now = CACurrentMediaTime()
            laps.append(String(format: "%@ %.2f", name, now - mark))
            mark = now
        }
        var st = Stats()
        guard var h0 = hull.positions.first else { return nil }
        var h1 = h0
        for p in hull.positions { h0 = simd_min(h0, p); h1 = simd_max(h1, p) }
        let size = max(h1.x - h0.x, max(h1.y - h0.y, h1.z - h0.z))
        // 格子不能太细：三角形一多（十几万个），贴图挑照片那一步会碎成小片，切开后表面是花的。
        // 按表面积定：出来大约六万个三角形（一格见方的表面大约出 2.8 个），和电脑精修那边减面之后一样多；
        // 空心的东西（敞口箱子）里外两层，会多到十来万。
        var area: Float = 0
        for t in hull.tris {
            let a = hull.positions[Int(t.x)], b = hull.positions[Int(t.y)], c = hull.positions[Int(t.z)]
            area += simd_length(simd_cross(b - a, c - a)) / 2
        }
        let voxel = Args.float("-genVoxel").map { $0 / 1000 } ?? min(max((area * 2.8 / 60000).squareRoot(), max(size / 150, 0.0008)), 0.004)
        st.voxel = voxel
        // 格子：包住手机的模型（生成的形状伸到它外面去的部分反正要削掉，不用包）。底下不要桌面以下的。
        let pad = 4 * voxel
        let lo = V3(h0.x - pad, h0.y - 1.5 * voxel, h0.z - pad), hi = h1 + V3(repeating: pad)
        let g = Grid(nx: Int(((hi.x - lo.x) / voxel).rounded(.up)) + 1, ny: Int(((hi.y - lo.y) / voxel).rounded(.up)) + 1,
                     nz: Int(((hi.z - lo.z) / voxel).rounded(.up)) + 1, origin: lo, cell: voxel)
        let nx = g.nx, ny = g.ny, nz = g.nz
        guard g.count < 40_000_000 else { return nil }
        let sh = signedDistance(hull, g)
        lap("手机模型的距离")

        // 生成的形状：每格换到它自己的坐标里去问。先看粗格子——周围八个角都明明白白在里面 / 外面的，不用问；只问表面附近的。
        let fixed = align.pose.fix(align.p)
        let n = shape.n, m = n + 1
        let step = shape.step
        var kind = [UInt8](repeating: 2, count: n * n * n)     // 0 = 整格在外面，1 = 整格在里面，2 = 表面附近
        for k in 0..<n { for j in 0..<n { for i in 0..<n {
            var lo = Float.infinity, hi = -Float.infinity
            for c in 0..<8 {
                let v = shape.grid[((k + (c >> 2)) * m + j + ((c >> 1) & 1)) * m + i + (c & 1)]
                lo = min(lo, v); hi = max(hi, v)
            }
            kind[(k * n + j) * n + i] = hi <= -0.95 ? 0 : lo >= 0.95 ? 1 : 2
        } } }
        let margin = 3 * voxel
        var occ = [UInt8](repeating: 0, count: g.count)
        var ask = [[Int32]](repeating: [], count: nz)
        var askAt = [[V3]](repeating: [], count: nz)
        occ.withUnsafeMutableBufferPointer { op in
            ask.withUnsafeMutableBufferPointer { ap in
                askAt.withUnsafeMutableBufferPointer { pp in
                    let o = op, a = ap, at = pp
                    DispatchQueue.concurrentPerform(iterations: nz) { k in
                        var list: [Int32] = [], pts: [V3] = []
                        for j in 0..<ny { for i in 0..<nx {
                            let idx = (k * ny + j) * nx + i
                            let c = align.pose.invert(g.point(i, j, k), fixed) + align.gc
                            let u = (c + V3(repeating: Gen.box)) / step
                            let ci = Int(u.x.rounded(.down)), cj = Int(u.y.rounded(.down)), ck = Int(u.z.rounded(.down))
                            if ci < 0 || cj < 0 || ck < 0 || ci >= n || cj >= n || ck >= n { continue }
                            let kd = kind[(ck * n + cj) * n + ci]
                            if kd == 1 { o[idx] = 1; continue }
                            if kd == 0 { continue }
                            if sh[idx] > margin {
                                // 手机模型外面老远：合成结果反正是空的，粗格子上估个里外就行（只为了下面找「围起来的空腔」时杯壁是连着的）。
                                let f = u - V3(Float(ci), Float(cj), Float(ck))
                                var v: Float = 0
                                for cc in 0..<8 {
                                    let w = ((cc & 1) == 1 ? f.x : 1 - f.x) * (((cc >> 1) & 1) == 1 ? f.y : 1 - f.y) * ((cc >> 2) == 1 ? f.z : 1 - f.z)
                                    v += w * shape.grid[((ck + (cc >> 2)) * m + cj + ((cc >> 1) & 1)) * m + ci + (cc & 1)]
                                }
                                if v > 0 { o[idx] = 1 }
                                continue
                            }
                            list.append(Int32(idx)); pts.append(c)
                        } }
                        a[k] = list; at[k] = pts
                    }
                }
            }
        }
        let askIdx = ask.flatMap { $0 }
        let values = shape.query(askAt.flatMap { $0 })
        guard values.count == askIdx.count else { return nil }
        st.queries = askIdx.count
        // 表面附近的格子，值直接就是距离（÷ band，生成模型自己的单位）；换成格数。
        let unit = Float(exp((align.p[3] + align.p[4] + align.p[5]) / 3)) * Gen.band / voxel
        var seed = [Float](repeating: far, count: g.count)
        for (q, idx) in askIdx.enumerated() {
            let v = values[q]
            if v > 0 { occ[Int(idx)] = 1 }
            if abs(v) < 0.9 { let d = abs(v) * unit; seed[Int(idx)] = d * d }
        }
        lap("问生成的形状（\(askIdx.count) 个点）")

        var open = [UInt8](repeating: 0, count: nx * nz)
        st.level = fill(&occ, &seed, open: &open, g: g, sh: sh, kfs: kfs, views: align.views, floor: floor)
        lap("填空腔")

        // 顶上那一截的高矮听手机的：生成的形状常常比真东西矮几毫米、还歪一点（猫杯子：矮 4～9 毫米、歪 3°），
        // 照它来的话杯沿一圈高高低低、参差不齐。顶面是手机从四周的照片量出来的，平、准。
        // 做法：生成的形状在最顶上那一截（离手机模型的顶不到 band）的每一列，从它自己的顶往上接到 band 那么高——
        // 之后和手机的模型一取交集，顶就是手机的顶。敞口空腔的那些列不接（接了口子就堵上了）。
        if !Args.flag("-genNoLift") {
            let band = min(0.012, 0.15 * (h1.y - h0.y))
            let lift = Int((band / voxel).rounded(.up))
            let topJ = Int(((h1.y - lo.y) / voxel).rounded(.down))
            var lifted = 0
            for k in 0..<nz { for i in 0..<nx where open[k * nx + i] == 0 {
                var j = min(ny - 1, topJ + 2)
                while j >= 0, occ[(k * ny + j) * nx + i] == 0 { j -= 1 }
                guard j >= 0, topJ - j <= lift, j < topJ + 2 else { continue }
                seed[(k * ny + j) * nx + i] = far
                var jj = j + 1
                while jj < ny, jj <= j + lift {
                    let idx = (k * ny + jj) * nx + i
                    occ[idx] = 1; seed[idx] = far
                    jj += 1
                    lifted += 1
                }
            } }
            if lifted > 0 { log(String(format: "手机生成：生成的形状顶上那 %.1f 厘米往上接了 %d 格（顶的高矮听手机的）", band * 100, lifted)) }
        }
        lap("接顶")

        // 种子只留真在表面边上的（填上的地方，原来的内壁已经不是表面了）。
        let sx = 1, sy = nx, sz = nx * ny
        for k in 1..<nz - 1 { for j in 1..<ny - 1 { for i in 1..<nx - 1 {
            let idx = (k * ny + j) * nx + i
            if seed[idx] >= far / 10 { continue }
            let me = occ[idx]
            var edge = false
            for dk in -1...1 where !edge { for dj in -1...1 where !edge { for di in -1...1 where occ[idx + di * sx + dj * sy + dk * sz] != me { edge = true; break } } }
            if !edge { seed[idx] = far }
        } } }
        // 没有种子可依的交界（粗格子上估的、填出来的边）：按半格算。
        for k in 1..<nz - 1 { for j in 1..<ny - 1 { for i in 1..<nx - 1 {
            let idx = (k * ny + j) * nx + i
            if seed[idx] < far / 10 { continue }
            let me = occ[idx]
            if occ[idx - sx] != me || occ[idx + sx] != me || occ[idx - sy] != me || occ[idx + sy] != me || occ[idx - sz] != me || occ[idx + sz] != me {
                var near = false
                for d in [-sx, sx, -sy, sy, -sz, sz] where seed[idx + d] < 0.25 { near = true; break }
                if !near { seed[idx] = 0.25 }
            }
        } } }
        spread(&seed, g)
        var sg = seed
        for i in 0..<sg.count {
            let d = min(sg[i], 1e8).squareRoot() * voxel
            sg[i] = occ[i] > 0 ? -d : d
        }
        lap("生成形状的距离")

        // 两边差不多的地方信手机的模型：它是很多张照片量出来的，表面的位置是准的；生成的只是「像」，表面会里外晃一两毫米，
        // 照它来的话照片贴上去就对不齐。只有生成的形状明显凹进去的地方（杯口、浮雕的沟）才听它的。
        let tol = min(max(0.012 * size, 0.001), 0.006)
        var f = [Float](repeating: 0, count: g.count)
        var nh = 0, ng = 0, nc = 0
        for i in 0..<f.count {
            let a = sh[i], b = sg[i]
            let t = min(max((b - a - 0.6 * tol) / tol, 0), 1)
            let w = t * t * (3 - 2 * t)
            f[i] = a + w * (max(a, b - slack) - a)
            if a < 0 { nh += 1 }
            if b < 0 { ng += 1 }
            if f[i] < 0 { nc += 1 }
        }
        let cc = voxel * voxel * voxel * 1e6
        st.hullCC = Float(nh) * cc; st.genCC = Float(ng) * cc; st.cutCC = Float(nc) * cc
        lap("取交集")

        // 补回：削掉的格子里，有哪些在照片里落在「抠图里、但现在没东西盖」的像素上（两张以上的照片这么说才补）。
        let centre = (h0 + h1) / 2
        var views = align.views
        if views.count > 24 {
            let dirs = views.map { $0.direction(centre) }
            var chosen = [0]
            var farthest = dirs.map { 1 - simd_dot($0, dirs[0]) }
            while chosen.count < 24 {
                let i = farthest.indices.max { farthest[$0] < farthest[$1] }!
                chosen.append(i)
                for j in farthest.indices { farthest[j] = min(farthest[j], 1 - simd_dot(dirs[j], dirs[i])) }
            }
            views = chosen.map { views[$0] }
        }
        var rim: [V3] = [], removed: [Int32] = []
        for k in 1..<nz - 1 { for j in 1..<ny - 1 { for i in 1..<nx - 1 {
            let idx = (k * ny + j) * nx + i
            if f[idx] < 0 {
                if f[idx - sx] >= 0 || f[idx + sx] >= 0 || f[idx - sy] >= 0 || f[idx + sy] >= 0 || f[idx - sz] >= 0 || f[idx + sz] >= 0 { rim.append(g.point(i, j, k)) }
            } else if sh[idx] < 0 {
                removed.append(Int32(idx))
            }
        } } }
        if !removed.isEmpty, !views.isEmpty {
            var votes = [[UInt8]](repeating: [], count: views.count)
            votes.withUnsafeMutableBufferPointer { vp in
                let out = vp
                DispatchQueue.concurrentPerform(iterations: views.count) { vi in
                    let v = views[vi]
                    let bare = uncovered(v, rim)
                    guard bare.contains(1) else { return }
                    var mine = [UInt8](repeating: 0, count: removed.count)
                    for (r, idx) in removed.enumerated() {
                        let i = Int(idx) % nx, j = (Int(idx) / nx) % ny, k = Int(idx) / (nx * ny)
                        if let q = v.project(g.point(i, j, k)), bare[q.y * v.w + q.x] > 0 { mine[r] = 1 }
                    }
                    out[vi] = mine
                }
            }
            var back = [UInt8](repeating: 0, count: g.count)
            for (r, idx) in removed.enumerated() {
                var c = 0
                for v in votes where !v.isEmpty { c += Int(v[r]) }
                if c >= 2 { back[Int(idx)] = 1 }
            }
            // 零星的不算：先收一圈再放一圈。
            var thin = back
            for idx in removed {
                let i = Int(idx)
                if back[i] > 0, back[i - sx] == 0 || back[i + sx] == 0 || back[i - sy] == 0 || back[i + sy] == 0 || back[i - sz] == 0 || back[i + sz] == 0 { thin[i] = 0 }
            }
            var count = 0
            for idx in removed {
                let i = Int(idx)
                if back[i] > 0, thin[i] > 0 || thin[i - sx] > 0 || thin[i + sx] > 0 || thin[i - sy] > 0 || thin[i + sy] > 0 || thin[i - sz] > 0 || thin[i + sz] > 0 {
                    f[i] = sh[i]
                    count += 1
                }
            }
            st.restoredCC = Float(count) * cc
        }
        // 补出去：手机的模型有时把真有的东西削掉了（猫杯子的杯沿有一侧被削成斜坡），生成的杯壁正好落在它外面，
        // 一取交集那一段杯壁就没了，杯沿缺一块。生成的形状在手机模型外面的那些格子，拿照片来判：
        // 看得到它的照片里九成以上都把它算在抠图里（没有哪个方向说「这里是空的」），而且不是薄薄一层皮，才补上。
        var added: [Int32] = []
        if !Args.flag("-genNoAdd") {
            let reach = min(max(0.1 * size, 4 * voxel), 0.015)
            var cand: [Int32] = []
            for k in 1..<nz - 1 { for j in 1..<ny - 1 { for i in 1..<nx - 1 {
                let idx = (k * ny + j) * nx + i
                if sh[idx] >= 0, sh[idx] < reach, sg[idx] < 0, f[idx] >= 0 { cand.append(Int32(idx)) }
            } } }
            if !cand.isEmpty, views.count >= 6 {
                var ok = [UInt8](repeating: 0, count: cand.count)
                ok.withUnsafeMutableBufferPointer { op in
                    let out = op
                    DispatchQueue.concurrentPerform(iterations: 16) { part in
                        var c = part
                        while c < cand.count {
                            let idx = Int(cand[c]), i = idx % nx, j = (idx / nx) % ny, k = idx / (nx * ny)
                            let P = g.point(i, j, k)
                            var total = 0, inside = 0
                            for v in views {
                                guard let q = v.project(P) else { continue }
                                let kf = kfs[v.k]
                                let x = min(q.x * 2, kf.w - 1), y = min(q.y * 2, kf.h - 1)
                                total += 1
                                if kf.mask[y * kf.w + x] > 0 { inside += 1 }
                            }
                            if total >= max(4, views.count / 3), inside * 10 >= total * 9 { out[c] = 1 }
                            c += 16
                        }
                    }
                }
                // 薄薄一层皮不算：先收一圈再放一圈（挨着已有的实心不算边）。
                var mark = [UInt8](repeating: 0, count: g.count)
                for (c, idx) in cand.enumerated() where ok[c] > 0 { mark[Int(idx)] = 1 }
                func solid(_ i: Int) -> Bool { mark[i] > 0 || f[i] < 0 }
                var thin: [Int32] = []
                for (c, idx) in cand.enumerated() where ok[c] > 0 {
                    let i = Int(idx)
                    if solid(i - sx), solid(i + sx), solid(i - sy), solid(i + sy), solid(i - sz), solid(i + sz) { thin.append(idx) }
                }
                var core = [UInt8](repeating: 0, count: g.count)
                for idx in thin { core[Int(idx)] = 1 }
                for (c, idx) in cand.enumerated() where ok[c] > 0 {
                    let i = Int(idx)
                    if core[i] > 0 || core[i - sx] > 0 || core[i + sx] > 0 || core[i - sy] > 0 || core[i + sy] > 0 || core[i - sz] > 0 || core[i + sz] > 0 { added.append(idx) }
                }
                // 杯壁只有两三格厚，上面那一收一放会在壁上留下小洞：从留下来的那些出发，在照片认了的格子里再往外长两格，把洞补上
                //（真正的薄皮周围没有留下来的芯，长不回来）。
                var taken = [UInt8](repeating: 0, count: g.count)
                for idx in added { taken[Int(idx)] = 1 }
                var grow = added
                for _ in 0..<2 {
                    var next: [Int32] = []
                    for c in grow { for d in [-sx, sx, -sy, sy, -sz, sz] {
                        let n = Int(c) + d
                        if mark[n] > 0, taken[n] == 0 { taken[n] = 1; next.append(Int32(n)) }
                    } }
                    added.append(contentsOf: next)
                    grow = next
                }
                for idx in added { f[Int(idx)] = min(sg[Int(idx)], -0.25 * voxel) }
                var passed = 0
                for v in ok where v > 0 { passed += 1 }
                st.addedCC = Float(added.count) * cc
                log(String(format: "手机生成：生成的形状在手机模型外面的 %.1f 立方厘米里，照片认的有 %.1f，去掉薄皮补上 %.1f 立方厘米",
                           Float(cand.count) * cc, Float(passed) * cc, st.addedCC))
            }
        }
        lap("补出去")

        // 只在真凹进去的地方听生成的形状，别处一律原样用手机的模型。
        // 生成的形状整体会比手机的瘦一两毫米、细东西（吸管、盖沿）对不准：照单全收的话，表面刮薄一层、细东西被削坏、边缘变毛，
        // 真机上用户看着不如手机自己的。它真正的用处只有手机雕不出来的凹陷（杯膛、盖子上的凹槽、浮雕的沟）。
        // 做法：削掉的格子里，离手机模型表面够深的算「凹陷的芯」；从芯沿着削掉的格子往外走几格（把凹陷的口子打通），
        // 走得到的才真削，其余的还回去；凹陷周围两三格以外，整个场就是手机模型自己的。
        // `-genRegion off` = 老办法（哪儿都听生成的），`-genRegion none` = 一点不听（调试：看手机模型过一遍这套出网格的流程变不变样）。
        let regionMode = Args.string("-genRegion") ?? "deep"
        if regionMode != "off" {
            let dCore = min(max(0.02 * size, 0.0015), 0.006)
            var state = [UInt8](repeating: 0, count: g.count)       // 1 = 削掉了，2 = 凹陷（真削）
            var frontier: [Int32] = []
            var removedCount = 0
            for k in 1..<nz - 1 { for j in 1..<ny - 1 { for i in 1..<nx - 1 {
                let idx = (k * ny + j) * nx + i
                guard f[idx] >= 0, sh[idx] < 0 else { continue }
                removedCount += 1
                if regionMode == "deep", sh[idx] < -dCore { state[idx] = 2; frontier.append(Int32(idx)) } else { state[idx] = 1 }
            } } }
            let coreCount = frontier.count
            var keep = frontier
            var steps = Int((1.5 * dCore / voxel).rounded(.up)) + 2
            while steps > 0, !frontier.isEmpty {
                var next: [Int32] = []
                for c in frontier { for d in [-sx, sx, -sy, sy, -sz, sz] {
                    let n = Int(c) + d
                    if state[n] == 1 { state[n] = 2; next.append(Int32(n)) }
                } }
                keep.append(contentsOf: next)
                frontier = next
                steps -= 1
            }
            // 凹陷周围三格：场照合成的来（表面要从手机的平滑过渡到生成的）；再往外就是手机模型自己的。
            var zone = [UInt8](repeating: 0, count: g.count)
            for c in keep { zone[Int(c)] = 1 }
            for c in added where zone[Int(c)] == 0 { zone[Int(c)] = 1; keep.append(c) }
            frontier = keep
            for _ in 0..<3 {
                var next: [Int32] = []
                for c in frontier {
                    let idx = Int(c), i = idx % nx, j = (idx / nx) % ny, k = idx / (nx * ny)
                    if i < 1 || j < 1 || k < 1 || i >= nx - 1 || j >= ny - 1 || k >= nz - 1 { continue }
                    for d in [-sx, sx, -sy, sy, -sz, sz] where zone[idx + d] == 0 { zone[idx + d] = 1; next.append(Int32(idx + d)) }
                }
                frontier = next
            }
            for i in 0..<f.count where zone[i] == 0 { f[i] = sh[i] }
            log(String(format: "手机生成：削掉的 %.0f 立方厘米里，真凹进去的（深过 %.1f 毫米的芯 %.0f，连口子一共）%.0f 立方厘米照削，其余 %.0f 立方厘米还给手机的模型",
                       Float(removedCount) * cc, dCore * 1000, Float(coreCount) * cc, Float(keep.count - added.count) * cc, Float(removedCount - keep.count + added.count) * cc))
        }
        var nf = 0
        for v in f where v < 0 { nf += 1 }
        st.fusedCC = Float(nf) * cc
        // 削掉的里面，有多少是「凹进去」的（离手机模型的表面有一段距离），有多少只是表面薄薄刮掉一层。
        var deep = [Int](repeating: 0, count: 4)
        let depths: [Float] = [0.02, 0.03, 0.04, 0.06].map { $0 * size }
        for i in 0..<f.count where f[i] >= 0 && sh[i] < 0 {
            for (j, d) in depths.enumerated() where sh[i] < -d { deep[j] += 1 }
        }
        st.deepCC = Float(deep[3]) * cc
        log(String(format: "手机生成：削掉的 %.0f 立方厘米里，离手机模型表面 %.1f / %.1f / %.1f / %.1f 毫米以上的各有 %.1f / %.1f / %.1f / %.1f 立方厘米（占手机模型的 %.1f%% / %.1f%% / %.1f%% / %.1f%%）",
                   st.hullCC - st.fusedCC, depths[0] * 1000, depths[1] * 1000, depths[2] * 1000, depths[3] * 1000,
                   Float(deep[0]) * cc, Float(deep[1]) * cc, Float(deep[2]) * cc, Float(deep[3]) * cc,
                   Float(deep[0]) * cc / st.hullCC * 100, Float(deep[1]) * cc / st.hullCC * 100, Float(deep[2]) * cc / st.hullCC * 100, Float(deep[3]) * cc / st.hullCC * 100))
        lap("补回")

        // 出网格：里面 = 正，抹一遍，抽表面，只留最大的一块，轻轻磨掉格子的台阶。
        for i in 0..<f.count { f[i] = -f[i] / voxel }
        FineModel.blur(&f, nx, ny, nz)
        var mesh = FineModel.surfaceNets(f, nx, ny, nz, origin: g.origin, cell: voxel, iso: 0)
        guard mesh.tris.count >= 200 else { return nil }
        FineModel.keepLargest(&mesh.positions, &mesh.tris)
        FineModel.smooth(&mesh.positions, mesh.tris, floor: floor, cell: voxel)
        st.tris = mesh.tris.count
        lap("出网格")

        // 检查：合成之后，每张照片里的抠图还盖得住多少（和手机的模型比）。
        let hs = max(1, hull.positions.count / 60000), fs = max(1, mesh.positions.count / 60000)
        var lost = [Float](repeating: 0, count: align.views.count)
        lost.withUnsafeMutableBufferPointer { lp in
            let out = lp
            DispatchQueue.concurrentPerform(iterations: align.views.count) { vi in
                let v = align.views[vi]
                out[vi] = missing(v, mesh.positions, stride: fs) - missing(v, hull.positions, stride: hs)
            }
        }
        lost.sort()
        st.lostP90 = lost.isEmpty ? 0 : lost[min(lost.count - 1, Int(Float(lost.count) * 0.9))]
        lap("检查")
        log(String(format: "手机生成：合成 格子 %d×%d×%d（每格 %.2f 毫米），问了 %d 个点；手机的模型 %.0f，生成的 %.0f，交集 %.0f，补回 %.0f，合成 %.0f 立方厘米；%@；%d 个三角形；照片盖不住的多了 %.1f%%（九成照片不超过）",
                   nx, ny, nz, voxel * 1000, st.queries, st.hullCC, st.genCC, st.cutCC, st.restoredCC, st.fusedCC,
                   st.level.map { String(format: "里面装到离桌面 %.1f 厘米", $0 * 100) } ?? "没有要填的空腔", st.tris, st.lostP90 * 100))
        log("手机生成：合成各步用时（秒）：" + laps.joined(separator: "  "))
        return (Refined.Mesh(positions: mesh.positions, tris: mesh.tris), st)
    }

    /// 点投到一张照片里盖住的像素（长一圈、补上里面的洞）；返回「抠图里、没被盖住」的像素（去掉零星的）。
    private static func uncovered(_ v: GenAlign.View, _ pts: [V3]) -> [UInt8] {
        let w = v.w, h = v.h
        var cov = [UInt8](repeating: 0, count: w * h)
        for p in pts { if let q = v.project(p) { cov[q.y * w + q.x] = 1 } }
        cov = grow(cov, w, h)
        // 补洞：从画面的边往里灌，灌不到的空白是洞。
        var out = [UInt8](repeating: 0, count: w * h)
        var stack: [Int32] = []
        func push(_ i: Int) { if cov[i] == 0, out[i] == 0 { out[i] = 1; stack.append(Int32(i)) } }
        for x in 0..<w { push(x); push((h - 1) * w + x) }
        for y in 0..<h { push(y * w); push(y * w + w - 1) }
        while let cur = stack.popLast() {
            let i = Int(cur), x = i % w, y = i / w
            if x > 0 { push(i - 1) }
            if x < w - 1 { push(i + 1) }
            if y > 0 { push(i - w) }
            if y < h - 1 { push(i + w) }
        }
        var bare = [UInt8](repeating: 0, count: w * h)
        for i in 0..<w * h where v.mask[i] > 0 && out[i] > 0 { bare[i] = 1 }
        return grow(shrink(bare, w, h), w, h)
    }

    private static func grow(_ m: [UInt8], _ w: Int, _ h: Int) -> [UInt8] {
        var t = m
        for y in 0..<h { for x in 0..<w where m[y * w + x] == 0 {
            let j = y * w + x
            if (x > 0 && m[j - 1] > 0) || (x < w - 1 && m[j + 1] > 0) || (y > 0 && m[j - w] > 0) || (y < h - 1 && m[j + w] > 0) { t[j] = 1 }
        } }
        return t
    }

    private static func shrink(_ m: [UInt8], _ w: Int, _ h: Int) -> [UInt8] {
        var t = m
        for y in 0..<h { for x in 0..<w where m[y * w + x] > 0 {
            let j = y * w + x
            if x == 0 || y == 0 || x == w - 1 || y == h - 1 || m[j - 1] == 0 || m[j + 1] == 0 || m[j - w] == 0 || m[j + w] == 0 { t[j] = 0 }
        } }
        return t
    }

    /// 抠图里没被这些点盖住的比例（点长两圈、再把缝合上）。
    private static func missing(_ v: GenAlign.View, _ pts: [V3], stride: Int) -> Float {
        let w = v.w, h = v.h
        var cov = [UInt8](repeating: 0, count: w * h)
        var i = 0
        while i < pts.count {
            if let q = v.project(pts[i]) { cov[q.y * w + q.x] = 1 }
            i += stride
        }
        for _ in 0..<4 { cov = grow(cov, w, h) }
        for _ in 0..<2 { cov = shrink(cov, w, h) }
        var miss = 0
        for j in 0..<w * h where v.mask[j] > 0 && cov[j] == 0 { miss += 1 }
        return Float(miss) / Float(v.area)
    }

    // MARK: 空腔

    /// 生成模型不认「杯子里有水」：敞口的容器它生成出来是空的，切开只剩一圈薄壁。
    /// 1. 完全封在里面的空洞（灌水灌不到）：填实。
    /// 2. 敞口的空腔（每一层横着看都被壁围住、但从上面灌得进去）：里面装到多高，拿各张照片的深度图量——
    ///    俯视的照片里，视线穿过口子打到的那个面（水面，或者空杯子的杯底）有多高；量出来比底高不了多少就是空的，不填。
    /// 返回水面离桌面的高度（填了的话）。
    private static func fill(_ occ: inout [UInt8], _ seed: inout [Float], open: inout [UInt8], g: Grid, sh: [Float], kfs: [Keyframe], views: [GenAlign.View], floor: Float) -> Float? {
        if Args.flag("-genNoFill") { return nil }
        let nx = g.nx, ny = g.ny, nz = g.nz, sx = 1, sy = nx, sz = nx * ny
        // 1. 从格子外圈灌水。
        var water = [UInt8](repeating: 0, count: g.count)
        var stack: [Int32] = []
        func pour(_ i: Int) { if occ[i] == 0, water[i] == 0 { water[i] = 1; stack.append(Int32(i)) } }
        for k in 0..<nz { for j in 0..<ny { for i in 0..<nx where i == 0 || j == 0 || k == 0 || i == nx - 1 || j == ny - 1 || k == nz - 1 { pour((k * ny + j) * nx + i) } } }
        while let cur = stack.popLast() {
            let idx = Int(cur), i = idx % nx, j = (idx / nx) % ny, k = idx / (nx * ny)
            if i > 0 { pour(idx - sx) }
            if i < nx - 1 { pour(idx + sx) }
            if j > 0 { pour(idx - sy) }
            if j < ny - 1 { pour(idx + sy) }
            if k > 0 { pour(idx - sz) }
            if k < nz - 1 { pour(idx + sz) }
        }
        var sealed = 0
        for i in 0..<g.count where occ[i] == 0 && water[i] == 0 { occ[i] = 1; sealed += 1 }
        // 2. 一层一层横着看：从这一层的边上灌（壁加厚一格，针眼大的缝不算漏），灌不到的空格子就是被围住的。
        var cavity = [UInt8](repeating: 0, count: g.count)
        cavity.withUnsafeMutableBufferPointer { cp in
            let out = cp
            let o = occ
            DispatchQueue.concurrentPerform(iterations: ny) { j in
                var wall = [UInt8](repeating: 0, count: nx * nz)
                var any = false
                for k in 0..<nz { for i in 0..<nx where o[(k * ny + j) * nx + i] > 0 { wall[k * nx + i] = 1; any = true } }
                if !any { return }
                let thick = grow(wall, nx, nz)
                var wet = [UInt8](repeating: 0, count: nx * nz)
                var st: [Int32] = []
                func push(_ c: Int) { if thick[c] == 0, wet[c] == 0 { wet[c] = 1; st.append(Int32(c)) } }
                for i in 0..<nx { push(i); push((nz - 1) * nx + i) }
                for k in 0..<nz { push(k * nx); push(k * nx + nx - 1) }
                while let cur = st.popLast() {
                    let c = Int(cur), i = c % nx, k = c / nx
                    if i > 0 { push(c - 1) }
                    if i < nx - 1 { push(c + 1) }
                    if k > 0 { push(c - nx) }
                    if k < nz - 1 { push(c + nx) }
                }
                var dry = [UInt8](repeating: 0, count: nx * nz)
                var n = 0
                for c in 0..<nx * nz where thick[c] == 0 && wet[c] == 0 { dry[c] = 1; n += 1 }
                if n < 12 { return }
                // 壁加厚的那一格还回来，贴到壁上。
                dry = grow(grow(dry, nx, nz), nx, nz)
                for k in 0..<nz { for i in 0..<nx where dry[k * nx + i] > 0 && wall[k * nx + i] == 0 && wet[k * nx + i] == 0 { out[(k * ny + j) * nx + i] = 1 } }
            }
        }
        // 口子在俯视图里的范围，往里收一圈（收掉内壁：视线打到内壁上的点不能算水面）。
        var foot = [UInt8](repeating: 0, count: nx * nz)
        var bottom = ny, top = -1, cells = 0
        for k in 0..<nz { for j in 0..<ny { for i in 0..<nx where cavity[(k * ny + j) * nx + i] > 0 {
            foot[k * nx + i] = 1
            bottom = min(bottom, j); top = max(top, j); cells += 1
        } } }
        var area = 0
        for v in foot where v > 0 { area += 1 }
        open = foot
        let radius = (Float(area) / .pi).squareRoot()
        guard cells > 200, top - bottom >= 4, radius >= 5 else {
            if sealed > 0 { log("手机生成：封在里面的空洞填实了 \(sealed) 格") }
            return nil
        }
        var inner = foot
        for _ in 0..<max(2, Int(0.2 * radius)) { inner = shrink(inner, nx, nz) }
        // 3. 深度图量水面。
        let rimY = g.origin.y + Float(top) * g.cell, bottomY = g.origin.y + Float(bottom) * g.cell
        var heights: [Float] = []
        var used = 0
        for v in views {
            let kf = kfs[v.k]
            guard kf.dw > 0, kf.depth.count == kf.dw * kf.dh else { continue }
            let d = kf.position - V3(g.origin.x + Float(nx) * g.cell / 2, rimY, g.origin.z + Float(nz) * g.cell / 2)
            if d.y / max(simd_length(d), 1e-6) < 0.34 { continue }      // 俯角不到 20° 的看不进口子里
            used += 1
            for y in stride(from: 0, to: kf.dh, by: 2) { for x in stride(from: 0, to: kf.dw, by: 2) {
                let z = kf.depth[y * kf.dw + x]
                if z <= 0 { continue }
                let u = (Float(x) + 0.5) * Float(kf.w) / Float(kf.dw), vv = (Float(y) + 0.5) * Float(kf.h) / Float(kf.dh)
                let mx = Int(u) / 2, my = Int(vv) / 2
                if mx >= v.w || my >= v.h || v.mask[my * v.w + mx] == 0 { continue }
                let p = kf.position + kf.lens.ray(u, vv) * z
                let i = Int(((p.x - g.origin.x) / g.cell).rounded()), k = Int(((p.z - g.origin.z) / g.cell).rounded())
                if i < 0 || k < 0 || i >= nx || k >= nz || inner[k * nx + i] == 0 { continue }
                if p.y < bottomY - 0.01 || p.y > rimY + 0.01 { continue }
                heights.append(p.y)
            } }
        }
        guard heights.count >= 150 else {
            log("手机生成：有个敞口的空腔（深 \(String(format: "%.1f", (rimY - bottomY) * 100)) 厘米），但深度图上看进去的点太少（\(heights.count) 个，\(used) 张俯视的照片），不填")
            return nil
        }
        heights.sort()
        if Args.flag("-genLog") {
            var hist = [Int](repeating: 0, count: 24)
            for y in heights { hist[min(23, max(0, Int((y - floor) / 0.005)))] += 1 }
            log("手机生成：打到的面的高度分布（每 5 毫米一档，从桌面起）：" + hist.map(String.init).joined(separator: " "))
        }
        let median = heights[heights.count / 2], q1 = heights[heights.count / 4], q3 = heights[heights.count * 3 / 4]
        // 深度图在杯子里面量得不准（常常偏浅一厘米）；照片上水面那道颜色的分界线清楚的话，以它为准，深度只管「大概在哪」。
        var chosen = median
        if let c = levelByColor(cavity: cavity, g: g, bottom: bottom, top: top, kfs: kfs, views: views, floor: floor) {
            let ok = c.step >= 0.10 && c.clear >= 1.6 && c.y >= q1 - 0.012 && c.y <= q3 + 0.004
            log(String(format: "手机生成：照片上内壁的颜色在离桌面 %.1f 厘米的地方变了（变化 %.2f，是别处的 %.1f 倍，%d 张照片）%@",
                       (c.y - floor) * 100, c.step, c.clear, c.views, ok ? "，水面按它算" : "，不够清楚或者和深度对不上，不用"))
            if ok { chosen = c.y }
        }
        let level = min(chosen, rimY - g.cell)
        log(String(format: "手机生成：敞口的空腔 底离桌面 %.1f 厘米、口 %.1f 厘米；%d 张俯视的照片里 %d 个深度点看进去，打到的面高 %.1f 厘米（四分位 %.1f ~ %.1f）",
                   (bottomY - floor) * 100, (rimY - floor) * 100, used, heights.count, (median - floor) * 100, (q1 - floor) * 100, (q3 - floor) * 100))
        if level - bottomY < max(0.004, 0.15 * (rimY - bottomY)) {
            log("手机生成：里面是空的，不填")
            return nil
        }
        // 4. 水面以下的空腔填实；水面上下一格记下离水面的精确距离（水面是平的）。
        let lj = (level - g.origin.y) / g.cell
        for k in 0..<nz { for j in 0..<ny { for i in 0..<nx where cavity[(k * ny + j) * nx + i] > 0 {
            let idx = (k * ny + j) * nx + i
            let d = Float(j) - lj
            if d <= 0 { occ[idx] = 1 }
            // 口子中间的才是水面；贴着壁的那一圈让壁自己的距离说了算。
            if abs(d) < 1, inner[k * nx + i] > 0 || foot[k * nx + i] > 0 { seed[idx] = min(seed[idx], d * d) }
        } } }
        _ = sh
        return level - floor
    }

    /// 看颜色找水面：从口子看进去，对面内壁一圈一圈往下，颜色在水面那一层从壁的颜色变成水的颜色。
    /// 水面以下的那几圈其实是隔着水面看到的，所以是水的颜色。返回变化最大的那一层的高度、变化有多大、比别处大几倍。
    private static func levelByColor(cavity: [UInt8], g: Grid, bottom: Int, top: Int, kfs: [Keyframe], views: [GenAlign.View],
                                     floor: Float) -> (y: Float, step: Float, clear: Float, views: Int)? {
        let nx = g.nx, ny = g.ny, nz = g.nz
        let m = max(2, Int((0.003 / g.cell).rounded()))
        guard top - bottom >= 2 * m + 3 else { return nil }
        // 口子：最上面往下一层的空腔范围，收一格。
        var open = [UInt8](repeating: 0, count: nx * nz)
        for k in 0..<nz { for i in 0..<nx where cavity[(k * ny + top - 1) * nx + i] > 0 { open[k * nx + i] = 1 } }
        open = shrink(open, nx, nz)
        let rimY = g.origin.y + Float(top) * g.cell
        // 每一层贴着内壁的一圈点。
        var rings = [[V3]](repeating: [], count: ny)
        for j in bottom...top {
            var pts: [V3] = []
            for k in 1..<nz - 1 { for i in 1..<nx - 1 where cavity[(k * ny + j) * nx + i] > 0 {
                let c = (k * ny + j) * nx + i
                if cavity[c - 1] == 0 || cavity[c + 1] == 0 || cavity[c - nx * ny] == 0 || cavity[c + nx * ny] == 0 {
                    pts.append(V3(g.origin.x + Float(i) * g.cell, g.origin.y + Float(j) * g.cell, g.origin.z + Float(k) * g.cell))
                }
            } }
            rings[j] = pts
        }
        let centre = V3(g.origin.x + Float(nx) * g.cell / 2, rimY, g.origin.z + Float(nz) * g.cell / 2)
        var sum = [Float](repeating: 0, count: ny), cnt = [Int](repeating: 0, count: ny)
        var usedViews = 0
        for v in views {
            let kf = kfs[v.k]
            let d = kf.position - centre
            if d.y / max(simd_length(d), 1e-6) < 0.34 { continue }
            var col = [V3](repeating: V3(0, 0, 0), count: ny), n = [Int](repeating: 0, count: ny)
            for j in bottom...top {
                for p in rings[j] {
                    let dir = p - kf.position
                    if dir.y > -1e-4 { continue }
                    // 视线得是从口子里穿进来的（不然就是隔着杯壁，看不见）。
                    let r = kf.position + dir * ((rimY - kf.position.y) / dir.y)
                    let i = Int(((r.x - g.origin.x) / g.cell).rounded()), k = Int(((r.z - g.origin.z) / g.cell).rounded())
                    if i < 0 || k < 0 || i >= nx || k >= nz || open[k * nx + i] == 0 { continue }
                    guard let q = kf.project(p), q.u >= 2, q.v >= 2, q.u < Float(kf.w - 2), q.v < Float(kf.h - 2), kf.maskAt(q.u, q.v) >= 0.5 else { continue }
                    col[j] += kf.colorAt(q.u, q.v)
                    n[j] += 1
                }
                if n[j] >= 10 { col[j] /= Float(n[j]) }
            }
            var any = false
            for j in (bottom + m)...(top - m - 1) {
                var a = V3(0, 0, 0), b = V3(0, 0, 0)
                var ok = true
                for s in 1...m {
                    if n[j + s] < 10 || n[j - s] < 10 { ok = false; break }
                    a += col[j + s]; b += col[j - s]
                }
                if !ok { continue }
                sum[j] += simd_length(a - b) / Float(m)
                cnt[j] += 1
                any = true
            }
            if any { usedViews += 1 }
        }
        let need = max(1, usedViews / 3)
        var best = -1
        var bestS: Float = 0
        var all: [Float] = []
        for j in bottom...top where cnt[j] >= need {
            let s = sum[j] / Float(cnt[j])
            all.append(s)
            if s > bestS { bestS = s; best = j }
        }
        guard best >= 0, all.count >= 5 else { return nil }
        if Args.flag("-genLog") {
            var text = ""
            for j in bottom...top where cnt[j] >= need { text += String(format: " %.1f:%.2f", (g.origin.y + Float(j) * g.cell - floor) * 100, sum[j] / Float(cnt[j])) }
            log("手机生成：内壁颜色的变化（高度厘米:变化量）" + text)
        }
        all.sort()
        return (g.origin.y + Float(best) * g.cell, bestS, bestS / max(all[all.count / 2], 1e-3), usedViews)
    }

    /// 调试：把网格存成 OBJ。
    static func writeOBJ(_ positions: [V3], _ tris: [SIMD3<Int32>], _ path: String) {
        var text = ""
        text.reserveCapacity(positions.count * 30 + tris.count * 24)
        for p in positions { text += String(format: "v %.5f %.5f %.5f\n", p.x, p.y, p.z) }
        for t in tris { text += "f \(t.x + 1) \(t.y + 1) \(t.z + 1)\n" }
        try? text.write(toFile: path, atomically: true, encoding: .utf8)
    }
}
