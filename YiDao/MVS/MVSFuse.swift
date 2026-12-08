import Foundation
import Metal
import simd

/// 深度图 → 网格：截断符号距离场（TSDF）融合，再用 Surface Nets 抽面。
///
/// 每个体素看每张深度图：在表面前面（看穿过去的空间）记正，刚好在表面后面一小段记负，更后面（被挡住）不管。
/// 飘在空中的噪点：别的照片都看穿了它，正的票多，自然就没了。
extension MVS {
    struct Grid {
        var nx: Int, ny: Int, nz: Int
        var origin: SIMD3<Float>
        var voxel: Float
        var tsdf: [Float]
        var weight: [Float]
        /// 有多大比例的照片把这个体素拍在画面里。
        var seen: [Float]
        var nviews: Int = 0
        /// 按抠图：落在背景上的照片数、落在主物件上的照片数（没给抠图时是 nil）。
        var hullBG: [Float]? = nil
        var hullFG: [Float]? = nil
        /// 真深度里明确「看穿」这个体素的照片数（第二遍、离群剔除之后）。
        var hullPos: [Float]? = nil
        /// 真深度里说「刚好在表面后面一点点」的照片数（薄片两面都看到时，这个比平均值可靠）。
        var hullNeg: [Float]? = nil
        var hullNote = ""
        @inline(__always) func index(_ x: Int, _ y: Int, _ z: Int) -> Int { (z * ny + y) * nx + x }
        func point(_ x: Float, _ y: Float, _ z: Float) -> SIMD3<Float> { origin + SIMD3(x, y, z) * voxel }
    }

    struct Mesh {
        var positions: [SIMD3<Float>] = []
        var tris: [SIMD3<Int32>] = []
    }

    struct FuseParams {
        var dims: SIMD4<UInt32> = .zero      // nx, ny, nz, 视图数
        var origin: SIMD4<Float> = .zero     // xyz, 体素边长
        var trunc: Float = 0
        var width: UInt32 = 0, height: UInt32 = 0
        var robust: Float = 0
        var useMask: UInt32 = 0
        var pad0: UInt32 = 0, pad1: UInt32 = 0, pad2: UInt32 = 0
    }

    /// 体素网格放在 [lo, hi] 里，体素边长按「最长边不超过 maxDim 格」定。
    static func fuse(_ maps: DepthMaps, lo: SIMD3<Float>, hi: SIMD3<Float>, maxDim: Int, truncVoxels: Float = 6, robust: Float = 0.5, masks: [[UInt8]]? = nil, gpu: GPU, say: (String) -> Void) throws -> Grid {
        let t0 = Date()
        let ext = hi - lo
        let voxel = max(ext.max() / Float(maxDim), 0.0008)
        let nx = Int((ext.x / voxel).rounded(.up)) + 1, ny = Int((ext.y / voxel).rounded(.up)) + 1, nz = Int((ext.z / voxel).rounded(.up)) + 1
        let nv = nx * ny * nz
        let n = maps.count
        let npx = maps.w * maps.h
        let gcams = maps.cams.map { gpuCam($0) }
        guard let camBuf = gpu.device.makeBuffer(bytes: gcams, length: MemoryLayout<GPUCam>.stride * n, options: .storageModeShared),
              let tBuf = gpu.device.makeBuffer(length: nv * 4, options: .storageModeShared),
              let wBuf = gpu.device.makeBuffer(length: nv * 4, options: .storageModeShared),
              let sBuf = gpu.device.makeBuffer(length: nv * 4, options: .storageModeShared),
              let hBuf = gpu.device.makeBuffer(length: nv * 16, options: .storageModeShared) else { throw Failure("显存不够（\(nx)×\(ny)×\(nz)）") }
        var p = FuseParams()
        p.dims = SIMD4(UInt32(nx), UInt32(ny), UInt32(nz), UInt32(n))
        p.origin = SIMD4(lo.x, lo.y, lo.z, voxel)
        p.trunc = max(voxel * truncVoxels, 0.003)
        p.width = UInt32(maps.w); p.height = UInt32(maps.h)
        p.robust = robust
        try gpu.run { cb in
        guard let enc = cb.makeComputeCommandEncoder() else { throw Failure("GPU 起不来") }
        enc.setBuffer(camBuf, offset: 0, index: 0)
        enc.setBytes(&p, length: MemoryLayout<FuseParams>.stride, index: 1)
        enc.setBuffer(maps.depthBuf, offset: 0, index: 2)
        enc.setBuffer(tBuf, offset: 0, index: 3)
        enc.setBuffer(wBuf, offset: 0, index: 4)
        enc.setBuffer(sBuf, offset: 0, index: 5)
        enc.setBuffer(maps.normalBuf, offset: 0, index: 6)
        var mflat = [UInt8](repeating: MVS.maskUnknown, count: max(npx * n, 1))
        if let masks { for k in 0..<n where masks[k].count == npx { mflat.replaceSubrange((k * npx)..<((k + 1) * npx), with: masks[k]) } }
        p.useMask = masks == nil ? 0 : 1
        enc.setBytes(&p, length: MemoryLayout<FuseParams>.stride, index: 1)
        guard let mBuf = gpu.device.makeBuffer(bytes: mflat, length: mflat.count, options: .storageModeShared) else { throw Failure("显存不够") }
        enc.setBuffer(mBuf, offset: 0, index: 7)
        enc.setBuffer(hBuf, offset: 0, index: 8)
        if masks != nil {
            gpu.dispatch(enc, try gpu.pipe("mask_check"), maps.w, maps.h, n)
            enc.memoryBarrier(scope: .buffers)
        }
        gpu.dispatch(enc, try gpu.pipe("tsdf_fuse"), nx, ny, nz)
        enc.endEncoding()
        }
        let tsdf = Array(UnsafeBufferPointer(start: tBuf.contents().bindMemory(to: Float.self, capacity: nv), count: nv))
        let weight = Array(UnsafeBufferPointer(start: wBuf.contents().bindMemory(to: Float.self, capacity: nv), count: nv))
        let seen = Array(UnsafeBufferPointer(start: sBuf.contents().bindMemory(to: Float.self, capacity: nv), count: nv))
        say(String(format: "融合：%d×%d×%d 体素（%.1f 毫米），%.1f 秒", nx, ny, nz, voxel * 1000, Date().timeIntervalSince(t0)))
        var g = Grid(nx: nx, ny: ny, nz: nz, origin: lo, voxel: voxel, tsdf: tsdf, weight: weight, seen: seen)
        g.nviews = n
        if masks != nil {
            let hp = hBuf.contents().bindMemory(to: SIMD4<Float>.self, capacity: nv)
            var bg = [Float](repeating: 0, count: nv), fg = bg, pos = bg, neg = bg
            for i in 0..<nv { bg[i] = hp[i].x; fg[i] = hp[i].y; pos[i] = hp[i].z; neg[i] = hp[i].w }
            g.hullBG = bg; g.hullFG = fg; g.hullPos = pos; g.hullNeg = neg
        }
        return g
    }

    /// Surface Nets：每个跨过零面的格子放一个顶点（各条边过零点的平均），每条跨过零面的边连一个四边形。
    /// 权重不够（没几张照片看到过）的格子不出面。
    static func surface(_ g: Grid, minWeight: Float) -> Mesh {
        let nx = g.nx, ny = g.ny, nz = g.nz
        let cx = nx - 1, cy = ny - 1, cz = nz - 1
        var vid = [Int32](repeating: -1, count: cx * cy * cz)
        var mesh = Mesh()
        let corners: [SIMD3<Int>] = [SIMD3(0, 0, 0), SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(1, 1, 0), SIMD3(0, 0, 1), SIMD3(1, 0, 1), SIMD3(0, 1, 1), SIMD3(1, 1, 1)]
        let edges: [(Int, Int)] = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
        g.tsdf.withUnsafeBufferPointer { f in
            g.weight.withUnsafeBufferPointer { w in
                for z in 0..<cz {
                    for y in 0..<cy {
                        for x in 0..<cx {
                            var v = [Float](repeating: 0, count: 8)
                            var ok = true, neg = 0
                            for (k, c) in corners.enumerated() {
                                let i = g.index(x + c.x, y + c.y, z + c.z)
                                if w[i] < minWeight { ok = false; break }
                                v[k] = f[i]
                                if f[i] < 0 { neg += 1 }
                            }
                            if !ok || neg == 0 || neg == 8 { continue }
                            var sum = SIMD3<Float>.zero, cnt: Float = 0
                            for (a, b) in edges where (v[a] < 0) != (v[b] < 0) {
                                let t = v[a] / (v[a] - v[b])
                                sum += SIMD3<Float>(corners[a]) + (SIMD3<Float>(corners[b]) - SIMD3<Float>(corners[a])) * t
                                cnt += 1
                            }
                            let p = sum / cnt
                            vid[(z * cy + y) * cx + x] = Int32(mesh.positions.count)
                            mesh.positions.append(g.point(Float(x) + p.x, Float(y) + p.y, Float(z) + p.z))
                        }
                    }
                }
                func cell(_ x: Int, _ y: Int, _ z: Int) -> Int32 {
                    if x < 0 || y < 0 || z < 0 || x >= cx || y >= cy || z >= cz { return -1 }
                    return vid[(z * cy + y) * cx + x]
                }
                func quad(_ a: Int32, _ b: Int32, _ c: Int32, _ d: Int32, _ flip: Bool) {
                    if a < 0 || b < 0 || c < 0 || d < 0 { return }
                    let q = flip ? [a, d, c, b] : [a, b, c, d]
                    // 沿短的那条对角线切
                    let p = q.map { mesh.positions[Int($0)] }
                    if simd_distance_squared(p[0], p[2]) <= simd_distance_squared(p[1], p[3]) {
                        mesh.tris.append(SIMD3(q[0], q[1], q[2])); mesh.tris.append(SIMD3(q[0], q[2], q[3]))
                    } else {
                        mesh.tris.append(SIMD3(q[0], q[1], q[3])); mesh.tris.append(SIMD3(q[1], q[2], q[3]))
                    }
                }
                for z in 0..<nz {
                    for y in 0..<ny {
                        for x in 0..<nx {
                            let i = g.index(x, y, z)
                            if w[i] < minWeight { continue }
                            let a = f[i]
                            if x + 1 < nx, w[i + 1] >= minWeight, (a < 0) != (f[i + 1] < 0) {
                                // 法线 +x：(y,z) 平面逆时针
                                quad(cell(x, y - 1, z - 1), cell(x, y, z - 1), cell(x, y, z), cell(x, y - 1, z), a > 0)
                            }
                            if y + 1 < ny, w[g.index(x, y + 1, z)] >= minWeight, (a < 0) != (f[g.index(x, y + 1, z)] < 0) {
                                // 法线 +y：(z,x) 平面逆时针
                                quad(cell(x - 1, y, z - 1), cell(x - 1, y, z), cell(x, y, z), cell(x, y, z - 1), a > 0)
                            }
                            if z + 1 < nz, w[g.index(x, y, z + 1)] >= minWeight, (a < 0) != (f[g.index(x, y, z + 1)] < 0) {
                                // 法线 +z：(x,y) 平面逆时针
                                quad(cell(x - 1, y - 1, z), cell(x, y - 1, z), cell(x, y, z), cell(x - 1, y, z), a > 0)
                            }
                        }
                    }
                }
            }
        }
        return mesh
    }
}

// MARK: - 补洞、清理、抹平
extension MVS {
    /// 没有任何一张照片「看穿过」也没量到过的体素当成实心：深度图有洞的地方（黑色反光的塑料）就用
    /// 「周围看穿过的空间」围出来的形状补上（相当于空间雕刻），而不是留个窟窿。
    /// 只补大多数照片都把它拍在画面里的体素（物体内部）；画面边上、范围角落里没人拍到的地方不补，不然会长出几堵墙。
    static func fillUnseen(_ g: inout Grid, minSeen: Float = 0.6) {
        // 东西是放在桌上的：只填「头顶上有真看到的实心」的那些（被挡住的背面、底下），
        // 头顶上什么都没有的（范围边角上没深度的空气）不填，不然会立起一片墙。
        let nx = g.nx, ny = g.ny, nz = g.nz
        for z in 0..<nz {
            for x in 0..<nx {
                var covered = false
                for y in stride(from: ny - 1, through: 0, by: -1) {
                    let i = g.index(x, y, z)
                    if g.weight[i] >= 1 && g.tsdf[i] < 0 { covered = true }
                    if covered && g.weight[i] == 0 && g.seen[i] >= minSeen {
                        g.tsdf[i] = -1
                        g.weight[i] = 0.5
                    }
                }
            }
        }
    }

    /// 体素场做一次 3×3×3 的平滑（只在双方都有权重的地方），去掉单张深度图的高频噪点。
    static func blur(_ g: inout Grid, passes: Int = 1) {
        let nx = g.nx, ny = g.ny, nz = g.nz
        for _ in 0..<passes {
            for axis in 0..<3 {
                let src = g.tsdf, wt = g.weight
                let (stride, len) = axis == 0 ? (1, nx) : axis == 1 ? (nx, ny) : (nx * ny, nz)
                var dst = src
                let gg = g
                dst.withUnsafeMutableBufferPointer { d in
                    DispatchQueue.concurrentPerform(iterations: nz) { z in
                        for y in 0..<ny {
                            for x in 0..<nx {
                                let i = gg.index(x, y, z)
                                if wt[i] == 0 { continue }
                                let c = axis == 0 ? x : axis == 1 ? y : z
                                var s = 2 * src[i], w: Float = 2
                                if c > 0, wt[i - stride] > 0 { s += src[i - stride]; w += 1 }
                                if c < len - 1, wt[i + stride] > 0 { s += src[i + stride]; w += 1 }
                                d[i] = s / w
                            }
                        }
                    }
                }
                g.tsdf = dst
            }
        }
    }

    /// 填掉里面的空泡：和网格外边界连不通的「空」体素（离群深度、误挖的空地方）都算实心，只留一层外表面。
    static func fillCavities(_ g: inout Grid, seal: Int = 2) {
        let nx = g.nx, ny = g.ny, nz = g.nz, n = g.tsdf.count
        let sx = 1, sy = nx, sz = nx * ny
        // 表面有噪点、会有细缝，外面会顺着缝漏进里面。先把实心往外胀 seal 格封住缝，再从边界灌水，最后把灌到的再胀回去。
        func dilate(_ m: [Bool], _ r: Int) -> [Bool] {
            var a = m
            for (stride, len) in [(sx, nx), (sy, ny), (sz, nz)] {
                var b = a
                for i in 0..<n where a[i] {
                    let c = (i / stride) % len
                    for d in 1...r {
                        if c - d >= 0 { b[i - d * stride] = true }
                        if c + d < len { b[i + d * stride] = true }
                    }
                }
                a = b
            }
            return a
        }
        let solid = g.tsdf.map { $0 <= 0 }
        let blocked = dilate(solid, seal)
        var reach = [Bool](repeating: false, count: n)
        var stack: [Int] = []
        stack.reserveCapacity(1 << 16)
        func push(_ i: Int) { if !reach[i] && !blocked[i] { reach[i] = true; stack.append(i) } }
        for z in 0..<nz { for y in 0..<ny { push(g.index(0, y, z)); push(g.index(nx - 1, y, z)) } }
        for z in 0..<nz { for x in 0..<nx { push(g.index(x, 0, z)); push(g.index(x, ny - 1, z)) } }
        for y in 0..<ny { for x in 0..<nx { push(g.index(x, y, 0)); push(g.index(x, y, nz - 1)) } }
        while let i = stack.popLast() {
            let x = i % nx, y = (i / nx) % ny, z = i / sz
            if x > 0 { push(i - sx) }; if x < nx - 1 { push(i + sx) }
            if y > 0 { push(i - sy) }; if y < ny - 1 { push(i + sy) }
            if z > 0 { push(i - sz) }; if z < nz - 1 { push(i + sz) }
        }
        let outside = dilate(reach, seal + 1)
        for i in 0..<n where g.tsdf[i] > 0 && !outside[i] {
            g.tsdf[i] = -1
            if g.weight[i] < 0.5 { g.weight[i] = 0.5 }
        }
    }

    /// 只留大块：比最大那块小很多的（飘在空中的碎渣）去掉。
    static func keepLarge(_ m: Mesh, fraction: Double = 0.05) -> Mesh {
        let nv = m.positions.count
        var parent = Array(0..<nv)
        func find(_ x: Int) -> Int {
            var r = x
            while parent[r] != r { r = parent[r] }
            var y = x
            while parent[y] != r { let n = parent[y]; parent[y] = r; y = n }
            return r
        }
        for t in m.tris {
            let a = find(Int(t.x)), b = find(Int(t.y)), c = find(Int(t.z))
            parent[a] = b; parent[find(c)] = find(b)
        }
        var count: [Int: Int] = [:]
        for t in m.tris { count[find(Int(t.x)), default: 0] += 1 }
        let biggest = count.values.max() ?? 0
        let keep = Set(count.filter { Double($0.value) >= Double(biggest) * fraction }.map { $0.key })
        var remap = [Int32](repeating: -1, count: nv)
        var out = Mesh()
        for t in m.tris where keep.contains(find(Int(t.x))) {
            var nt = SIMD3<Int32>(0, 0, 0)
            for k in 0..<3 {
                let v = Int(t[k])
                if remap[v] < 0 { remap[v] = Int32(out.positions.count); out.positions.append(m.positions[v]) }
                nt[k] = remap[v]
            }
            out.tris.append(nt)
        }
        return out
    }

    /// Taubin 平滑（先缩后胀，不会越抹越小）。
    static func smooth(_ m: inout Mesh, iterations: Int, lambda: Float = 0.5, mu: Float = -0.53) {
        let nv = m.positions.count
        var nbr = [[Int32]](repeating: [], count: nv)
        for t in m.tris {
            for k in 0..<3 {
                let a = Int(t[k]), b = t[(k + 1) % 3]
                if !nbr[a].contains(b) { nbr[a].append(b) }
                if !nbr[Int(b)].contains(Int32(a)) { nbr[Int(b)].append(Int32(a)) }
            }
        }
        for _ in 0..<iterations {
            for f in [lambda, mu] {
                let p = m.positions
                for i in 0..<nv where !nbr[i].isEmpty {
                    var s = SIMD3<Float>.zero
                    for j in nbr[i] { s += p[Int(j)] }
                    s /= Float(nbr[i].count)
                    m.positions[i] = p[i] + (s - p[i]) * f
                }
            }
        }
    }
}
