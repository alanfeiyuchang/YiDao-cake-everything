import Foundation
import simd

/// 能被切的网格：顶点是共用的（切的时候要靠它认出切口的一圈），贴图坐标按三角形的每个角存。
struct CutMesh {
    var positions: [V3] = []
    var tris: [SIMD3<Int32>] = []
    /// 每个三角形三个角的贴图坐标（原点在左上）。
    var uvs: [V2] = []
    /// 每个三角形是什么：0 = 表皮（贴照片），1 = 切面（画蛋糕）。
    /// 切面三角形的贴图坐标不是贴图坐标：x = 这一点在整样东西里的高度（0 = 贴着桌面，1 = 顶），蛋糕是按它分层的。
    var kinds: [UInt8] = []
    /// 这块网格的原点在「整样东西原来的坐标」里的位置。碎块的网格会挪到自己的重心上，
    /// 加上它才知道某一点原来在整样东西的哪儿——蛋糕的层和花纹是按原来的位置长的，切几刀都接得上。
    var home = V3(0, 0, 0)
    /// 整样东西的底（桌面高度）和它有多高（原来的坐标）。
    var floorY: Float = 0
    var height: Float = 1

    var isEmpty: Bool { tris.isEmpty }

    /// 体积和重心（按封闭网格算）。
    func massProperties() -> (volume: Float, centroid: V3) {
        var vol: Float = 0
        var c = V3(0, 0, 0)
        for t in tris {
            let a = positions[Int(t.x)], b = positions[Int(t.y)], cc = positions[Int(t.z)]
            let v = simd_dot(a, simd_cross(b, cc)) / 6
            vol += v
            c += (a + b + cc) * (v / 4)
        }
        if abs(vol) < 1e-12 {
            var m = V3(0, 0, 0)
            for p in positions { m += p }
            return (0, positions.isEmpty ? m : m / Float(positions.count))
        }
        return (vol, c / vol)
    }

    func bounds() -> (lo: V3, hi: V3) {
        var lo = V3(repeating: .infinity), hi = V3(repeating: -.infinity)
        for p in positions { lo = simd_min(lo, p); hi = simd_max(hi, p) }
        return (lo, hi)
    }

    mutating func translate(_ d: V3) {
        for i in 0..<positions.count { positions[i] += d }
        home -= d
    }

    /// 切面上一点的「贴图坐标」：它在整样东西里的高度。
    private func capUV(_ p: V3) -> V2 {
        V2((p.y + home.y - floorY) / max(height, 1e-4), 0)
    }

    /// 沿平面 n·p = d 切成两半：前一半在 n 指的那一侧。切口用切面材质封上。
    /// 平面没碰到网格（或者只蹭到一点）时返回 nil。
    func split(normal n: V3, d: Float) -> (front: CutMesh, back: CutMesh)? {
        let count = positions.count
        var side = [Float](repeating: 0, count: count)
        var nf = 0, nb = 0
        for i in 0..<count {
            var s = simd_dot(n, positions[i]) - d
            // 正好落在平面上的顶点往前挪一丝，省得处理退化的情况。
            if abs(s) < 1e-6 { s = 1e-6 }
            side[i] = s
            if s > 0 { nf += 1 } else { nb += 1 }
        }
        if nf < 3 || nb < 3 { return nil }

        var front = CutMesh(), back = CutMesh()
        front.home = home; front.floorY = floorY; front.height = height
        back.home = home; back.floorY = floorY; back.height = height
        var mapF = [Int32](repeating: -1, count: count), mapB = [Int32](repeating: -1, count: count)
        // 切出来的新顶点：按原来那条棱记，两边的三角形才会共用同一个。
        var cutIndex: [UInt64: Int] = [:]
        var cutPos: [V3] = []
        var cutF: [Int32] = [], cutB: [Int32] = []
        var segments: [(Int, Int)] = []

        func vf(_ i: Int32) -> Int32 {
            if mapF[Int(i)] < 0 { mapF[Int(i)] = Int32(front.positions.count); front.positions.append(positions[Int(i)]) }
            return mapF[Int(i)]
        }
        func vb(_ i: Int32) -> Int32 {
            if mapB[Int(i)] < 0 { mapB[Int(i)] = Int32(back.positions.count); back.positions.append(positions[Int(i)]) }
            return mapB[Int(i)]
        }
        func cut(_ a: Int32, _ b: Int32) -> (id: Int, t: Float) {
            let lo = UInt64(min(a, b)), hi = UInt64(max(a, b))
            let key = lo << 32 | hi
            let t = side[Int(a)] / (side[Int(a)] - side[Int(b)])
            if let id = cutIndex[key] { return (id, t) }
            let id = cutPos.count
            cutIndex[key] = id
            cutPos.append(positions[Int(a)] + (positions[Int(b)] - positions[Int(a)]) * t)
            cutF.append(-1)
            cutB.append(-1)
            return (id, t)
        }
        func cf(_ id: Int) -> Int32 {
            if cutF[id] < 0 { cutF[id] = Int32(front.positions.count); front.positions.append(cutPos[id]) }
            return cutF[id]
        }
        func cb(_ id: Int) -> Int32 {
            if cutB[id] < 0 { cutB[id] = Int32(back.positions.count); back.positions.append(cutPos[id]) }
            return cutB[id]
        }

        for (ti, t) in tris.enumerated() {
            let idx = [t.x, t.y, t.z]
            let s = [side[Int(t.x)] > 0, side[Int(t.y)] > 0, side[Int(t.z)] > 0]
            let uv = [uvs[ti * 3], uvs[ti * 3 + 1], uvs[ti * 3 + 2]]
            let kind = kinds[ti]
            if s[0] == s[1], s[1] == s[2] {
                if s[0] {
                    front.tris.append(SIMD3(vf(idx[0]), vf(idx[1]), vf(idx[2])))
                    front.uvs += uv; front.kinds.append(kind)
                } else {
                    back.tris.append(SIMD3(vb(idx[0]), vb(idx[1]), vb(idx[2])))
                    back.uvs += uv; back.kinds.append(kind)
                }
                continue
            }
            // 找出落单的那个角 A，按原来的顺序转到 (A, B, C)。
            let lone = s[0] != s[1] && s[0] != s[2] ? 0 : (s[1] != s[0] && s[1] != s[2] ? 1 : 2)
            let a = idx[lone], b = idx[(lone + 1) % 3], c = idx[(lone + 2) % 3]
            let ua = uv[lone], ub = uv[(lone + 1) % 3], uc = uv[(lone + 2) % 3]
            let p = cut(a, b), q = cut(a, c)
            let up = ua + (ub - ua) * p.t, uq = ua + (uc - ua) * q.t
            segments.append((p.id, q.id))
            if s[lone] {
                front.tris.append(SIMD3(vf(a), cf(p.id), cf(q.id)))
                front.uvs += [ua, up, uq]; front.kinds.append(kind)
                back.tris.append(SIMD3(cb(p.id), vb(b), vb(c)))
                back.uvs += [up, ub, uc]; back.kinds.append(kind)
                back.tris.append(SIMD3(cb(p.id), vb(c), cb(q.id)))
                back.uvs += [up, uc, uq]; back.kinds.append(kind)
            } else {
                back.tris.append(SIMD3(vb(a), cb(p.id), cb(q.id)))
                back.uvs += [ua, up, uq]; back.kinds.append(kind)
                front.tris.append(SIMD3(cf(p.id), vf(b), vf(c)))
                front.uvs += [up, ub, uc]; front.kinds.append(kind)
                front.tris.append(SIMD3(cf(p.id), vf(c), cf(q.id)))
                front.uvs += [up, uc, uq]; front.kinds.append(kind)
            }
        }
        guard segments.count >= 3 else { return nil }

        // 切口：把一段段连成圈，在切面里摊平成二维多边形，剪成三角形。
        let ref: V3 = abs(n.y) < 0.9 ? V3(0, 1, 0) : V3(1, 0, 0)
        let t1 = simd_normalize(simd_cross(ref, n)), t2 = simd_cross(n, t1)
        let flat = cutPos.map { V2(simd_dot($0, t1), simd_dot($0, t2)) }
        var adjacency = [[Int]](repeating: [], count: cutPos.count)
        for (a, b) in segments where a != b {
            adjacency[a].append(b)
            adjacency[b].append(a)
        }
        var used = [Bool](repeating: false, count: cutPos.count)
        var loops: [[Int]] = []
        for start in 0..<cutPos.count where !used[start] && adjacency[start].count >= 2 {
            var loop = [start]
            used[start] = true
            var prev = -1, cur = start
            while true {
                var next = -1
                for cand in adjacency[cur] where cand != prev && !used[cand] { next = cand; break }
                if next < 0 { break }
                used[next] = true
                loop.append(next)
                prev = cur
                cur = next
            }
            if loop.count >= 3 { loops.append(loop) }
        }
        func area(_ loop: [Int]) -> Float {
            var a: Float = 0
            for i in 0..<loop.count {
                let p = flat[loop[i]], q = flat[loop[(i + 1) % loop.count]]
                a += p.x * q.y - q.x * p.y
            }
            return a / 2
        }
        func inside(_ p: V2, _ loop: [Int]) -> Bool {
            var c = false
            var j = loop.count - 1
            for i in 0..<loop.count {
                let a = flat[loop[i]], b = flat[loop[j]]
                if (a.y > p.y) != (b.y > p.y), p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x { c.toggle() }
                j = i
            }
            return c
        }
        for (li, raw) in loops.enumerated() {
            // 套在别的圈里面的是洞（空心的东西才会有）：不单独封，外圈封的时候就盖住了。
            var isHole = false
            for (lj, other) in loops.enumerated() where lj != li && abs(area(other)) > abs(area(raw)) {
                if inside(flat[raw[0]], other) { isHole = true; break }
            }
            if isHole { continue }
            let loop = area(raw) > 0 ? raw : raw.reversed()
            // 在 (t1, t2) 里逆时针 = 法线朝 n。前一半的切面朝 -n，后一半的朝 +n。
            for tri in earClip(loop, flat) {
                let uv = [capUV(cutPos[tri.0]), capUV(cutPos[tri.1]), capUV(cutPos[tri.2])]
                back.tris.append(SIMD3(cb(tri.0), cb(tri.1), cb(tri.2)))
                back.uvs += uv; back.kinds.append(1)
                front.tris.append(SIMD3(cf(tri.0), cf(tri.2), cf(tri.1)))
                front.uvs += [uv[0], uv[2], uv[1]]; front.kinds.append(1)
            }
        }
        if front.tris.count < 4 || back.tris.count < 4 { return nil }
        return (front, back)
    }

    /// 剪耳朵：把一个逆时针的简单多边形剪成三角形。
    private func earClip(_ loop: [Int], _ p: [V2]) -> [(Int, Int, Int)] {
        var idx = loop
        var out: [(Int, Int, Int)] = []
        func cross(_ a: V2, _ b: V2, _ c: V2) -> Float { (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x) }
        var guardCount = 0
        while idx.count > 3, guardCount < 20000 {
            guardCount += 1
            var clipped = false
            let m = idx.count
            for i in 0..<m {
                let a = idx[(i + m - 1) % m], b = idx[i], c = idx[(i + 1) % m]
                let pa = p[a], pb = p[b], pc = p[c]
                if cross(pa, pb, pc) <= 1e-12 { continue }
                var empty = true
                for j in 0..<m {
                    let q = idx[j]
                    if q == a || q == b || q == c { continue }
                    let pq = p[q]
                    if cross(pa, pb, pq) >= 0, cross(pb, pc, pq) >= 0, cross(pc, pa, pq) >= 0 { empty = false; break }
                }
                if !empty { continue }
                out.append((a, b, c))
                idx.remove(at: i)
                clipped = true
                break
            }
            if !clipped {
                // 剪不动了（共线的点、自己打结的圈）：去掉最不像角的那个点接着剪，总比留个窟窿好。
                var worst = 0
                var worstValue = Float.infinity
                for i in 0..<m {
                    let v = abs(cross(p[idx[(i + m - 1) % m]], p[idx[i]], p[idx[(i + 1) % m]]))
                    if v < worstValue { worstValue = v; worst = i }
                }
                let a = idx[(worst + m - 1) % m], b = idx[worst], c = idx[(worst + 1) % m]
                if worstValue > 1e-12 { out.append((a, b, c)) }
                idx.remove(at: worst)
            }
        }
        if idx.count == 3 { out.append((idx[0], idx[1], idx[2])) }
        return out
    }

    /// 拆成互不相连的几块（一刀下去弯的东西可能断成三截）。
    func components() -> [CutMesh] {
        var parent = Array(0..<positions.count)
        func find(_ a: Int) -> Int {
            var x = a
            while parent[x] != x { parent[x] = parent[parent[x]]; x = parent[x] }
            return x
        }
        for t in tris {
            let a = find(Int(t.x))
            parent[find(Int(t.y))] = a
            parent[find(Int(t.z))] = a
        }
        var groups: [Int: [Int]] = [:]
        for (i, t) in tris.enumerated() { groups[find(Int(t.x)), default: []].append(i) }
        if groups.count <= 1 { return [self] }
        var out: [CutMesh] = []
        for (_, list) in groups.sorted(by: { $0.value.count > $1.value.count }) {
            var m = CutMesh()
            m.home = home; m.floorY = floorY; m.height = height
            var remap: [Int32: Int32] = [:]
            for ti in list {
                var t = tris[ti]
                for c in 0..<3 {
                    if let r = remap[t[c]] { t[c] = r } else {
                        let r = Int32(m.positions.count)
                        remap[t[c]] = r
                        m.positions.append(positions[Int(t[c])])
                        t[c] = r
                    }
                }
                m.tris.append(t)
                m.uvs += [uvs[ti * 3], uvs[ti * 3 + 1], uvs[ti * 3 + 2]]
                m.kinds.append(kinds[ti])
            }
            out.append(m)
        }
        return out
    }
}
