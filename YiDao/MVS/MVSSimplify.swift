import Foundation
import simd

/// 减面：二次误差（QEM）边折叠。每次折叠误差最小的一条边，折到让周围平面误差最小的位置；
/// 会把三角形翻过来的折叠不做；开口的边（地面一圈）加垂直的约束平面，轮廓不缩。
extension MVS {
    private struct Quadric {
        // 对称 4×4 的上三角 10 个数。
        var a = [Double](repeating: 0, count: 10)
        init() {}
        init(plane n: SIMD3<Double>, d: Double, weight w: Double) {
            let p = [n.x, n.y, n.z, d]
            var k = 0
            for i in 0..<4 { for j in i..<4 { a[k] = p[i] * p[j] * w; k += 1 } }
        }
        static func + (l: Quadric, r: Quadric) -> Quadric { var o = l; for i in 0..<10 { o.a[i] += r.a[i] }; return o }
        static func += (l: inout Quadric, r: Quadric) { for i in 0..<10 { l.a[i] += r.a[i] } }
        func error(_ v: SIMD3<Double>) -> Double {
            let x = v.x, y = v.y, z = v.z
            return a[0] * x * x + 2 * a[1] * x * y + 2 * a[2] * x * z + 2 * a[3] * x
                + a[4] * y * y + 2 * a[5] * y * z + 2 * a[6] * y
                + a[7] * z * z + 2 * a[8] * z + a[9]
        }
        /// 误差最小的点（矩阵接近奇异时返回 nil）。
        func optimum() -> SIMD3<Double>? {
            let m = simd_double3x3(rows: [SIMD3(a[0], a[1], a[2]), SIMD3(a[1], a[4], a[5]), SIMD3(a[2], a[5], a[7])])
            let det = m.determinant
            if abs(det) < 1e-18 { return nil }
            return -(m.inverse * SIMD3(a[3], a[6], a[8]))
        }
    }

    private struct HeapItem { var cost: Double; var a: Int32; var b: Int32; var sa: UInt32; var sb: UInt32 }

    static func simplify(_ mesh: Mesh, target: Int) -> Mesh {
        var tris = mesh.tris
        if tris.count <= target { return mesh }
        let nv = mesh.positions.count
        var pos = mesh.positions.map { SIMD3<Double>($0) }
        var Q = [Quadric](repeating: Quadric(), count: nv)
        var vf = [[Int32]](repeating: [], count: nv)
        var alive = [Bool](repeating: true, count: tris.count)
        var stamp = [UInt32](repeating: 0, count: nv)
        var vAlive = [Bool](repeating: true, count: nv)
        func normal(_ t: SIMD3<Int32>) -> SIMD3<Double> { simd_cross(pos[Int(t.y)] - pos[Int(t.x)], pos[Int(t.z)] - pos[Int(t.x)]) }
        for (f, t) in tris.enumerated() {
            let n = normal(t)
            let len = simd_length(n)
            vf[Int(t.x)].append(Int32(f)); vf[Int(t.y)].append(Int32(f)); vf[Int(t.z)].append(Int32(f))
            guard len > 1e-20 else { continue }
            let u = n / len
            let q = Quadric(plane: u, d: -simd_dot(u, pos[Int(t.x)]), weight: len / 2)
            Q[Int(t.x)] += q; Q[Int(t.y)] += q; Q[Int(t.z)] += q
        }
        // 开口的边：数一下每条边属于几个三角形。
        var edgeCount: [UInt64: Int] = [:]
        @inline(__always) func key(_ a: Int32, _ b: Int32) -> UInt64 { let (x, y) = a < b ? (a, b) : (b, a); return UInt64(UInt32(x)) << 32 | UInt64(UInt32(y)) }
        for t in tris { for (a, b) in [(t.x, t.y), (t.y, t.z), (t.z, t.x)] { edgeCount[key(a, b), default: 0] += 1 } }
        for (f, t) in tris.enumerated() {
            let n = normal(t)
            guard simd_length(n) > 1e-20 else { continue }
            for (a, b) in [(t.x, t.y), (t.y, t.z), (t.z, t.x)] where edgeCount[key(a, b)] == 1 {
                let e = pos[Int(b)] - pos[Int(a)]
                var p = simd_cross(e, n)
                let l = simd_length(p)
                guard l > 1e-20 else { continue }
                p /= l
                let q = Quadric(plane: p, d: -simd_dot(p, pos[Int(a)]), weight: simd_length_squared(e) * 10)
                Q[Int(a)] += q; Q[Int(b)] += q
            }
            _ = f
        }
        // 小根堆
        var heap: [HeapItem] = []
        heap.reserveCapacity(edgeCount.count * 2)
        func push(_ it: HeapItem) {
            heap.append(it)
            var i = heap.count - 1
            while i > 0 { let p = (i - 1) / 2; if heap[p].cost <= heap[i].cost { break }; heap.swapAt(p, i); i = p }
        }
        func pop() -> HeapItem? {
            guard !heap.isEmpty else { return nil }
            let top = heap[0]
            let last = heap.removeLast()
            if !heap.isEmpty {
                heap[0] = last
                var i = 0
                while true {
                    let l = 2 * i + 1, r = l + 1
                    var m = i
                    if l < heap.count && heap[l].cost < heap[m].cost { m = l }
                    if r < heap.count && heap[r].cost < heap[m].cost { m = r }
                    if m == i { break }
                    heap.swapAt(i, m); i = m
                }
            }
            return top
        }
        func place(_ a: Int32, _ b: Int32) -> (SIMD3<Double>, Double) {
            let q = Q[Int(a)] + Q[Int(b)]
            var best = (pos[Int(a)] + pos[Int(b)]) / 2
            var cost = q.error(best)
            if let o = q.optimum(), simd_length(o - best) < simd_length(pos[Int(a)] - pos[Int(b)]) * 2 {
                let c = q.error(o)
                if c < cost { best = o; cost = c }
            }
            for c in [pos[Int(a)], pos[Int(b)]] { let e = q.error(c); if e < cost { best = c; cost = e } }
            return (best, max(cost, 0))
        }
        func pushEdge(_ a: Int32, _ b: Int32) {
            let (_, c) = place(a, b)
            push(HeapItem(cost: c, a: a, b: b, sa: stamp[Int(a)], sb: stamp[Int(b)]))
        }
        for k in edgeCount.keys { pushEdge(Int32(k >> 32), Int32(k & 0xffff_ffff)) }

        var count = tris.count
        while count > target, let it = pop() {
            let a = it.a, b = it.b
            guard vAlive[Int(a)], vAlive[Int(b)], stamp[Int(a)] == it.sa, stamp[Int(b)] == it.sb else { continue }
            let (p, _) = place(a, b)
            // 会不会翻面、会不会出现太扁的三角形
            var ok = true
            for (v, other) in [(a, b), (b, a)] {
                for f in vf[Int(v)] where alive[Int(f)] {
                    let t = tris[Int(f)]
                    if t.x == other || t.y == other || t.z == other { continue }
                    let n0 = normal(t)
                    var t2 = t
                    if t2.x == v { t2.x = -1 } else if t2.y == v { t2.y = -1 } else { t2.z = -1 }
                    let pa = t2.x < 0 ? p : pos[Int(t2.x)], pb = t2.y < 0 ? p : pos[Int(t2.y)], pc = t2.z < 0 ? p : pos[Int(t2.z)]
                    let n1 = simd_cross(pb - pa, pc - pa)
                    let l0 = simd_length(n0), l1 = simd_length(n1)
                    if l1 < 1e-24 || simd_dot(n0, n1) < 0.3 * l0 * l1 { ok = false; break }
                    // 太扁：面积 / 最长边² 太小
                    let longest = max(simd_length_squared(pb - pa), simd_length_squared(pc - pb), simd_length_squared(pa - pc))
                    if l1 / max(longest, 1e-24) < 0.05 { ok = false; break }
                }
                if !ok { break }
            }
            if !ok { continue }
            // 折叠 b → a
            for f in vf[Int(b)] where alive[Int(f)] {
                var t = tris[Int(f)]
                if t.x == a || t.y == a || t.z == a { alive[Int(f)] = false; count -= 1; continue }
                if t.x == b { t.x = a } else if t.y == b { t.y = a } else { t.z = a }
                tris[Int(f)] = t
                vf[Int(a)].append(f)
            }
            vf[Int(a)] = vf[Int(a)].filter { alive[Int($0)] }
            vf[Int(b)] = []
            vAlive[Int(b)] = false
            pos[Int(a)] = p
            Q[Int(a)] += Q[Int(b)]
            stamp[Int(a)] &+= 1
            var nbr = Set<Int32>()
            for f in vf[Int(a)] { let t = tris[Int(f)]; for v in [t.x, t.y, t.z] where v != a { nbr.insert(v) } }
            // 只有连着 a 的边代价变了（别的边两头的误差矩阵都没动）。
            for v in nbr { pushEdge(a, v) }
        }
        // 重新编号
        var remap = [Int32](repeating: -1, count: nv)
        var out = Mesh()
        for (f, t) in tris.enumerated() where alive[f] {
            var nt = SIMD3<Int32>(0, 0, 0)
            for c in 0..<3 {
                let v = Int(t[c])
                if remap[v] < 0 { remap[v] = Int32(out.positions.count); out.positions.append(SIMD3<Float>(pos[v])) }
                nt[c] = remap[v]
            }
            if nt.x != nt.y && nt.y != nt.z && nt.x != nt.z { out.tris.append(nt) }
        }
        return out
    }
}
