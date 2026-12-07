import Foundation
import simd

/// 模拟器里的「现实」：一个房间，一张木桌，桌上摆着三样东西（苹果、盒子、罐子）。
/// 全是解析几何，用光线求交画出相机画面和深度图。应用后面那一整套（扫描、建模、抹除、切割）
/// 拿到的只有这些画面，和真机上拿到相机画面是一回事。
struct SimWorld {
    static let fine = Args.flag("-simFine")
    static let tableY: Float = -0.35
    static let tableCenter = V3(0, tableY, -0.6)
    static let tableHalf = V2(0.45, 0.35)
    static let tableThickness: Float = 0.04
    static let roomLo = V3(-2.2, -1.07, -3.2)
    static let roomHi = V3(2.4, 1.4, 2.0)
    static let light = simd_normalize(V3(0.45, 1, 0.35))

    enum Kind { case sphere, box, cylinder }

    struct Obj {
        var kind: Kind
        /// 底面中心（贴着桌面）。
        var base: V3
        /// 球：a = 半径。盒子：a、b、c = 半宽、高、半深。圆柱：a = 半径，b = 高。
        var a: Float
        var b: Float = 0
        var c: Float = 0
        var yaw: Float = 0
    }

    var objects: [Obj] = [
        Obj(kind: .sphere, base: V3(-0.13, tableY, -0.53), a: 0.046),
        Obj(kind: .box, base: V3(0.11, tableY, -0.60), a: 0.045, b: 0.13, c: 0.03, yaw: 0.45),
        Obj(kind: .cylinder, base: V3(-0.01, tableY, -0.74), a: 0.034, b: 0.12),
    ]

    /// `-simObjects 1`：只留前几样（调单个物体时用）。
    init(count: Int? = nil) {
        if let count { objects = Array(objects.prefix(max(1, count))) }
    }

    struct Hit {
        var t: Float = .infinity
        /// 0 = 房间，1 = 桌子，2… = 第几样东西 + 2。
        var id: Int = 0
        var normal = V3(0, 1, 0)
        var color = V3(0, 0, 0)
    }

    // MARK: 求交

    private func hitObject(_ ob: Obj, _ o: V3, _ d: V3) -> (t: Float, n: V3, local: V3)? {
        switch ob.kind {
        case .sphere:
            let c = ob.base + V3(0, ob.a, 0)
            let oc = o - c
            let a = simd_dot(d, d), b = simd_dot(oc, d), cc = simd_dot(oc, oc) - ob.a * ob.a
            let disc = b * b - a * cc
            if disc < 0 { return nil }
            let t = (-b - disc.squareRoot()) / a
            if t < 1e-4 { return nil }
            let n = simd_normalize(oc + d * t)
            return (t, n, n)
        case .box:
            let cs = cos(ob.yaw), sn = sin(ob.yaw)
            let c = ob.base + V3(0, ob.b / 2, 0)
            func toLocal(_ v: V3) -> V3 { V3(cs * v.x - sn * v.z, v.y, sn * v.x + cs * v.z) }
            func toWorld(_ v: V3) -> V3 { V3(cs * v.x + sn * v.z, v.y, -sn * v.x + cs * v.z) }
            let lo = toLocal(o - c), ld = toLocal(d)
            let half = V3(ob.a, ob.b / 2, ob.c)
            var t0 = -Float.infinity, t1 = Float.infinity
            var axis = 0
            for k in 0..<3 {
                if abs(ld[k]) < 1e-8 {
                    if abs(lo[k]) > half[k] { return nil }
                    continue
                }
                var ta = (-half[k] - lo[k]) / ld[k], tb = (half[k] - lo[k]) / ld[k]
                if ta > tb { swap(&ta, &tb) }
                if ta > t0 { t0 = ta; axis = k }
                t1 = min(t1, tb)
            }
            if t0 > t1 || t0 < 1e-4 { return nil }
            var n = V3(0, 0, 0)
            n[axis] = ld[axis] > 0 ? -1 : 1
            return (t0, toWorld(n), lo + ld * t0)
        case .cylinder:
            let c = ob.base
            let oc = o - c
            var best: Float = .infinity
            var n = V3(0, 1, 0)
            let a = d.x * d.x + d.z * d.z
            if a > 1e-10 {
                let b = oc.x * d.x + oc.z * d.z
                let cc = oc.x * oc.x + oc.z * oc.z - ob.a * ob.a
                let disc = b * b - a * cc
                if disc >= 0 {
                    let t = (-b - disc.squareRoot()) / a
                    let y = oc.y + d.y * t
                    if t > 1e-4, y >= 0, y <= ob.b {
                        best = t
                        n = simd_normalize(V3(oc.x + d.x * t, 0, oc.z + d.z * t))
                    }
                }
            }
            if abs(d.y) > 1e-8 {
                // 顶盖（底盖贴着桌面，看不见）。
                let t = (ob.b - oc.y) / d.y
                let px = oc.x + d.x * t, pz = oc.z + d.z * t
                if t > 1e-4, t < best, px * px + pz * pz <= ob.a * ob.a {
                    best = t
                    n = V3(0, 1, 0)
                }
            }
            if best == .infinity { return nil }
            return (best, n, oc + d * best)
        }
    }

    private func objectColor(_ index: Int, _ ob: Obj, local p: V3, normal n: V3) -> V3 {
        switch ob.kind {
        case .sphere:
            // 苹果：红底，朝一侧泛黄绿，带细斑点；顶上一个深色的蒂窝。
            let blush = smoothstep(-0.2, 0.7, simd_dot(p, simd_normalize(V3(0.7, 0.5, -0.4))) + 0.5 * (Noise.value(p * 3.1) - 0.5))
            var c = simd_mix(V3(0.70, 0.08, 0.07), V3(0.78, 0.70, 0.22), V3(repeating: blush * 0.85))
            let speck = Noise.value(p * 38)
            if speck > 0.78 { c = simd_mix(c, V3(0.95, 0.85, 0.55), V3(repeating: 0.45)) }
            if p.y > 0.93 { c *= mix(1, 0.35, smoothstep(0.93, 1, p.y)) }
            // 竖条纹（果皮的纹路）。
            let stripe = 0.5 + 0.5 * sin(atan2(p.z, p.x) * 26 + Noise.value(p * 5) * 4)
            return c * (0.9 + 0.1 * stripe)
        case .box:
            // 包装盒：青色，每个面一条白腰带和几块深色的「字」。
            var u: Float, v: Float
            if abs(n.y) > 0.5 {
                u = p.x / ob.a; v = p.z / ob.c
            } else {
                let cs = cos(ob.yaw), sn = sin(ob.yaw)
                let ln = V3(cs * n.x - sn * n.z, n.y, sn * n.x + cs * n.z)
                u = abs(ln.x) > 0.5 ? p.z / ob.c : p.x / ob.a
                v = p.y / (ob.b / 2)
            }
            var c = V3(0.13, 0.50, 0.62)
            if abs(n.y) > 0.5 {
                c = V3(0.85, 0.80, 0.30)
                if abs(u) < 0.5, abs(v) < 0.4 { c = V3(0.75, 0.25, 0.20) }
            } else {
                if v > 0.15, v < 0.55 { c = V3(0.93, 0.93, 0.90) }
                if v > 0.24, v < 0.46 {
                    let cell = floor((u + 1) * 5)
                    if Int(cell) % 2 == 0, abs(u) < 0.8 { c = V3(0.15, 0.15, 0.2) }
                }
                if v < -0.55, v > -0.8, abs(u) < 0.6 { c = V3(0.95, 0.65, 0.15) }
            }
            return c
        case .cylinder:
            // 罐子：上下两道银边，绿色的身子上竖条纹，中间一圈红。
            if n.y > 0.5 {
                let r = (p.x * p.x + p.z * p.z).squareRoot() / ob.a
                return r > 0.82 ? V3(0.78, 0.78, 0.80) : V3(0.62, 0.63, 0.66) * (0.9 + 0.1 * sin(r * 40))
            }
            let h = p.y / ob.b
            if h < 0.08 || h > 0.92 { return V3(0.76, 0.76, 0.79) }
            if h > 0.42, h < 0.58 { return V3(0.80, 0.14, 0.12) }
            let ang = atan2(p.z, p.x)
            // `-simFine YES`：上半截印一圈 3 毫米的黑白小格子（像包装上的小字）。整张照片上一格只有两个多像素，糊成灰的；
            // 特写上有五个像素，分得清。用来看主物件的特写有没有真的让贴图变清楚。
            if SimWorld.fine, h > 0.62, h < 0.88 {
                let cu = Int((ang * ob.a / 0.003).rounded(.down)), cv = Int((p.y / 0.003).rounded(.down))
                return (cu + cv) & 1 == 0 ? V3(0.08, 0.08, 0.10) : V3(0.93, 0.92, 0.86)
            }
            let stripe = sin(ang * 6)
            return stripe > 0.55 ? V3(0.92, 0.92, 0.88) : V3(0.12, 0.46, 0.20)
        }
    }

    private func tableColor(_ p: V3) -> V3 {
        // 木纹：沿 x 方向的长条，颜色一条深一条浅，带一点弯。
        let wob = Noise.value(V3(p.x * 2.2, 0, p.z * 3.1)) * 0.06
        let g = Noise.value(V3(p.x * 1.6, 3.3, (p.z + wob) * 55))
        let plank = Noise.value(V3(floor(p.z / 0.12) * 7.3, 1.1, floor(p.x / 0.6 + floor(p.z / 0.12) * 0.37) * 3.7))
        var c = V3(0.60, 0.43, 0.27) * (0.80 + 0.28 * g) * (0.88 + 0.22 * plank)
        // 板缝。
        let seam = abs(p.z / 0.12 - (p.z / 0.12).rounded())
        if seam < 0.012 { c *= 0.6 }
        return c
    }

    private func roomColor(_ p: V3, axis: Int, positive: Bool) -> V3 {
        var base: V3
        switch (axis, positive) {
        case (1, false):
            base = V3(0.42, 0.44, 0.47)
            let cx = Int(floor(p.x / 0.4)), cz = Int(floor(p.z / 0.4))
            if (cx + cz) & 1 == 0 { base *= 0.82 }
        case (1, true): base = V3(0.86, 0.86, 0.83)
        case (0, _):
            base = V3(0.72, 0.75, 0.80)
            // 墙上挂一幅「画」和一条踢脚线，背景要有东西可认。
            if p.z > -2.4, p.z < -1.2, p.y > -0.1, p.y < 0.7 { base = V3(0.30, 0.42, 0.62) * (0.8 + 0.4 * Noise.value(p * 6)) }
        default:
            base = V3(0.82, 0.78, 0.70)
            if p.x > -1.2, p.x < -0.2, p.y > -0.2, p.y < 0.8 { base = V3(0.62, 0.36, 0.28) * (0.8 + 0.4 * Noise.value(p * 5)) }
            if p.x > 0.6, p.x < 1.5, p.y > -0.6, p.y < 0.5 { base = V3(0.30, 0.55, 0.40) * (0.8 + 0.4 * Noise.value(p * 7)) }
        }
        if axis != 1, p.y < Self.roomLo.y + 0.1 { base = V3(0.25, 0.22, 0.2) }
        return base
    }

    private func roomCast(_ o: V3, _ d: V3) -> (t: Float, axis: Int, positive: Bool) {
        var best = Float.infinity
        var axis = 0
        var positive = false
        for a in 0..<3 where abs(d[a]) > 1e-7 {
            let pos = d[a] > 0
            let t = ((pos ? Self.roomHi[a] : Self.roomLo[a]) - o[a]) / d[a]
            if t > 0, t < best { best = t; axis = a; positive = pos }
        }
        return (best, axis, positive)
    }

    /// 桌面板（一块薄板）。
    private func hitTable(_ o: V3, _ d: V3) -> (t: Float, n: V3)? {
        let c = Self.tableCenter - V3(0, Self.tableThickness / 2, 0)
        let half = V3(Self.tableHalf.x, Self.tableThickness / 2, Self.tableHalf.y)
        let lo = o - c
        var t0 = -Float.infinity, t1 = Float.infinity
        var axis = 0
        for k in 0..<3 {
            if abs(d[k]) < 1e-8 {
                if abs(lo[k]) > half[k] { return nil }
                continue
            }
            var ta = (-half[k] - lo[k]) / d[k], tb = (half[k] - lo[k]) / d[k]
            if ta > tb { swap(&ta, &tb) }
            if ta > t0 { t0 = ta; axis = k }
            t1 = min(t1, tb)
        }
        if t0 > t1 || t0 < 1e-4 { return nil }
        var n = V3(0, 0, 0)
        n[axis] = d[axis] > 0 ? -1 : 1
        return (t0, n)
    }

    private func shadowed(_ p: V3) -> Bool {
        let o = p + Self.light * 0.002
        for ob in objects where hitObject(ob, o, Self.light) != nil { return true }
        if p.y < Self.tableY - 0.01, hitTable(o, Self.light) != nil { return true }
        return false
    }

    /// 一条视线看到什么。d 不用归一化，t 是它的倍数。
    func trace(_ o: V3, _ d: V3) -> Hit {
        var hit = Hit()
        var albedo = V3(0, 0, 0)
        for (i, ob) in objects.enumerated() {
            if let h = hitObject(ob, o, d), h.t < hit.t {
                hit.t = h.t
                hit.id = i + 2
                hit.normal = h.n
                albedo = objectColor(i, ob, local: h.local, normal: h.n)
            }
        }
        if let h = hitTable(o, d), h.t < hit.t {
            hit.t = h.t
            hit.id = 1
            hit.normal = h.n
            albedo = h.n.y > 0.5 ? tableColor(o + d * h.t) : V3(0.36, 0.25, 0.16)
        }
        if hit.id == 0 {
            let r = roomCast(o, d)
            hit.t = r.t
            var n = V3(0, 0, 0)
            n[r.axis] = r.positive ? -1 : 1
            hit.normal = n
            albedo = roomColor(o + d * r.t, axis: r.axis, positive: r.positive)
        }
        let p = o + d * hit.t
        let ndl = max(simd_dot(hit.normal, Self.light), 0)
        let lit: Float = ndl > 0 && !shadowed(p) ? 1 : 0
        hit.color = albedo * (0.50 + 0.50 * ndl * lit)
        return hit
    }

    /// 物体的包围球（调试和剧本里找物体用）。
    func center(of index: Int) -> V3 {
        let ob = objects[index]
        switch ob.kind {
        case .sphere: return ob.base + V3(0, ob.a, 0)
        case .box, .cylinder: return ob.base + V3(0, ob.b / 2, 0)
        }
    }
}

/// 格点哈希做的三维噪声，0…1。
enum Noise {
    private static func hash(_ x: Int32, _ y: Int32, _ z: Int32) -> Float {
        var h = UInt32(bitPattern: x) &* 374_761_393 &+ UInt32(bitPattern: y) &* 668_265_263 &+ UInt32(bitPattern: z) &* 2_147_483_647
        h = (h ^ (h >> 13)) &* 1_274_126_177
        h ^= h >> 16
        return Float(h & 0xFFFF) / 65535
    }

    static func value(_ p: V3) -> Float {
        let f = V3(floor(p.x), floor(p.y), floor(p.z))
        let xi = Int32(f.x), yi = Int32(f.y), zi = Int32(f.z)
        var t = p - f
        t = t * t * (V3(repeating: 3) - 2 * t)
        func l(_ a: Float, _ b: Float, _ t: Float) -> Float { a + (b - a) * t }
        let x00 = l(hash(xi, yi, zi), hash(xi + 1, yi, zi), t.x)
        let x10 = l(hash(xi, yi + 1, zi), hash(xi + 1, yi + 1, zi), t.x)
        let x01 = l(hash(xi, yi, zi + 1), hash(xi + 1, yi, zi + 1), t.x)
        let x11 = l(hash(xi, yi + 1, zi + 1), hash(xi + 1, yi + 1, zi + 1), t.x)
        return l(l(x00, x10, t.y), l(x01, x11, t.y), t.z)
    }
}
