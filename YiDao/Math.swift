import Foundation
import simd

typealias V3 = SIMD3<Float>
typealias V2 = SIMD2<Float>

extension simd_float4x4 {
    init(rotation q: simd_quatf, position p: V3) {
        self = simd_float4x4(q)
        columns.3 = SIMD4(p.x, p.y, p.z, 1)
    }

    var position: V3 { V3(columns.3.x, columns.3.y, columns.3.z) }
    var right: V3 { V3(columns.0.x, columns.0.y, columns.0.z) }
    var up: V3 { V3(columns.1.x, columns.1.y, columns.1.z) }
    /// 相机朝前是 -Z。
    var forward: V3 { -V3(columns.2.x, columns.2.y, columns.2.z) }

    func point(_ p: V3) -> V3 {
        let r = self * SIMD4(p.x, p.y, p.z, 1)
        return V3(r.x, r.y, r.z)
    }

    func direction(_ d: V3) -> V3 {
        let r = self * SIMD4(d.x, d.y, d.z, 0)
        return V3(r.x, r.y, r.z)
    }
}

func safeNormalize(_ v: V3, fallback: V3 = V3(0, 1, 0)) -> V3 {
    let l = simd_length(v)
    return l > 1e-6 ? v / l : fallback
}

func mix(_ a: Float, _ b: Float, _ t: Float) -> Float { a + (b - a) * t }
func clamp01(_ x: Float) -> Float { min(max(x, 0), 1) }
func smoothstep(_ a: Float, _ b: Float, _ x: Float) -> Float {
    let t = clamp01((x - a) / (b - a))
    return t * t * (3 - 2 * t)
}

/// 帧率无关的指数趋近：每秒按 rate 的速度靠过去。
func approach(_ rate: Float, _ dt: Float) -> Float { 1 - exp(-rate * dt) }

/// 由「+Y 朝哪」和「+Z 大致朝哪」拼一个朝向。剑的 +Y 是剑尖方向。
func orientation(y: V3, zHint: V3) -> simd_quatf {
    let yy = safeNormalize(y)
    var z = zHint - simd_dot(zHint, yy) * yy
    if simd_length(z) < 1e-4 {
        // 提示方向和 y 平行：随便挑一个不平行的。
        let alt: V3 = abs(yy.x) < 0.9 ? V3(1, 0, 0) : V3(0, 0, 1)
        z = alt - simd_dot(alt, yy) * yy
    }
    z = simd_normalize(z)
    let x = simd_cross(yy, z)
    return simd_quatf(simd_float3x3(columns: (x, yy, z)))
}

/// 由「+Z 朝哪」和「上」拼一个朝向（贴花、怪物用）。
func orientation(z: V3, upHint: V3) -> simd_quatf {
    let zz = safeNormalize(z, fallback: V3(0, 0, 1))
    var x = simd_cross(upHint, zz)
    if simd_length(x) < 1e-4 { x = simd_cross(V3(1, 0, 0), zz) }
    if simd_length(x) < 1e-4 { x = simd_cross(V3(0, 0, 1), zz) }
    x = simd_normalize(x)
    let y = simd_cross(zz, x)
    return simd_quatf(simd_float3x3(columns: (x, y, zz)))
}

/// 二阶弹簧。omega 越大跟得越紧，zeta = 1 不过冲，小于 1 带一点回弹。
struct Spring {
    var x: V3
    var v: V3 = .zero

    init(_ x: V3) { self.x = x }

    mutating func step(to target: V3, omega: Float, zeta: Float, dt: Float, maxSpeed: Float = .infinity) {
        guard dt > 0 else { return }
        // 步子太大半隐式欧拉会发散，切细了走。
        let n = max(1, Int((dt * omega / 0.2).rounded(.up)))
        let h = dt / Float(n)
        for _ in 0..<n {
            let a = omega * omega * (target - x) - 2 * zeta * omega * v
            v += a * h
            let s = simd_length(v)
            if s > maxSpeed { v *= maxSpeed / s }
            x += v * h
        }
    }
}

/// One Euro 滤波：手停着的时候压抖动，动得快的时候少拖。
struct OneEuro2 {
    var minCutoff: Float = 1.3
    var beta: Float = 7
    private var x: V2?
    private var dx: V2 = .zero
    private var lastTime: Double = 0

    mutating func reset() { x = nil; dx = .zero }

    private func alpha(_ cutoff: Float, _ dt: Float) -> Float {
        let tau = 1 / (2 * .pi * cutoff)
        return 1 / (1 + tau / dt)
    }

    mutating func filter(_ value: V2, at time: Double) -> V2 {
        guard let prev = x else {
            x = value
            lastTime = time
            return value
        }
        let dt = Float(max(time - lastTime, 1.0 / 240))
        lastTime = time
        let rawD = (value - prev) / dt
        dx += (rawD - dx) * alpha(1.0, dt)
        let cutoff = minCutoff + beta * simd_length(dx)
        let out = prev + (value - prev) * alpha(cutoff, dt)
        x = out
        return out
    }
}

/// 线段 a→b 离点 c 最近的距离。
func segmentDistance(_ a: V3, _ b: V3, _ c: V3) -> Float {
    let ab = b - a
    let l2 = simd_length_squared(ab)
    guard l2 > 1e-10 else { return simd_distance(a, c) }
    let t = clamp01(simd_dot(c - a, ab) / l2)
    return simd_distance(a + ab * t, c)
}

/// 可复现的小随机数（模拟器里截图要每次一样）。
struct Rand {
    private var s: UInt64
    init(_ seed: UInt64) { s = seed &* 0x9E37_79B9_7F4A_7C15 | 1 }
    mutating func next() -> Float {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17
        return Float(s >> 40) / Float(1 << 24)
    }
    mutating func range(_ a: Float, _ b: Float) -> Float { a + (b - a) * next() }
}
