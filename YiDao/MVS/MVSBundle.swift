import Foundation
import simd

/// 对齐相机的第二步：光束法平差。所有照片的朝向、位置和所有轨迹点一起调，让每个点投回每张照片都落在找到它的那个像素上。
///
/// ARKit 记的位置当先验（σ 几毫米）：既定住整体的位置、朝向、缩放（和手机的坐标一致），又防止照片少的地方乱跑。
/// 用 Schur 补消掉点，只解相机那个小方阵（6 × 照片数），稠密 Cholesky。
extension MVS {
    struct BundleStats: CustomStringConvertible {
        var points = 0, observations = 0
        var rmsBefore = 0.0, rmsAfter = 0.0
        var iterations = 0
        var description: String {
            String(format: "%d 个点、%d 次观测，重投影误差 %.2f → %.2f 像素（%d 轮）", points, observations, rmsBefore, rmsAfter, iterations)
        }
    }

    /// 三角化：几条视线最近的那一点。视线夹角太小（定不准深度）或点在某张照片背后的返回 nil。
    static func triangulate(_ cams: [Camera], _ obs: [(view: Int, uv: SIMD2<Double>)], minAngle: Double = 1.0) -> SIMD3<Double>? {
        var a = simd_double3x3(0), b = SIMD3<Double>.zero
        var dirs: [SIMD3<Double>] = []
        for o in obs {
            let c = cams[o.view]
            let d = simd_normalize(c.ray(o.uv.x, o.uv.y))
            dirs.append(d)
            let m = matrix_identity_double3x3 - simd_double3x3(columns: (d * d.x, d * d.y, d * d.z))
            a += m
            b += m * c.c
        }
        guard abs(a.determinant) > 1e-12 else { return nil }
        let x = a.inverse * b
        var widest = 0.0
        for i in 0..<dirs.count { for j in (i + 1)..<dirs.count { widest = max(widest, acos(min(max(simd_dot(dirs[i], dirs[j]), -1), 1))) } }
        if widest * 180 / .pi < minAngle { return nil }
        for o in obs where cams[o.view].project(x).z <= 0.01 { return nil }
        return x
    }

    /// 调相机和点。`sigmaC` = ARKit 位置先验（米），`sigmaR` = 朝向先验（度），`huber` = 鲁棒核（像素）。
    @discardableResult
    static func adjust(cams: inout [Camera], priors: [Camera], tracks: inout [Track], iterations: Int = 25,
                       huber: Double = 2, sigmaC: Double = 0.005, sigmaR: Double = 3, refineFocal: Bool = false) -> BundleStats {
        let n = cams.count
        let np = tracks.count
        var st = BundleStats()
        st.points = np
        st.observations = tracks.reduce(0) { $0 + $1.obs.count }
        guard np > 0 else { return st }
        let wc = 1 / (sigmaC * sigmaC), wr = 1 / pow(sigmaR * .pi / 180, 2)

        func cost(_ cams: [Camera], _ tracks: [Track]) -> (total: Double, rms: Double) {
            var c = 0.0, sq = 0.0, cnt = 0
            for t in tracks {
                for o in t.obs {
                    let p = cams[o.view].project(t.x)
                    if p.z <= 1e-4 { c += 1e6; continue }
                    let e = SIMD2(p.u, p.v) - o.uv
                    let r = simd_length(e)
                    sq += r * r; cnt += 1
                    c += r <= huber ? r * r : 2 * huber * r - huber * huber
                }
            }
            for k in 0..<n {
                c += simd_length_squared(cams[k].c - priors[k].c) * wc
                let a = angle(cams[k].r, priors[k].r) * .pi / 180
                c += a * a * wr
            }
            return (c, cnt > 0 ? (sq / Double(cnt)).squareRoot() : 0)
        }

        var current = cost(cams, tracks)
        st.rmsBefore = current.rms
        var lambda = 1e-3
        // 最后一个参数（要调焦距时）：所有照片共用的焦距相对改变量。
        let m = 6 * n + (refineFocal ? 1 : 0)
        let g = m - 1
        for it in 0..<iterations {
            st.iterations = it + 1
            // 法方程：相机块 A（稠密 6n×6n，只填对角块 + Schur 项）、梯度。
            var A = [Double](repeating: 0, count: m * m)
            var gc = [Double](repeating: 0, count: m)
            var V = [simd_double3x3](repeating: simd_double3x3(0), count: np)
            var gp = [SIMD3<Double>](repeating: .zero, count: np)
            // 每个观测的 W（6×3，存成两个 3×3：转角部分、位置部分）
            var W: [[(view: Int, wr: simd_double3x3, wc: simd_double3x3)]] = Array(repeating: [], count: np)
            var Wg = [SIMD3<Double>](repeating: .zero, count: np)
            for (pi, t) in tracks.enumerated() {
                var w3: [(view: Int, wr: simd_double3x3, wc: simd_double3x3)] = []
                w3.reserveCapacity(t.obs.count)
                for o in t.obs {
                    let cam = cams[o.view]
                    let v = t.x - cam.c
                    let rt = cam.r.transpose
                    let q = rt * v
                    let z = -q.z
                    if z <= 1e-4 { continue }
                    let e = SIMD2(cam.cx + cam.fx * q.x / z - o.uv.x, cam.cy - cam.fy * q.y / z - o.uv.y)
                    let r = simd_length(e)
                    let wgt = r <= huber ? 1 : huber / r
                    // d(u,v)/dq
                    let ju = SIMD3(cam.fx / z, 0, cam.fx * q.x / (z * z))
                    let jv = SIMD3(0, -cam.fy / z, -cam.fy * q.y / (z * z))
                    // dq/dω = Rᵀ[v]ₓ，dq/dC = -Rᵀ，dq/dX = Rᵀ
                    let vx = simd_double3x3(columns: (SIMD3(0, v.z, -v.y), SIMD3(-v.z, 0, v.x), SIMD3(v.y, -v.x, 0)))
                    let dqdw = rt * vx
                    // 行向量 × 矩阵 = 矩阵ᵀ × 列向量
                    let juw = dqdw.transpose * ju, jvw = dqdw.transpose * jv
                    let jux = rt.transpose * ju, jvx = rt.transpose * jv
                    let juc = -jux, jvc = -jvx
                    let jcam: [SIMD3<Double>] = [juw, juc, jvw, jvc]
                    let base = 6 * o.view
                    // A 的对角块
                    for (row, e1) in [(0, e.x), (1, e.y)] {
                        let jw = jcam[row * 2], jc = jcam[row * 2 + 1]
                        let full = [jw.x, jw.y, jw.z, jc.x, jc.y, jc.z]
                        for a in 0..<6 {
                            gc[base + a] += wgt * full[a] * e1
                            for b in 0..<6 { A[(base + a) * m + base + b] += wgt * full[a] * full[b] }
                        }
                    }
                    let jx = [jux, jvx]
                    if refineFocal {
                        let jg = [cam.fx * q.x / z, -cam.fy * q.y / z]
                        for row in 0..<2 {
                            let jw = jcam[row * 2], jc = jcam[row * 2 + 1]
                            let full = [jw.x, jw.y, jw.z, jc.x, jc.y, jc.z]
                            let e1 = row == 0 ? e.x : e.y
                            for a in 0..<6 {
                                A[(base + a) * m + g] += wgt * full[a] * jg[row]
                                A[g * m + base + a] += wgt * full[a] * jg[row]
                            }
                            A[g * m + g] += wgt * jg[row] * jg[row]
                            gc[g] += wgt * jg[row] * e1
                            Wg[pi] += wgt * jg[row] * jx[row]
                        }
                    }
                    V[pi] += wgt * (simd_double3x3(columns: (jux * jux.x, jux * jux.y, jux * jux.z)) + simd_double3x3(columns: (jvx * jvx.x, jvx * jvx.y, jvx * jvx.z)))
                    gp[pi] += wgt * (jux * e.x + jvx * e.y)
                    // W = Jcamᵀ Jx（6×3）：前三行 = jw ⊗ jx，后三行 = jc ⊗ jx
                    var wR = simd_double3x3(0), wC = simd_double3x3(0)
                    for row in 0..<2 {
                        let jw = jcam[row * 2], jc = jcam[row * 2 + 1], x = jx[row]
                        // 矩阵列 = x 的分量；wR[col][rowIdx] = jw[rowIdx] * x[col]
                        wR += wgt * simd_double3x3(columns: (jw * x.x, jw * x.y, jw * x.z))
                        wC += wgt * simd_double3x3(columns: (jc * x.x, jc * x.y, jc * x.z))
                    }
                    w3.append((o.view, wR, wC))
                }
                W[pi] = w3
            }
            // 先验
            for k in 0..<n {
                let base = 6 * k
                let dc = cams[k].c - priors[k].c
                for a in 0..<3 {
                    A[(base + 3 + a) * m + base + 3 + a] += wc
                    gc[base + 3 + a] += wc * dc[a]
                }
                // 朝向先验：ω ≈ log(R Rpriorᵀ)
                let d = rotationLog(cams[k].r * priors[k].r.transpose)
                for a in 0..<3 {
                    A[(base + a) * m + base + a] += wr
                    gc[base + a] += wr * d[a]
                }
            }
            // 阻尼 + Schur
            var S = A
            for i in 0..<m { S[i * m + i] += lambda * max(A[i * m + i], 1e-9) + 1e-12 }
            var b = gc.map { -$0 }
            var Vinv = [simd_double3x3](repeating: simd_double3x3(0), count: np)
            for pi in 0..<np {
                var v = V[pi]
                for a in 0..<3 { v[a][a] += lambda * max(V[pi][a][a], 1e-9) + 1e-9 }
                guard abs(v.determinant) > 1e-18 else { continue }
                let vi = v.inverse
                Vinv[pi] = vi
                let w = W[pi]
                // b -= W V⁻¹ (-gp) → b += W V⁻¹ gp
                let vg = vi * gp[pi]
                for o in w {
                    let base = 6 * o.view
                    let top = o.wr * vg, bot = o.wc * vg
                    for a in 0..<3 { b[base + a] += top[a]; b[base + 3 + a] += bot[a] }
                }
                if refineFocal {
                    let vwg = vi * Wg[pi]
                    b[g] += simd_dot(Wg[pi], vg)
                    S[g * m + g] -= simd_dot(Wg[pi], vwg)
                    for oi in w {
                        let top = oi.wr * vwg, bot = oi.wc * vwg
                        let base = 6 * oi.view
                        for a in 0..<3 {
                            S[(base + a) * m + g] -= top[a]; S[g * m + base + a] -= top[a]
                            S[(base + 3 + a) * m + g] -= bot[a]; S[g * m + base + 3 + a] -= bot[a]
                        }
                    }
                }
                // S -= W_i V⁻¹ W_jᵀ
                S.withUnsafeMutableBufferPointer { sp in
                    @inline(__always) func sub(_ blk: simd_double3x3, _ ro: Int, _ co: Int) {
                        for c in 0..<3 { for r in 0..<3 { sp[(ro + r) * m + co + c] -= blk[c][r] } }
                    }
                    for oi in w {
                        let ti = oi.wr * vi, bi = oi.wc * vi
                        let bi0 = 6 * oi.view
                        for oj in w {
                            let bj0 = 6 * oj.view
                            let jr = oj.wr.transpose, jc = oj.wc.transpose
                            sub(ti * jr, bi0, bj0); sub(ti * jc, bi0, bj0 + 3)
                            sub(bi * jr, bi0 + 3, bj0); sub(bi * jc, bi0 + 3, bj0 + 3)
                        }
                    }
                }
            }
            guard let dc = cholesky(&S, b, m) else { lambda *= 10; continue }
            // 回代点
            var newCams = cams
            for k in 0..<n {
                let w = SIMD3(dc[6 * k], dc[6 * k + 1], dc[6 * k + 2])
                newCams[k].r = orthonormalized(rotation(w) * cams[k].r)
                newCams[k].c = cams[k].c + SIMD3(dc[6 * k + 3], dc[6 * k + 4], dc[6 * k + 5])
            }
            if refineFocal {
                let k = 1 + dc[g]
                for i in 0..<n { newCams[i].fx = cams[i].fx * k; newCams[i].fy = cams[i].fy * k }
            }
            var newTracks = tracks
            for pi in 0..<np {
                var rhs = -gp[pi]
                for o in W[pi] {
                    let base = 6 * o.view
                    let dw = SIMD3(dc[base], dc[base + 1], dc[base + 2]), dcc = SIMD3(dc[base + 3], dc[base + 4], dc[base + 5])
                    rhs -= o.wr.transpose * dw + o.wc.transpose * dcc
                }
                if refineFocal { rhs -= Wg[pi] * dc[g] }
                newTracks[pi].x = tracks[pi].x + Vinv[pi] * rhs
            }
            let next = cost(newCams, newTracks)
            if next.total < current.total {
                let gain = (current.total - next.total) / max(current.total, 1e-12)
                cams = newCams; tracks = newTracks; current = next
                lambda = max(lambda / 3, 1e-7)
                if gain < 1e-6 { break }
            } else {
                lambda *= 4
                if lambda > 1e6 { break }
            }
        }
        st.rmsAfter = current.rms
        return st
    }

    static func rotationLog(_ r: simd_double3x3) -> SIMD3<Double> {
        let tr = r.columns.0.x + r.columns.1.y + r.columns.2.z
        let t = acos(min(max((tr - 1) / 2, -1), 1))
        if t < 1e-9 { return .zero }
        let v = SIMD3(r.columns.1.z - r.columns.2.y, r.columns.2.x - r.columns.0.z, r.columns.0.y - r.columns.1.x)
        return v * (t / (2 * sin(t)))
    }

    /// 解对称正定方程（行主序 m×m，会被改掉）。
    static func cholesky(_ a: inout [Double], _ b: [Double], _ m: Int) -> [Double]? {
        var ok = true
        a.withUnsafeMutableBufferPointer { p in
            for j in 0..<m {
                var d = p[j * m + j]
                for k in 0..<j { d -= p[j * m + k] * p[j * m + k] }
                if d <= 0 { ok = false; return }
                let l = d.squareRoot()
                p[j * m + j] = l
                let inv = 1 / l
                DispatchQueue.concurrentPerform(iterations: max(1, (m - j - 1 + 63) / 64)) { chunk in
                    let i0 = j + 1 + chunk * 64, i1 = min(m, i0 + 64)
                    if i0 >= i1 { return }
                    for i in i0..<i1 {
                        var s = p[i * m + j]
                        let ri = i * m, rj = j * m
                        for k in 0..<j { s -= p[ri + k] * p[rj + k] }
                        p[ri + j] = s * inv
                    }
                }
            }
        }
        if !ok { return nil }
        var y = b
        for i in 0..<m {
            var s = y[i]
            for k in 0..<i { s -= a[i * m + k] * y[k] }
            y[i] = s / a[i * m + i]
        }
        for i in stride(from: m - 1, through: 0, by: -1) {
            var s = y[i]
            for k in (i + 1)..<m { s -= a[k * m + i] * y[k] }
            y[i] = s / a[i * m + i]
        }
        return y
    }
}
