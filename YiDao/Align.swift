import Foundation
import simd

/// 按主物件把各张照片对齐。
///
/// 手持绕一圈，系统给的相机位姿前后会漂一两厘米（实测：同一样东西投回各张照片，和照片自己的轮廓差 3~10 个像素）。
/// 外形是所有角度轮廓的「交集」，哪张照片偏了，它就把别人都认可的部分削掉一条——模型比实物瘦一圈、边角发圆，
/// 贴图也会把旁边桌面的颜色带到东西上。
///
/// 做法：先认出主物件（离扫描中心最近的那一团），只对着它用小格子雕一个外形，投回每张照片，
/// 看照片里它的轮廓中心和外形投影的中心差多少，就把那张照片的画面挪多少（改镜头的主点，等于相机微微转一点）。
/// 挪完再雕、再量，几轮下来各张照片在主物件这里就对齐了；之后整套建模都用挪过的镜头参数。
enum MainAlign {
    static let enabled = !Args.flag("-noAlign")

    struct Result {
        var lo: V3
        var hi: V3
        /// 挪了的照片数、挪得最多的那张挪了多少像素。
        var moved = 0
        var most: Float = 0
        /// 对齐前后：外形投影和照片轮廓的重合度（交 / 并，量得出来的照片的平均），和小格子外形的体积（立方厘米）。
        var iouBefore: Float = 0
        var iouAfter: Float = 0
        var volumeBefore: Float = 0
        var volumeAfter: Float = 0
    }

    /// 一个小格子外形：`occ` 里有东西的格子的中心。
    static func hull(_ kfs: [Keyframe], lo: V3, hi: V3, cell: Float) -> [V3] {
        let nx = max(1, Int(((hi.x - lo.x) / cell).rounded(.up))), ny = max(1, Int(((hi.y - lo.y) / cell).rounded(.up)))
        let nz = max(1, Int(((hi.z - lo.z) / cell).rounded(.up)))
        var slices = [[V3]](repeating: [], count: nz)
        slices.withUnsafeMutableBufferPointer { sp in
            let s = sp
            DispatchQueue.concurrentPerform(iterations: nz) { k in
                var out: [V3] = []
                for j in 0..<ny {
                    for i in 0..<nx {
                        let p = lo + V3(Float(i) + 0.5, Float(j) + 0.5, Float(k) + 0.5) * cell
                        var seen = 0, miss = 0
                        for kf in kfs {
                            guard let q = kf.project(p) else { continue }
                            if q.u < 2 || q.v < 2 || q.u >= Float(kf.w - 2) || q.v >= Float(kf.h - 2) { continue }
                            seen += 1
                            if kf.mask[Int(q.v) * kf.w + Int(q.u)] == 0 { miss += 1 }
                        }
                        // 和精细建模同一个规矩：照片少一张不容，8 张以上容一张，再多按比例容。
                        let allow = seen >= 8 ? max(1, Int(Float(seen) * FineModel.fineSkip)) : 0
                        if seen >= 3, miss <= allow { out.append(p) }
                    }
                }
                s[k] = out
            }
        }
        return slices.flatMap { $0 }
    }

    /// 主物件大概在哪：整个范围用粗格子雕一遍，从上往下看挨着的算一团，取离扫描中心最近的那一团的包围盒。
    static func findMain(_ kfs: [Keyframe], region: Region) -> (lo: V3, hi: V3)? {
        let cell = 2 * region.half / 72
        let lo = V3(region.center.x - region.half, region.y + 0.012 * region.scale, region.center.z - region.half)
        let hi = V3(region.center.x + region.half, region.y + region.height, region.center.z + region.half)
        let pts = hull(kfs, lo: lo, hi: hi, cell: cell)
        let n = 72
        if Args.flag("-alignLog") { log("找主物件：粗外形 \(pts.count) 格") }
        var top = [Float](repeating: -1, count: n * n)
        for p in pts {
            let x = min(n - 1, max(0, Int((p.x - lo.x) / cell))), z = min(n - 1, max(0, Int((p.z - lo.z) / cell)))
            top[z * n + x] = max(top[z * n + x], p.y - region.y)
        }
        var seen = [Bool](repeating: false, count: n * n)
        var best: (d: Float, lo: V3, hi: V3)?
        for start in top.indices where top[start] >= 0 && !seen[start] {
            var stack = [start]
            seen[start] = true
            var x0 = n, x1 = -1, z0 = n, z1 = -1, count = 0
            var y1: Float = 0, d = Float.infinity
            while let cur = stack.popLast() {
                let x = cur % n, z = cur / n
                count += 1
                x0 = min(x0, x); x1 = max(x1, x); z0 = min(z0, z); z1 = max(z1, z); y1 = max(y1, top[cur])
                d = min(d, hypot(Float(x) + 0.5 - Float(n) / 2, Float(z) + 0.5 - Float(n) / 2))
                for a in -1...1 {
                    for b in -1...1 where a != 0 || b != 0 {
                        let qx = x + a, qz = z + b
                        if qx < 0 || qz < 0 || qx >= n || qz >= n { continue }
                        let q = qz * n + qx
                        if top[q] >= 0, !seen[q] { seen[q] = true; stack.append(q) }
                    }
                }
            }
            if Args.flag("-alignLog") { log(String(format: "找主物件：一团 %d 格，离中心 %.2f 米，高 %.2f 米", count, d * cell, y1)) }
            if count < 3 || d * cell > 0.3 * region.half { continue }
            if best == nil || d < best!.d {
                best = (d, V3(lo.x + Float(x0 - 1) * cell, region.y, lo.z + Float(z0 - 1) * cell),
                        V3(lo.x + Float(x1 + 2) * cell, region.y + y1 + 1.5 * cell, lo.z + Float(z1 + 2) * cell))
            }
        }
        return best.map { ($0.lo, $0.hi) }
    }

    /// 对齐。改的是 `kfs` 里每张照片镜头的主点。认不出主物件返回 nil（什么都不改）。
    static func run(_ kfs: inout [Keyframe], region: Region) -> Result? {
        guard kfs.count >= 6, let box = findMain(kfs, region: region) else { return nil }
        var result = Result(lo: box.lo, hi: box.hi)
        let ext = box.hi - box.lo
        let cell = max(max(ext.x, max(ext.y, ext.z)) / 44, 0.002)
        let lo = V3(box.lo.x, region.y + 0.012 * region.scale, box.lo.z)
        var total = [SIMD2<Float>](repeating: SIMD2(0, 0), count: kfs.count)
        // 每一轮量的时候各张照片已经挪了多少、那时外形多大：最后取外形最大的那一轮（外形是各张轮廓的交集，
        // 照片之间越一致它越大），而且要比没挪的时候明显大才算数——不然说明量出来的偏差是轮廓本身的毛刺，不是位姿的问题，
        // 跟着它挪只会越挪越乱（位姿本来就准、轮廓又粗的时候就是这样），那就一张都不挪。
        let start = kfs.map { SIMD2($0.lens.cx, $0.lens.cy) }
        var best: (volume: Float, iou: Float, total: [SIMD2<Float>])?
        let rounds = Int(Args.float("-alignRounds") ?? 5)
        for round in 0...rounds {
            let pts = hull(kfs, lo: lo, hi: box.hi, cell: cell)
            guard pts.count >= 30 else { break }
            let fits = PoseCheck.all(kfs, points: [1: pts], cell: cell).map(\.first)
            let measured = fits.compactMap { $0 }
            guard measured.count >= 4 else { break }
            let iou = measured.reduce(Float(0)) { $0 + $1.both / max($1.mask + $1.model - $1.both, 1) } / Float(measured.count)
            let volume = Float(pts.count) * cell * cell * cell * 1e6
            if round == 0 { result.iouBefore = iou; result.volumeBefore = volume }
            if best == nil || volume > best!.volume { best = (volume, iou, total) }
            if round == rounds { break }
            // 各张照片量出来的偏差里，有一部分是「大家一致」的：相当于主物件整个往某个方向挪了一点
            //（比如每张照片的轮廓都带着一点贴地的影子，中心都偏下）。这部分不能改——改了等于把东西搬了地方，
            // 玩的时候实时画面的位姿可没跟着改，模型就和真东西错开了。所以先求出「把东西整体挪多少最能解释这些偏差」，
            // 把它从每张照片的偏差里减掉，只改剩下的、照片之间互相矛盾的那部分。
            let c = pts.reduce(V3(0, 0, 0), +) / Float(pts.count)
            var jac = [(SIMD2<Float>, SIMD2<Float>, SIMD2<Float>)?](repeating: nil, count: kfs.count)
            var ata = simd_float3x3(0), atb = V3(0, 0, 0)
            for (i, kf) in kfs.enumerated() {
                let e: Float = 0.01
                guard let q = kf.project(c), let qx = kf.project(c + V3(e, 0, 0)), let qy = kf.project(c + V3(0, e, 0)), let qz = kf.project(c + V3(0, 0, e)) else { continue }
                let j = (SIMD2(qx.u - q.u, qx.v - q.v) / e, SIMD2(qy.u - q.u, qy.v - q.v) / e, SIMD2(qz.u - q.u, qz.v - q.v) / e)
                jac[i] = j
                guard let f = fits[i] else { continue }
                let rows = [V3(j.0.x, j.1.x, j.2.x), V3(j.0.y, j.1.y, j.2.y)]
                for (r, o) in zip(rows, [f.offset.x, f.offset.y]) {
                    ata += simd_float3x3(columns: (r * r.x, r * r.y, r * r.z))
                    atb += r * o
                }
            }
            // 加一点阻尼：照片都挤在一边的时候（没绕全），沿视线方向的那个分量定不准。
            let damp = (ata[0][0] + ata[1][1] + ata[2][2]) / 3 * 0.02 + 1e-3
            let shiftAll = (ata + simd_float3x3(diagonal: V3(repeating: damp))).inverse * atb
            var step = [SIMD2<Float>?](repeating: nil, count: kfs.count)
            for (i, f) in fits.enumerated() {
                guard let f, let j = jac[i] else { continue }
                step[i] = f.offset - (j.0 * shiftAll.x + j.1 * shiftAll.y + j.2 * shiftAll.z)
            }
            // 量不出来的照片（主物件和别的东西连成一片、或者没拍全）：前后拍的照片量出来了的话，按时间插值——位姿是慢慢漂的。
            let known = step
            for i in kfs.indices where known[i] == nil {
                var a = i - 1, b = i + 1
                while a >= 0, known[a] == nil { a -= 1 }
                while b < kfs.count, known[b] == nil { b += 1 }
                let near = 6
                if a >= 0, b < kfs.count, b - a <= 2 * near {
                    let t = Float(i - a) / Float(b - a)
                    step[i] = known[a]! * (1 - t) + known[b]! * t
                } else if a >= 0, i - a <= 2 {
                    step[i] = known[a]! * 0.5
                } else if b < kfs.count, b - i <= 2 {
                    step[i] = known[b]! * 0.5
                }
            }
            var biggest: Float = 0
            for i in kfs.indices {
                guard var s = step[i] else { continue }
                // 一轮最多挪 6 个像素，总共最多 24 个：量错了也不至于把一张照片挪飞。
                s *= 0.8
                let len = simd_length(s)
                if len > 6 { s *= 6 / len }
                var t = total[i] + s
                let tl = simd_length(t)
                if tl > 24 { t *= 24 / tl }
                s = t - total[i]
                total[i] = t
                kfs[i].lens.cx += s.x
                kfs[i].lens.cy += s.y
                biggest = max(biggest, simd_length(s))
            }
            if Args.flag("-alignLog") {
                log(String(format: "对齐第 %d 轮：量出 %d 张，重合 %.1f%%，外形 %.0f 立方厘米，这一轮最多挪 %.1f 像素（大家一致的那部分相当于东西挪了 %.1f 毫米，没动它）",
                           round + 1, measured.count, iou * 100, volume, biggest, simd_length(shiftAll) * 1000))
            }
            if biggest < 0.4 {
                // 最后这一小步之后的样子还没量过，补量一次。
                let last = hull(kfs, lo: lo, hi: box.hi, cell: cell)
                let v = Float(last.count) * cell * cell * cell * 1e6
                if let b = best, v > b.volume {
                    let m = PoseCheck.all(kfs, points: [1: last], cell: cell).compactMap(\.first)
                    let i = m.isEmpty ? b.iou : m.reduce(Float(0)) { $0 + $1.both / max($1.mask + $1.model - $1.both, 1) } / Float(m.count)
                    best = (v, i, total)
                }
                break
            }
        }
        if let b = best, b.volume >= result.volumeBefore * 1.02 {
            total = b.total
            result.iouAfter = b.iou
            result.volumeAfter = b.volume
        } else {
            total = [SIMD2<Float>](repeating: SIMD2(0, 0), count: kfs.count)
            result.iouAfter = result.iouBefore
            result.volumeAfter = result.volumeBefore
        }
        for i in kfs.indices {
            kfs[i].lens.cx = start[i].x + total[i].x
            kfs[i].lens.cy = start[i].y + total[i].y
        }
        for t in total {
            let l = simd_length(t)
            if l >= 0.5 { result.moved += 1 }
            result.most = max(result.most, l)
        }
        return result
    }
}
