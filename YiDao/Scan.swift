import CoreImage
import CoreVideo
import Foundation
import simd

/// 主物件的特写：扫描时一旦认出主物件在哪，就从相机的原图里把它那一块单独裁下来存着。
/// 整张照片为了省内存缩到了 720 宽，主物件在里面常常只有两三百像素；特写不缩（或者少缩），同一样东西多两三倍的像素，
/// 贴图和轮廓都从这里取。
struct Detail {
    /// 特写的左上角在照片里的位置（照片的像素），和照片上 1 个像素 = 特写上几个像素。
    var x: Float
    var y: Float
    var k: Float
    var w: Int
    var h: Int
    /// RGBA（sRGB），w × h。
    var rgba: [UInt8]
    /// 系统抠图在特写上认出的物体（标签图，w × h；没有是空的）。
    var subject: [UInt8] = []
    /// 前景 = 255（建模时算，w × h；没算是空的）。
    var mask: [UInt8] = []

    func color(_ u: Float, _ v: Float) -> V3 {
        let x = u - 0.5, y = v - 0.5
        let x0 = max(0, min(w - 2, Int(x.rounded(.down)))), y0 = max(0, min(h - 2, Int(y.rounded(.down))))
        let tx = clamp01(x - Float(x0)), ty = clamp01(y - Float(y0))
        return rgba.withUnsafeBufferPointer { p in
            func px(_ i: Int) -> V3 { V3(Float(p[i]), Float(p[i + 1]), Float(p[i + 2])) }
            let i = (y0 * w + x0) * 4
            let top = px(i) * (1 - tx) + px(i + 4) * tx
            let bot = px(i + w * 4) * (1 - tx) + px(i + w * 4 + 4) * tx
            return (top * (1 - ty) + bot * ty) / 255
        }
    }

    func maskValue(_ u: Float, _ v: Float) -> Float {
        let x = u - 0.5, y = v - 0.5
        let x0 = max(0, min(w - 2, Int(x.rounded(.down)))), y0 = max(0, min(h - 2, Int(y.rounded(.down))))
        let tx = clamp01(x - Float(x0)), ty = clamp01(y - Float(y0))
        let i = y0 * w + x0
        let a = Float(mask[i]), b = Float(mask[i + 1]), c = Float(mask[i + w]), d = Float(mask[i + w + 1])
        return ((a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty) / 255
    }
}

/// 扫描时留下的一张关键帧：照片、相机参数、深度图，和后面算出来的「哪些像素是桌上的东西」。
struct Keyframe {
    var lens: Pinhole
    var inverse: simd_float4x4
    /// 照片，RGBA（sRGB），lens.w × lens.h。
    var rgba: [UInt8]
    var dw = 0
    var dh = 0
    /// 沿光轴的深度（米），0 = 不知道。dw × dh，和照片是同一个取景，只是分辨率低。
    var depth: [Float] = []
    /// 前景（桌面以上的东西）= 255，lens.w × lens.h。
    var mask: [UInt8] = []
    /// 系统抠图给的物体轮廓（真机才有）。同样大小，0 = 没有。
    var subject: [UInt8] = []
    /// 模拟器里的标准答案，只在 `-oracle YES` 时用。
    var truth: SimTruth?
    /// 拍这张时界面的方向（`CameraFrame.uiTurns`），只有回放时用来把画面摆正。
    var uiTurns = 0
    /// 主物件的特写（认出主物件之后拍的才有）。
    var detail: Detail?

    var position: V3 { lens.cam.position }
    var w: Int { lens.w }
    var h: Int { lens.h }

    func project(_ p: V3) -> (u: Float, v: Float, z: Float)? { lens.project(p, inverse: inverse) }

    /// 双线性取深度；像素坐标是照片的。
    func depthAt(_ u: Float, _ v: Float) -> Float {
        guard dw > 0 else { return 0 }
        let x = u * Float(dw) / Float(lens.w) - 0.5, y = v * Float(dh) / Float(lens.h) - 0.5
        let x0 = max(0, min(dw - 2, Int(x.rounded(.down)))), y0 = max(0, min(dh - 2, Int(y.rounded(.down))))
        let tx = clamp01(x - Float(x0)), ty = clamp01(y - Float(y0))
        let a = depth[y0 * dw + x0], b = depth[y0 * dw + x0 + 1], c = depth[(y0 + 1) * dw + x0], d = depth[(y0 + 1) * dw + x0 + 1]
        if a <= 0 || b <= 0 || c <= 0 || d <= 0 { return max(max(a, b), max(c, d)) }
        return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty
    }

    /// 双线性取颜色（sRGB，0…1）。落在特写里的从特写取（清楚得多）。
    func colorAt(_ u: Float, _ v: Float) -> V3 {
        if let d = detail {
            let du = (u - d.x) * d.k, dv = (v - d.y) * d.k
            if du >= 1, dv >= 1, du <= Float(d.w - 1), dv <= Float(d.h - 1) { return d.color(du, dv) }
        }
        let w = lens.w, h = lens.h
        let x = u - 0.5, y = v - 0.5
        let x0 = max(0, min(w - 2, Int(x.rounded(.down)))), y0 = max(0, min(h - 2, Int(y.rounded(.down))))
        let tx = clamp01(x - Float(x0)), ty = clamp01(y - Float(y0))
        return rgba.withUnsafeBufferPointer { p in
            func px(_ i: Int) -> V3 { V3(Float(p[i]), Float(p[i + 1]), Float(p[i + 2])) }
            let i = (y0 * w + x0) * 4
            let top = px(i) * (1 - tx) + px(i + 4) * tx
            let bot = px(i + w * 4) * (1 - tx) + px(i + w * 4 + 4) * tx
            return (top * (1 - ty) + bot * ty) / 255
        }
    }

    /// 前景遮罩的双线性值，0…1。落在特写里的用特写上的轮廓（边更准）。
    func maskAt(_ u: Float, _ v: Float) -> Float {
        if let d = detail, !d.mask.isEmpty {
            let du = (u - d.x) * d.k, dv = (v - d.y) * d.k
            if du >= 1, dv >= 1, du <= Float(d.w - 1), dv <= Float(d.h - 1) { return d.maskValue(du, dv) }
        }
        let w = lens.w, h = lens.h
        let x = u - 0.5, y = v - 0.5
        let x0 = max(0, min(w - 2, Int(x.rounded(.down)))), y0 = max(0, min(h - 2, Int(y.rounded(.down))))
        let tx = clamp01(x - Float(x0)), ty = clamp01(y - Float(y0))
        let i = y0 * w + x0
        let a = Float(mask[i]), b = Float(mask[i + 1]), c = Float(mask[i + w]), d = Float(mask[i + w + 1])
        return ((a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty) / 255
    }
}

/// 把相对逆深度（单目模型的输出）对齐成真实的米数。
///
/// 对照有两种：跟踪用的特征点，和桌面本身——桌面的高度是知道的，画面里只要是桌面的像素，深度就能直接算出来。
/// 先稳健地拟合一个整体的缩放和偏移，再按「桌面像素应该正好落在桌面上」分格子把残差抹平：
/// 这一步之后桌面是平的，上面的东西才分得出来。
enum DepthAligner {
    struct Sample {
        var i: Int
        var z: Float
        var plane: Bool
    }

    static func align(_ disp: Disparity, frame: CameraFrame, table: TablePlane?) -> (depth: [Float], status: String)? {
        let w = disp.w, h = disp.h
        let lens = frame.lens.scaled(to: w, h)
        let inv = lens.cam.inverse
        var samples: [Sample] = []
        for p in frame.points {
            guard let q = lens.project(p, inverse: inv) else { continue }
            let u = Int(q.u), v = Int(q.v)
            if u < 2 || v < 2 || u >= w - 2 || v >= h - 2 || q.z > 6 { continue }
            samples.append(Sample(i: v * w + u, z: q.z, plane: false))
        }
        let featureCount = samples.count
        if let table { samples += planeSamples(lens, table: table) }
        let n = samples.count
        guard n >= 12 else { return nil }
        let d = samples.map { disp.d[$0.i] }
        let y = samples.map { 1 / $0.z }
        // 随机两点定一条线，数有多少对照点认可（相对误差 6% 以内）。
        var seed: UInt32 = 0x9E37_79B9
        func next(_ bound: Int) -> Int {
            seed = seed &* 1_664_525 &+ 1_013_904_223
            return Int(seed >> 8) % bound
        }
        var best = 0
        var bestA: Float = 0, bestB: Float = 0
        for _ in 0..<160 {
            let i = next(n), j = next(n)
            let dd = d[i] - d[j]
            if i == j || abs(dd) < 1e-5 { continue }
            let a = (y[i] - y[j]) / dd
            if a <= 0 { continue }
            let b = y[i] - a * d[i]
            var c = 0
            for k in 0..<n where abs(a * d[k] + b - y[k]) < 0.06 * y[k] { c += 1 }
            if c > best { best = c; bestA = a; bestB = b }
        }
        guard best >= 10 else { return nil }
        // 内点上做最小二乘（按 1/y² 加权 = 最小化相对误差）。
        var sw: Float = 0, sd: Float = 0, sy: Float = 0, sdd: Float = 0, sdy: Float = 0
        for k in 0..<n where abs(bestA * d[k] + bestB - y[k]) < 0.06 * y[k] {
            let wgt = 1 / (y[k] * y[k])
            sw += wgt; sd += wgt * d[k]; sy += wgt * y[k]; sdd += wgt * d[k] * d[k]; sdy += wgt * d[k] * y[k]
        }
        let det = sw * sdd - sd * sd
        var a = bestA, b = bestB
        if abs(det) > 1e-9 {
            let a2 = (sw * sdy - sd * sy) / det
            if a2 > 0 { a = a2; b = (sdd * sy - sd * sdy) / det }
        }
        var depth = [Float](repeating: 0, count: w * h)
        for i in 0..<w * h {
            let inv = a * disp.d[i] + b
            depth[i] = inv > 0.12 ? 1 / inv : 0
        }
        flatten(&depth, w: w, h: h, planes: samples.filter { $0.plane })
        return (depth, "对齐 \(best)/\(n)（特征 \(featureCount)）")
    }

    /// 画面里凡是视线落在桌面范围里的像素：要是那里真是桌面，深度应该是多少（隔 6 个像素取一个）。
    static func planeSamples(_ lens: Pinhole, table: TablePlane) -> [Sample] {
        let w = lens.w, h = lens.h
        let o = lens.cam.position
        var samples: [Sample] = []
        var v = 3
        while v < h - 2 {
            var u = 3
            while u < w - 2 {
                let d = lens.ray(Float(u) + 0.5, Float(v) + 0.5)
                if d.y < -0.05 {
                    let t = (table.y - o.y) / d.y
                    if t > 0.1, t < 4, table.contains(o + d * t, margin: -0.02) {
                        samples.append(Sample(i: v * w + u, z: t, plane: true))
                    }
                }
                u += 6
            }
            v += 6
        }
        return samples
    }

    /// 激光雷达的深度：数是真的，不用对齐；只做「桌面像素正好落在桌面上」那一步
    /// （它和系统估的桌面高度之间常差几毫米，不抹平的话桌面会被当成薄薄一层东西）。
    static func lidar(_ m: MetricDepth, frame: CameraFrame, table: TablePlane?) -> (depth: [Float], status: String) {
        var depth = m.d
        // 没量准的像素多半在物体轮廓上（一半打在物体上、一半打在后面）。按旁边最近的那个深度补上：
        // 宁可把轮廓算大一点（抹掉真东西的补丁能盖全），也不能算小了露出一圈边。只补两圈，大片量不到的地方照旧算不知道。
        for _ in 0..<2 {
            let src = depth
            for y in 0..<m.h {
                for x in 0..<m.w where src[y * m.w + x] <= 0 {
                    var near = Float.infinity
                    for dy in -1...1 where y + dy >= 0 && y + dy < m.h {
                        for dx in -1...1 where x + dx >= 0 && x + dx < m.w {
                            let z = src[(y + dy) * m.w + x + dx]
                            if z > 0 { near = min(near, z) }
                        }
                    }
                    if near.isFinite { depth[y * m.w + x] = near }
                }
            }
        }
        var planes: [Sample] = []
        if let table { planes = planeSamples(frame.lens.scaled(to: m.w, m.h), table: table) }
        flatten(&depth, w: m.w, h: m.h, planes: planes)
        let known = m.d.reduce(0) { $0 + ($1 > 0 ? 1 : 0) }
        return (depth, "激光雷达（\(known * 100 / max(depth.count, 1))% 的像素量到了）")
    }

    /// 扫完以后统一再校一遍：每张照片的深度都按「最后定下来的桌面」重新对齐。
    /// 扫的时候是按当时的桌面高度校的，而系统对桌面高度的估计一路在变（真机上前后差过三四厘米）：
    /// 早先的照片里整张桌面比最后的桌面高出一截，全被当成了「东西」；后来的又低一截，把矮的东西削掉一半。
    /// 桌面高度差一点 = 桌面像素的深度整体差一个倍数，所以先找出这个倍数（桌面像素的 深度/应有深度 最集中的那个值），
    /// 再分格子把剩下的小起伏抹平。
    static func settle(_ kfs: inout [Keyframe], region: Region) {
        let n = kfs.count
        var ratios = [Float](repeating: 1, count: n)
        kfs.withUnsafeMutableBufferPointer { kp in
            ratios.withUnsafeMutableBufferPointer { rp in
                let kb = kp, rb = rp
                DispatchQueue.concurrentPerform(iterations: n) { k in rb[k] = settleOne(&kb[k], region: region) }
            }
        }
        let notes = ratios.enumerated().filter { abs($0.element - 1) > 0.012 }.map { String(format: "%d:%+.1f%%", $0.offset, ($0.element - 1) * 100) }
        if !notes.isEmpty { log("深度按最后的桌面重校，偏得多的 \(notes.count) 张：" + notes.prefix(14).joined(separator: " ")) }
    }

    /// 一张照片的重校；返回它原来偏的倍数（1 = 没动）。
    private static func settleOne(_ kf: inout Keyframe, region: Region) -> Float {
        do {
            let w = kf.dw, h = kf.dh
            guard w > 0, h > 0, kf.depth.count == w * h else { return 1 }
            let lens = kf.lens.scaled(to: w, h)
            let o = lens.cam.position
            // 视线落在扫描范围里的像素：要是那里是桌面，深度应该是多少。范围里也有地板、有东西，靠后面挑。
            var samples: [Sample] = []
            var v = 2
            while v < h - 1 {
                var u = 2
                while u < w - 1 {
                    let d = lens.ray(Float(u) + 0.5, Float(v) + 0.5)
                    if d.y < -0.05 {
                        let t = (region.y - o.y) / d.y
                        let p = o + d * t
                        if t > 0.1, t < 4, abs(p.x - region.center.x) < region.half, abs(p.z - region.center.z) < region.half {
                            samples.append(Sample(i: v * w + u, z: t, plane: true))
                        }
                    }
                    u += 4
                }
                v += 4
            }
            // 深度/应有深度 的直方图（0.85…1.15，每格 0.5%）：桌面像素挤在同一个值附近，东西偏小，地板大得多。
            let bins = 60
            var hist = [Float](repeating: 0, count: bins)
            for s in samples {
                let z = kf.depth[s.i]
                if z <= 0 { continue }
                let b = Int(((z / s.z - 0.85) / 0.005).rounded(.down))
                if b >= 0, b < bins { hist[b] += 1 }
            }
            var best = 0
            var bestCount: Float = 0
            for b in 1..<bins - 1 {
                let c = hist[b - 1] + hist[b] * 2 + hist[b + 1]
                if c > bestCount { bestCount = c; best = b }
            }
            guard bestCount >= 120 else { return 1 }
            let peak = 0.85 + (Float(best) + 0.5) * 0.005
            var sum: Float = 0, cnt: Float = 0
            for s in samples {
                let z = kf.depth[s.i]
                if z > 0, abs(z / s.z - peak) < 0.0075 { sum += z / s.z; cnt += 1 }
            }
            let ratio = cnt > 0 ? sum / cnt : peak
            for i in kf.depth.indices { kf.depth[i] /= ratio }
            // 倍数对上以后，比桌面近 3% 以上的是东西（半米高看下去，3% ≈ 一厘米半高），不许拿去抹平；远的只可能是估歪了。
            flattenLocal(&kf.depth, w: w, h: h, planes: samples, near: 0.03, far: 0.10)
            return ratio
        }
    }

    /// 抹平的细致版（扫完以后用）：每个地方的修正量 = 周围一大片（约三成画面宽）桌面像素残差的中位数。
    /// 单目深度在桌子边上会往地板那边「塌」下去几个百分点，分大格子抹跟不上；而格子一小，摆在那儿的小东西
    /// 又会占满整格、被当成桌面抹掉。窗口比东西大、取中位数，两头都顾得上：窗口里桌面占多数，东西带不偏它。
    static func flattenLocal(_ depth: inout [Float], w: Int, h: Int, planes samples: [Sample], near: Float, far: Float) {
        let step = 12
        let gw = (w + step - 1) / step + 1, gh = (h + step - 1) / step + 1
        // 对照点按节点分桶（一桶 = 一个 step×step 的小块）。
        var bucket = [[Float]](repeating: [], count: gw * gh)
        for s in samples {
            let z = depth[s.i]
            if z <= 0 { continue }
            let r = s.z / z
            if r - 1 > near || 1 - r > far { continue }
            bucket[((s.i / w) / step) * gw + (s.i % w) / step].append(r)
        }
        let reach = max(2, w / 7 / step)
        var field = [Float](repeating: 0, count: gw * gh)
        var scratch: [Float] = []
        for gy in 0..<gh {
            for gx in 0..<gw {
                scratch.removeAll(keepingCapacity: true)
                for y in max(0, gy - reach)...min(gh - 1, gy + reach) {
                    for x in max(0, gx - reach)...min(gw - 1, gx + reach) { scratch.append(contentsOf: bucket[y * gw + x]) }
                }
                if scratch.count >= 24 {
                    scratch.sort()
                    field[gy * gw + gx] = scratch[scratch.count / 2]
                }
            }
        }
        // 周围没有桌面像素的节点（画面里看不到桌面的那一带）向旁边借，借不到的不动。
        for _ in 0..<gw + gh {
            var changed = false
            var next = field
            for gy in 0..<gh {
                for gx in 0..<gw where field[gy * gw + gx] == 0 {
                    var acc: Float = 0, k: Float = 0
                    for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                        let x = gx + dx, y = gy + dy
                        if x >= 0, y >= 0, x < gw, y < gh, field[y * gw + x] > 0 { acc += field[y * gw + x]; k += 1 }
                    }
                    if k > 0 { next[gy * gw + gx] = acc / k; changed = true }
                }
            }
            field = next
            if !changed { break }
        }
        for v in 0..<h {
            let gyf = Float(v) / Float(step) - 0.5
            let y0 = max(0, min(gh - 1, Int(gyf.rounded(.down)))), y1 = min(gh - 1, y0 + 1)
            let ty = clamp01(gyf - Float(y0))
            for u in 0..<w where depth[v * w + u] > 0 {
                let gxf = Float(u) / Float(step) - 0.5
                let x0 = max(0, min(gw - 1, Int(gxf.rounded(.down)))), x1 = min(gw - 1, x0 + 1)
                let tx = clamp01(gxf - Float(x0))
                let a = field[y0 * gw + x0], b = field[y0 * gw + x1], c = field[y1 * gw + x0], d = field[y1 * gw + x1]
                if a == 0 || b == 0 || c == 0 || d == 0 { continue }
                depth[v * w + u] *= (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty
            }
        }
    }

    /// 按「桌面像素应该正好落在桌面上」分格子把残差抹平。
    /// `near` / `far` = 比桌面近 / 远多少以内的才算「桌面估歪了」（更近的是桌上摆着东西）。
    static func flatten(_ depth: inout [Float], w: Int, h: Int, planes samples: [Sample], near: Float = 0.07, far: Float = 0.07) {
        let gw = 10, gh = 8
        var lists = [[Float]](repeating: [], count: gw * gh)
        for s in samples {
            let z = depth[s.i]
            if z <= 0 { continue }
            let r = s.z / z
            if r - 1 > near || 1 - r > far { continue }
            let u = s.i % w, v = s.i / w
            lists[(v * gh / h) * gw + u * gw / w].append(r)
        }
        var cnt = [Float](repeating: 0, count: gw * gh)
        var cell = [Float](repeating: 1, count: gw * gh)
        for g in 0..<gw * gh {
            let l = lists[g]
            cnt[g] = Float(l.count)
            if l.count >= 8 {
                // 取中位数：格子里有一小块是矮东西的话不会被它带偏。
                cell[g] = l.sorted()[l.count / 2]
            } else {
                cell[g] = (l.reduce(0, +) + 2) / (Float(l.count) + 2)
            }
        }
        // 没有对照点的格子向有的借。
        for _ in 0..<3 {
            var nextCell = cell
            for gy in 0..<gh {
                for gx in 0..<gw {
                    var acc: Float = 0, k: Float = 0
                    for dy in -1...1 where gy + dy >= 0 && gy + dy < gh {
                        for dx in -1...1 where gx + dx >= 0 && gx + dx < gw {
                            let g = (gy + dy) * gw + gx + dx
                            let wgt = (cnt[g] + 0.5) * ((dx == 0 && dy == 0) ? 2 : 1)
                            acc += cell[g] * wgt
                            k += wgt
                        }
                    }
                    nextCell[gy * gw + gx] = acc / k
                }
            }
            cell = nextCell
        }
        for v in 0..<h {
            let gyf = (Float(v) + 0.5) * Float(gh) / Float(h) - 0.5
            let y0 = max(0, min(gh - 1, Int(gyf.rounded(.down)))), y1 = min(gh - 1, y0 + 1)
            let ty = clamp01(gyf - Float(y0))
            for u in 0..<w where depth[v * w + u] > 0 {
                let gxf = (Float(u) + 0.5) * Float(gw) / Float(w) - 0.5
                let x0 = max(0, min(gw - 1, Int(gxf.rounded(.down)))), x1 = min(gw - 1, x0 + 1)
                let tx = clamp01(gxf - Float(x0))
                let top = cell[y0 * gw + x0] * (1 - tx) + cell[y0 * gw + x1] * tx
                let bot = cell[y1 * gw + x0] * (1 - tx) + cell[y1 * gw + x1] * tx
                depth[v * w + u] *= top * (1 - ty) + bot * ty
            }
        }
    }
}

/// 把相机画面缩成关键帧用的 RGBA。长边超过 `maxWidth` 的按整数倍缩小（盒式平均）。
enum FrameCopy {
    static func rgba(_ pixels: CVPixelBuffer, maxWidth: Int) -> (w: Int, h: Int, data: [UInt8]) {
        CVPixelBufferLockBaseAddress(pixels, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixels, .readOnly) }
        let sw = CVPixelBufferGetWidth(pixels), sh = CVPixelBufferGetHeight(pixels)
        let k = max(1, Int((Float(sw) / Float(maxWidth)).rounded(.up)))
        let w = sw / k, h = sh / k
        var out = [UInt8](repeating: 255, count: w * h * 4)
        guard let base = CVPixelBufferGetBaseAddress(pixels) else { return (w, h, out) }
        let rowBytes = CVPixelBufferGetBytesPerRow(pixels)
        let kk = k * k
        out.withUnsafeMutableBufferPointer { o in
            for y in 0..<h {
                for x in 0..<w {
                    var b = 0, g = 0, r = 0
                    for dy in 0..<k {
                        let row = base.advanced(by: (y * k + dy) * rowBytes).assumingMemoryBound(to: UInt8.self)
                        for dx in 0..<k {
                            let i = (x * k + dx) * 4
                            b += Int(row[i]); g += Int(row[i + 1]); r += Int(row[i + 2])
                        }
                    }
                    let i = (y * w + x) * 4
                    o[i] = UInt8(r / kk); o[i + 1] = UInt8(g / kk); o[i + 2] = UInt8(b / kk)
                }
            }
        }
        return (w, h, out)
    }
}

/// 拍特写：把主物件在这一帧里占的那一块，从相机原图（没缩过的）里裁出来。
enum DetailCrop {
    /// `-noDetail YES` 关掉（对比用）。
    static let enabled = !Args.flag("-noDetail")
    /// 特写最长的一边最多多少像素（主物件占满画面时，原图那一块比这个大，就缩到这么大）。
    static let maxSide = Int(Args.float("-detailSide") ?? 960)
    private static let ci = CIContext(options: [.workingColorSpace: NSNull(), .cacheIntermediates: false])

    struct Shot {
        var x: Float
        var y: Float
        var k: Float
        var w: Int
        var h: Int
        /// 裁出来的那一块（BGRA）。
        var pixels: CVPixelBuffer
        /// 这一块在 `CameraFrame.pixels` 里的位置（x, y, 宽, 高；像素）。
        var rect: SIMD4<Float>
    }

    /// `box` = 主物件的包围盒（世界坐标）。`size` = 这张关键帧的大小。主线程上调（几毫秒）。
    /// 主物件不在画面里、太小，或者裁出来并不比关键帧清楚多少的，返回 nil。
    static func take(_ f: CameraFrame, box: (lo: V3, hi: V3), size: (w: Int, h: Int)) -> Shot? {
        let lens = f.lens, inv = lens.cam.inverse
        var u0 = Float.infinity, v0 = Float.infinity, u1 = -Float.infinity, v1 = -Float.infinity
        for i in 0..<8 {
            let p = V3(i & 1 == 0 ? box.lo.x : box.hi.x, i & 2 == 0 ? box.lo.y : box.hi.y, i & 4 == 0 ? box.lo.z : box.hi.z)
            guard let q = lens.project(p, inverse: inv), q.z > 0.05 else { return nil }
            u0 = min(u0, q.u); u1 = max(u1, q.u); v0 = min(v0, q.v); v1 = max(v1, q.v)
        }
        // 四周留一圈：盒子是粗格子估的，会小一点；抠图也要看得到一点背景才分得出东西。
        let margin = 0.18 * max(u1 - u0, v1 - v0) + 10
        u0 = max(0, u0 - margin); v0 = max(0, v0 - margin)
        u1 = min(Float(lens.w), u1 + margin); v1 = min(Float(lens.h), v1 + margin)
        guard u1 - u0 >= 48, v1 - v0 >= 48 else { return nil }
        let src = f.raw ?? f.pixels
        let sw = CVPixelBufferGetWidth(src), sh = CVPixelBufferGetHeight(src)
        // 原图比 `pixels` 大几倍。
        let up = Float(sw) / Float(lens.w)
        let rx = Int((u0 * up).rounded(.down)), ry = Int((v0 * up).rounded(.down))
        let rw = min(sw - rx, Int(((u1 - u0) * up).rounded(.up))), rh = min(sh - ry, Int(((v1 - v0) * up).rounded(.up)))
        guard rw >= 32, rh >= 32 else { return nil }
        let s = min(1, Float(maxSide) / Float(max(rw, rh)))
        let ow = max(16, Int(Float(rw) * s)), oh = max(16, Int(Float(rh) * s))
        // 照片上 1 个像素 = 特写上几个像素。不到 1.3 倍的不值得存。
        let toKey = Float(size.w) / Float(sw)
        let k = Float(ow) / (Float(rw) * toKey)
        guard k >= 1.3 else { return nil }
        var out: CVPixelBuffer?
        let attrs: [CFString: Any] = [kCVPixelBufferMetalCompatibilityKey: true, kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary]
        CVPixelBufferCreate(nil, ow, oh, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &out)
        guard let out else { return nil }
        // 图像处理那一套的坐标原点在左下角。
        let r = CGRect(x: rx, y: sh - ry - rh, width: rw, height: rh)
        var image = CIImage(cvPixelBuffer: src).cropped(to: r).transformed(by: CGAffineTransform(translationX: -r.minX, y: -r.minY))
        if ow != rw || oh != rh { image = image.transformed(by: CGAffineTransform(scaleX: CGFloat(ow) / CGFloat(rw), y: CGFloat(oh) / CGFloat(rh))) }
        ci.render(image, to: out, bounds: CGRect(x: 0, y: 0, width: ow, height: oh), colorSpace: CGColorSpace(name: CGColorSpace.sRGB))
        return Shot(x: Float(rx) * toKey, y: Float(ry) * toKey, k: k, w: ow, h: oh, pixels: out,
                    rect: SIMD4(Float(rx) / up, Float(ry) / up, Float(rw) / up, Float(rh) / up))
    }
}

/// 一次扫描：边走边挑关键帧、算深度，记下绕了多少。
final class ScanSession {
    private(set) var keyframes: [Keyframe] = []
    private(set) var table: TablePlane
    /// 扫描中心（桌面上的一点）：开始时镜头正对的地方。
    let focus: V3
    static let sectors = 24
    private(set) var covered = [Bool](repeating: false, count: ScanSession.sectors)
    private let queue = DispatchQueue(label: "scan.depth", qos: .userInitiated)
    private let lock = NSLock()
    private var pending = 0
    private var lastPose: simd_float4x4?
    private var lastTime: Double = 0
    private(set) var rejected = 0
    private(set) var lastStatus = ""
    /// 最多留多少张。以前是 40：真机上每次都是还没绕完就拍满了被强制结束（绕了七成，背面一张没有）。
    static let maxKeyframes = Int(Args.float("-maxKeyframes") ?? 72)
    /// 留下来的每一张是从哪看的：从扫描中心到镜头的方向和距离。新的一张得和它们都不一样才留。
    private var views: [(dir: V3, dist: Float, detail: Bool)] = []
    private var prev: (position: V3, forward: V3, time: Double)?
    /// 最近一次留下关键帧的时间（和 `CameraFrame.time` 同一个钟）。
    private(set) var lastAdded: Double = 0
    private let maxWidth: Int
    weak var source: FrameSource?
    /// 一张关键帧的深度算好了（在后台线程上调）。扫描时的覆盖视图用。
    var onKeyframe: ((Keyframe, TablePlane) -> Void)?
    /// 主物件现在估在哪（世界坐标的包围盒；还没认出来是 nil）。覆盖视图给的。
    var mainBox: (() -> (lo: V3, hi: V3)?)?
    /// 拍了几张特写、平均比照片清楚几倍。
    private(set) var details = 0
    private var detailGain: Float = 0
    var detailSummary: String { details > 0 ? String(format: "主物件特写 %d 张，平均比整张照片清楚 %.1f 倍", details, detailGain / Float(details)) : "没有主物件特写" }

    init(table: TablePlane, focus: V3, source: FrameSource, maxWidth: Int) {
        self.table = table
        self.focus = focus
        self.source = source
        self.maxWidth = maxWidth
    }

    var count: Int { lock.lock(); defer { lock.unlock() }; return keyframes.count }
    var busy: Bool { lock.lock(); defer { lock.unlock() }; return pending > 0 }
    var coverage: Float { Float(covered.filter { $0 }.count) / Float(Self.sectors) }

    /// 扫描中心离系统认出来的那块平面的边多远以内还算在它上面（大件的中心在东西底下，系统看不到那块地面，要放宽）。
    var planeMargin: Float = 0.1

    /// 每帧调：位姿变得够多了就留一张关键帧。
    func feed(_ f: CameraFrame) {
        guard f.tracking else { return }
        // 桌面高度跟着系统的平面估计走（它会越扫越准）。
        if let p = f.planes.filter({ abs($0.y - table.y) < 0.04 && $0.contains(focus, margin: planeMargin) }).min(by: { abs($0.y - table.y) < abs($1.y - table.y) }) {
            table = p
        }
        let cam = f.lens.cam
        // 手机这一刻动得快不快（快的时候画面是糊的）。
        var fast = false
        if let p = prev {
            let dt = Float(max(f.time - p.time, 1e-3))
            let turned = acos(min(1, max(-1, simd_dot(p.forward, cam.forward))))
            fast = simd_distance(p.position, cam.position) / dt > 0.6 || turned / dt > 1.2
        }
        prev = (cam.position, cam.forward, f.time)
        if lastPose != nil, f.time - lastTime < 0.2 { return }
        // 镜头得对着扫描中心附近。
        guard let q = f.lens.project(focus, inverse: cam.inverse), q.u > 0, q.v > 0, q.u < Float(f.lens.w), q.v < Float(f.lens.h) else { return }
        // 这个角度有没有拍过：从扫描中心看过来，方向差 7.5° 以上，或者远近差两成以上（凑近拍细节），才算新的。
        // 来回扫、原地晃都不会重复占名额，名额留给没拍过的那一面和凑近的特写。
        let to = cam.position - focus
        let dist = max(simd_length(to), 1e-3)
        let dir = to / dist
        let az = atan2(to.x, to.z)
        let sector = max(0, Int(((az + .pi) / (2 * .pi) * Float(Self.sectors)).rounded(.down)) % Self.sectors)
        // 认出主物件以后，之前没带特写的那些角度不算拍过：路过时带着特写再拍一张。
        let box = DetailCrop.enabled ? mainBox?() : nil
        for v in views where simd_dot(v.dir, dir) > 0.99144 && abs(log(dist / v.dist)) < 0.2 && (v.detail || box == nil) {
            // 这个角度拍过了：这一格也算绕到了（紧挨着的那张可能正好落在隔壁一格里）。
            covered[sector] = true
            return
        }
        // 动得快的时候先不拍，等慢下来；一直不慢下来的话，过一秒也拍（总比没有强）。
        if fast, lastPose != nil, f.time - lastTime < 1 { return }
        lock.lock()
        let full = keyframes.count + pending >= Self.maxKeyframes
        if !full { pending += 1 }
        lock.unlock()
        if full { return }
        lastPose = cam
        lastTime = f.time
        lastAdded = f.time
        views.append((dir, dist, box != nil))
        covered[sector] = true
        let copy = FrameCopy.rgba(f.pixels, maxWidth: maxWidth)
        let shot = box.flatMap { DetailCrop.take(f, box: $0, size: (copy.w, copy.h)) }
        if let shot { details += 1; detailGain += shot.k }
        // 原图只在上面裁特写时用，不带进后台（留着它相机会没有空的缓冲可用）。
        var f = f
        f.raw = nil
        let table = self.table
        queue.async { [weak self] in
            guard let self else { return }
            var kf = Keyframe(lens: f.lens.scaled(to: copy.w, copy.h), inverse: cam.inverse, rgba: copy.data)
            kf.uiTurns = f.uiTurns
            kf.truth = f.truth
            var status = "没有深度"
            if let m = f.lidar {
                // 有激光雷达：深度是量出来的，直接用。
                let r = DepthAligner.lidar(m, frame: f, table: table)
                kf.dw = m.w
                kf.dh = m.h
                kf.depth = r.depth
                status = r.status
            } else if let disp = self.source?.disparity(for: f), let r = DepthAligner.align(disp, frame: f, table: table) {
                kf.dw = disp.w
                kf.dh = disp.h
                kf.depth = r.depth
                status = r.status
            }
            if kf.dw > 0, let sub = self.source?.subjects(for: f, width: copy.w, height: copy.h) { kf.subject = sub }
            if kf.dw > 0, let shot {
                var d = Detail(x: shot.x, y: shot.y, k: shot.k, w: shot.w, h: shot.h, rgba: FrameCopy.rgba(shot.pixels, maxWidth: shot.w).data)
                d.subject = self.source?.subjects(for: f, detail: shot) ?? []
                kf.detail = d
            }
            self.lock.lock()
            self.pending -= 1
            if kf.dw > 0 { self.keyframes.append(kf) } else { self.rejected += 1 }
            self.lastStatus = status
            self.lock.unlock()
            if kf.dw > 0 { self.onKeyframe?(kf, table) }
        }
    }

    /// 等后台的深度都算完，交出关键帧。
    func finish() async -> [Keyframe] {
        while busy { try? await Task.sleep(nanoseconds: 30_000_000) }
        lock.lock()
        defer { lock.unlock() }
        return keyframes
    }
}
