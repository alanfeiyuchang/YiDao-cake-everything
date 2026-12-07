import Foundation
import simd

/// 给生成模型准备那一张图：从扫描的照片里挑一张，把主物件抠出来、摆正、垫白底，缩成 518×518。
///（照着 tools/server/refine_job.py 的 pick_view / cutout 和官方的预处理写的，搬到手机上。）
enum GenPick {
    struct Choice {
        /// 挑中的是第几张照片。
        var k: Int
        /// [3 × 518 × 518]，已经减均值除方差，直接喂给 enc。
        var image: [Float]
        /// 同一张图（给人看的，调试用）。
        var shown: Bitmap
        var elevation: Float
        var detailed: Bool
    }

    /// 一张照片里的主物件：抠图（kf.mask）里不只有它（旁边的杂物也是「前景」），只留它的影子附近、和影子连着的那几块。
    /// `points` = 主物件的粗外形（一格格的点），`cell` = 格子大小。返回整张照片大小的遮罩（0/255）和「有没有拍全」。
    static func restrict(_ kf: Keyframe, points: [V3], cell: Float) -> (mask: [UInt8], whole: Bool)? {
        let w = kf.w, h = kf.h
        guard kf.mask.count == w * h else { return nil }
        let s = FineModel.Cover.splat(points, kf, cell: cell, grow: 0)
        var x0 = w, x1 = -1, y0 = h, y1 = -1, count = 0
        for y in 0..<h { for x in 0..<w where s.image[y * w + x] > 0 {
            count += 1
            x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y)
        } }
        guard count >= 200 else { return nil }
        let r = max(3, Int((0.04 * Float(max(x1 - x0, y1 - y0))).rounded()))
        let away = FineModel.distanceOutside(s.image.map { $0 > 0 ? 255 : 0 }, w, h)
        // 和影子连着的那几块：从「影子里的前景」出发，在「影子附近的前景」里漫开。
        var out = [UInt8](repeating: 0, count: w * h)
        var stack: [Int32] = []
        for i in 0..<w * h where s.image[i] > 0 && kf.mask[i] > 0 { out[i] = 255; stack.append(Int32(i)) }
        while let cur = stack.popLast() {
            let i = Int(cur), x = i % w, y = i / w
            func visit(_ j: Int) {
                if out[j] == 0, kf.mask[j] > 0, Int(away[j]) <= r { out[j] = 255; stack.append(Int32(j)) }
            }
            if x > 0 { visit(i - 1) }
            if x < w - 1 { visit(i + 1) }
            if y > 0 { visit(i - w) }
            if y < h - 1 { visit(i + w) }
        }
        var area = 0
        for v in out where v > 0 { area += 1 }
        guard area >= 200 else { return nil }
        return (out, s.whole)
    }

    /// 主物件的粗外形：在它的范围里撒一格格的点，照片里落在抠图外面的削掉。
    static func roughHull(_ kfs: [Keyframe], box: (lo: V3, hi: V3), floor: Float) -> (points: [V3], cell: Float, centre: V3)? {
        let ext = box.hi - box.lo
        let pad = ext * 0.15 + V3(repeating: 0.01)
        var lo = box.lo - pad
        let hi = box.hi + pad
        lo.y = floor
        let cell = max(hi.x - lo.x, max(hi.y - lo.y, hi.z - lo.z)) / 72
        let pts = MainAlign.hull(kfs, lo: lo, hi: hi, cell: cell)
        guard pts.count >= 30 else { return nil }
        var a = pts[0], b = pts[0]
        for p in pts { a = simd_min(a, p); b = simd_max(b, p) }
        return (pts, cell, (a + b) / 2)
    }

    /// 挑给生成模型看的那一张：把东西拍全了、稍微俯视（它见得最多的角度）、花纹最多最清楚的一面。
    static func pick(_ kfs: [Keyframe], masks: [(mask: [UInt8], whole: Bool)?], centre: V3) -> (k: Int, elevation: Float)? {
        let some = kfs.contains { $0.detail != nil }
        var scores = [(s: Float, k: Int, el: Float)?](repeating: nil, count: kfs.count)
        scores.withUnsafeMutableBufferPointer { sp in
            let out = sp
            DispatchQueue.concurrentPerform(iterations: kfs.count) { k in
                guard let m = masks[k], m.whole else { return }
                let kf = kfs[k]
                let d = kf.position - centre
                let el = asin(d.y / max(simd_length(d), 1e-6)) * 180 / .pi
                let off = max(0, max(8 - el, el - 40))
                // 缩一半的灰度图上量「花纹有多少」：先抹一下再求梯度，只在物体里面（轮廓往里收三圈）加起来。
                let w = kf.w / 2, h = kf.h / 2
                var gray = [Float](repeating: 0, count: w * h)
                var core = [UInt8](repeating: 0, count: w * h)
                kf.rgba.withUnsafeBufferPointer { p in
                    for y in 0..<h { for x in 0..<w {
                        var sum: Float = 0
                        var inside = 0
                        for dy in 0..<2 { for dx in 0..<2 {
                            let i = (y * 2 + dy) * kf.w + x * 2 + dx
                            sum += 0.299 * Float(p[i * 4]) + 0.587 * Float(p[i * 4 + 1]) + 0.114 * Float(p[i * 4 + 2])
                            if m.mask[i] > 0 { inside += 1 }
                        } }
                        gray[y * w + x] = sum / 4
                        core[y * w + x] = inside >= 2 ? 255 : 0
                    } }
                }
                for _ in 0..<3 { core = Masks.erode(core, w: w, h: h) }
                var n = 0
                for v in core where v > 0 { n += 1 }
                guard n >= 200 else { return }
                let g = blur5(gray, w, h)
                var sum: Float = 0
                for y in 1..<h - 1 { for x in 1..<w - 1 where core[y * w + x] > 0 {
                    let gx = (g[y * w + x + 1] - g[y * w + x - 1]) / 2, gy = (g[(y + 1) * w + x] - g[(y - 1) * w + x]) / 2
                    sum += (gx * gx + gy * gy).squareRoot()
                } }
                var s = sum * exp(-(off / 12) * (off / 12))
                if some, kf.detail == nil { s *= 0.6 }
                out[k] = (s, k, el)
            }
        }
        let rows = scores.compactMap { $0 }.sorted { $0.s > $1.s }
        // 调试：`-genPhoto 编号` 指定用哪张。
        let forced = Args.float("-genPhoto").flatMap { f in rows.first { $0.k == Int(f) } }
        guard let best = forced ?? rows.first else { return nil }
        log("手机生成：挑照片（分数 / 编号 / 俯角）：" + rows.prefix(6).map { String(format: "%.0f/%d/%.0f°", $0.s, $0.k, $0.el) }.joined(separator: "  "))
        return (best.k, best.el)
    }

    /// 1-4-6-4-1 抹一遍（相当于 σ = 1 的高斯）。
    static func blur5(_ f: [Float], _ w: Int, _ h: Int) -> [Float] {
        var t = f, o = f
        for y in 0..<h { for x in 0..<w {
            let a = max(x - 2, 0), b = max(x - 1, 0), c = min(x + 1, w - 1), d = min(x + 2, w - 1), r = y * w
            t[r + x] = (f[r + a] + 4 * f[r + b] + 6 * f[r + x] + 4 * f[r + c] + f[r + d]) / 16
        } }
        for y in 0..<h { for x in 0..<w {
            let a = max(y - 2, 0), b = max(y - 1, 0), c = min(y + 1, h - 1), d = min(y + 2, h - 1)
            o[y * w + x] = (t[a * w + x] + 4 * t[b * w + x] + 6 * t[y * w + x] + 4 * t[c * w + x] + t[d * w + x]) / 16
        } }
        return o
    }

    /// 第 k 张照片里的主物件 → 生成模型要的那张图：有特写用特写（清楚得多），世界的「上」转到朝上，
    /// 物体的外接框占边长的 85%，居中，垫白底。
    static func cutout(_ kf: Keyframe, mask obj: [UInt8], centre: V3) -> (image: [Float], shown: Bitmap, detailed: Bool)? {
        var w = kf.w, h = kf.h
        var m = obj
        var rgba = kf.rgba
        var k: Float = 1, ox: Float = 0, oy: Float = 0     // 这张图上的像素 = (照片像素 - (ox, oy)) × k
        var detailed = false
        if let det = kf.detail, det.rgba.count == det.w * det.h * 4 {
            let dw = det.w, dh = det.h
            var base = [UInt8](repeating: 0, count: dw * dh)
            var nb = 0
            for y in 0..<dh { for x in 0..<dw {
                let u = Int(det.x + (Float(x) + 0.5) / det.k), v = Int(det.y + (Float(y) + 0.5) / det.k)
                if u >= 0, v >= 0, u < w, v < h, obj[v * w + u] > 0 { base[y * dw + x] = 255; nb += 1 }
            } }
            var use = base
            if det.mask.count == dw * dh {
                // 特写上自己的轮廓（边更准）：只留整张照片的抠图附近、和它连着的。
                let r = max(4, Int(0.02 * Float(max(dw, dh))))
                let away = FineModel.distanceOutside(base, dw, dh)
                var dm = [UInt8](repeating: 0, count: dw * dh)
                var stack: [Int32] = []
                for i in 0..<dw * dh where base[i] > 0 && det.mask[i] > 0 { dm[i] = 255; stack.append(Int32(i)) }
                var nd = stack.count
                while let cur = stack.popLast() {
                    let i = Int(cur), x = i % dw, y = i / dw
                    func visit(_ j: Int) {
                        if dm[j] == 0, det.mask[j] > 0, Int(away[j]) <= r { dm[j] = 255; nd += 1; stack.append(Int32(j)) }
                    }
                    if x > 0 { visit(i - 1) }
                    if x < dw - 1 { visit(i + 1) }
                    if y > 0 { visit(i - dw) }
                    if y < dh - 1 { visit(i + dw) }
                }
                if Float(nd) > 0.6 * Float(nb) { use = dm }
            }
            m = use; rgba = det.rgba; w = dw; h = dh
            k = det.k; ox = det.x; oy = det.y
            detailed = true
        }
        var area = 0
        for v in m where v > 0 { area += 1 }
        guard area >= 400 else { return nil }
        fillSmallHoles(&m, w, h, limit: max(1, Int(0.004 * Float(area))))
        let alpha = blur5(m.map { $0 > 0 ? 1 : 0 }, w, h)
        // 世界的「上」在这张图里朝哪。
        guard let a = kf.project(centre), let b = kf.project(centre + V3(0, 0.05, 0)) else { return nil }
        var up = SIMD2<Float>(b.u - a.u, b.v - a.v)
        let len = simd_length(up)
        guard len > 1e-3 else { return nil }
        up /= len
        let right = SIMD2<Float>(-up.y, up.x)
        // 转正之后的坐标 (a, b)：a 朝右、b 朝下。物体（透明度 > 0.1 的像素）在里面的外接框：
        var a0 = Float.infinity, a1 = -Float.infinity, b0 = Float.infinity, b1 = -Float.infinity
        for y in 0..<h { for x in 0..<w where alpha[y * w + x] > 0.1 {
            let p = SIMD2<Float>(Float(x) + 0.5, Float(y) + 0.5)
            let pa = simd_dot(p, right), pb = -simd_dot(p, up)
            a0 = min(a0, pa); a1 = max(a1, pa); b0 = min(b0, pb); b1 = max(b1, pb)
        } }
        guard a1 > a0, b1 > b0 else { return nil }
        let side = Gen.side
        let zoom = Float(side) * 0.85 / max(a1 - a0, b1 - b0)
        let ac = (a0 + a1) / 2, bc = (b0 + b1) / 2
        var image = [Float](repeating: 0, count: 3 * side * side)
        var shown = Bitmap(w: side, h: side)
        let mean: [Float] = [0.485, 0.456, 0.406], std: [Float] = [0.229, 0.224, 0.225]
        rgba.withUnsafeBufferPointer { src in
            func sample(_ p: SIMD2<Float>) -> SIMD4<Float> {
                let x = p.x - 0.5, y = p.y - 0.5
                if x < 0 || y < 0 || x > Float(w - 1) || y > Float(h - 1) { return SIMD4(255, 255, 255, 0) }
                let x0 = min(w - 2, Int(x)), y0 = min(h - 2, Int(y))
                let tx = x - Float(x0), ty = y - Float(y0)
                func px(_ i: Int) -> SIMD4<Float> { SIMD4(Float(src[i * 4]), Float(src[i * 4 + 1]), Float(src[i * 4 + 2]), alpha[i]) }
                let i = y0 * w + x0
                let top = px(i) * (1 - tx) + px(i + 1) * tx, bot = px(i + w) * (1 - tx) + px(i + w + 1) * tx
                return top * (1 - ty) + bot * ty
            }
            // 缩小的时候每个像素取 3×3 个样，不然细花纹会闪。
            let taps = zoom < 0.7 ? 3 : 2
            for j in 0..<side { for i in 0..<side {
                var rgb = SIMD3<Float>(0, 0, 0)
                for sj in 0..<taps { for si in 0..<taps {
                    let pa = ac + (Float(i) + (Float(si) + 0.5) / Float(taps) - Float(side) / 2) / zoom
                    let pb = bc + (Float(j) + (Float(sj) + 0.5) / Float(taps) - Float(side) / 2) / zoom
                    let s = sample(right * pa - up * pb)
                    let al = min(max(s.w, 0), 1)
                    rgb += SIMD3(s.x, s.y, s.z) * al + SIMD3(repeating: 255) * (1 - al)
                } }
                rgb /= Float(taps * taps)
                for c in 0..<3 { image[c * side * side + j * side + i] = (rgb[c] / 255 - mean[c]) / std[c] }
                shown.set(i, j, V3(rgb.x, rgb.y, rgb.z) / 255)
            } }
        }
        _ = (k, ox, oy)
        return (image, shown, detailed)
    }

    /// 遮罩里的小窟窿补上（抠图上的噪点）；大的洞留着（把手中间那种是真的洞）。
    static func fillSmallHoles(_ m: inout [UInt8], _ w: Int, _ h: Int, limit: Int) {
        var lab = [Int32](repeating: 0, count: w * h)    // 0 = 没看过，-1 = 和外面连着
        var stack: [Int32] = []
        func flood(_ start: Int, _ id: Int32) -> [Int32] {
            var cells: [Int32] = [Int32(start)]
            lab[start] = id
            stack.append(Int32(start))
            while let cur = stack.popLast() {
                let i = Int(cur), x = i % w, y = i / w
                func visit(_ j: Int) { if m[j] == 0, lab[j] == 0 { lab[j] = id; stack.append(Int32(j)); if id > 0 { cells.append(Int32(j)) } } }
                if x > 0 { visit(i - 1) }
                if x < w - 1 { visit(i + 1) }
                if y > 0 { visit(i - w) }
                if y < h - 1 { visit(i + w) }
            }
            return cells
        }
        for x in 0..<w { for y in [0, h - 1] where m[y * w + x] == 0 && lab[y * w + x] == 0 { _ = flood(y * w + x, -1) } }
        for y in 0..<h { for x in [0, w - 1] where m[y * w + x] == 0 && lab[y * w + x] == 0 { _ = flood(y * w + x, -1) } }
        var id: Int32 = 0
        for i in 0..<w * h where m[i] == 0 && lab[i] == 0 {
            id += 1
            let cells = flood(i, id)
            if cells.count < limit { for c in cells { m[Int(c)] = 255 } }
        }
    }

    /// 全套：粗外形 → 每张照片里圈出主物件 → 挑一张 → 抠出来。
    static func choose(_ kfs: [Keyframe], box: (lo: V3, hi: V3), floor: Float) -> Choice? {
        guard let hull = roughHull(kfs, box: box, floor: floor) else { return nil }
        var masks = [(mask: [UInt8], whole: Bool)?](repeating: nil, count: kfs.count)
        masks.withUnsafeMutableBufferPointer { mp in
            let m = mp
            DispatchQueue.concurrentPerform(iterations: kfs.count) { k in m[k] = restrict(kfs[k], points: hull.points, cell: hull.cell) }
        }
        guard let best = pick(kfs, masks: masks, centre: hull.centre), let mask = masks[best.k]?.mask,
              let cut = cutout(kfs[best.k], mask: mask, centre: hull.centre) else { return nil }
        log(String(format: "手机生成：用第 %d 张照片%@（俯角 %.0f°）", best.k, cut.detailed ? "的特写" : "", best.elevation))
        return Choice(k: best.k, image: cut.image, shown: cut.shown, elevation: best.elevation, detailed: cut.detailed)
    }
}
