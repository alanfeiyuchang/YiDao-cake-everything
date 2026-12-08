import CoreGraphics
import Foundation
import simd

/// 一张 RGBA 图（sRGB，8 位）。
struct Bitmap {
    var w: Int
    var h: Int
    var px: [UInt8]

    init(w: Int, h: Int, fill: SIMD4<UInt8> = SIMD4(0, 0, 0, 255)) {
        self.w = w
        self.h = h
        px = [UInt8](repeating: 0, count: w * h * 4)
        for i in 0..<w * h { px[i * 4] = fill.x; px[i * 4 + 1] = fill.y; px[i * 4 + 2] = fill.z; px[i * 4 + 3] = fill.w }
    }

    mutating func set(_ x: Int, _ y: Int, _ c: V3, alpha: UInt8 = 255) {
        let i = (y * w + x) * 4
        px[i] = UInt8(min(max(c.x, 0), 1) * 255 + 0.5)
        px[i + 1] = UInt8(min(max(c.y, 0), 1) * 255 + 0.5)
        px[i + 2] = UInt8(min(max(c.z, 0), 1) * 255 + 0.5)
        px[i + 3] = alpha
    }

    func get(_ x: Int, _ y: Int) -> V3 {
        let i = (y * w + x) * 4
        return V3(Float(px[i]), Float(px[i + 1]), Float(px[i + 2])) / 255
    }

    func cgImage() -> CGImage? {
        var copy = px
        return copy.withUnsafeMutableBytes { raw -> CGImage? in
            guard let ctx = CGContext(data: raw.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                      space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
            return ctx.makeImage()
        }
    }
}

// MARK: - 物体的贴图

/// 给建出来的网格贴上照片：每个三角形挑一张看它看得最正、最近的关键帧，把那几张照片里物体的那一块裁下来拼成一张图。
enum Atlas {
    struct Output {
        var bitmap: Bitmap
        /// 每个三角形三个角的贴图坐标。
        var uvs: [V2]
        var mean: V3
        var views: Int
    }

    /// byDetail：挑照片时让有图案的地方说了算（精修出来的模型用）。
    /// first：先用这一张照片贴（精修的模型是照着它生成的）。
    /// 一块有图案的地方（杯子上的小猫）要是被两三张照片拼着贴，形状差一点图案就对不上，成了一团糊的；
    /// 让正对着图案、把它看得最全的那张照片先挑，这块图案就整个出自同一张照片。
    static func build(positions: [V3], tris: [SIMD3<Int32>], kfs: [Keyframe], byDetail: Bool = false, first: Int? = nil) -> Output {
        let nt = tris.count, nk = kfs.count
        var normal = [V3](repeating: V3(0, 1, 0), count: nt), centroid = [V3](repeating: V3(0, 0, 0), count: nt)
        for (i, t) in tris.enumerated() {
            let a = positions[Int(t.x)], b = positions[Int(t.y)], c = positions[Int(t.z)]
            normal[i] = safeNormalize(simd_cross(b - a, c - a))
            centroid[i] = (a + b + c) / 3
        }
        // 谁挨着谁。
        var edgeOwner: [UInt64: Int] = [:]
        var neighbors = [SIMD3<Int32>](repeating: SIMD3(-1, -1, -1), count: nt)
        for (i, t) in tris.enumerated() {
            for e in 0..<3 {
                let a = UInt64(t[e]), b = UInt64(t[(e + 1) % 3])
                let key = min(a, b) << 32 | max(a, b)
                if let j = edgeOwner[key] {
                    neighbors[i][e] = Int32(j)
                    for f in 0..<3 where neighbors[j][f] < 0 {
                        let ja = UInt64(tris[j][f]), jb = UInt64(tris[j][(f + 1) % 3])
                        if min(ja, jb) << 32 | max(ja, jb) == key { neighbors[j][f] = Int32(i); break }
                    }
                } else {
                    edgeOwner[key] = i
                }
            }
        }
        // 朝向用抹平过的：抽出来的表面有细小的起伏，按每个三角形自己的朝向挑照片，两张照片的交界会是一道毛边。
        for _ in 0..<4 {
            var next = normal
            for i in 0..<nt {
                var sum = normal[i]
                for e in 0..<3 where neighbors[i][e] >= 0 { sum += normal[Int(neighbors[i][e])] }
                next[i] = safeNormalize(sum)
            }
            normal = next
        }
        // 模型有多大（对角线，米）。大件（车）：自己挡自己的容差跟着放大，照片也多用几张。
        var blo = V3(repeating: .infinity), bhi = V3(repeating: -.infinity)
        for p in positions { blo = simd_min(blo, p); bhi = simd_max(bhi, p) }
        let diag = positions.isEmpty ? 0 : simd_length(bhi - blo)
        let selfGap: Float = max(0.008, 0.004 * diag)
        // 「深度说前面有别的东西挡着」：大件上估出来的深度一张和一张差着一二十厘米，按小东西的门槛会把明明看得见的面刷掉。
        let depthGap: Float = diag > 2.5 ? 0.03 * diag : 0
        // 桌上的东西十五张照片够贴一圈；车要贴着绕一大圈拍，十五张只够贴一半（另一半是灰的）。
        let maxPhotos = Args.float("-atlasPhotos").map { Int($0) } ?? (diag > 2.5 ? 40 : 15)
        // 每张关键帧给每个三角形打分（看不见的是 0）。
        var score = [Float](repeating: 0, count: nt * nk)
        // 调试：正对着（≥ 0.5）却没给分的三角形，各是被哪一关刷掉的（自己挡自己 / 抠图说不是它 / 深度说被挡）。
        var why = [Int32](repeating: 0, count: nk * 4)
        var proj = [[SIMD3<Float>]](repeating: [], count: nk)
        // 每张照片看每个三角形看得有多正（0…1，看不见的是 0）。
        var face = [Float](repeating: 0, count: nt * nk)
        face.withUnsafeMutableBufferPointer { fp in
        let fc = fp
        why.withUnsafeMutableBufferPointer { wp in
        let wy = wp
        score.withUnsafeMutableBufferPointer { sp in
            let s = sp
            proj.withUnsafeMutableBufferPointer { pp in
                let pr = pp
                DispatchQueue.concurrentPerform(iterations: nk) { k in
                    let kf = kfs[k]
                    var uvz = [SIMD3<Float>](repeating: SIMD3(-1, -1, -1), count: positions.count)
                    var lo = V2(.infinity, .infinity), hi = V2(-.infinity, -.infinity)
                    // 镜头背后的点（贴着大件拍的时候，车的另一头就在镜头背后）记成 z < 0，带这种点的三角形不画、不贴；
                    // 以前是只要有一个点在背后，这张照片就整张不用——贴着车拍的照片大半这样没了。
                    var front = 0
                    for (i, p) in positions.enumerated() {
                        guard let q = kf.project(p) else { continue }
                        uvz[i] = SIMD3(q.u, q.v, q.z)
                        front += 1
                        // 框只按画面里的算：离镜头很近的点投出去能有几万像素远，会把下面那张小深度图撑得只剩几格。
                        let c = V2(min(max(q.u, 0), Float(kf.w)), min(max(q.v, 0), Float(kf.h)))
                        lo = simd_min(lo, c); hi = simd_max(hi, c)
                    }
                    pr[k] = uvz
                    if front == 0 || hi.x < 4 || hi.y < 4 || lo.x > Float(kf.w - 4) || lo.y > Float(kf.h - 4) { return }
                    // 自己挡自己：先把网格画成一张小深度图。
                    let bw = max(hi.x - lo.x, 1), bh = max(hi.y - lo.y, 1)
                    let scale = min(1, 320 / max(bw, bh))
                    let zw = Int(bw * scale) + 3, zh = Int(bh * scale) + 3
                    var zbuf = [Float](repeating: .infinity, count: zw * zh)
                    for t in tris {
                        let a = uvz[Int(t.x)], b = uvz[Int(t.y)], c = uvz[Int(t.z)]
                        if a.z <= 0 || b.z <= 0 || c.z <= 0 { continue }
                        let ax = (a.x - lo.x) * scale + 1, ay = (a.y - lo.y) * scale + 1
                        let bx = (b.x - lo.x) * scale + 1, by = (b.y - lo.y) * scale + 1
                        let cx = (c.x - lo.x) * scale + 1, cy = (c.y - lo.y) * scale + 1
                        let area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
                        if abs(area) < 1e-6 { continue }
                        let x0 = max(0, Int(min(ax, min(bx, cx)))), x1 = min(zw - 1, Int(max(ax, max(bx, cx))) + 1)
                        let y0 = max(0, Int(min(ay, min(by, cy)))), y1 = min(zh - 1, Int(max(ay, max(by, cy))) + 1)
                        if x0 > x1 || y0 > y1 { continue }
                        for y in y0...y1 {
                            for x in x0...x1 {
                                let px = Float(x) + 0.5, py = Float(y) + 0.5
                                let w0 = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area
                                let w1 = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area
                                let w2 = 1 - w0 - w1
                                if w0 < -0.01 || w1 < -0.01 || w2 < -0.01 { continue }
                                let z = w0 * a.z + w1 * b.z + w2 * c.z
                                if z < zbuf[y * zw + x] { zbuf[y * zw + x] = z }
                            }
                        }
                    }
                    let o = kf.position
                    for i in 0..<nt {
                        let c = centroid[i]
                        let toCam = o - c
                        let dist = simd_length(toCam)
                        let facing = simd_dot(normal[i], toCam) / max(dist, 1e-5)
                        if facing < 0.22 { continue }
                        guard let q = kf.project(c) else { continue }
                        if q.u < 3 || q.v < 3 || q.u >= Float(kf.w - 3) || q.v >= Float(kf.h - 3) { continue }
                        let zx = min(zw - 1, max(0, Int((q.u - lo.x) * scale + 1))), zy = min(zh - 1, max(0, Int((q.v - lo.y) * scale + 1)))
                        // 深度图比照片粗：棱边上的一格里常常混着旁边那个面（或者表面上一个小鼓包）更近的深度，
                        // 只看正中那一格会把明明朝着镜头的一条边判成「被挡住」，这条边就落到别的照片上，成了一道撕开的毛边。
                        // 周围 3×3 格里只要有一格说它没被挡，就算看得见。
                        var far: Float = -.infinity
                        for dy in -1...1 where zy + dy >= 0 && zy + dy < zh {
                            for dx in -1...1 where zx + dx >= 0 && zx + dx < zw {
                                let z = zbuf[(zy + dy) * zw + zx + dx]
                                if z.isFinite { far = max(far, z) }
                            }
                        }
                        if q.z > far + selfGap { if facing > 0.5 { wy[k * 4] += 1 }; continue }
                        let tv = tris[i]
                        if uvz[Int(tv.x)].z <= 0 || uvz[Int(tv.y)].z <= 0 || uvz[Int(tv.z)].z <= 0 { continue }
                        // 这张照片里那个位置得真的是物体（网格比真东西胖出来的部分——比如圆东西底下够不着的那一圈——
                        // 投过去是桌面，不能拿桌面的颜色当表皮）。
                        if kf.maskAt(q.u, q.v) < 0.5 { if facing > 0.5 { wy[k * 4 + 1] += 1 }; continue }
                        // 别的东西挡在前面。
                        let d = kf.depthAt(q.u, q.v)
                        if d > 0, d < q.z - (0.035 + 0.05 * q.z) - depthGap { if facing > 0.5 { wy[k * 4 + 2] += 1 }; continue }
                        // 落在主物件特写里的更清楚（同样的距离多几倍的像素），优先用。
                        var sharp: Float = 1
                        if let dt = kf.detail {
                            let du = (q.u - dt.x) * dt.k, dv = (q.v - dt.y) * dt.k
                            if du >= 2, dv >= 2, du <= Float(dt.w - 2), dv <= Float(dt.h - 2) { sharp = min(dt.k, 3) }
                        }
                        s[i * nk + k] = facing / max(dist, 0.05) * sharp
                        fc[i * nk + k] = facing
                        if facing > 0.5 { wy[k * 4 + 3] += 1 }
                    }
                }
            }
        }
        }
        }
        // 挑照片。以前是每个三角形各挑各的最好的一张：表面稍微有点起伏，相邻的三角形就挑到不同的照片上去，
        // 而各张照片之间总差着几个像素（位姿漂、外形不准），一个平平的盒子正面于是被撕成几百块互相错开的碎片。
        // 现在反过来，一张照片一大片：每次挑「能把最多还没贴的三角形贴得差不多好」的那张照片，把这些三角形全给它，
        // 再挑下一张。盒子的一个面基本上就出自正对着它的那一张照片，面里面没有接缝，接缝落在棱上。
        var best = [Float](repeating: 0, count: nt)
        for i in 0..<nt { for k in 0..<nk where score[i * nk + k] > best[i] { best[i] = score[i * nk + k] } }
        var label = [Int](repeating: -1, count: nt)
        var kept: [Int] = []
        let greedy = !Args.flag("-atlasOld")
        if greedy {
            // 一张照片「贴得了」一个三角形 = 看得见它，而且看得够正（不比看它看得最正的那张差太多）。
            // 只按朝向定，不掺清晰度和远近：掺进去的话，两张照片的交界会跑到面的中间去，而不是落在棱上。
            var bestFace = [Float](repeating: 0, count: nt)
            for i in 0..<nt { for k in 0..<nk where face[i * nk + k] > bestFace[i] { bestFace[i] = face[i * nk + k] } }
            let need = bestFace.map { min(0.5, 0.75 * $0) }
            // 每个三角形有多少图案：在看它看得最好的那张照片上，三个角的颜色差多少。
            var weight = [Float](repeating: 1, count: nt)
            if byDetail {
                for i in 0..<nt where best[i] > 0 {
                    var kb = -1
                    var b: Float = 0
                    for k in 0..<nk where score[i * nk + k] > b { b = score[i * nk + k]; kb = k }
                    guard kb >= 0 else { continue }
                    let t = tris[i], kf = kfs[kb]
                    let pa = proj[kb][Int(t.x)], pb = proj[kb][Int(t.y)], pc = proj[kb][Int(t.z)]
                    let ca = kf.colorAt(pa.x, pa.y), cb = kf.colorAt(pb.x, pb.y), cc = kf.colorAt(pc.x, pc.y)
                    let d = max(simd_length(ca - cb), max(simd_length(cb - cc), simd_length(ca - cc)))
                    weight[i] = 1 + 30 * min(d, 0.3)
                }
            }
            var left = (0..<nt).filter { best[$0] > 0 }
            let total = left.count
            while kept.count < maxPhotos, !left.isEmpty {
                var gain = [Float](repeating: 0, count: nk)
                gain.withUnsafeMutableBufferPointer { gp in
                    let g = gp
                    DispatchQueue.concurrentPerform(iterations: nk) { k in
                        var sum: Float = 0
                        for i in left where face[i * nk + k] >= need[i] && score[i * nk + k] > 0 { sum += score[i * nk + k] / best[i] * weight[i] }
                        g[k] = sum
                    }
                }
                // 精修的模型是照着某一张照片生成的：图案（凸出来的小猫之类）在那张照片的角度上和形状对得最准，
                // 先让它贴它看得见的。不这样的话头一张是「盖得最多」的那张，两张照片得分常常只差万分之几，
                // 网格稍微变一点就换一张，图案被几张斜着看的照片拼着贴，就花了。
                var pick = (0..<nk).max(by: { gain[$0] < gain[$1] })
                if kept.isEmpty, let first, first >= 0, first < nk, gain[first] > 0 { pick = first }
                guard let k = pick, gain[k] > 0 else { break }
                // 剩下的零零碎碎不值得再占一张照片。
                if !kept.isEmpty, gain[k] < max(12, 0.004 * Float(total)) { break }
                kept.append(k)
                left.removeAll { i in
                    if face[i * nk + k] >= need[i], score[i * nk + k] > 0 { label[i] = k; return true }
                    return false
                }
            }
            // 没轮上的：在挑中的照片里找一张看得见它的。
            for i in left {
                var b: Float = 0
                for k in kept where score[i * nk + k] > b { b = score[i * nk + k]; label[i] = k }
            }
            // 交界修直：三个邻居里有两个用的是另一张照片、那张照片也看得见自己，就跟过去。
            for _ in 0..<8 {
                var changed = 0
                for i in 0..<nt where label[i] >= 0 {
                    var a = -1, b = -1, c = -1
                    if neighbors[i][0] >= 0 { a = label[Int(neighbors[i][0])] }
                    if neighbors[i][1] >= 0 { b = label[Int(neighbors[i][1])] }
                    if neighbors[i][2] >= 0 { c = label[Int(neighbors[i][2])] }
                    let l = (a == b || a == c) ? a : (b == c ? b : -1)
                    if l >= 0, l != label[i], face[i * nk + l] >= 0.3 { label[i] = l; changed += 1 }
                }
                if changed == 0 { break }
            }
            // 交界抹平：上面那一步只管得了单个三角形。表面有点起伏的时候，两张照片的交界是犬牙交错的一条条「手指」，
            // 几毫米宽、几厘米长，两张照片的明暗又不一样，看着就是一块块补丁。
            // 每个三角形看自己周围五圈：过半数用的是另一张照片、那张照片也看得见自己，就跟过去。直的交界不会动，手指和小岛被抹掉。
            if !Args.flag("-atlasNoMode") {
                var stamp = [Int32](repeating: -1, count: nt)
                var ring: [Int32] = []
                ring.reserveCapacity(256)
                var votes = [Int32](repeating: 0, count: nk)
                for pass in 0..<6 {
                    var next = label
                    var changed = 0
                    for i in 0..<nt where label[i] >= 0 {
                        ring.removeAll(keepingCapacity: true)
                        ring.append(Int32(i))
                        var head = 0, levelEnd = 1, depth = 0
                        let mark = Int32(truncatingIfNeeded: pass &* 1_000_003 &+ i)
                        stamp[i] = mark
                        while head < ring.count, depth < 5 {
                            let j = Int(ring[head]); head += 1
                            for e in 0..<3 {
                                let m = Int(neighbors[j][e])
                                if m >= 0, stamp[m] != mark, label[m] >= 0 { stamp[m] = mark; ring.append(Int32(m)) }
                            }
                            if head == levelEnd { depth += 1; levelEnd = ring.count }
                        }
                        var top = -1
                        var topVotes: Int32 = 0
                        for j in ring { let l = label[Int(j)]; votes[l] += 1; if votes[l] > topVotes { topVotes = votes[l]; top = l } }
                        for j in ring { votes[label[Int(j)]] = 0 }
                        if top >= 0, top != label[i], Int(topVotes) * 2 > ring.count, score[i * nk + top] > 0, face[i * nk + top] >= 0.3 {
                            next[i] = top
                            changed += 1
                        }
                    }
                    label = next
                    if changed == 0 { break }
                }
            }
            // 小碎片并到旁边的大片里去（只要旁边那张照片也看得见它）。
            for _ in 0..<3 {
                var comp = [Int](repeating: -1, count: nt)
                var merged = 0
                for i in 0..<nt where comp[i] < 0 && label[i] >= 0 {
                    var members = [i], head = 0
                    comp[i] = i
                    while head < members.count {
                        let j = members[head]; head += 1
                        for e in 0..<3 {
                            let m = Int(neighbors[j][e])
                            if m >= 0, comp[m] < 0, label[m] == label[i] { comp[m] = i; members.append(m) }
                        }
                    }
                    if members.count >= max(60, nt / 120) { continue }
                    // 旁边各张照片各挨着几条边、看得见这片里的几个三角形。
                    var border: [Int: Int] = [:]
                    for j in members { for e in 0..<3 {
                        let m = Int(neighbors[j][e])
                        if m >= 0, label[m] >= 0, label[m] != label[i] { border[label[m], default: 0] += 1 }
                    } }
                    var pick = -1, pickEdges = 0
                    for (l, n) in border where n > pickEdges {
                        let seen = members.filter { score[$0 * nk + l] > 0 }.count
                        if seen * 10 >= members.count * 8 { pick = l; pickEdges = n }
                    }
                    if pick >= 0 {
                        for j in members where score[j * nk + pick] > 0 { label[j] = pick }
                        merged += 1
                    }
                }
                if merged == 0 { break }
            }
        } else {
        for i in 0..<nt {
            var b: Float = 0
            for k in 0..<nk where score[i * nk + k] > b { b = score[i * nk + k]; label[i] = k }
        }
        // 相邻的三角形尽量用同一张照片：接缝少，颜色不跳。
        for _ in 0..<6 {
            var changed = 0
            for i in 0..<nt {
                let own = label[i]
                let ownScore = own >= 0 ? score[i * nk + own] : 0
                var bestAlt = -1
                var bestCount = 0
                for e in 0..<3 where neighbors[i][e] >= 0 {
                    let l = label[Int(neighbors[i][e])]
                    if l < 0 || l == own { continue }
                    var c = 0
                    for f in 0..<3 where neighbors[i][f] >= 0 && label[Int(neighbors[i][f])] == l { c += 1 }
                    if c > bestCount { bestCount = c; bestAlt = l }
                }
                if bestAlt >= 0, bestCount >= 2 || own < 0, score[i * nk + bestAlt] > 0.6 * ownScore, score[i * nk + bestAlt] > 0 {
                    label[i] = bestAlt
                    changed += 1
                }
            }
            if changed == 0 { break }
        }
        // 最多用 15 张照片，用得少的并到别的上面去。
        var count = [Int](repeating: 0, count: nk)
        for l in label where l >= 0 { count[l] += 1 }
        let ranked = (0..<nk).filter { count[$0] > 0 }.sorted { count[$0] > count[$1] }
        kept = Array(ranked.prefix(15))
        let keptSet = Set(kept)
        for i in 0..<nt where label[i] >= 0 && !keptSet.contains(label[i]) {
            var b: Float = 0
            var bestK = -1
            for k in kept where score[i * nk + k] > b { b = score[i * nk + k]; bestK = k }
            label[i] = bestK
        }
        }

        if Args.flag("-atlasLog") {
            // 接缝有多少：两边用的不是同一张照片的边占多少；同一张照片的三角形连成了多少片。
            var seams = 0, edges = 0
            for i in 0..<nt { for e in 0..<3 where neighbors[i][e] > Int32(i) {
                edges += 1
                if label[Int(neighbors[i][e])] != label[i] { seams += 1 }
            } }
            var seen = [Bool](repeating: false, count: nt)
            var islands = 0, small = 0
            for i in 0..<nt where !seen[i] {
                islands += 1
                var stack = [i], n = 0
                seen[i] = true
                while let j = stack.popLast() {
                    n += 1
                    for e in 0..<3 {
                        let m = Int(neighbors[j][e])
                        if m >= 0, !seen[m], label[m] == label[j] { seen[m] = true; stack.append(m) }
                    }
                }
                if n < 30 { small += 1 }
            }
for k in kept {
                log(String(format: "  照片%d：贴了 %d 个；正对着它的三角形里 给分 %d、自己挡自己 %d、抠图说不是 %d、深度说被挡 %d",
                           k, label.filter { $0 == k }.count, why[k * 4 + 3], why[k * 4], why[k * 4 + 1], why[k * 4 + 2]))
            }
                        log(String(format: "贴图：%d 个三角形用了 %d 张照片，连成 %d 片（其中不到 30 个三角形的碎片 %d 片），接缝占边数 %.1f%%，没照片的 %d 个",
                       nt, kept.count, islands, small, 100 * Float(seams) / Float(max(edges, 1)), label.filter { $0 < 0 }.count))
        }
        // 各张照片的曝光和白平衡不一样（相机自己在调），同一块白瓷在这张里偏灰、那张里偏蓝，两张照片的交界就成了一块块补丁。
        // 拿两张照片都看得见的那些三角形比一比各自拍出来的颜色，给每张照片每个颜色通道算一个倍数，让它们在重叠的地方对上。
        var gainOf = [V3](repeating: V3(1, 1, 1), count: nk)
        if kept.count > 1, !Args.flag("-atlasNoGain") {
            let m = kept.count
            var sum = [V3](repeating: V3(0, 0, 0), count: m * m)
            var cnt = [Float](repeating: 0, count: m * m)
            var cols = [V3](repeating: V3(0, 0, 0), count: m)
            var has = [Bool](repeating: false, count: m)
            for i in 0..<nt where label[i] >= 0 {
                let t = tris[i]
                var seen = 0
                for (a, k) in kept.enumerated() {
                    has[a] = score[i * nk + k] > 0 && face[i * nk + k] >= 0.35
                    guard has[a] else { continue }
                    let q = (proj[k][Int(t.x)] + proj[k][Int(t.y)] + proj[k][Int(t.z)]) / 3
                    cols[a] = kfs[k].colorAt(q.x, q.y)
                    seen += 1
                }
                guard seen > 1 else { continue }
                for a in 0..<m where has[a] { for b in 0..<m where b != a && has[b] { sum[a * m + b] += cols[a]; cnt[a * m + b] += 1 } }
            }
            var lg = [V3](repeating: V3(0, 0, 0), count: m)
            func lmean(_ a: Int, _ b: Int) -> V3 {
                let v = simd_max(sum[a * m + b] / max(cnt[a * m + b], 1), V3(repeating: 0.02))
                return V3(log(v.x), log(v.y), log(v.z))
            }
            for _ in 0..<60 {
                for a in 0..<m {
                    var num = V3(0, 0, 0)
                    var den: Float = 0
                    for b in 0..<m where b != a && cnt[a * m + b] >= 30 {
                        let w = cnt[a * m + b]
                        num += w * (lg[b] + lmean(b, a) - lmean(a, b))
                        den += w
                    }
                    // 稍微往「不动」拉一点，免得一串照片一路漂下去。
                    if den > 0 { lg[a] = num / (den * 1.05) }
                }
            }
            // 整体亮度不变：按各张照片贴了多少三角形算平均，挪回 0。
            var used = [Float](repeating: 0, count: m)
            for l in label where l >= 0 { if let a = kept.firstIndex(of: l) { used[a] += 1 } }
            var shift = V3(0, 0, 0)
            for a in 0..<m { shift += used[a] * lg[a] }
            shift /= max(used.reduce(0, +), 1)
            for (a, k) in kept.enumerated() {
                let l = lg[a] - shift
                gainOf[k] = simd_clamp(V3(exp(l.x), exp(l.y), exp(l.z)), V3(repeating: 0.6), V3(repeating: 1.6))
            }
            if Args.flag("-atlasLog") {
                log("贴图：各张照片的颜色倍数 " + kept.map { String(format: "%d:%.2f/%.2f/%.2f", $0, gainOf[$0].x, gainOf[$0].y, gainOf[$0].z) }.joined(separator: " "))
            }
        }
        // 拼图：一张照片一格，最后一格留给「没拍到的地方」用的平均色。
        let cells = kept.count + 1
        let grid = Int(Float(cells).squareRoot().rounded(.up))
        // 一格通常 512 像素。有特写的时候照片里这样东西可能有上千像素宽，512 装不下那些细节：这时整张图放大一倍。
        var need: Float = 0
        for k in kept {
            guard let dt = kfs[k].detail else { continue }
            var lo = V2(.infinity, .infinity), hi = V2(-.infinity, -.infinity)
            for i in 0..<nt where label[i] == k {
                for c in 0..<3 {
                    let q = proj[k][Int(tris[i][c])]
                    lo = simd_min(lo, V2(q.x, q.y)); hi = simd_max(hi, V2(q.x, q.y))
                }
            }
            if hi.x > lo.x { need = max(need, max(hi.x - lo.x, hi.y - lo.y) * dt.k) }
        }
        let size = (grid <= 2 ? 1024 : 2048) * (need > 700 || kept.count > 15 ? 2 : 1)
        let cell = size / grid
        let pad = 3
        var bitmap = Bitmap(w: size, h: size)
        var uvs = [V2](repeating: V2(0, 0), count: nt * 3)
        var meanSum = V3(0, 0, 0)
        var meanCount: Float = 0
        var rects = [SIMD4<Float>](repeating: SIMD4(0, 0, 1, 1), count: nk)
        var slotOf = [Int](repeating: -1, count: nk)
        for (slot, k) in kept.enumerated() {
            slotOf[k] = slot
            let kf = kfs[k]
            var lo = V2(.infinity, .infinity), hi = V2(-.infinity, -.infinity)
            for i in 0..<nt where label[i] == k {
                for c in 0..<3 {
                    let q = proj[k][Int(tris[i][c])]
                    lo = simd_min(lo, V2(q.x, q.y)); hi = simd_max(hi, V2(q.x, q.y))
                }
            }
            lo = simd_max(lo - V2(4, 4), V2(0, 0))
            hi = simd_min(hi + V2(4, 4), V2(Float(kf.w), Float(kf.h)))
            rects[k] = SIMD4(lo.x, lo.y, max(hi.x - lo.x, 1), max(hi.y - lo.y, 1))
            let ox = (slot % grid) * cell, oy = (slot / grid) * cell
            let inner = Float(cell - 2 * pad)
            // 先按原样采样，记下哪些是物体自己的像素；物体外面的（桌面、背景）用最近的物体颜色顶替，
            // 不然网格比真东西胖一点的地方会带一圈桌面的颜色。
            var tile = [V3](repeating: V3(0, 0, 0), count: cell * cell)
            var known = [UInt8](repeating: 0, count: cell * cell)
            for y in 0..<cell {
                for x in 0..<cell {
                    let u = lo.x + (Float(x - pad) + 0.5) / inner * rects[k].z
                    let v = lo.y + (Float(y - pad) + 0.5) / inner * rects[k].w
                    let uc = min(max(u, 1), Float(kf.w - 1)), vc = min(max(v, 1), Float(kf.h - 1))
                    tile[y * cell + x] = simd_min(kf.colorAt(uc, vc) * gainOf[k], V3(repeating: 1))
                    if kf.maskAt(uc, vc) > 0.6 { known[y * cell + x] = 1 }
                }
            }
            for _ in 0..<10 {
                var nextKnown = known
                var nextTile = tile
                for y in 1..<cell - 1 {
                    for x in 1..<cell - 1 where known[y * cell + x] == 0 {
                        var sum = V3(0, 0, 0)
                        var c: Float = 0
                        for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] where known[(y + dy) * cell + x + dx] == 1 {
                            sum += tile[(y + dy) * cell + x + dx]
                            c += 1
                        }
                        if c > 0 { nextTile[y * cell + x] = sum / c; nextKnown[y * cell + x] = 1 }
                    }
                }
                known = nextKnown
                tile = nextTile
            }
            for y in 0..<cell {
                for x in 0..<cell {
                    if Args.flag("-atlasLabels") {
                        // 调试：每张照片的那一片染上自己的颜色，看得出接缝在哪。
                        let hues: [V3] = [V3(1, 0.3, 0.3), V3(0.3, 1, 0.3), V3(0.3, 0.4, 1), V3(1, 1, 0.2), V3(1, 0.3, 1), V3(0.2, 1, 1), V3(1, 0.6, 0.1), V3(0.6, 0.3, 1)]
                        tile[y * cell + x] = tile[y * cell + x] * 0.45 + hues[slot % hues.count] * 0.55
                    }
                    bitmap.set(ox + x, oy + y, tile[y * cell + x])
                    if known[y * cell + x] == 1 { meanSum += tile[y * cell + x]; meanCount += 1 }
                }
            }
        }
        let mean = meanCount > 0 ? meanSum / meanCount : V3(0.5, 0.5, 0.5)
        let flatSlot = kept.count
        let fx = (flatSlot % grid) * cell, fy = (flatSlot / grid) * cell
        for y in 0..<size {
            for x in 0..<size {
                let slot = (y / cell) * grid + x / cell
                if slot >= flatSlot { bitmap.set(x, y, mean) }
            }
        }
        let flatUV = V2((Float(fx) + Float(cell) / 2) / Float(size), (Float(fy) + Float(cell) / 2) / Float(size))
        for i in 0..<nt {
            let k = label[i]
            if k < 0 {
                uvs[i * 3] = flatUV; uvs[i * 3 + 1] = flatUV; uvs[i * 3 + 2] = flatUV
                continue
            }
            let slot = slotOf[k]
            let ox = Float((slot % grid) * cell + pad), oy = Float((slot / grid) * cell + pad)
            let inner = Float(cell - 2 * pad)
            for c in 0..<3 {
                let q = proj[k][Int(tris[i][c])]
                uvs[i * 3 + c] = V2((ox + (q.x - rects[k].x) / rects[k].z * inner) / Float(size),
                                    (oy + (q.y - rects[k].y) / rects[k].w * inner) / Float(size))
            }
        }
        // 没照片的三角形（底下、顶上、够不着的缝）：以前一律涂整样东西的平均色，车上就是一大片发灰的补丁。
        // 改成从旁边有照片的三角形一圈圈漫过来——车底那一截挨着黑的轮胎和裙边就是黑的，车顶挨着什么色就是什么色。
        // 每个这样的三角形在最后那一格里占一个像素（三个角的贴图坐标都指着它，所以是纯色，不会和邻居混）。
        if !Args.flag("-atlasNoSpread") {
            var tcol = [V3](repeating: mean, count: nt)
            var done = [Bool](repeating: false, count: nt)
            for i in 0..<nt where label[i] >= 0 {
                let c = (uvs[i * 3] + uvs[i * 3 + 1] + uvs[i * 3 + 2]) / 3
                tcol[i] = bitmap.get(min(size - 1, max(0, Int(c.x * Float(size)))), min(size - 1, max(0, Int(c.y * Float(size)))))
                done[i] = true
            }
            let bare = (0..<nt).filter { label[$0] < 0 }
            var pending = bare
            while !pending.isEmpty {
                var next: [Int] = []
                var got: [(Int, V3)] = []
                for i in pending {
                    var sum = V3(0, 0, 0)
                    var n: Float = 0
                    for e in 0..<3 where neighbors[i][e] >= 0 && done[Int(neighbors[i][e])] { sum += tcol[Int(neighbors[i][e])]; n += 1 }
                    if n > 0 { got.append((i, sum / n)) } else { next.append(i) }
                }
                if got.isEmpty { break }
                for (i, c) in got { tcol[i] = c; done[i] = true }
                pending = next
            }
            // 抹几遍：一圈圈漫进来的颜色是一道一道的。
            for _ in 0..<8 {
                var nextCol = tcol
                for i in bare {
                    var sum = tcol[i]
                    var n: Float = 1
                    for e in 0..<3 where neighbors[i][e] >= 0 { sum += tcol[Int(neighbors[i][e])]; n += 1 }
                    nextCol[i] = sum / n
                }
                tcol = nextCol
            }
            let side = cell - 2
            for (m, i) in bare.enumerated() where m < side * side - 1 {
                let x = fx + 1 + m % side, y = fy + 1 + m / side
                bitmap.set(x, y, tcol[i])
                let uv = V2((Float(x) + 0.5) / Float(size), (Float(y) + 0.5) / Float(size))
                uvs[i * 3] = uv; uvs[i * 3 + 1] = uv; uvs[i * 3 + 2] = uv
            }
            // 放不下的（极少）用最后一个像素，还是平均色。
            if bare.count >= side * side - 1 {
                let uv = V2((Float(fx + side) + 0.5) / Float(size), (Float(fy + side) + 0.5) / Float(size))
                for (m, i) in bare.enumerated() where m >= side * side - 1 { uvs[i * 3] = uv; uvs[i * 3 + 1] = uv; uvs[i * 3 + 2] = uv }
            }
        }
        return Output(bitmap: bitmap, uvs: uvs, mean: mean, views: kept.count)
    }
}

// MARK: - 桌面

/// 桌面的俯视贴图：把各个角度的照片投到桌面上拼起来。物体压住的地方谁也没拍到，是个洞；
/// 物体的影子虽然拍到了，但物体被劈开以后那个影子就不该在了，也算洞。洞用周围的桌面补上。
final class TableMap {
    let region: Region
    let size: Int
    /// 线性存的颜色（sRGB 值，0…1）。
    var color: [V3]
    /// 1 = 这里确实拍到了桌面。
    var seen: [UInt8]
    /// 属于哪个物体的洞（脚印 + 影子），0 = 不是洞。
    var hole: [UInt8]
    /// 1 = 这里是桌面（拍到的，或者补出来的）；0 = 不是桌面（桌子外面），补丁到这里改查背景。
    var table: [UInt8]

    init(region: Region, size: Int = 1024) {
        self.region = region
        self.size = size
        color = [V3](repeating: V3(0, 0, 0), count: size * size)
        seen = [UInt8](repeating: 0, count: size * size)
        hole = [UInt8](repeating: 0, count: size * size)
        table = [UInt8](repeating: 0, count: size * size)
    }

    var texel: Float { 2 * region.half / Float(size) }
    /// 补洞之前的颜色（只有大件留）。
    private(set) var raw: [V3]?

    /// 大件换上照片模型以后，按照片模型重新定这样东西的洞、重新补。手机自己的模型在没有激光雷达的手机上很不准
    /// （扫车时比车大一圈、或者只建出一角），按它定的洞补出来，车周围就是一圈糊斑、或者车有一部分没抹掉。
    /// 新的洞 = 照片模型从正上方的投影（放大一圈） + 原来的洞里离它不远的部分（影子）。返回补好的一份新桌面，原来的不动。
    func refit(id: Int, mesh: CutMesh) -> (table: TableMap, note: String)? {
        guard let raw, !mesh.tris.isEmpty, id > 0, id < 255 else { return nil }
        let n = size, tag = UInt8(id)
        // 照片模型的投影：每个三角形投到桌面上涂满。
        var cover = [UInt8](repeating: 0, count: n * n)
        let inv = 1 / texel, ox = region.center.x - region.half, oz = region.center.z - region.half
        for t in mesh.tris {
            let a = mesh.positions[Int(t.x)], b = mesh.positions[Int(t.y)], c = mesh.positions[Int(t.z)]
            let pa = SIMD2((a.x - ox) * inv, (a.z - oz) * inv), pb = SIMD2((b.x - ox) * inv, (b.z - oz) * inv), pc = SIMD2((c.x - ox) * inv, (c.z - oz) * inv)
            let x0 = max(0, Int(min(pa.x, pb.x, pc.x).rounded(.down))), x1 = min(n - 1, Int(max(pa.x, pb.x, pc.x).rounded(.up)))
            let y0 = max(0, Int(min(pa.y, pb.y, pc.y).rounded(.down))), y1 = min(n - 1, Int(max(pa.y, pb.y, pc.y).rounded(.up)))
            if x0 > x1 || y0 > y1 { continue }
            let area = (pb.x - pa.x) * (pc.y - pa.y) - (pb.y - pa.y) * (pc.x - pa.x)
            if abs(area) < 1e-6 {
                // 立着的三角形（投影成一条线）：把三个角涂上就够了，旁边的三角形会把面盖满。
                for p in [pa, pb, pc] where p.x >= 0 && p.y >= 0 && p.x < Float(n) && p.y < Float(n) { cover[Int(p.y) * n + Int(p.x)] = 1 }
                continue
            }
            for y in y0...y1 {
                for x in x0...x1 {
                    let q = SIMD2(Float(x) + 0.5, Float(y) + 0.5)
                    let w0 = (pb.x - q.x) * (pc.y - q.y) - (pb.y - q.y) * (pc.x - q.x)
                    let w1 = (pc.x - q.x) * (pa.y - q.y) - (pc.y - q.y) * (pa.x - q.x)
                    let w2 = (pa.x - q.x) * (pb.y - q.y) - (pa.y - q.y) * (pb.x - q.x)
                    if (w0 >= 0 && w1 >= 0 && w2 >= 0) || (w0 <= 0 && w1 <= 0 && w2 <= 0) { cover[y * n + x] = 1 }
                }
            }
        }
        // 到投影的距离（格数，两遍扫的近似欧氏距离）。
        let far = Float(n * 2)
        var d = [Float](repeating: far, count: n * n)
        for i in 0..<n * n where cover[i] == 1 { d[i] = 0 }
        let diag: Float = 1.414
        for y in 0..<n {
            for x in 0..<n {
                let i = y * n + x
                var v = d[i]
                if x > 0 { v = min(v, d[i - 1] + 1) }
                if y > 0 { v = min(v, d[i - n] + 1); if x > 0 { v = min(v, d[i - n - 1] + diag) }; if x < n - 1 { v = min(v, d[i - n + 1] + diag) } }
                d[i] = v
            }
        }
        for y in stride(from: n - 1, through: 0, by: -1) {
            for x in stride(from: n - 1, through: 0, by: -1) {
                let i = y * n + x
                var v = d[i]
                if x < n - 1 { v = min(v, d[i + 1] + 1) }
                if y < n - 1 { v = min(v, d[i + n] + 1); if x < n - 1 { v = min(v, d[i + n + 1] + diag) }; if x > 0 { v = min(v, d[i + n - 1] + diag) } }
                d[i] = v
            }
        }
        // 投影放大 1.2 厘米 × 尺度（和手机模型的脚印一样往外放一圈）；原来的洞只留离投影 8 厘米 × 尺度以内的（影子）。
        let grow = 0.012 * region.scale * inv, keep = 0.08 * region.scale * inv
        // 原来的洞里拍到了的地面：颜色和附近的地面一样就还回去用真纹理（手机模型比车胖一圈，那一圈本来拍得好好的，
        // 补成糊的反而成了车四周一圈糊斑）。偏暗（影子）、偏色（车漆投到地上）的才留在洞里。
        // 先糊一下再比，碎石一颗颗的明暗不算。参照 = 脚印外面一圈（keep～2·keep）拍到的地面的中位数。
        let soft = Self.boxBlur(raw, n, radius: 3)
        func lum(_ c: V3) -> Float { 0.299 * c.x + 0.587 * c.y + 0.114 * c.z }
        var refs: [V3] = []
        for i in 0..<n * n where seen[i] == 1 && hole[i] == 0 && d[i] > keep && d[i] <= 2 * keep { refs.append(soft[i]) }
        var ref: V3?
        if refs.count >= 200 {
            func median(_ k: Int) -> Float { let v = refs.map { $0[k] }.sorted(); return v[v.count / 2] }
            ref = V3(median(0), median(1), median(2))
        }
        func odd(_ i: Int) -> Bool {
            guard let ref else { return true }
            let c = soft[i], l = lum(c), lr = max(lum(ref), 1e-3)
            if l < 0.85 * lr || l > 1.3 * lr { return true }
            return simd_length(c / max(l, 1e-3) - ref / lr) > 0.12
        }
        var hole2 = hole
        var before = 0, after = 0, back = 0
        for i in 0..<n * n {
            if hole[i] == tag { before += 1 }
            if hole2[i] == tag && d[i] > keep { hole2[i] = 0 }
            if hole2[i] == tag && d[i] > grow && seen[i] == 1 { hole2[i] = 255 }   // 待定：拍到了，看颜色
            if d[i] <= grow && (hole2[i] == 0 || hole2[i] == tag) { hole2[i] = tag }
        }
        // 待定的格子：从洞往外一格一格长，只经过「颜色不对」的格子（影子、车漆贴着车，连成一片）；长不到的还回去。
        var stack: [Int] = []
        for i in 0..<n * n where hole2[i] == tag { stack.append(i) }
        while let i = stack.popLast() {
            let x = i % n, y = i / n
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let a = x + dx, b = y + dy
                guard a >= 0, b >= 0, a < n, b < n else { continue }
                let j = b * n + a
                if hole2[j] == 255, odd(j) { hole2[j] = tag; stack.append(j) }
            }
        }
        for i in 0..<n * n {
            if hole2[i] == 255 { hole2[i] = 0; back += 1 }
            if hole2[i] == tag { after += 1 }
        }
        let out = TableMap(region: region, size: n)
        out.color = raw
        out.seen = seen
        out.hole = hole2
        out.inpaint()
        let m2 = texel * texel
        return (out, String(format: "补地面按照片模型重算：洞 %.1f → %.1f 平方米（拍到了、颜色对的 %.1f 平方米还回去用原样）", Float(before) * m2, Float(after) * m2, Float(back) * m2))
    }

    /// 抄一份（数组写时才真复制）：在主线程抄，后台拿去 `refit`，主线程这边照常换。
    func copy() -> TableMap {
        let o = TableMap(region: region, size: size)
        o.take(self)
        return o
    }

    /// 把另一份（`refit` 出来的）桌面换进来。在主线程调，之后叫 `Play.tableChanged()`。
    func take(_ o: TableMap) {
        color = o.color
        seen = o.seen
        hole = o.hole
        table = o.table
        raw = o.raw
    }

    func point(_ x: Int, _ y: Int) -> V3 {
        V3(region.center.x - region.half + (Float(x) + 0.5) * texel, region.y, region.center.z - region.half + (Float(y) + 0.5) * texel)
    }

    func coords(_ p: V3) -> (x: Int, y: Int)? {
        let x = Int(((p.x - region.center.x + region.half) / texel).rounded(.down))
        let y = Int(((p.z - region.center.z + region.half) / texel).rounded(.down))
        if x < 0 || y < 0 || x >= size || y >= size { return nil }
        return (x, y)
    }

    /// 双线性取颜色。
    func sample(_ p: V3) -> V3? {
        guard let c = coords(p) else { return nil }
        return color[c.y * size + c.x]
    }

    func project(_ kfs: [Keyframe], wide: [[UInt8]]) {
        let size = self.size
        color.withUnsafeMutableBufferPointer { cp in
            seen.withUnsafeMutableBufferPointer { sp in
                let c = cp, s = sp
                DispatchQueue.concurrentPerform(iterations: size) { y in
                    // 这一格在哪几张照片里、各自的权重（先只算几何，不读图）。
                    var cand = [(k: Int, u: Float, v: Float, z: Float, base: Float)](repeating: (0, 0, 0, 0, 0), count: kfs.count)
                    for x in 0..<size {
                        let p = self.point(x, y)
                        var n = 0
                        var top: Float = 0
                        for (k, kf) in kfs.enumerated() {
                            guard let q = kf.project(p) else { continue }
                            if q.u < 3 || q.v < 3 || q.u >= Float(kf.w - 3) || q.v >= Float(kf.h - 3) { continue }
                            let to = kf.position - p
                            let dist = simd_length(to)
                            let cosv = to.y / max(dist, 1e-4)
                            if cosv < 0.12 { continue }
                            // 正对着、离得近的照片为主；但所有照片都按权重连续地掺进来，照片的边上淡出。
                            // 以前只取最好的一两张：亮面桌子的反光随角度变，哪张最好一换，贴图上就是一道硬边，
                            // 拼出来一块亮一块暗，东西抹掉之后透出来的桌面就是花的。
                            let edge = min(min(q.u, Float(kf.w) - q.u), min(q.v, Float(kf.h) - q.v))
                            let base = cosv * cosv / (dist * dist) * smoothstep(3, 3 + 0.1 * Float(kf.w), edge)
                            if base <= 0 { continue }
                            cand[n] = (k, q.u, q.v, q.z, base)
                            n += 1
                            top = max(top, base)
                        }
                        if n == 0 { continue }
                        var sum = V3(0, 0, 0)
                        var total: Float = 0
                        // 权重是三次方，比最好的那张差到三成以下的照片加起来也不到百分之几：先不读它们的图（照片多了以后这一步最费时间）。
                        // 最好的那几张要是都被挡住了（一张也没用上），再回头用剩下的。
                        for pass in 0..<2 {
                            for i in 0..<n {
                                let e = cand[i]
                                if (e.base >= 0.3 * top) != (pass == 0) { continue }
                                let kf = kfs[e.k]
                                if wide[e.k][Int(e.v) * kf.w + Int(e.u)] > 0 { continue }
                                // 深度对不上的不是桌面：桌子外面（更远的地板），或者被别的东西挡着。
                                // 按高度比（不是按视线上的深度比）：这条视线上实际看到的那一点，离桌面的高度差得不多才算。
                                // 斜着看桌子侧面的时候，深度只差一点点，高度差就明显了。
                                let d = kf.depthAt(e.u, e.v)
                                if d <= 0 || abs(d - e.z) / max(e.z, 1e-3) * abs(kf.position.y - p.y) > 0.012 + 0.012 * e.z { continue }
                                let wgt = e.base * e.base * e.base
                                sum += kf.colorAt(e.u, e.v) * wgt
                                total += wgt
                            }
                            if total > 0 { break }
                        }
                        if total > 0 {
                            c[y * size + x] = sum / total
                            s[y * size + x] = 1
                        }
                    }
                }
            }
        }
    }

    /// 标出每个物体的脚印（它压住的桌面），返回每个物体脚印的半径（米）和中心。
    func markFootprints(_ volume: CoarseVolume) {
        let ids = Set(volume.candidates.map { Int16($0.id) })
        let n = volume.n
        // 每一竖列里有没有这个物体。
        var column = [Int16](repeating: 0, count: n * n)
        for y in 0..<volume.ny {
            for z in 0..<n {
                for x in 0..<n {
                    let l = volume.label[volume.index(x, y, z)]
                    if l != 0, ids.contains(l) { column[z * n + x] = l }
                }
            }
        }
        for y in 0..<size {
            for x in 0..<size {
                let p = point(x, y)
                guard let c = volume.cellOf(V3(p.x, region.y + 0.001, p.z)) else { continue }
                let l = column[c.z * n + c.x]
                if l != 0 { hole[y * size + x] = UInt8(l) }
            }
        }
        // 往外放一圈：轮廓本来就收过一圈，物体实际压住的比雕出来的大一点。
        let grow = Int((0.012 / texel).rounded(.up))
        for _ in 0..<grow {
            var next = hole
            for y in 1..<size - 1 {
                for x in 1..<size - 1 where hole[y * size + x] == 0 {
                    let i = y * size + x
                    let l = max(max(hole[i - 1], hole[i + 1]), max(hole[i - size], hole[i + size]))
                    if l != 0 { next[i] = l }
                }
            }
            hole = next
        }
    }

    /// 找影子：物体脚印旁边、比周围桌面明显暗、而且和脚印连着的一片。
    func markShadows(_ candidates: [Candidate]) {
        func lum(_ c: V3) -> Float { 0.299 * c.x + 0.587 * c.y + 0.114 * c.z }
        for c in candidates {
            // 只从一侧拍到的东西（背景里的杂物）不找影子：它的外形本来就不准，找出来的「影子」多半是一大片别的东西。
            if c.sweep < 60 { continue }
            let id = UInt8(clamping: c.id)
            guard let cc = coords(V3(c.center.x, region.y, c.center.z)) else { continue }
            let footR = max(c.hi.x - c.lo.x, c.hi.z - c.lo.z) / 2
            let reach = min(max(1.4 * c.height, 0.04), 0.3)
            let rIn = Int((footR + reach) / texel), rOut = rIn + Int(0.05 / texel)
            // 参照亮度：再往外一圈的桌面。
            var ring: [Float] = []
            var y = max(1, cc.y - rOut)
            while y < min(size - 1, cc.y + rOut) {
                var x = max(1, cc.x - rOut)
                while x < min(size - 1, cc.x + rOut) {
                    let d2 = (x - cc.x) * (x - cc.x) + (y - cc.y) * (y - cc.y)
                    let i = y * size + x
                    if d2 > rIn * rIn, d2 < rOut * rOut, seen[i] == 1, hole[i] == 0 { ring.append(lum(color[i])) }
                    x += 2
                }
                y += 2
            }
            guard ring.count > 30 else { continue }
            ring.sort()
            let ref = ring[ring.count / 2]
            let x0 = max(1, cc.x - rIn), x1 = min(size - 2, cc.x + rIn), y0 = max(1, cc.y - rIn), y1 = min(size - 2, cc.y + rIn)
            let bw = x1 - x0 + 1, bh = y1 - y0 + 1
            if bw < 4 || bh < 4 { continue }
            var dark = [UInt8](repeating: 0, count: bw * bh)
            for y in y0...y1 {
                for x in x0...x1 {
                    let i = y * size + x
                    let d2 = (x - cc.x) * (x - cc.x) + (y - cc.y) * (y - cc.y)
                    if d2 < rIn * rIn, seen[i] == 1, hole[i] == 0, lum(color[i]) < 0.8 * ref { dark[(y - y0) * bw + x - x0] = 255 }
                }
            }
            // 去掉细线（木板缝之类的），再从脚印边上往外漫：只留和脚印连着的。
            var open = dark
            for _ in 0..<2 { open = Masks.erode(open, w: bw, h: bh) }
            for _ in 0..<2 { open = Masks.dilate(open, w: bw, h: bh) }
            var reached = [UInt8](repeating: 0, count: bw * bh)
            var stack: [Int] = []
            for y in 1..<bh - 1 {
                for x in 1..<bw - 1 where open[y * bw + x] > 0 {
                    // 旁边（隔 1 格或 3 格）是不是这样东西的脚印。东西靠着贴图边的时候，往外数 3 格会数到贴图外面去，要挡住。
                    let gx = x + x0, gy = y + y0
                    var touches = false
                    for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-3, 0), (3, 0), (0, -3), (0, 3)] {
                        let nx = gx + dx, ny = gy + dy
                        if nx >= 0, ny >= 0, nx < size, ny < size, hole[ny * size + nx] == id { touches = true; break }
                    }
                    if touches {
                        reached[y * bw + x] = 255
                        stack.append(y * bw + x)
                    }
                }
            }
            while let i = stack.popLast() {
                let x = i % bw, y = i / bw
                if x < 1 || y < 1 || x >= bw - 1 || y >= bh - 1 { continue }
                for j in [i - 1, i + 1, i - bw, i + bw] where open[j] > 0 && reached[j] == 0 {
                    reached[j] = 255
                    stack.append(j)
                }
            }
            // 影子的边是虚的（几盏灯一起照的时候尤其宽）：从认准的影子出发，顺着「还是偏暗」的地方再往外漫最多 5 厘米。
            // 不这样的话洞边上留着一圈半影，补洞是拿洞边的颜色往里抹的，补出来就是一片灰。
            var soft = [UInt8](repeating: 0, count: bw * bh)
            for y in y0...y1 {
                for x in x0...x1 {
                    let i = y * size + x
                    if seen[i] == 1, hole[i] == 0, lum(color[i]) < 0.94 * ref { soft[(y - y0) * bw + x - x0] = 255 }
                }
            }
            for _ in 0..<Int((0.05 / texel).rounded(.up)) {
                let grown = Masks.dilate(reached, w: bw, h: bh)
                var changed = false
                for i in 0..<bw * bh where grown[i] > 0 && reached[i] == 0 && soft[i] > 0 { reached[i] = 255; changed = true }
                if !changed { break }
            }
            for _ in 0..<Int((0.008 / texel).rounded(.up)) { reached = Masks.dilate(reached, w: bw, h: bh) }
            var added = 0
            for y in 0..<bh {
                for x in 0..<bw where reached[y * bw + x] > 0 {
                    let gi = (y + y0) * size + x + x0
                    if hole[gi] == 0 { hole[gi] = id; added += 1 }
                }
            }
            log("影子 物体\(c.id) \(added) 格（参照亮度 \(String(format: "%.2f", ref))）")
        }
    }

    /// 补洞。先用「推-拉」把洞外面的颜色平滑地漫进来（大的明暗对得上），再从旁边搬一块桌面的纹理细节叠上去
    /// （木纹之类的才接得上，不然补出来是一块糊的）。
    func inpaint() {
        let n = size
        // 大件（车）：补洞之前的颜色留一份。洞是按手机自己的模型定的，换上照片模型以后要按它的真实大小重新补（见 `refit`）。
        if region.big && raw == nil { raw = color }
        // 哪些是可靠的桌面像素。
        var known = [UInt8](repeating: 0, count: n * n)
        for i in 0..<n * n where seen[i] == 1 && hole[i] == 0 { known[i] = 1 }
        let fill = PullPush.fill(color, known: known, size: n)
        // 桌面的范围：拍到的，加上洞。离拍到的桌面很远的地方不算桌面。
        for i in 0..<n * n { table[i] = (seen[i] == 1 || hole[i] != 0) ? 1 : 0 }
        // 往里收一圈（1.5 厘米）：桌子边上那一条容易把桌子侧面的颜色算成桌面，宁可不要。
        let shrink = Int((0.015 / texel).rounded())
        var tmp = table
        for y in 0..<n {
            for x in 0..<n where table[y * n + x] == 1 {
                if x < shrink || x >= n - shrink { continue }
                var ok = true
                var k = -shrink
                while k <= shrink { if table[y * n + x + k] == 0 { ok = false; break }; k += 1 }
                if !ok { tmp[y * n + x] = 0 }
            }
        }
        var out = tmp
        for y in shrink..<n - shrink {
            for x in 0..<n where tmp[y * n + x] == 1 {
                var ok = true
                var k = -shrink
                while k <= shrink { if tmp[(y + k) * n + x] == 0 { ok = false; break }; k += 1 }
                if !ok { out[y * n + x] = 0 }
            }
        }
        table = out
        var filled = color
        for i in 0..<n * n where known[i] == 0 { filled[i] = fill[i] }
        // 低频：把「洞已经抹平」的图再糊一下，细节 = 原图 - 低频。
        let low = Self.boxBlur(filled, n, radius: 7)
        var ids = Set<UInt8>()
        for v in hole where v != 0 { ids.insert(v) }
        for id in ids {
            var lo = SIMD2<Int>(n, n), hi = SIMD2<Int>(0, 0)
            for y in 0..<n { for x in 0..<n where hole[y * n + x] == id {
                lo = SIMD2(min(lo.x, x), min(lo.y, y)); hi = SIMD2(max(hi.x, x), max(hi.y, y))
            } }
            if hi.x < lo.x { continue }
            let ext = max(hi.x - lo.x, hi.y - lo.y) + 1
            // 候选的平移：16 个方向，几种距离。挑一个「洞里每个点平移过去都是可靠的桌面」而且「洞边一圈平移前后最像」的。
            // 洞里的一点平移 1…steps 次，第一次落在可靠桌面上的那个位置（都落不到是 -1）。
            func source(_ x: Int, _ y: Int, _ dx: Int, _ dy: Int, _ steps: Int) -> Int {
                var sx = x, sy = y
                for _ in 0..<steps {
                    sx += dx; sy += dy
                    if sx < 0 || sy < 0 || sx >= n || sy >= n { return -1 }
                    if known[sy * n + sx] == 1 { return sy * n + sx }
                }
                return -1
            }
            var best: (dx: Int, dy: Int, cost: Float, steps: Int)?
            // 先试整块搬（平移一次就出洞）。洞太大、贴图里放不下一整块的时候（地上的大件），
            // 改成小步子、一截一截地搬：每个点顺着同一个方向走，走到第一块可靠的地面为止，纹理会重复，但比一片糊的强。
            for (mults, steps) in [([1.15, 1.5, 2.0], 1), ([0.25, 0.4, 0.6], 4)] as [([Float], Int)] where best == nil {
                for dirIndex in 0..<16 {
                    let ang = Float(dirIndex) / 16 * 2 * .pi
                    for mult in mults {
                        let dist = Float(ext) * mult + 10
                        let dx = Int((cos(ang) * dist).rounded()), dy = Int((sin(ang) * dist).rounded())
                        var ok = 0, total = 0
                        var cost: Float = 0
                        var ringCount: Float = 0
                        var busy: Float = 0
                        var y = lo.y - 6
                        while y <= hi.y + 6 {
                            var x = lo.x - 6
                            while x <= hi.x + 6 {
                                if x >= 0, y >= 0, x < n, y < n {
                                    let i = y * n + x
                                    if hole[i] == id {
                                        total += 1
                                        let j = source(x, y, dx, dy, steps)
                                        if j >= 0 {
                                            ok += 1
                                            busy += simd_length_squared(color[j] - low[j])
                                        }
                                    } else if known[i] == 1 {
                                        let sx = x + dx, sy = y + dy
                                        if sx >= 0, sy >= 0, sx < n, sy < n, known[sy * n + sx] == 1 {
                                            // 洞边上的可靠像素：比细节像不像。
                                            let a = color[i] - low[i], b = color[sy * n + sx] - low[sy * n + sx]
                                            cost += simd_length_squared(a - b)
                                            ringCount += 1
                                        }
                                    }
                                }
                                x += 2
                            }
                            y += 2
                        }
                        if total == 0 || ok * 100 < total * 96 || ringCount < 8 { continue }
                        // 要搬的那一块本身越「素」越好：上面躺着别的东西（一张纸、一双筷子）的话，会把它也搬进洞里。
                        let c = cost / ringCount + busy / Float(max(ok, 1))
                        if best == nil || c < best!.cost { best = (dx, dy, c, steps) }
                    }
                }
            }
            // 哪个方向都搬不成（洞比周围拍到的地面还宽：车底下那一片）：找一块拍到的、离洞最近的干净地面当花砖，
            // 镜像着铺满整个洞。花纹会重复，但地面多半是碎石、沥青、地砖这种，比一片糊的强得多。
            var tile: (x: Int, y: Int, side: Int)?
            if best == nil, !Args.flag("-noTile") {
                var integral = [Int32](repeating: 0, count: (n + 1) * (n + 1))
                for y in 0..<n {
                    var row: Int32 = 0
                    for x in 0..<n {
                        row += Int32(known[y * n + x])
                        integral[(y + 1) * (n + 1) + x + 1] = integral[y * (n + 1) + x + 1] + row
                    }
                }
                let cx = (lo.x + hi.x) / 2, cy = (lo.y + hi.y) / 2
                for side in [128, 96, 64, 48, 32] where tile == nil {
                    var bestD = Int.max
                    var y = 0
                    while y + side <= n {
                        var x = 0
                        while x + side <= n {
                            let sum = integral[(y + side) * (n + 1) + x + side] - integral[y * (n + 1) + x + side]
                                - integral[(y + side) * (n + 1) + x] + integral[y * (n + 1) + x]
                            if Int(sum) == side * side {
                                let d = (x + side / 2 - cx) * (x + side / 2 - cx) + (y + side / 2 - cy) * (y + side / 2 - cy)
                                if d < bestD { bestD = d; tile = (x, y, side) }
                            }
                            x += side / 4
                        }
                        y += side / 4
                    }
                }
            }
            func tiled(_ x: Int, _ y: Int) -> Int {
                guard let t = tile else { return -1 }
                func fold(_ v: Int) -> Int { let m = ((v % (2 * t.side)) + 2 * t.side) % (2 * t.side); return m < t.side ? m : 2 * t.side - 1 - m }
                return (t.y + fold(y - lo.y)) * n + t.x + fold(x - lo.x)
            }
            // 洞边一圈的细节有多大（九成的点都不超过的值）：搬来的细节超过它两倍的，是别的东西（字、边、污渍），不要。
            var rim: [Float] = []
            var ry = max(0, lo.y - 6)
            while ry <= min(n - 1, hi.y + 6) {
                var rx = max(0, lo.x - 6)
                while rx <= min(n - 1, hi.x + 6) {
                    let i = ry * n + rx
                    if known[i] == 1 { rim.append(simd_length(color[i] - low[i])) }
                    rx += 2
                }
                ry += 2
            }
            rim.sort()
            let limit = rim.isEmpty ? 0 : 2 * rim[rim.count * 9 / 10] + 0.004
            for y in lo.y...hi.y {
                for x in lo.x...hi.x where hole[y * n + x] == id {
                    let i = y * n + x
                    var c = fill[i]
                    if let b = best {
                        let j = source(x, y, b.dx, b.dy, b.steps)
                        if j >= 0 {
                            let detail = color[j] - low[j]
                            if simd_length(detail) <= limit { c += detail }
                        }
                    } else if tile != nil {
                        let j = tiled(x, y)
                        let detail = color[j] - low[j]
                        if simd_length(detail) <= limit { c += detail }
                    }
                    filled[i] = c
                }
            }
            log("补洞 物体\(id) \(hi.x - lo.x + 1)×\(hi.y - lo.y + 1) 格，纹理从 \(best.map { "(\($0.dx), \($0.dy))" + ($0.steps > 1 ? " 一截一截" : "") } ?? tile.map { "一块 \($0.side) 格见方的地面（\($0.x), \($0.y)）铺" } ?? "无") 搬")
        }
        color = filled
    }

    static func boxBlur(_ src: [V3], _ n: Int, radius r: Int) -> [V3] {
        var tmp = src, out = src
        let inv = 1 / Float(2 * r + 1)
        for y in 0..<n {
            var acc = V3(0, 0, 0)
            for x in -r...r { acc += src[y * n + min(max(x, 0), n - 1)] }
            for x in 0..<n {
                tmp[y * n + x] = acc * inv
                acc += src[y * n + min(x + r + 1, n - 1)] - src[y * n + max(x - r, 0)]
            }
        }
        for x in 0..<n {
            var acc = V3(0, 0, 0)
            for y in -r...r { acc += tmp[min(max(y, 0), n - 1) * n + x] }
            for y in 0..<n {
                out[y * n + x] = acc * inv
                acc += tmp[min(y + r + 1, n - 1) * n + x] - tmp[max(y - r, 0) * n + x]
            }
        }
        return out
    }

    /// 整张桌面贴图。A = 是不是桌面。
    func bitmap() -> Bitmap {
        var b = Bitmap(w: size, h: size)
        for y in 0..<size {
            for x in 0..<size {
                let i = y * size + x
                b.set(x, y, color[i], alpha: table[i] == 1 ? 255 : 0)
            }
        }
        return b
    }

    /// 发给电脑补的图：整张桌面，洞（脚印 + 影子）的地方 alpha = 0。
    func holeImage() -> Bitmap {
        var b = Bitmap(w: size, h: size)
        for y in 0..<size {
            for x in 0..<size {
                let i = y * size + x
                b.set(x, y, color[i], alpha: hole[i] != 0 ? 0 : 255)
            }
        }
        return b
    }

    /// 换上别处补好的桌面（电脑上的大模型，或者本机的小模型）。只动洞和洞边上一圈，别的地方保持拍到的样子。
    @discardableResult
    func apply(filled b: Bitmap, margin: Int = 18) -> Bool {
        guard b.w == size, b.h == size else { return false }
        let n = size
        // 保险：大模型偶尔会在洞里「摆」一件东西或者画一片影子。糊掉细节之后跟本机补的比，
        // 大块的颜色差得多就说明它画了不该有的东西，这次不用。
        var theirs = [V3](repeating: V3(0, 0, 0), count: n * n)
        for y in 0..<n { for x in 0..<n { theirs[y * n + x] = b.get(x, y) } }
        let lowA = Self.boxBlur(color, n, radius: 8), lowB = Self.boxBlur(theirs, n, radius: 8)
        var diff: Float = 0, worst: Float = 0, cnt: Float = 0
        for i in 0..<n * n where hole[i] != 0 {
            let d = simd_reduce_max(simd_abs(lowA[i] - lowB[i]))
            diff += d; worst = max(worst, d); cnt += 1
        }
        if cnt > 0, diff / cnt > 0.06 || worst > 0.3 {
            log(String(format: "电脑补的桌面跟本机的差太多（平均 %.0f、最大 %.0f /255），不用", diff / cnt * 255, worst * 255))
            return false
        }
        // 洞往外放 margin 格。
        var near = [UInt8](repeating: 0, count: n * n)
        for y in 0..<n {
            var last = -1_000_000
            for x in 0..<n { if hole[y * n + x] != 0 { last = x }; if x - last <= margin { near[y * n + x] = 1 } }
            last = 1_000_000
            for x in stride(from: n - 1, through: 0, by: -1) { if hole[y * n + x] != 0 { last = x }; if last - x <= margin { near[y * n + x] = 1 } }
        }
        var out = near
        for x in 0..<n {
            var last = -1_000_000
            for y in 0..<n { if near[y * n + x] != 0 { last = y }; if y - last <= margin { out[y * n + x] = 1 } }
            last = 1_000_000
            for y in stride(from: n - 1, through: 0, by: -1) { if near[y * n + x] != 0 { last = y }; if last - y <= margin { out[y * n + x] = 1 } }
        }
        for y in 0..<n { for x in 0..<n where out[y * n + x] == 1 { color[y * n + x] = theirs[y * n + x] } }
        return true
    }

    /// 某个物体的「地面补丁」：它的洞（脚印 + 影子）那一块桌面，边上淡出。返回图和它在世界里的中心、边长。
    /// 某样东西的洞周围一圈可靠的桌面点（世界坐标 + 线性颜色），最多三百来个。玩的时候拿它们量「现在这一圈比扫描时亮多少」。
    func ringSamples(for id: Int) -> [(p: V3, ref: V3)] {
        let n = size
        var lo = SIMD2<Int>(n, n), hi = SIMD2<Int>(0, 0)
        for y in 0..<n { for x in 0..<n where hole[y * n + x] == UInt8(id) {
            lo = SIMD2(min(lo.x, x), min(lo.y, y)); hi = SIMD2(max(hi.x, x), max(hi.y, y))
        } }
        if hi.x < lo.x { return [] }
        func lin(_ c: Float) -> Float { c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4) }
        // 洞的外接框往外放一圈（框的四分之一，至少 6 厘米），框里不是洞的可靠桌面都算。
        let band = max(Int((0.06 / texel).rounded()), max(hi.x - lo.x, hi.y - lo.y) / 4)
        let x0 = max(0, lo.x - band), x1 = min(n - 1, hi.x + band), y0 = max(0, lo.y - band), y1 = min(n - 1, hi.y + band)
        let step = max(2, Int((Float((x1 - x0) * (y1 - y0)) / 600).squareRoot()))
        var out: [(p: V3, ref: V3)] = []
        var y = y0
        while y <= y1 {
            var x = x0
            while x <= x1 {
                let i = y * n + x
                if seen[i] > 0, table[i] == 1, hole[i] == 0 {
                    let c = color[i]
                    out.append((point(x, y), V3(lin(c.x), lin(c.y), lin(c.z))))
                }
                x += step
            }
            y += step
        }
        return out
    }

    func groundPatch(for id: Int) -> (bitmap: Bitmap, center: V3, side: Float)? {
        let n = size
        var lo = SIMD2<Int>(n, n), hi = SIMD2<Int>(0, 0)
        for y in 0..<n { for x in 0..<n where hole[y * n + x] == UInt8(id) {
            lo = SIMD2(min(lo.x, x), min(lo.y, y)); hi = SIMD2(max(hi.x, x), max(hi.y, y))
        } }
        if hi.x < lo.x { return nil }
        // 边上淡出的宽度：桌上的小东西 2 厘米，大件按比例加宽。
        let feather = Int((0.02 * region.scale / texel).rounded(.up))
        let cx = (lo.x + hi.x) / 2, cy = (lo.y + hi.y) / 2
        let half = max(hi.x - lo.x, hi.y - lo.y) / 2 + feather + 3
        let side = 2 * half
        // 到洞的距离（格数），用来算淡出。
        var dist = [Int](repeating: feather + 1, count: side * side)
        for y in 0..<side {
            for x in 0..<side {
                let gx = cx - half + x, gy = cy - half + y
                if gx >= 0, gy >= 0, gx < n, gy < n, hole[gy * n + gx] == UInt8(id) { dist[y * side + x] = 0 }
            }
        }
        for step in 1...feather {
            var next = dist
            for y in 1..<side - 1 {
                for x in 1..<side - 1 where dist[y * side + x] > step {
                    let i = y * side + x
                    if dist[i - 1] == step - 1 || dist[i + 1] == step - 1 || dist[i - side] == step - 1 || dist[i + side] == step - 1 { next[i] = step }
                }
            }
            dist = next
        }
        // 输出不用那么细：最多 512 见方（以前是 256，大件的地面补丁有一米来宽，256 格看得出一格一格的锯齿）。
        let outSize = min(512, side)
        var b = Bitmap(w: outSize, h: outSize)
        for y in 0..<outSize {
            for x in 0..<outSize {
                let sx = min(side - 1, x * side / outSize), sy = min(side - 1, y * side / outSize)
                let gx = min(max(cx - half + sx, 0), n - 1), gy = min(max(cy - half + sy, 0), n - 1)
                let a = 1 - smoothstep(0, Float(feather), Float(dist[sy * side + sx]))
                b.set(x, y, color[gy * n + gx], alpha: UInt8(a * 255))
            }
        }
        let center = point(cx, cy)
        return (b, center, Float(side) * texel)
    }
}

/// 「推-拉」补洞：一层层缩小（只累加已知的像素），再一层层放大回来，缺的地方用更粗一层的值。
enum PullPush {
    static func fill(_ color: [V3], known: [UInt8], size n: Int) -> [V3] {
        var levelsC: [[V3]] = [], levelsW: [[Float]] = [], sizes: [Int] = []
        var c = [V3](repeating: V3(0, 0, 0), count: n * n), w = [Float](repeating: 0, count: n * n)
        for i in 0..<n * n where known[i] == 1 { c[i] = color[i]; w[i] = 1 }
        var s = n
        levelsC.append(c); levelsW.append(w); sizes.append(s)
        while s > 2 {
            let h = s / 2
            var nc = [V3](repeating: V3(0, 0, 0), count: h * h), nw = [Float](repeating: 0, count: h * h)
            for y in 0..<h {
                for x in 0..<h {
                    var sc = V3(0, 0, 0)
                    var sw: Float = 0
                    for dy in 0..<2 { for dx in 0..<2 {
                        let i = (y * 2 + dy) * s + x * 2 + dx
                        sc += levelsC.last![i] * levelsW.last![i]
                        sw += levelsW.last![i]
                    } }
                    if sw > 0 { nc[y * h + x] = sc / sw; nw[y * h + x] = min(1, sw) }
                }
            }
            levelsC.append(nc); levelsW.append(nw); sizes.append(h)
            s = h
        }
        // 最粗的一层还有空的话，用全图平均。
        var mean = V3(0, 0, 0)
        var mw: Float = 0
        for i in 0..<levelsC.last!.count { mean += levelsC.last![i] * levelsW.last![i]; mw += levelsW.last![i] }
        mean = mw > 0 ? mean / mw : V3(0.5, 0.5, 0.5)
        var up = levelsC.last!
        for i in 0..<up.count where levelsW.last![i] <= 0 { up[i] = mean }
        for level in stride(from: levelsC.count - 2, through: 0, by: -1) {
            let s = sizes[level], h = sizes[level + 1]
            var out = levelsC[level]
            let wl = levelsW[level]
            for y in 0..<s {
                let fy = (Float(y) + 0.5) / 2 - 0.5
                let y0 = max(0, min(h - 1, Int(fy.rounded(.down)))), y1 = min(h - 1, y0 + 1)
                let ty = clamp01(fy - Float(y0))
                for x in 0..<s {
                    let i = y * s + x
                    if wl[i] >= 1 { continue }
                    let fx = (Float(x) + 0.5) / 2 - 0.5
                    let x0 = max(0, min(h - 1, Int(fx.rounded(.down)))), x1 = min(h - 1, x0 + 1)
                    let tx = clamp01(fx - Float(x0))
                    let coarse = (up[y0 * h + x0] * (1 - tx) + up[y0 * h + x1] * tx) * (1 - ty)
                        + (up[y1 * h + x0] * (1 - tx) + up[y1 * h + x1] * tx) * ty
                    out[i] = out[i] * wl[i] + coarse * (1 - wl[i])
                }
            }
            up = out
        }
        return up
    }
}

// MARK: - 背景

/// 桌子以外的背景：以桌面上方一点为中心的一张全景图（等距柱状）。补丁上的视线落不到桌面时查它。
enum Panorama {
    static let width = 1024
    static let height = 512
    /// 距离存在 A 里：0…1 对应 0…这么多米。
    static let maxDistance: Float = 8

    static func build(_ kfs: [Keyframe], region: Region) -> (bitmap: Bitmap, radius: Float) {
        let w = width, h = height
        let center = region.center + V3(0, 0.15, 0)
        var sum = [V3](repeating: V3(0, 0, 0), count: w * h)
        var cnt = [Float](repeating: 0, count: w * h)
        var far = [Float](repeating: 0, count: w * h)
        var dists: [Float] = []
        for kf in kfs {
            let o = kf.position
            var v = 2
            while v < kf.h - 2 {
                var u = 2
                while u < kf.w - 2 {
                    if kf.mask[v * kf.w + u] == 0 {
                        var z = kf.depthAt(Float(u) + 0.5, Float(v) + 0.5)
                        if z <= 0 { z = 3 }
                        let p = o + kf.lens.ray(Float(u) + 0.5, Float(v) + 0.5) * z
                        let d = p - center
                        let len = simd_length(d)
                        // 桌子本身不进背景：桌面另有一张贴图，背景里要的是桌子挡住的地板和墙。
                        let onTable = abs(p.x - region.center.x) < region.half && abs(p.z - region.center.z) < region.half
                            && p.y > region.y - 0.12 && p.y < region.y + 0.02
                        if len > 0.25 && !onTable {
                            let q = d / len
                            let px = Int((atan2(q.x, -q.z) / (2 * .pi) + 0.5) * Float(w)) % w
                            let py = min(h - 1, Int(acos(min(1, max(-1, q.y))) / .pi * Float(h)))
                            let i = py * w + max(0, px)
                            sum[i] += kf.colorAt(Float(u) + 0.5, Float(v) + 0.5)
                            cnt[i] += 1
                            far[i] += len
                            if len > 0.9, dists.count < 200_000 { dists.append(len) }
                        }
                    }
                    u += 2
                }
                v += 2
            }
        }
        dists.sort()
        let radius = dists.isEmpty ? 2 : min(max(dists[dists.count / 2], 1), 6)
        // 全景图不是正方形：补成 1024×1024 的两半分别补洞太麻烦，直接按 1024 见方、上下各重复一次来做推-拉。
        // 第二份放每个方向上的东西离中心多远（着色器按它修正视差：背景不是都在同一个球面上）。
        var sq = [V3](repeating: V3(0, 0, 0), count: w * w)
        var sqFar = [V3](repeating: V3(0, 0, 0), count: w * w)
        var known = [UInt8](repeating: 0, count: w * w)
        for y in 0..<w {
            let sy = y / 2
            for x in 0..<w {
                let i = sy * w + x
                if cnt[i] > 0 {
                    sq[y * w + x] = sum[i] / cnt[i]
                    sqFar[y * w + x] = V3(repeating: far[i] / cnt[i])
                    known[y * w + x] = 1
                }
            }
        }
        let filled = PullPush.fill(sq, known: known, size: w)
        let filledFar = PullPush.fill(sqFar, known: known, size: w)
        var b = Bitmap(w: w, h: h)
        for y in 0..<h {
            for x in 0..<w {
                let i = (y * 2) * w + x
                b.set(x, y, filled[i], alpha: UInt8(min(max(filledFar[i].x / Panorama.maxDistance, 0), 1) * 255))
            }
        }
        return (b, radius)
    }
}
