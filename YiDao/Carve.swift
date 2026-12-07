import Foundation
import simd

/// 扫描的范围：桌面上以 `center` 为中心、边长 2×half 的一块正方形，往上 `height` 米。
struct Region {
    var center: V3
    var half: Float
    var height: Float = 0.42
    /// 这次扫的东西比「桌上的小东西」大几倍（1 = 桌面上半米远拍的；地上的大件离得远，范围和格子都跟着放大）。
    var scale: Float = 1
    var y: Float { center.y }
    /// 用户能定的最大范围（8 米见方、高 3.4 米：一辆车连周围一圈）。
    static let maxScale: Float = 8
    /// 大件（用户定的范围超过 3 米：车这种）。人是贴着它绕着拍的，没有一张照片拍得全，
    /// 「拿整样东西的轮廓去雕」那套不管用了，建模改成以深度为主（见 `CoarseVolume.voteBig`）。`-noBig YES` 关掉对照。
    var big: Bool { scale > 3 && !Args.flag("-noBig") }

    /// 按拍的时候离扫描中心多远来定：拍摄距离的中位数 0.7 米以内算 1 倍，再远按比例放大，最多 3 倍。
    /// 人拍东西会自己站到「能把它装进画面」的距离，所以距离就是大小的线索。
    /// `chosen`：扫之前用户自己定的范围（边长几米就是几倍），定了就听它的，最大 `maxScale`。
    static func scale(for kfs: [Keyframe], center: V3, chosen: Float? = nil) -> Float {
        if let s = Args.float("-regionScale") { return s }
        if let chosen { return min(max(chosen, 1), maxScale) }
        let d = kfs.map { simd_length($0.position - center) }.sorted()
        guard !d.isEmpty else { return 1 }
        return min(max(d[d.count / 2] / 0.7, 1), 3)
    }
}

/// 桌上的一样东西（候选）：粗体素里的一个连通块。
struct Candidate {
    var id: Int
    var lo: V3
    var hi: V3
    var voxels: Int
    var center: V3 { (lo + hi) / 2 }
    var height: Float { hi.y - lo.y }
    /// 包围球半径（高亮、点选用）。
    var radius: Float { simd_length(hi - lo) / 2 }
    /// 被多少张照片完整拍到，这些照片绕着它转了多大一圈（度）。
    var views = 0
    var sweep: Float = 0
}

/// 第一遍：每张关键帧里哪些像素是「桌面以上的东西」。
enum Masks {
    /// `oracle`：模拟器里直接用标准答案（验证后面的步骤时把这一步的误差拿掉）。
    static func compute(_ kfs: inout [Keyframe], region: Region, oracle: Bool) {
        let n = kfs.count
        var out = [(mask: [UInt8], detail: [UInt8])](repeating: ([], []), count: n)
        let src = kfs
        out.withUnsafeMutableBufferPointer { op in
            let o = op
            DispatchQueue.concurrentPerform(iterations: n) { i in
                let m = one(src[i], region: region, oracle: oracle)
                o[i] = (m, oracle ? [] : detailMask(src[i], base: m))
            }
        }
        for i in 0..<n {
            kfs[i].mask = out[i].mask
            kfs[i].detail?.mask = out[i].detail
        }
    }

    /// 特写上的前景：先把照片上的前景放大过来，再拿特写自己的抠图描边（主物件在特写里占的像素多，边准得多）。
    /// 特写上没抠出东西的返回空的（那就还用照片上的）。
    private static func detailMask(_ kf: Keyframe, base: [UInt8]) -> [UInt8] {
        guard let d = kf.detail, d.subject.count == d.w * d.h else { return [] }
        var probe = kf
        probe.detail = nil
        probe.mask = base
        var m = [UInt8](repeating: 0, count: d.w * d.h)
        for v in 0..<d.h {
            for u in 0..<d.w {
                let ku = d.x + (Float(u) + 0.5) / d.k, kv = d.y + (Float(v) + 0.5) / d.k
                if ku < 1 || kv < 1 || ku > Float(kf.w - 1) || kv > Float(kf.h - 1) { continue }
                if probe.maskAt(ku, kv) >= 0.5 { m[v * d.w + u] = 255 }
            }
        }
        guard merge(&m, subject: d.subject, w: d.w, h: d.h, ring: Int((Float(max(4, kf.w / 120)) * d.k).rounded(.up))) else { return [] }
        return m
    }

    private static func one(_ kf: Keyframe, region: Region, oracle: Bool) -> [UInt8] {
        let w = kf.w, h = kf.h
        var m = [UInt8](repeating: 0, count: w * h)
        if oracle, let t = kf.truth, t.w % w == 0, t.h == h * (t.w / w) {
            let r = t.w / w
            for v in 0..<h { for u in 0..<w where t.ids[(v * r + r / 2) * t.w + u * r + r / 2] >= 2 { m[v * w + u] = 255 } }
            return m
        }
        let o = kf.position
        // 用户定的大范围（> 3 米：车这种）：
        // · 地面不是一张平面（车道有坡、有接缝），「比地面高一厘米多」的门槛太紧，一条条地面会被当成东西 → 门槛跟着范围放大。
        // · 没有激光雷达时深度是估的，贴着车身拍的特写里尤其离谱：房子、树、连天空都被估到范围里面来，成了「前景」，
        //   该削的地方（引擎盖上方、车顶两头）就削不掉了。系统抠图在车上很准 → 这张照片里抠图管用的话，只信抠图，
        //   光凭深度说是前景的一律不算（见下面 merge 的 far）；抠图没认出东西的照片照旧。
        let big = region.big && !Args.flag("-noBigMask")
        let lift: Float = 0.012 * (big ? region.scale - 2 : 1)
        var far = [Bool](repeating: false, count: big ? w * h : 0)
        for v in 0..<h {
            for u in 0..<w {
                let z = kf.depthAt(Float(u) + 0.5, Float(v) + 0.5)
                if z <= 0 { continue }
                let p = o + kf.lens.ray(Float(u) + 0.5, Float(v) + 0.5) * z
                let hgt = p.y - region.y
                // 门槛随距离放宽：远处的深度本来就没那么准。
                if hgt > lift + 0.012 * z, hgt < region.height,
                   abs(p.x - region.center.x) < region.half, abs(p.z - region.center.z) < region.half {
                    m[v * w + u] = 255
                    if big { far[v * w + u] = true }
                }
            }
        }
        // 系统抠图认出了物体的话，拿它的轮廓当边（比深度图的边清楚）：
        // 一个抠出来的物体只要有四成落在深度认出的前景里，就整个算前景；深度前景里没被任何抠图盖到的块照旧保留。
        if !kf.subject.isEmpty { merge(&m, subject: kf.subject, w: w, h: h, far: big ? far : nil) }
        // 去掉零星的点（3×3 里不到 5 个的去掉），再往里收一圈：深度图的边缘是糊的，前景会胖出来一点。
        var t = m
        for v in 1..<h - 1 {
            for u in 1..<w - 1 where m[v * w + u] > 0 {
                var c = 0
                for dv in -1...1 { for du in -1...1 where m[(v + dv) * w + u + du] > 0 { c += 1 } }
                if c < 5 { t[v * w + u] = 0 }
            }
        }
        let shrink = kf.subject.isEmpty ? max(1, w / 640) : 0
        for _ in 0..<shrink { t = erode(t, w: w, h: h) }
        return t
    }

    @discardableResult
    private static func merge(_ m: inout [UInt8], subject: [UInt8], w: Int, h: Int, ring: Int? = nil, far: [Bool]? = nil) -> Bool {
        var total = [Int](repeating: 0, count: 256), hit = [Int](repeating: 0, count: 256)
        for i in 0..<w * h where subject[i] > 0 {
            total[Int(subject[i])] += 1
            if m[i] > 0 { hit[Int(subject[i])] += 1 }
        }
        var accept = [Bool](repeating: false, count: 256)
        for k in 1..<256 where total[k] > 40 && hit[k] * 10 >= total[k] * 4 { accept[k] = true }
        guard accept.contains(true) else { return false }
        // 被接受的抠图：轮廓以它为准（它盖到的地方是前景；深度前景里紧挨着它、但在它外面的那一圈去掉）。
        var near = [UInt8](repeating: 0, count: w * h)
        for i in 0..<w * h where subject[i] > 0 && accept[Int(subject[i])] { near[i] = 255 }
        let r = ring ?? max(4, w / 120)
        var grown = near
        for _ in 0..<r { grown = dilate(grown, w: w, h: h) }
        // 深度前景里「从抠图的边上连出去」的部分也去掉，最远追到十圈那么远（照片宽的十二分之一左右）。
        // 单目深度在东西的边上是糊的：东西旁边一大片桌面会被说成「比桌面高」，像一圈光晕。以前只去掉紧贴轮廓的那一圈，
        // 光晕宽了就剩下一大块留在前景里——薄盒子侧着拍的那几张照片里，盒子正面外头多出三四厘米，
        // 而只有这几张照片能看出正面是平的，于是 4 厘米厚的盒子雕成了 11 厘米厚的橄榄形，贴图投上去处处对不上。
        // 和抠图不挨着的深度前景（系统没认出来的别的东西）照旧保留。
        if !Args.flag("-keepHalo") {
            let reach = r * 10
            var dist = [Int16](repeating: -1, count: w * h)
            var frontier: [Int32] = []
            for v in 1..<h - 1 { for u in 1..<w - 1 where near[v * w + u] > 0 {
                let i = v * w + u
                if near[i - 1] == 0 || near[i + 1] == 0 || near[i - w] == 0 || near[i + w] == 0 { frontier.append(Int32(i)); dist[i] = 0 }
            } }
            var step: Int16 = 0
            while !frontier.isEmpty, Int(step) < reach {
                step += 1
                var next: [Int32] = []
                for f in frontier {
                    let i = Int(f), u = i % w, v = i / w
                    if u < 1 || v < 1 || u >= w - 1 || v >= h - 1 { continue }
                    for j in [i - 1, i + 1, i - w, i + w] where dist[j] < 0 && near[j] == 0 && (m[j] > 0 || grown[j] > 0) {
                        dist[j] = step
                        next.append(Int32(j))
                    }
                }
                frontier = next
            }
            for i in 0..<w * h where dist[i] > 0 { m[i] = 0 }
        }
        // 光凭深度认的前景（见 one 里的说明）：这张照片里抠图是管用的，就只信抠图。
        if let far { for i in 0..<w * h where far[i] && near[i] == 0 { m[i] = 0 } }
        for i in 0..<w * h {
            if near[i] > 0 { m[i] = 255 } else if grown[i] > 0 { m[i] = 0 }
        }
        return true
    }

    static func erode(_ m: [UInt8], w: Int, h: Int) -> [UInt8] {
        var t = m
        for v in 1..<h - 1 {
            for u in 1..<w - 1 where m[v * w + u] > 0 {
                if m[v * w + u - 1] == 0 || m[v * w + u + 1] == 0 || m[(v - 1) * w + u] == 0 || m[(v + 1) * w + u] == 0 { t[v * w + u] = 0 }
            }
        }
        return t
    }

    static func dilate(_ m: [UInt8], w: Int, h: Int) -> [UInt8] {
        var t = m
        for v in 1..<h - 1 {
            for u in 1..<w - 1 where m[v * w + u] == 0 {
                if m[v * w + u - 1] > 0 || m[v * w + u + 1] > 0 || m[(v - 1) * w + u] > 0 || m[(v + 1) * w + u] > 0 { t[v * w + u] = 255 }
            }
        }
        return t
    }
}

/// 粗体素：把扫描范围切成小格子，用各个角度的轮廓去雕——哪张照片里这个格子落在「不是东西」的像素上，它就是空的。
/// 剩下来的连成一块一块，每块就是桌上的一样东西。
final class CoarseVolume {
    let region: Region
    let cell: Float
    let n: Int
    let ny: Int
    /// 每个格子属于第几块（0 = 空）。
    private(set) var label: [Int16]
    private(set) var candidates: [Candidate] = []
    /// 桌面以上多高才开始用轮廓雕；这以下的直接照着上面一层往下拉（东西是放在桌上的，贴着桌面那一圈深度分不出来）。
    static let skirt: Float = 0.018

    init(region: Region) {
        self.region = region
        cell = 0.006 * region.scale
        n = Int((2 * region.half / cell).rounded())
        ny = Int((region.height / cell).rounded())
        label = [Int16](repeating: 0, count: n * n * ny)
    }

    @inline(__always) func index(_ x: Int, _ y: Int, _ z: Int) -> Int { (y * n + z) * n + x }

    func point(_ x: Int, _ y: Int, _ z: Int) -> V3 {
        V3(region.center.x - region.half + (Float(x) + 0.5) * cell, region.y + (Float(y) + 0.5) * cell,
           region.center.z - region.half + (Float(z) + 0.5) * cell)
    }

    func cellOf(_ p: V3) -> (x: Int, y: Int, z: Int)? {
        let x = Int(((p.x - region.center.x + region.half) / cell).rounded(.down))
        let y = Int(((p.y - region.y) / cell).rounded(.down))
        let z = Int(((p.z - region.center.z + region.half) / cell).rounded(.down))
        if x < 0 || y < 0 || z < 0 || x >= n || y >= ny || z >= n { return nil }
        return (x, y, z)
    }

    /// 某一点所在的格子属于第几块（0 = 空的或在范围外）。
    func labelAt(_ p: V3) -> Int16 {
        guard let c = cellOf(p) else { return 0 }
        return label[index(c.x, c.y, c.z)]
    }

    /// 某一点落在哪一块里（看它所在的格子和紧挨着的格子）。
    func labelNear(_ p: V3, id: Int16) -> Bool {
        guard let c = cellOf(p) else { return false }
        for dy in -1...1 {
            let y = c.y + dy
            if y < 0 || y >= ny { continue }
            for dz in -1...1 {
                let z = c.z + dz
                if z < 0 || z >= n { continue }
                for dx in -1...1 {
                    let x = c.x + dx
                    if x < 0 || x >= n { continue }
                    if label[index(x, y, z)] == id { return true }
                }
            }
        }
        return false
    }

    /// 留下来的（属于某一块的）格子，一个个给出中心点。调试用。
    func forEachOccupied(_ body: (V3, Int) -> Void) {
        let keep = Set(candidates.map { Int16($0.id) })
        for y in 0..<ny { for z in 0..<n { for x in 0..<n where keep.contains(label[index(x, y, z)]) { body(point(x, y, z), Int(label[index(x, y, z)])) } } }
    }

    func build(_ kfs: [Keyframe], core: [[UInt8]]) {
        let n = self.n, ny = self.ny
        // 哪些竖列里可能有东西：把每张照片里前景像素的三维位置撒下去。
        var column = [UInt8](repeating: 0, count: n * n)
        for kf in kfs {
            let o = kf.position
            var v = 1
            while v < kf.h {
                var u = 1
                while u < kf.w {
                    if kf.mask[v * kf.w + u] > 0 {
                        let z = kf.depthAt(Float(u) + 0.5, Float(v) + 0.5)
                        if z > 0, let c = cellOf(o + kf.lens.ray(Float(u) + 0.5, Float(v) + 0.5) * z) { column[c.z * n + c.x] = 255 }
                    }
                    u += 3
                }
                v += 3
            }
        }
        for _ in 0..<3 { column = Masks.dilate(column, w: n, h: n) }
        let big = region.big
        // 大件的顶（车顶）比镜头还高，没有前景像素落在上面：四周围住的那一片列也算上。
        if big { Self.fillHoles(&column, n) }
        // 大件：抠图没认出东西的照片（贴着车身的特写）不参加投票——它的「前景」是光凭深度认的，房子和树都在里面。
        let voters = big && kfs.filter({ !$0.subject.isEmpty }).count * 2 >= kfs.count ? kfs.filter { !$0.subject.isEmpty } : kfs
        let reach = Self.reach(region.scale)

        let y0 = Int((Self.skirt / cell).rounded(.up))
        let minSeen = kfs.count >= 6 ? 3 : 2
        let behind = Self.behind(region.scale)
        var occ = [UInt8](repeating: 0, count: n * n * ny)
        occ.withUnsafeMutableBufferPointer { op in
            let o = op
            DispatchQueue.concurrentPerform(iterations: n) { z in
                for x in 0..<n where column[z * n + x] > 0 {
                    for y in y0..<ny {
                        let p = self.point(x, y, z)
                        o[self.index(x, y, z)] = big ? Self.voteBig(p, voters, minSeen: minSeen, reach: reach)
                            : Self.vote(p, kfs, core: core, minSeen: minSeen, behind: behind)
                    }
                    for y in 0..<y0 { o[self.index(x, y, z)] = o[self.index(x, y0, z)] }
                }
            }
        }

        if !big, !Args.flag("-noPits") { fillPits(&occ) }
        for i in occ.indices where occ[i] == 2 { occ[i] = 0 }
        // 大件：哪些格子上有量到的表面（下面数每一块里有多少）。
        var skin = [Bool](repeating: false, count: big ? occ.count : 0)
        if big { for i in occ.indices where occ[i] == 3 { skin[i] = true; occ[i] = 1 } }

        // 连成块。
        var lab = [Int16](repeating: 0, count: n * n * ny)
        var found: [Candidate] = []
        var stack: [Int] = []
        var next: Int16 = 1
        for start in 0..<occ.count where occ[start] == 1 && lab[start] == 0 {
            if next >= 2000 { break }
            let id = next
            next += 1
            stack.append(start)
            lab[start] = id
            var lo = SIMD3<Int>(Int.max, Int.max, Int.max), hi = SIMD3<Int>(0, 0, 0)
            var count = 0, skinned = 0
            while let i = stack.popLast() {
                count += 1
                if big, skin[i] { skinned += 1 }
                let x = i % n, z = (i / n) % n, y = i / (n * n)
                lo = SIMD3(min(lo.x, x), min(lo.y, y), min(lo.z, z))
                hi = SIMD3(max(hi.x, x), max(hi.y, y), max(hi.z, z))
                func visit(_ j: Int) { if occ[j] == 1, lab[j] == 0 { lab[j] = id; stack.append(j) } }
                if x > 0 { visit(i - 1) }
                if x < n - 1 { visit(i + 1) }
                if z > 0 { visit(i - n) }
                if z < n - 1 { visit(i + n) }
                if y > 0 { visit(i - n * n) }
                if y < ny - 1 { visit(i + n * n) }
            }
            // 太小的是噪声；碰到范围边上的是桌子边、墙、大件，不是「桌上的一样东西」。
            let border = lo.x <= 0 || lo.z <= 0 || hi.x >= n - 1 || hi.z >= n - 1 || hi.y >= ny - 1
            let tall = Float(hi.y + 1) * cell
            if Args.flag("-carveLog"), count >= 12 {
                let c = (point(lo.x, lo.y, lo.z) + point(hi.x, hi.y, hi.z)) / 2
                log(String(format: "块 %d：%d 格，中心 (%.2f, %.2f, %.2f)，高 %.3f 米%@", Int(id), count, c.x, c.y, c.z, tall, border ? "，碰到范围边" : ""))
            }
            if count < 60 || border || tall < 0.02 { continue }
            // 大件：一块里几乎没有量到的表面（真东西有三四成），是「没人看得见、也没人说它空」攒出来的一团，不是东西。
            if big, skinned * 12 < count { continue }
            let a = point(lo.x, lo.y, lo.z) - V3(repeating: cell / 2), b = point(hi.x, hi.y, hi.z) + V3(repeating: cell / 2)
            var cand = Candidate(id: Int(id), lo: V3(a.x, region.y, a.z), hi: b, voxels: count)
            (cand.views, cand.sweep) = Self.coverage(cand, kfs, big: big)
            found.append(cand)
        }
        found.sort { $0.voxels > $1.voxels }
        candidates = Array(found.prefix(8))
        // 留下来的重新编号成 1、2、3…（大的在前），没留的清成 0。
        // 连通块的原始编号能到两千，而桌面贴图里「这个洞是谁的」只有一个字节：东西一杂，编号过了 255 就崩（真机上崩过）。
        var remap = [Int16](repeating: 0, count: Int(next) + 1)
        for i in candidates.indices {
            remap[candidates[i].id] = Int16(i + 1)
            candidates[i].id = i + 1
        }
        for i in lab.indices where lab[i] != 0 { lab[i] = remap[Int(lab[i])] }
        label = lab
    }

    /// 深度能不能说「这一点在表面前面，是空的」（`-front` 可调，对照用）：
    /// hull = 只在量到的表面点落在轮廓外形里面的时候才算数（默认）；off = 一概不算；old = 一概算数（以前的做法）。
    enum Front { case hull, off, old }
    static let front: Front = { switch Args.string("-front") { case "off": return .off; case "old": return .old; default: return .hull } }()
    /// 这一块被多少张照片完整拍到，这些照片绕着它转了多大一圈（度）。
    /// 只从一侧看过的东西，轮廓交不出像样的外形（沿着视线方向会拖出长长一条）。
    static func coverage(_ c: Candidate, _ kfs: [Keyframe], big: Bool = false) -> (Int, Float) {
        var angles: [Float] = []
        let center = c.center
        for kf in kfs {
            // 大件没有哪张照片拍得全：对着它中间拍的就算数。
            if big {
                if let q = kf.project(center), q.u > 4, q.v > 4, q.u < Float(kf.w - 4), q.v < Float(kf.h - 4) {
                    angles.append(atan2(kf.position.x - center.x, kf.position.z - center.z) * 180 / .pi)
                }
                continue
            }
            var whole = true
            for i in 0..<8 {
                let p = V3(i & 1 == 0 ? c.lo.x : c.hi.x, i & 2 == 0 ? c.lo.y : c.hi.y, i & 4 == 0 ? c.lo.z : c.hi.z)
                guard let q = kf.project(p), q.u > 4, q.v > 4, q.u < Float(kf.w - 4), q.v < Float(kf.h - 4) else { whole = false; break }
            }
            if whole { angles.append(atan2(kf.position.x - center.x, kf.position.z - center.z) * 180 / .pi) }
        }
        guard angles.count >= 2 else { return (angles.count, 0) }
        angles.sort()
        var gap = angles[0] + 360 - angles[angles.count - 1]
        for i in 1..<angles.count { gap = max(gap, angles[i] - angles[i - 1]) }
        return (angles.count, 360 - gap)
    }

    static let frontShare: Float = Args.float("-frontShare") ?? 0.5
    /// 在量到的表面后面多深就不算这样东西了（只扫半圈时靠它收住背面）。桌上的小东西 0.35 米；
    /// 大件自己就有半米多厚，门槛得跟着放大，不然从侧面拍的每一张都会把远的那半边削掉。
    static func behind(_ scale: Float) -> Float { Args.float("-behind") ?? 0.35 + 0.6 * (scale - 1) }
    /// 看得见某一点的照片里，容许有多大比例说它「不是东西」（`-voteTol` 可调）。
    static let tolerance: Float = Args.float("-voteTol") ?? 0.1

    /// 大件：离量到的表面多深以内算「这张照片托着它」（见 `voteBig`）。车宽两米出头，一半是一米多；范围 8 米时取 1.6 米。
    static func reach(_ scale: Float) -> Float { Args.float("-bigReach") ?? 0.2 * scale }
    /// 大件：看得见某一点的照片里，容许多大比例说它是空的（`-bigTol` 可调）。
    static let bigTolerance: Float = Args.float("-bigTol") ?? 0.15
    /// 大件：一张照片说某一点「在量到的表面前面」要超出多少才算（米；随距离放宽）。
    @inline(__always) static func frontMargin(_ z: Float) -> Float { 0.03 + 0.05 * z }

    /// 大件（范围 > 3 米）上一个点是不是「东西」。和 `vote` 的区别——
    ///
    /// 小东西每张照片都拍得全，轮廓一交外形就出来了，深度只当弱证据。大件是贴着绕着拍的，每张只拍到一截：
    /// 轮廓几乎交不出东西（镜头比引擎盖高，引擎盖上方那一大块从哪张照片看都落在车身上），反过来深度拼起来倒是个像样的外形。
    /// 所以这里「落在前景外面」和「在量到的表面前面」都算一票「空」，票数超过看得见它的照片的一成半就是空的。
    ///
    /// 「在表面后面」不算证据（被挡住了，不知道）。这样车里面没人看得见的地方是实心的；
    /// 镜面车身上被反光骗了的那几张深度（把车门估到车里面一两米去）只是少数票，削不动。
    /// 但人走的那一圈外面也没人看得见，所以还得有照片「托着」：至少三张照片里，它在量到的表面后面不超过 `reach`。
    /// （原来那条「在表面后面超过多少就不算」对长东西不成立：从车头拍的把车尾削了，从车尾拍的把车头削了。）
    static func voteBig(_ p: V3, _ kfs: [Keyframe], minSeen: Int, reach: Float) -> UInt8 {
        var seen = 0, free = 0, held = 0, skin = 0
        for kf in kfs {
            guard let q = kf.project(p) else { continue }
            let u = Int(q.u), v = Int(q.v)
            if u < 2 || v < 2 || u >= kf.w - 2 || v >= kf.h - 2 { continue }
            seen += 1
            if kf.mask[v * kf.w + u] == 0 { free += 1; continue }
            let d = kf.depthAt(q.u, q.v)
            if d <= 0 { continue }
            if q.z < d - frontMargin(q.z) { free += 1 } else if q.z <= d + reach {
                held += 1
                if q.z <= d + 0.15 * reach { skin += 1 }
            }
        }
        guard seen >= minSeen, held >= 3 else { return 0 }
        // 3 = 是东西，而且有两张以上的照片量到表面就在这儿（见 build 里「没有表面的块」）。
        return free <= max(2, Int(Float(seen) * bigTolerance)) ? (skin >= 2 ? 3 : 1) : 0
    }

    /// 平面图上被一圈围住的空格子填上（从四边往里漫，漫不到的就是围住的）。
    static func fillHoles(_ a: inout [UInt8], _ n: Int) {
        var out = [Bool](repeating: false, count: n * n)
        var stack: [Int] = []
        func push(_ i: Int) { if a[i] == 0, !out[i] { out[i] = true; stack.append(i) } }
        for k in 0..<n { push(k); push((n - 1) * n + k); push(k * n); push(k * n + n - 1) }
        while let i = stack.popLast() {
            let x = i % n, z = i / n
            if x > 0 { push(i - 1) }
            if x < n - 1 { push(i + 1) }
            if z > 0 { push(i - n) }
            if z < n - 1 { push(i + n) }
        }
        for i in 0..<n * n where a[i] == 0 && !out[i] { a[i] = 255 }
    }

    /// 一个点是不是「东西」：看得见它的照片里，它得几乎都落在前景上。
    /// 返回 1 = 是；0 = 不是；2 = 按轮廓是、但过半照片的深度说它悬在表面前面（坑里的格子是这种，见 `fillPits`）。
    static func vote(_ p: V3, _ kfs: [Keyframe], core: [[UInt8]], minSeen: Int, behind: Float) -> UInt8 {
        var seen = 0, out = 0, judged = 0, inFront = 0
        for (k, kf) in kfs.enumerated() {
            guard let q = kf.project(p) else { continue }
            let u = Int(q.u), v = Int(q.v)
            if u < 2 || v < 2 || u >= kf.w - 2 || v >= kf.h - 2 { continue }
            seen += 1
            let i = v * kf.w + u
            if kf.mask[i] == 0 {
                out += 1
            } else if core[k][i] > 0 {
                let d = kf.depthAt(q.u, q.v)
                if d > 0 {
                    judged += 1
                    // 在量到的表面后面太深的不算（只扫了半圈的时候，背面没有别的照片来雕，靠这个收住）。
                    if q.z > d + behind { out += 1 }
                    // 在量到的表面前面：单目深度的高矮不准，一两张照片这么说不能信（真机上会把东西的上半截削掉），
                    // 所以只记数，过半的照片都这么说才算（见下面）。
                    else if q.z < d - (0.03 + 0.05 * q.z) { if front == .old { out += 1 } else { inFront += 1 } }
                }
            }
            if out > 1 + Int(Float(kfs.count) * tolerance) { return 0 }
        }
        guard seen >= minSeen, out <= max(seen >= 8 ? 1 : 0, Int(Float(seen) * tolerance)) else { return 0 }
        if front == .hull, inFront >= 3, Float(inFront) >= frontShare * Float(judged) { return 2 }
        return 1
    }

    /// 把坑填平。敞口的箱子、碗、杯子，从上面看得见里面：深度会老老实实说里面是空的，雕出来就是一圈薄壁加一堆碎渣。
    /// 但这里所有东西都当实心蛋糕切，所以四周有一圈壁围着的坑一律填到壁最矮的地方那么高
    ///（地形图上「填洼」的做法：从外面往里漫水，水漫不走的地方就是坑）。平顶东西上面多出来的那个尖没有壁围着，照旧削掉。
    private func fillPits(_ occ: inout [UInt8]) {
        let n = self.n, ny = self.ny
        // 每一列实心部分的顶有多高（格数）。
        var top = [Int](repeating: 0, count: n * n)
        for z in 0..<n { for x in 0..<n {
            var y = ny - 1
            while y >= 0, occ[index(x, y, z)] != 1 { y -= 1 }
            top[z * n + x] = y + 1
        } }
        // 壁上一两格宽的缺口先补上（先取周围最高、再取周围最低），不然水从缺口漏光。
        func spread(_ a: [Int], _ pick: (Int, Int) -> Int) -> [Int] {
            var b = a
            for z in 1..<n - 1 { for x in 1..<n - 1 {
                let i = z * n + x
                b[i] = pick(pick(pick(a[i], a[i - 1]), pick(a[i + 1], a[i - n])), a[i + n])
            } }
            return b
        }
        var rim = top
        for _ in 0..<2 { rim = spread(rim, max) }
        for _ in 0..<2 { rim = spread(rim, min) }
        for i in 0..<n * n { rim[i] = max(rim[i], top[i]) }
        // 从四边往里漫：每一格的水位 = 走到边上的所有路里，「路上最高点」最低的那条。按水位从低到高一层层处理。
        var level = [Int](repeating: -1, count: n * n)
        var buckets = [[Int]](repeating: [], count: ny + 2)
        for z in 0..<n { for x in 0..<n where x == 0 || z == 0 || x == n - 1 || z == n - 1 {
            let i = z * n + x
            level[i] = rim[i]
            buckets[rim[i]].append(i)
        } }
        for l in 0...ny {
            while let i = buckets[l].popLast() {
                let x = i % n, z = i / n
                for j in [x > 0 ? i - 1 : -1, x < n - 1 ? i + 1 : -1, z > 0 ? i - n : -1, z < n - 1 ? i + n : -1] where j >= 0 && level[j] < 0 {
                    level[j] = max(rim[j], l)
                    buckets[level[j]].append(j)
                }
            }
        }
        // 水位比顶高出两格以上的才算坑；连同旁边两格（坑壁）记下来，精细建模时这些地方不许深度再往下挖。
        var pit = [Int16](repeating: 0, count: n * n)
        var cells = 0
        for z in 0..<n { for x in 0..<n {
            let i = z * n + x
            guard level[i] >= top[i] + 2 else { continue }
            var filled = false
            for y in 0..<level[i] where occ[index(x, y, z)] == 2 { occ[index(x, y, z)] = 1; cells += 1; filled = true }
            if filled { pit[i] = Int16(level[i]) }
        } }
        if cells > 0 {
            for _ in 0..<2 {
                var next = pit
                for z in 1..<n - 1 { for x in 1..<n - 1 {
                    let i = z * n + x
                    next[i] = max(max(pit[i], pit[i - 1]), max(pit[i + 1], max(pit[i - n], pit[i + n])))
                } }
                pit = next
            }
            if Args.flag("-carveLog") { log(String(format: "填坑：%d 格（%.0f 立方厘米）", cells, Float(cells) * cell * cell * cell * 1e6)) }
        }
        pitTop = pit
    }

    /// 每一列填到了多高（格数；0 = 这一列不是坑）。
    private(set) var pitTop: [Int16] = []

    /// 这一点是不是在填平了的坑里。
    func inPit(_ p: V3) -> Bool {
        guard !pitTop.isEmpty, let c = cellOf(p) else { return false }
        return c.y < Int(pitTop[c.z * n + c.x])
    }
}

/// 精细建模：对选中的那一块，在它的包围盒里用小得多的格子再雕一遍，这次留的是 0…1 的连续值，然后抽出表面。
enum FineModel {
    struct Result {
        var positions: [V3]
        var tris: [SIMD3<Int32>]
        var cell: Float
    }

    /// 精细建模时，看得见某一点的照片里容许多大比例说它「不是东西」（`-fineSkip` 可调）。
    static let fineSkip: Float = Args.float("-fineSkip") ?? 0.06

    /// `detailed`：主物件，格子切得更细（一边 100 格，别的东西 72 格）。
    static func build(_ c: Candidate, volume: CoarseVolume, kfs: [Keyframe], core: [[UInt8]], skip fineSkip: Float = FineModel.fineSkip, detailed: Bool = false) -> Result? {
        let region = volume.region
        let margin: Float = 0.012 * region.scale
        let lo = V3(c.lo.x - margin, region.y, c.lo.z - margin), hi = c.hi + V3(repeating: margin)
        let ext = hi - lo
        let cell = detailed ? min(max(max(ext.x, max(ext.y, ext.z)) / 100, 0.0011), 0.003 * region.scale)
            : min(max(max(ext.x, max(ext.y, ext.z)) / 72, 0.0015), 0.004 * region.scale)
        // 四周各留两格空的，底下留两格（桌面以下一律是空的，底面在这里封口）。
        let pad = 2
        let nx = Int((ext.x / cell).rounded(.up)) + 2 * pad + 1
        let ny = Int((ext.y / cell).rounded(.up)) + 2 * pad + 1
        let nz = Int((ext.z / cell).rounded(.up)) + 2 * pad + 1
        let origin = lo - V3(repeating: Float(pad) * cell)
        var field = [Float](repeating: 0, count: nx * ny * nz)
        // 同一遍里顺手算出「只容 1 / 2 / 3 张照片出错」时的结果（见下面「能收多紧收多紧」）。
        // 大件走深度为主的那套规则（`CoarseVolume.voteBig`），下面「能收多紧收多紧」那一步是给轮廓雕刻用的，不做。
        let big = region.big
        let adaptive = FineModel.adaptive && !big
        let voters = big && kfs.filter({ !$0.subject.isEmpty }).count * 2 >= kfs.count ? kfs.filter { !$0.subject.isEmpty } : kfs
        let reach = CoarseVolume.reach(region.scale)
        let tight = adaptive ? [1, 2, 3] : []
        var tightFields = [[Float]](repeating: [Float](repeating: 0, count: adaptive ? nx * ny * nz : 0), count: tight.count)
        let id = Int16(c.id)
        let minSeen = kfs.count >= 6 ? 3 : 2
        let probe = detailed && Args.flag("-fineProbe")
        let behind = CoarseVolume.behind(region.scale)
        // 每张照片里，每个像素离轮廓有多远（像素）。「明显在轮廓外面」的票另算，见下面。
        var away = [[UInt8]](repeating: [], count: kfs.count)
        if deepVotes > 0, !big {
            away.withUnsafeMutableBufferPointer { ap in
                let a = ap
                DispatchQueue.concurrentPerform(iterations: kfs.count) { k in a[k] = distanceOutside(kfs[k].mask, kfs[k].w, kfs[k].h) }
            }
        }
        let tightPointers = tightFields.indices.map { i in tightFields[i].withUnsafeMutableBufferPointer { $0 } }
        field.withUnsafeMutableBufferPointer { fp in
            let f = fp
            DispatchQueue.concurrentPerform(iterations: nz) { k in
                var vals = [Float](repeating: 0, count: kfs.count)
                for j in 0..<ny {
                    for i in 0..<nx {
                        var p = origin + V3(Float(i), Float(j), Float(k)) * cell
                        if p.y < region.y - cell * 0.25 { continue }
                        if !volume.labelNear(p, id: id) { continue }
                        // 贴着桌面的那一截照着上面一层来。
                        p.y = max(p.y, region.y + CoarseVolume.skirt)
                        if big {
                            // 和粗的那一遍同一条规则，只是「空」的票按前景的深浅算小数，边上才是顺的。
                            var seen = 0, held = 0
                            var free: Float = 0
                            for kf in voters {
                                guard let q = kf.project(p) else { continue }
                                if q.u < 2 || q.v < 2 || q.u >= Float(kf.w - 2) || q.v >= Float(kf.h - 2) { continue }
                                seen += 1
                                let m = kf.maskAt(q.u, q.v)
                                if m < 0.5 { free += 1 - m; continue }
                                let d = kf.depthAt(q.u, q.v)
                                if d <= 0 { continue }
                                let over = (d - q.z) / CoarseVolume.frontMargin(q.z)
                                if over > 0.5 { free += min(over - 0.5, 1) }
                                if over <= 1, q.z <= d + reach { held += 1 }
                            }
                            if seen < minSeen || held < 3 { continue }
                            let limit = Float(max(2, Int(Float(seen) * CoarseVolume.bigTolerance))) + 0.5
                            f[(k * ny + j) * nx + i] = min(max(0.5 + (limit - free) / 2, 0), 1)
                            continue
                        }
                        var seen = 0, inFront = 0, judged = 0, deep = 0
                        // 填平了的坑里（敞口箱子的里面）一律当实心，深度不作数。
                        let solid = volume.inPit(p)
                        for (kk, kf) in kfs.enumerated() {
                            guard let q = kf.project(p) else { continue }
                            if q.u < 2 || q.v < 2 || q.u >= Float(kf.w - 2) || q.v >= Float(kf.h - 2) { continue }
                            var m = kf.maskAt(q.u, q.v)
                            // 明显在轮廓外面：离轮廓的距离，超过了位姿对不齐能解释的范围（按 7 毫米算，至少 8 个像素）。
                            if deepVotes > 0, !solid, m < 0.5, Float(away[kk][Int(q.v) * kf.w + Int(q.u)]) > max(8, 0.007 * kf.lens.fx / q.z) { deep += 1 }
                            if !solid, m > 0.5, core[kk][Int(q.v) * kf.w + Int(q.u)] > 0 {
                                let d = kf.depthAt(q.u, q.v)
                                if d > 0 {
                                    judged += 1
                                    if q.z > d + behind {
                                        m = 0
                                    } else if q.z < d - (0.03 + 0.05 * q.z) {
                                        // 这一点在量到的表面前面。深度对的话它是空的——但单目深度的高矮常常不对，
                                        // 尤其在东西的边上和高的那一头。真东西一定在轮廓外形里面，所以量到的表面点也该在外形里面；
                                        // 落到外形外面去了，说明这条视线上的深度是错的，不算。
                                        switch CoarseVolume.front {
                                        case .old: m = 0
                                        case .off: break
                                        case .hull: if volume.labelNear(kf.position + kf.lens.ray(q.u, q.v) * d, id: id) { inFront += 1 }
                                        }
                                    }
                                }
                            }
                            vals[seen] = m
                            seen += 1
                        }
                        if seen < minSeen { continue }
                        // 有几张照片都说它「明显在轮廓外面」，那就是空的，不用等凑够下面那个比例。
                        // 下面的规则要好几张照片（照片多了以后是五六张）都说「不是」才削，是为了容位姿对不齐的那一两厘米；
                        // 但有些地方天生只有两三张照片削得到——薄盒子的正面，只有贴着那个面看过去的几张照片能看出它是平的。
                        // 票数凑不够，正面就留下一个几厘米的鼓包（4 厘米厚的盒子雕成了 11 厘米厚的橄榄形）。
                        if deep >= deepVotes, deepVotes > 0 { continue }
                        // 从小到大排，丢掉最小的几个再取接下来两个的平均：照片少的时候一个不丢，8 张以上丢一个（容一张照片出错），
                        // 再多就按比例丢（`fineSkip`）。手持绕一圈，位姿前后总有一两厘米对不齐；照片拍到五六十张的时候，
                        // 每个点几乎都有两三张说「不是」，只容一张的话整样东西会被削没（真机上瓶子就这么没的）。
                        let skip = seen >= 8 ? max(1, Int(Float(seen) * fineSkip)) : 0
                        var low = [Float](repeating: 2, count: skip + 2)
                        for s in 0..<seen {
                            let v = vals[s]
                            if v >= low[skip + 1] { continue }
                            var j = skip + 1
                            while j > 0, low[j - 1] > v { low[j] = low[j - 1]; j -= 1 }
                            low[j] = v
                        }
                        let value = (low[skip] + min(low[skip + 1], 1)) / 2
                        if probe, k == nz / 2, j == ny / 2, i % 3 == 0 {
                            var no = 0
                            var who = ""
                            for s in 0..<seen where vals[s] < 0.5 { no += 1 }
                            if no > 0, no <= 12 {
                                var idx = 0
                                for (kk, kf) in kfs.enumerated() {
                                    guard let q = kf.project(p) else { continue }
                                    if q.u < 2 || q.v < 2 || q.u >= Float(kf.w - 2) || q.v >= Float(kf.h - 2) { continue }
                                    if vals[idx] < 0.5 { who += " \(kk)" }
                                    idx += 1
                                }
                            }
                            log(String(format: "  探针 x=%.3f：%d 张看得见，%d 张说不是（%@），深度说在前面 %d/%d，取值 %.2f", p.x, seen, no, who, inFront, judged, value))
                        }
                        // 深度只当弱证据：要有相当比例的照片都说「这一点在表面前面」才算它是空的
                        //（轮廓交出来的外形在平顶的东西上面会多出一个尖，所有照片都看得见那个尖悬在表面前面，靠这个削掉）。
                        if inFront >= 3, Float(inFront) >= CoarseVolume.frontShare * Float(judged) { continue }
                        f[(k * ny + j) * nx + i] = value
                        for (li, l) in tight.enumerated() {
                            let sk = min(skip, l)
                            tightPointers[li][(k * ny + j) * nx + i] = (low[sk] + min(low[sk + 1], 1)) / 2
                        }
                    }
                }
            }
        }
        func extract(_ f: inout [Float]) -> (positions: [V3], tris: [SIMD3<Int32>])? {
            blur(&f, nx, ny, nz)
            // 大件的深度是估的，一张和一张差着十来厘米，票数在表面附近是一级一级的台阶：多抹两遍，薄片和台阶就没了。
            if big { for _ in 0..<2 { blur(&f, nx, ny, nz) } }
            var mesh = surfaceNets(f, nx, ny, nz, origin: origin, cell: cell)
            guard mesh.tris.count >= 20 else { return nil }
            keepLargest(&mesh.positions, &mesh.tris)
            smooth(&mesh.positions, mesh.tris, floor: region.y, cell: cell)
            return mesh
        }
        guard var mesh = extract(&field) else { return nil }
        // 能收多紧收多紧。上面那个比例（照片多了以后要五六张都说「不是」才削）是为了容错：总有几张照片位姿没对齐，
        // 或者抠图把这样东西漏了。可有些地方天生只有两三张照片削得到——薄盒子的正面，只有贴着那个面看过去的几张看得出它是平的，
        // 票数凑不够，盒子就鼓成了橄榄形（5 厘米厚的盒子雕出来 10 厘米）。所以先试最严的（只容 1 张出错），
        // 再拿结果去和所有照片对：真东西在每张照片里的轮廓，削完之后都还得被模型盖住。盖不住了说明削过头，放宽一档再试。
        if adaptive {
            let cover = Cover(base: mesh.positions, kfs: kfs, cell: cell)
            for (li, l) in tight.enumerated() {
                guard var m = extract(&tightFields[li]) else { continue }
                let lost = cover.lost(m.positions)
                if Args.flag("-carveLog") || Args.flag("-fineLog") {
                    log(String(format: "物体%d 只容 %d 张出错：%d 张照片能比，削完轮廓盖不住的比例 中位 %.1f%%、七成照片不超过 %.1f%%、最多 %.1f%%",
                               c.id, l, lost.count, lost.isEmpty ? 0 : lost[lost.count / 2] * 100, lost.isEmpty ? 0 : lost[lost.count * 7 / 10] * 100, (lost.last ?? 0) * 100))
                }
                if lost.count >= 4, lost[lost.count * 7 / 10] <= Cover.limit {
                    swap(&mesh, &m)
                    break
                }
            }
        }
        return Result(positions: mesh.positions, tris: mesh.tris, cell: cell)
    }

    static let adaptive = !Args.flag("-noAdaptive")

    /// 拿削得更狠的模型去和照片对：原来（宽松的）模型投影里的前景像素，现在还盖得住多少。
    struct Cover {
        static let limit: Float = Args.float("-coverLimit") ?? 0.015
        let kfs: [Keyframe]
        let cell: Float
        /// 每张照片：宽松模型的投影里的前景像素（下标）。投影有一部分出了画面的照片不用。
        var pixels: [[Int32]]

        static func splat(_ pts: [V3], _ kf: Keyframe, cell: Float, grow: Int) -> (image: [UInt8], whole: Bool) {
            let w = kf.w, h = kf.h
            var img = [UInt8](repeating: 0, count: w * h)
            var whole = true
            for p in pts {
                guard let q = kf.project(p) else { whole = false; continue }
                let r = max(1, Int((cell * kf.lens.fx / q.z * 0.6).rounded(.up))) + grow
                let u = Int(q.u), v = Int(q.v)
                if u < r || v < r || u >= w - r || v >= h - r { whole = false; continue }
                for dv in -r...r { for du in -r...r { img[(v + dv) * w + u + du] = 1 } }
            }
            return (img, whole)
        }

        init(base: [V3], kfs: [Keyframe], cell: Float) {
            self.kfs = kfs
            self.cell = cell
            var px = [[Int32]](repeating: [], count: kfs.count)
            px.withUnsafeMutableBufferPointer { pp in
                let o = pp
                DispatchQueue.concurrentPerform(iterations: kfs.count) { k in
                    let kf = kfs[k]
                    let s = Cover.splat(base, kf, cell: cell, grow: 0)
                    guard s.whole, kf.mask.count == kf.w * kf.h else { return }
                    var list: [Int32] = []
                    for i in 0..<kf.w * kf.h where s.image[i] > 0 && kf.mask[i] >= 128 { list.append(Int32(i)) }
                    if list.count >= 200 { o[k] = list }
                }
            }
            pixels = px
        }

        /// 每张能比的照片里，盖不住了的前景像素占多少；从小到大排好。
        func lost(_ pts: [V3]) -> [Float] {
            var out = [Float](repeating: -1, count: kfs.count)
            out.withUnsafeMutableBufferPointer { op in
                let o = op
                DispatchQueue.concurrentPerform(iterations: kfs.count) { k in
                    guard !pixels[k].isEmpty else { return }
                    let s = Cover.splat(pts, kfs[k], cell: cell, grow: 2)
                    var miss = 0
                    for i in pixels[k] where s.image[Int(i)] == 0 { miss += 1 }
                    o[k] = Float(miss) / Float(pixels[k].count)
                }
            }
            return out.filter { $0 >= 0 }.sorted()
        }
    }

    /// 几张照片说「明显在轮廓外面」就削（`-deepVotes`，默认 0 = 不用）。试过默认 2：盒子没变瘦（它胖不是因为票数），
    /// 反倒把另一次扫描里的瓶子整个削没了（有两张对不齐的照片就够）。留着开关只为以后对比。
    static let deepVotes = Int(Args.float("-deepVotes") ?? 0)

    /// 每个像素离遮罩（≥ 128 的像素）有多远，单位像素，封顶 255；遮罩里面是 0。两趟扫描的近似距离（直 3 斜 4，再除以 3）。
    static func distanceOutside(_ mask: [UInt8], _ w: Int, _ h: Int) -> [UInt8] {
        guard mask.count == w * h, w > 2, h > 2 else { return [UInt8](repeating: 0, count: max(w * h, 0)) }
        var d = [UInt16](repeating: 0, count: w * h)
        let far: UInt16 = 60000
        for i in 0..<w * h { d[i] = mask[i] >= 128 ? 0 : far }
        for y in 0..<h {
            for x in 0..<w {
                let i = y * w + x
                var v = d[i]
                if v == 0 { continue }
                if x > 0 { v = min(v, d[i - 1] &+ 3) }
                if y > 0 {
                    v = min(v, d[i - w] &+ 3)
                    if x > 0 { v = min(v, d[i - w - 1] &+ 4) }
                    if x < w - 1 { v = min(v, d[i - w + 1] &+ 4) }
                }
                d[i] = min(v, far)
            }
        }
        for y in stride(from: h - 1, through: 0, by: -1) {
            for x in stride(from: w - 1, through: 0, by: -1) {
                let i = y * w + x
                var v = d[i]
                if v == 0 { continue }
                if x < w - 1 { v = min(v, d[i + 1] &+ 3) }
                if y < h - 1 {
                    v = min(v, d[i + w] &+ 3)
                    if x < w - 1 { v = min(v, d[i + w + 1] &+ 4) }
                    if x > 0 { v = min(v, d[i + w - 1] &+ 4) }
                }
                d[i] = min(v, far)
            }
        }
        return d.map { UInt8(min(255, Int($0) / 3)) }
    }

    static func blur(_ f: inout [Float], _ nx: Int, _ ny: Int, _ nz: Int) {
        var t = f
        // 三个方向各一遍 1-2-1。
        for k in 0..<nz { for j in 0..<ny { for i in 1..<nx - 1 {
            let a = (k * ny + j) * nx + i
            t[a] = (f[a - 1] + 2 * f[a] + f[a + 1]) / 4
        } } }
        for k in 0..<nz { for j in 1..<ny - 1 { for i in 0..<nx {
            let a = (k * ny + j) * nx + i
            f[a] = (t[a - nx] + 2 * t[a] + t[a + nx]) / 4
        } } }
        let s = nx * ny
        for k in 1..<nz - 1 { for j in 0..<ny { for i in 0..<nx {
            let a = (k * ny + j) * nx + i
            t[a] = (f[a - s] + 2 * f[a] + f[a + s]) / 4
        } } }
        f = t
    }

    /// 抽表面（surface nets）：每个被表面穿过的小格子里放一个顶点（放在各条被穿过的棱的交点的平均处），
    /// 每条被穿过的棱周围的四个格子连成一个四边形。不用查表，出来的网格是封闭的。
    static func surfaceNets(_ f: [Float], _ nx: Int, _ ny: Int, _ nz: Int, origin: V3, cell: Float, iso: Float = 0.5)
        -> (positions: [V3], tris: [SIMD3<Int32>]) {
        let cx = nx - 1, cy = ny - 1, cz = nz - 1
        var vert = [Int32](repeating: -1, count: cx * cy * cz)
        var positions: [V3] = []
        @inline(__always) func at(_ i: Int, _ j: Int, _ k: Int) -> Float { f[(k * ny + j) * nx + i] }
        let edges: [(Int, Int)] = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
        var corner = [Float](repeating: 0, count: 8)
        for k in 0..<cz { for j in 0..<cy { for i in 0..<cx {
            var inside = 0
            for c in 0..<8 {
                corner[c] = at(i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1))
                if corner[c] > iso { inside += 1 }
            }
            if inside == 0 || inside == 8 { continue }
            var sum = V3(0, 0, 0)
            var count: Float = 0
            for (a, b) in edges {
                let fa = corner[a], fb = corner[b]
                if (fa > iso) == (fb > iso) { continue }
                let t = (iso - fa) / (fb - fa)
                let pa = V3(Float(a & 1), Float((a >> 1) & 1), Float((a >> 2) & 1))
                let pb = V3(Float(b & 1), Float((b >> 1) & 1), Float((b >> 2) & 1))
                sum += pa + (pb - pa) * t
                count += 1
            }
            vert[(k * cy + j) * cx + i] = Int32(positions.count)
            positions.append(origin + (V3(Float(i), Float(j), Float(k)) + sum / count) * cell)
        } } }
        var tris: [SIMD3<Int32>] = []
        @inline(__always) func v(_ i: Int, _ j: Int, _ k: Int) -> Int32 { vert[(k * cy + j) * cx + i] }
        func quad(_ a: Int32, _ b: Int32, _ c: Int32, _ d: Int32, flip: Bool) {
            if a < 0 || b < 0 || c < 0 || d < 0 { return }
            if flip {
                tris.append(SIMD3(a, c, b)); tris.append(SIMD3(a, d, c))
            } else {
                tris.append(SIMD3(a, b, c)); tris.append(SIMD3(a, c, d))
            }
        }
        for k in 1..<cz { for j in 1..<cy { for i in 1..<cx {
            let here = at(i, j, k) > iso
            // 沿 x、y、z 的三条棱（从这个格点出发）。里面在低的一头时，面朝正方向。
            if here != (at(i + 1, j, k) > iso) {
                quad(v(i, j - 1, k - 1), v(i, j, k - 1), v(i, j, k), v(i, j - 1, k), flip: !here)
            }
            if here != (at(i, j + 1, k) > iso) {
                quad(v(i - 1, j, k - 1), v(i - 1, j, k), v(i, j, k), v(i, j, k - 1), flip: !here)
            }
            if here != (at(i, j, k + 1) > iso) {
                quad(v(i - 1, j - 1, k), v(i, j - 1, k), v(i, j, k), v(i - 1, j, k), flip: !here)
            }
        } } }
        // 朝向以体积的正负为准：负的就整个翻过来。
        var vol: Float = 0
        for t in tris {
            vol += simd_dot(positions[Int(t.x)], simd_cross(positions[Int(t.y)], positions[Int(t.z)]))
        }
        if vol < 0 { tris = tris.map { SIMD3($0.x, $0.z, $0.y) } }
        return (positions, tris)
    }

    /// 只留最大的一块（雕出来偶尔会带几粒碎渣）。
    static func keepLargest(_ positions: inout [V3], _ tris: inout [SIMD3<Int32>]) {
        var parent = Array(0..<positions.count)
        func find(_ a: Int) -> Int {
            var x = a
            while parent[x] != x { parent[x] = parent[parent[x]]; x = parent[x] }
            return x
        }
        for t in tris {
            let a = find(Int(t.x)), b = find(Int(t.y)), c = find(Int(t.z))
            parent[b] = a
            parent[find(c)] = a
        }
        var size = [Int: Int]()
        for t in tris { size[find(Int(t.x)), default: 0] += 1 }
        guard size.count > 1, let best = size.max(by: { $0.value < $1.value })?.key else { return }
        tris = tris.filter { find(Int($0.x)) == best }
        var remap = [Int32](repeating: -1, count: positions.count)
        var kept: [V3] = []
        for i in 0..<tris.count {
            for c in 0..<3 {
                let old = Int(tris[i][c])
                if remap[old] < 0 { remap[old] = Int32(kept.count); kept.append(positions[old]) }
                tris[i][c] = remap[old]
            }
        }
        positions = kept
    }

    /// 轻轻抹两遍，把格子留下的台阶磨掉；贴着桌面的顶点压到桌面上、不许抬起来。
    static func smooth(_ p: inout [V3], _ tris: [SIMD3<Int32>], floor: Float, cell: Float) {
        var grounded = [Bool](repeating: false, count: p.count)
        for i in 0..<p.count where p[i].y < floor + cell * 0.9 {
            grounded[i] = true
            p[i].y = floor
        }
        for pass in 0..<4 {
            var sum = [V3](repeating: V3(0, 0, 0), count: p.count)
            var cnt = [Float](repeating: 0, count: p.count)
            for t in tris {
                let a = Int(t.x), b = Int(t.y), c = Int(t.z)
                sum[a] += p[b] + p[c]; cnt[a] += 2
                sum[b] += p[a] + p[c]; cnt[b] += 2
                sum[c] += p[a] + p[b]; cnt[c] += 2
            }
            // 一进一退（先收再放一点），体积不会越抹越小。
            let k: Float = pass % 2 == 0 ? 0.5 : -0.3
            for i in 0..<p.count where cnt[i] > 0 {
                var q = p[i] + (sum[i] / cnt[i] - p[i]) * k
                if grounded[i] { q.y = floor } else { q.y = max(q.y, floor) }
                p[i] = q
            }
        }
    }
}

/// 各张照片之间位姿对不齐的量：把雕出来的每一块投回每张照片，和那张照片自己认出的轮廓比一比中心差多少像素。
/// 雕出来的块是所有角度轮廓的「交集」：哪张照片的位姿偏了，它的轮廓就会把别人都认可的部分削掉一条，
/// 结果模型比实物小一圈（真机上手持扫一圈，相机位姿前后会漂一两厘米）。
enum PoseCheck {
    /// 一样东西在一张照片里：模型投影和照片自己认出的轮廓比。边的差 = 轮廓减模型（像素，照片自己的坐标）。
    struct Fit {
        var id: Int
        var u0: Int, u1: Int, v0: Int, v1: Int
        /// 轮廓面积、模型投影面积、两者重叠的面积。
        var mask: Float, model: Float, both: Float
        var offset: SIMD2<Float>
    }

    /// 每张照片的偏移（像素，照片自己的轮廓相对模型投影）；量不出来的是 nil。
    static func offsets(_ kfs: [Keyframe], volume: CoarseVolume) -> [SIMD2<Float>?] {
        var points: [Int: [V3]] = [:]
        volume.forEachOccupied { p, id in points[id, default: []].append(p) }
        return all(kfs, points: points, cell: volume.cell).map { fits in
            let w = fits.reduce(Float(0)) { $0 + $1.model }
            return w > 0 ? fits.reduce(SIMD2<Float>(0, 0)) { $0 + $1.offset * $1.model } / w : nil
        }
    }

    static func all(_ kfs: [Keyframe], points: [Int: [V3]], cell: Float) -> [[Fit]] {
        var out = [[Fit]](repeating: [], count: kfs.count)
        out.withUnsafeMutableBufferPointer { op in
            let o = op
            DispatchQueue.concurrentPerform(iterations: kfs.count) { k in o[k] = measure(kfs[k], points: points, cell: cell) }
        }
        return out
    }

    /// 每样东西的模型贴不贴它在各张照片里的轮廓，各写一行日志。`points` = 模型表面上的点。
    static func report(_ title: String, kfs: [Keyframe], points: [Int: [V3]], cell: Float) {
        let fits = all(kfs, points: points, cell: cell).flatMap { $0 }
        for id in points.keys.sorted() {
            let f = fits.filter { $0.id == id }
            guard !f.isEmpty else { log("\(title) 物体\(id)：没有能比的照片"); continue }
            func med(_ a: [Int]) -> Int { a.sorted()[a.count / 2] }
            let miss = f.reduce(Float(0)) { $0 + ($1.mask - $1.both) / $1.mask } / Float(f.count)
            let spill = f.reduce(Float(0)) { $0 + ($1.model - $1.both) / $1.model } / Float(f.count)
            log(String(format: "%@ 物体%d：%d 张照片，轮廓没盖到 %.0f%%，模型多出来 %.0f%%；边的差（中位数，像素）上 %+d 下 %+d 左 %+d 右 %+d",
                       title, id, f.count, miss * 100, spill * 100, med(f.map(\.u0)), med(f.map(\.u1)), med(f.map(\.v0)), med(f.map(\.v1))))
        }
    }

    private static func measure(_ kf: Keyframe, points: [Int: [V3]], cell: Float) -> [Fit] {
        let w = kf.w, h = kf.h
        var out: [Fit] = []
        var hull = [UInt8](repeating: 0, count: w * h)
        var seen = [UInt8](repeating: 0, count: w * h)
        for (id, pts) in points {
            // 这一块投到照片上（每个点盖一小块）。
            for i in hull.indices { hull[i] = 0 }
            var x0 = w, y0 = h, x1 = -1, y1 = -1
            var inside = 0
            for p in pts {
                guard let q = kf.project(p) else { continue }
                let r = max(1, Int((cell * kf.lens.fx / q.z * 0.6).rounded(.up)))
                let u = Int(q.u), v = Int(q.v)
                if u < r || v < r || u >= w - r || v >= h - r { continue }
                inside += 1
                for dv in -r...r { for du in -r...r { hull[(v + dv) * w + u + du] = 1 } }
                x0 = min(x0, u - r); x1 = max(x1, u + r); y0 = min(y0, v - r); y1 = max(y1, v + r)
            }
            // 只用整块都在画面里的。
            if inside < pts.count * 9 / 10 || x1 < 0 { continue }
            let pad = 28
            let bx0 = max(0, x0 - pad), by0 = max(0, y0 - pad), bx1 = min(w - 1, x1 + pad), by1 = min(h - 1, y1 + pad)
            if bx0 == 0 || by0 == 0 || bx1 == w - 1 || by1 == h - 1 { continue }
            // 从模型盖到的前景像素出发，把连着的前景都找出来 = 这张照片里这样东西的轮廓。
            var stack: [Int] = []
            var hs = SIMD2<Float>(0, 0), hn: Float = 0, ms = SIMD2<Float>(0, 0), mn: Float = 0, both: Float = 0
            var touchesEdge = false
            for v in by0...by1 { for u in bx0...bx1 { seen[v * w + u] = 0 } }
            for v in y0...y1 {
                for u in x0...x1 where hull[v * w + u] > 0 {
                    hs += SIMD2(Float(u), Float(v)); hn += 1
                    if kf.mask[v * w + u] > 0, seen[v * w + u] == 0 { seen[v * w + u] = 1; stack.append(v * w + u); both += 1 }
                }
            }
            var mu0 = w, mu1 = -1, mv0 = h, mv1 = -1
            while let i = stack.popLast() {
                let u = i % w, v = i / w
                ms += SIMD2(Float(u), Float(v)); mn += 1
                mu0 = min(mu0, u); mu1 = max(mu1, u); mv0 = min(mv0, v); mv1 = max(mv1, v)
                if u <= bx0 || v <= by0 || u >= bx1 || v >= by1 { touchesEdge = true; continue }
                for j in [i - 1, i + 1, i - w, i + w] where kf.mask[j] > 0 && seen[j] == 0 { seen[j] = 1; stack.append(j) }
            }
            // 轮廓伸出框外（和别的东西连成一片了）或者大小差太多的不算。
            if touchesEdge || hn < 150 || mn < hn * 0.5 || mn > hn * 3 { continue }
            out.append(Fit(id: id, u0: mu0 - x0, u1: mu1 - x1, v0: mv0 - y0, v1: mv1 - y1, mask: mn, model: hn, both: both, offset: ms / mn - hs / hn))
        }
        return out
    }
}
