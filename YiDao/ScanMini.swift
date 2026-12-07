import CoreGraphics
import Foundation
import QuartzCore
import simd

/// 扫描界面下面那个小模型：认出主物件以后，把它单独做成一个小号的立体模型摆在覆盖圈中间，
/// 拍到过的地方是照片上的颜色，还没拍到的地方是灰的——哪里不够一眼看得出来（以前圈中间只有一个照片张数）。
///
/// 做法和覆盖视图（ScanCloud）同一个原理，只是只管主物件那一小块、格子细得多（最长的一边切成 44 格左右）：
/// 每张照片给每个格子投票（落在东西上 = 赞成，落在桌面 / 背景上 = 反对），赞成多反对少的格子 = 有东西；
/// 再顺着每张照片的视线找最先碰到的格子 = 这张照片拍到的表面，记下拍到几次和照片上的颜色。
/// 没转到的那一面，格子还没被从侧面否掉，会顺着视线方向鼓出一截——都是灰的，转过去拍了才收成该有的形状、上颜色。
///
/// 画是自己画的（一个格子一个小方点，带深度比较），画成一张小图交给界面；视角跟着手机现在的位置走，
/// 所以它和覆盖圈是一套方位：圈的正下方是你现在站的地方。在小模型上左右拖可以转着看背面，松手转回来。
final class ScanMini: @unchecked Sendable {
    private let focus: V3
    private let lock = NSLock()
    private var frames: [(kf: Keyframe, tableY: Float)] = []

    // 格子（高度相对桌面）。
    private var lo = V3.zero
    private var cell: Float = 0
    private var nx = 0, ny = 0, nz = 0
    private var vin: [UInt8] = []
    private var vout: [UInt8] = []
    private var seen: [UInt8] = []
    private var rgb: [V3] = []
    /// 这套格子是按哪个主物件范围定的（不带余量）；范围变大了、或者缩了一大半就重定。
    private var boxLo = V3.zero, boxHi = V3.zero
    private var span: (half: Float, top: Float, scale: Float) = (0, 0, 1)

    // 要画的点（表面上的格子）。
    private struct Dot {
        var p: V3
        var n: V3
        var color: V3
        var weight: Float
    }
    private var dots: [Dot] = []
    private var center = V3.zero
    private var radius: Float = 0.1
    private var version = 0
    private(set) var rebuilds = 0

    init(focus: V3) { self.focus = focus }

    @inline(__always) private static func occupied(_ i: UInt8, _ o: UInt8) -> Bool { i >= 3 && Int(o) * 7 <= Int(i) }

    /// 一张关键帧算好深度了（覆盖视图已经用过它）。哪个线程调都行。
    func add(_ kf: Keyframe, table: TablePlane, cloud: ScanCloud) {
        guard kf.dw > 8, kf.dh > 8, kf.depth.count == kf.dw * kf.dh else { return }
        let main = cloud.mainLocal()
        lock.lock()
        defer { lock.unlock() }
        frames.append((kf, table.y))
        guard let main else { return }
        span = (main.half, main.top, main.scale)
        let grown = cell == 0 || main.lo.x < lo.x || main.lo.z < lo.z || main.hi.x > lo.x + Float(nx) * cell || main.hi.z > lo.z + Float(nz) * cell || main.hi.y > Float(ny) * cell
        let was = (boxHi.x - boxLo.x) * (boxHi.y - boxLo.y) * (boxHi.z - boxLo.z), now = (main.hi.x - main.lo.x) * (main.hi.y - main.lo.y) * (main.hi.z - main.lo.z)
        if grown || now < was * 0.45 {
            layout(main.lo, main.hi)
            for f in frames { vote(f.kf, f.tableY) }
            rehit()
        } else {
            vote(kf, table.y)
            // 早先的照片投票时格子还没定下来「有东西」，它们拍到的表面要回头补记；每隔几张从头数一遍。
            if frames.count % 4 == 0 { rehit() } else { hit(kf, table.y) }
        }
        surface()
    }

    private func layout(_ a: V3, _ b: V3) {
        boxLo = a; boxHi = b
        let size = b - a
        let longest = max(size.x, size.y, size.z, 0.02)
        let pad = 0.12 * longest + 0.014 * span.scale
        cell = max(longest / 44, 0.002)
        lo = V3(a.x - pad, 0, a.z - pad)
        nx = max(4, Int(((size.x + 2 * pad) / cell).rounded(.up)))
        nz = max(4, Int(((size.z + 2 * pad) / cell).rounded(.up)))
        ny = max(4, Int(((b.y + pad) / cell).rounded(.up)))
        let n = nx * ny * nz
        vin = [UInt8](repeating: 0, count: n)
        vout = vin
        seen = vin
        rgb = [V3](repeating: .zero, count: n)
        center = V3((a.x + b.x) / 2, b.y / 2, (a.z + b.z) / 2)
        radius = max(simd_length(V3(size.x, b.y, size.z)) / 2, 0.02)
        rebuilds += 1
    }

    /// 每个格子在这张照片里落在哪：回调（格子编号、深度图上的像素、到镜头的距离）。
    private func project(_ kf: Keyframe, _ tableY: Float, _ body: (Int, Int, Int, Float) -> Void) {
        let dw = kf.dw, dh = kf.dh
        let lens = kf.lens.scaled(to: dw, dh)
        let m = kf.inverse
        func camSpace(_ p: V3) -> V3 { let c = m * SIMD4(p.x, p.y, p.z, 1); return V3(c.x, c.y, c.z) }
        let origin = V3(lo.x + cell / 2, tableY + cell / 2, lo.z + cell / 2)
        let o = camSpace(origin)
        let sx = camSpace(origin + V3(cell, 0, 0)) - o, sy = camSpace(origin + V3(0, cell, 0)) - o, sz = camSpace(origin + V3(0, 0, cell)) - o
        let fx = lens.fx, fy = lens.fy, cx = lens.cx, cy = lens.cy
        for iy in 0..<ny {
            for iz in 0..<nz {
                var c = o + sy * Float(iy) + sz * Float(iz)
                var i = (iy * nz + iz) * nx
                for _ in 0..<nx {
                    defer { c += sx; i += 1 }
                    let zc = -c.z
                    if zc < 0.05 { continue }
                    let u = cx + fx * c.x / zc, v = cy - fy * c.y / zc
                    if u < 0 || v < 0 || u >= Float(dw) || v >= Float(dh) { continue }
                    body(i, Int(u), Int(v), zc)
                }
            }
        }
    }

    private func vote(_ kf: Keyframe, _ tableY: Float) {
        let dw = kf.dw
        let cam = kf.position
        let lens = kf.lens.scaled(to: kf.dw, kf.dh)
        let r0 = lens.cam.direction(V3(-lens.cx / lens.fx, lens.cy / lens.fy, -1))
        let rx = lens.cam.direction(V3(1 / lens.fx, 0, 0)), ry = lens.cam.direction(V3(0, -1 / lens.fy, 0))
        let half = span.half, top = span.top, scale = span.scale
        kf.depth.withUnsafeBufferPointer { depth in
            project(kf, tableY) { i, u, v, zc in
                let d = depth[v * dw + u]
                if d <= 0 { return }
                // 这个像素是什么：桌面、范围里的东西、还是范围外的背景（和覆盖视图同一套判断）。
                let p = cam + (r0 + rx * (Float(u) + 0.5) + ry * (Float(v) + 0.5)) * d
                let h = p.y - tableY
                let thing = h > 0.012 + 0.012 * d && abs(p.x - focus.x) < half && abs(p.z - focus.z) < half && h < top
                if thing {
                    if zc >= d - (0.04 * scale + 0.08 * d) {
                        if vin[i] < 255 { vin[i] += 1 }
                        return
                    }
                } else if d < zc - (0.03 + 0.06 * zc) {
                    return
                }
                if vout[i] < 255 { vout[i] += 1 }
            }
        }
    }

    /// 这张照片顺着视线最先碰到的格子：记一次「拍到了」，颜色加进去。
    private func hit(_ kf: Keyframe, _ tableY: Float) {
        let dw = kf.dw, dh = kf.dh
        let lens = kf.lens.scaled(to: dw, dh)
        let dist = max(simd_length(kf.position - V3(center.x, tableY + center.y, center.z)), 0.1)
        let zs = max(1, Int((cell * lens.fx / dist).rounded(.up)))
        let zw = dw / zs + 1, zh = dh / zs + 1
        var zmin = [Float](repeating: .infinity, count: zw * zh)
        var zid = [Int32](repeating: -1, count: zw * zh)
        var zuv = [SIMD2<Int32>](repeating: .zero, count: zw * zh)
        project(kf, tableY) { i, u, v, zc in
            guard Self.occupied(vin[i], vout[i]) else { return }
            let zp = (v / zs) * zw + u / zs
            if zc < zmin[zp] { zmin[zp] = zc; zid[zp] = Int32(i); zuv[zp] = SIMD2(Int32(u), Int32(v)) }
        }
        let w = kf.w, h = kf.h
        guard kf.rgba.count >= w * h * 4 else { return }
        kf.rgba.withUnsafeBufferPointer { px in
            for zp in zid.indices where zid[zp] >= 0 {
                let i = Int(zid[zp])
                let x = min(w - 1, (Int(zuv[zp].x) * 2 + 1) * w / (2 * dw)), y = min(h - 1, (Int(zuv[zp].y) * 2 + 1) * h / (2 * dh))
                let q = (y * w + x) * 4
                if seen[i] < 255 { seen[i] += 1 }
                rgb[i] += V3(Float(px[q]), Float(px[q + 1]), Float(px[q + 2]))
            }
        }
    }

    private func rehit() {
        for i in seen.indices { seen[i] = 0; rgb[i] = .zero }
        for f in frames { hit(f.kf, f.tableY) }
    }

    /// 表面上的格子（有东西、六个邻居里有空的）变成要画的点。
    private func surface() {
        @inline(__always) func occ(_ x: Int, _ y: Int, _ z: Int) -> Bool {
            if y < 0 { return true }
            if x < 0 || z < 0 || x >= nx || z >= nz || y >= ny { return false }
            let i = (y * nz + z) * nx + x
            return Self.occupied(vin[i], vout[i])
        }
        var out: [Dot] = []
        out.reserveCapacity(dots.count + 256)
        var slot = [Int32](repeating: -1, count: nx * ny * nz)
        var cells: [SIMD3<Int32>] = []
        for y in 0..<ny {
            for z in 0..<nz {
                for x in 0..<nx where occ(x, y, z) {
                    if occ(x - 1, y, z), occ(x + 1, y, z), occ(x, y + 1, z), occ(x, y, z - 1), occ(x, y, z + 1), y == 0 || occ(x, y - 1, z) { continue }
                    // 朝外的方向：往空的邻居那边。
                    var n = V3.zero
                    for a in -1...1 { for b in -1...1 { for c in -1...1 where a != 0 || b != 0 || c != 0 {
                        if !occ(x + a, y + b, z + c) { n += V3(Float(a), Float(b), Float(c)) }
                    } } }
                    let len = simd_length(n)
                    let i = (y * nz + z) * nx + x
                    let s = seen[i]
                    slot[i] = Int32(out.count)
                    cells.append(SIMD3(Int32(x), Int32(y), Int32(z)))
                    out.append(Dot(p: lo + (V3(Float(x), Float(y), Float(z)) + 0.5) * cell, n: len > 0 ? n / len : V3(0, 1, 0),
                                   color: s > 0 ? rgb[i] / (Float(s) * 255) : .zero, weight: min(Float(s), 2) / 2))
                }
            }
        }
        // 「拍到没有」和颜色在表面上抹匀一点：视线是按粗一号的像素找最先碰到的格子的，挨着的格子总有漏记的，
        // 不抹的话拍到的那一面上全是一粒粒灰点，分不清哪块是真没拍到。
        let raw = out
        for k in raw.indices {
            let q = cells[k]
            var w: Float = 0, count: Float = 0
            var col = V3.zero
            for a in -1...1 { for b in -1...1 { for c in -1...1 {
                let x = Int(q.x) + a, y = Int(q.y) + b, z = Int(q.z) + c
                if x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz { continue }
                let j = slot[(y * nz + z) * nx + x]
                if j < 0 { continue }
                let o = raw[Int(j)]
                count += 1
                w += o.weight
                col += o.color * o.weight
            } } }
            if w > 0 { out[k].color = col / w }
            out[k].weight = count > 0 ? min(1, w / count * 1.6) : 0
        }
        dots = out
        version += 1
    }

    /// 现在有多少表面拍到了（界面和日志用）。
    var summary: String {
        lock.lock(); defer { lock.unlock() }
        let got = dots.filter { $0.weight > 0 }.count
        return String(format: "小模型 %d×%d×%d 格（每格 %.1f 毫米），表面 %d 个点，拍到的 %d%%，重定过 %d 次", nx, ny, nz, cell * 1000, dots.count,
                      dots.isEmpty ? 0 : got * 100 / dots.count, rebuilds)
    }

    private var lastKey = SIMD4<Float>(repeating: .nan)
    private var lastVersion = -1

    /// 从 `eye`（手机现在的位置）看过去画一张 `side`×`side` 的小图；`spin` = 用户拖着多转的角度。
    /// 没东西可画、或者和上次画的一样（没新照片、手机没动）返回 nil。主线程调；后台正在投票就下次再说。
    func render(eye: V3, tableY: Float, spin: Float, side: Int) -> CGImage? {
        guard lock.try() else { return nil }
        let dots = self.dots, c = center, radius = self.radius, cell = self.cell, version = self.version
        lock.unlock()
        guard dots.count > 20 else { return nil }
        var d = eye - V3(c.x, tableY + c.y, c.z)
        let az = atan2(d.x, d.z) + spin
        // 太平、太俯都看不清：仰角收在 12°～65°。
        let el = min(max(atan2(d.y, max(hypot(d.x, d.z), 1e-3)), 0.21), 1.13)
        let key = SIMD4(az, el, Float(side), 0)
        if version == lastVersion, simd_reduce_max(simd_abs(key - lastKey)) < 0.01 { return nil }
        lastKey = key
        lastVersion = version
        d = V3(cos(el) * sin(az), sin(el), cos(el) * cos(az))
        let f = -d
        let right = simd_normalize(simd_cross(f, V3(0, 1, 0))), up = simd_cross(right, f)
        let s = Float(side) * 0.5 / radius
        let r = max(1, Int((s * cell * 0.72).rounded(.up)))
        let light = simd_normalize(d * 0.55 + up * 0.75 - right * 0.35)
        var px = [UInt8](repeating: 0, count: side * side * 4)
        var zbuf = [Float](repeating: .infinity, count: side * side)
        let half = Float(side) / 2
        for dot in dots {
            let q = dot.p - c
            let x = Int(half + simd_dot(q, right) * s), y = Int(half - simd_dot(q, up) * s)
            let z = simd_dot(q, f)
            if x + r < 0 || y + r < 0 || x - r >= side || y - r >= side { continue }
            let shade = 0.52 + 0.48 * max(0, simd_dot(dot.n, light))
            // 没拍到 = 淡蓝的网点（半透的「虚影」，和任何真实颜色都不会混）；拍到得少 = 颜色淡；拍够了 = 照片上的颜色。
            let ghost = dot.weight < 0.3
            let grey = V3(0.62, 0.76, 0.95) * (0.62 + 0.38 * shade)
            let lit = dot.color * (0.72 + 0.28 * shade)
            let col = ghost ? grey : grey + (lit - grey) * min(1, dot.weight * 1.25)
            let cr = UInt8(min(max(col.x, 0), 1) * 255), cg = UInt8(min(max(col.y, 0), 1) * 255), cb = UInt8(min(max(col.z, 0), 1) * 255)
            for yy in max(0, y - r)...min(side - 1, y + r) {
                for xx in max(0, x - r)...min(side - 1, x + r) {
                    let i = yy * side + xx
                    if z < zbuf[i] {
                        zbuf[i] = z
                        // 虚影只画一半的点（两像素一格的棋盘），另一半透出后面。
                        let on = !ghost || ((xx >> 1) + (yy >> 1)) & 1 == 0
                        px[i * 4] = on ? cr : 0; px[i * 4 + 1] = on ? cg : 0; px[i * 4 + 2] = on ? cb : 0; px[i * 4 + 3] = on ? 255 : 0
                    }
                }
            }
        }
        // 轮廓描一圈深色边：小图叠在相机画面上，没有边会糊进背景里。
        var edge = [Bool](repeating: false, count: side * side)
        for y in 1..<(side - 1) {
            for x in 1..<(side - 1) where px[(y * side + x) * 4 + 3] == 0 {
                if px[(y * side + x - 1) * 4 + 3] != 0 || px[(y * side + x + 1) * 4 + 3] != 0 || px[((y - 1) * side + x) * 4 + 3] != 0 || px[((y + 1) * side + x) * 4 + 3] != 0 { edge[y * side + x] = true }
            }
        }
        for i in edge.indices where edge[i] { px[i * 4] = 20; px[i * 4 + 1] = 22; px[i * 4 + 2] = 26; px[i * 4 + 3] = 150 }
        // 上面写的不是预乘的；边是半透明的，按预乘改一下。
        for i in edge.indices where edge[i] { px[i * 4] = 12; px[i * 4 + 1] = 13; px[i * 4 + 2] = 15 }
        let data = Data(px) as CFData
        guard let provider = CGDataProvider(data: data) else { return nil }
        return CGImage(width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: side * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue), provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}
