import Foundation
import QuartzCore
import RealityKit
import simd

/// 扫描时的覆盖视图：扫到的地方罩上一层半透明的浅色薄膜，一眼看得出哪里拍到了、哪里还空着。
///   - 桌面 / 地面：很淡的一层薄荷色，平铺在面上；
///   - 面上的东西：每样东西一种浅色，薄膜罩在它被镜头看到过的那一面上；没拍过的那一面是空的，正好提示该往哪补。
///   （第一版是一个个小圆点，用户嫌乱。）
///
/// 做法是边扫边做一个小号的「轮廓雕刻」，和建模时雕外形同一个原理，只是格子粗、每来一张照片就更新一次：
/// 把扫描范围切成小格子，每张照片给它看得到的每个格子投一票——这格子落在画面里「面上的东西」上 = 赞成，
/// 落在桌面或远处背景上 = 反对（视线穿过它到了后面，说明它是空的）。赞成够多、反对很少的格子就是「有东西」。
/// 然后每张照片再看一遍：顺着它的每条视线最先碰到的那个格子 = 它拍到的表面，标成「扫到了」。画的就是这些格子。
///
/// 为什么不直接把深度量到的点摆出来：没有激光雷达的手机，深度是估的，会把立着的东西往它背后的桌面上「压扁」，
/// 点大多落在东西后面的空气里（实测：瓶子、纸箱上的点十有八九被侧面的照片否掉）。
/// 「这个像素是桌面还是东西」却可靠得多，所以只拿它来投票；深度只用来否掉离量到的表面很远的、靠镜头这一侧的格子。
///
/// 系统对桌面高度的估计扫的过程中会变（真机上前后差过三四厘米），每张照片的深度是按当时的桌面校的，
/// 所以格子的高度都是「比桌面高多少」，用的时候加上那张照片的（画的时候加上最新的）桌面高度。
final class ScanCloud: @unchecked Sendable {
    let entity = ModelEntity()
    private let focus: V3
    private let lock = NSLock()
    /// 这次扫的东西有多大（和建模时的 `Region.scale` 同一个算法，按第一张照片的距离定；0 = 还没定）。
    private var scale: Float = 0
    private var cell: Float = 0
    private var half: Float = 0
    private var nx = 0, ny = 0, nz = 0
    /// 每个格子：赞成票、反对票、有没有被哪张照片最先碰到、碰到它的那些镜头的方向（加起来）。
    private var vin: [UInt8] = []
    private var vout: [UInt8] = []
    private var touched: [UInt8] = []
    private var tdir: [V3] = []
    /// 桌面上扫到了的格子（tn × tn）。
    private var tableSeen: [UInt8] = []
    private var tn = 0
    private var tcell: Float = 0
    /// 最新的桌面高度。
    private var tableY: Float = 0
    private var frames = 0
    private var dirty = false
    private var lastBuild = 0.0
    private var material: CustomMaterial?
    /// 上一次每个脚印格子（nx × nz）用的颜色：同一样东西的颜色不来回变（只在主线程上用）。
    private var prevColor: [UInt8] = []
    private var lastStats = ""
    static let colors = 7

    /// 扫之前用户定的范围（米）；nil = 按第一张照片的距离定。
    private let chosen: Float?

    init(focus: V3, scale: Float? = nil) {
        self.focus = focus
        chosen = scale
    }

    @inline(__always) private static func occupied(_ i: UInt8, _ o: UInt8) -> Bool { i >= 3 && Int(o) * 7 <= Int(i) }

    /// 一张关键帧算好深度了：用它投一轮票。哪个线程调都行（几毫秒）。
    func add(_ kf: Keyframe, table: TablePlane) {
        let dw = kf.dw, dh = kf.dh
        guard dw > 8, dh > 8, kf.depth.count == dw * dh else { return }
        let cam = kf.position
        lock.lock()
        defer { lock.unlock() }
        if scale == 0 {
            scale = chosen.map { min(max($0, 1), Region.maxScale) } ?? min(max(simd_length(cam - V3(focus.x, table.y, focus.z)) / 0.7, 1), 3)
            cell = 0.014 * scale
            half = 0.5 * scale
            nx = Int((2 * half / cell).rounded()); nz = nx
            ny = Int((0.42 * scale / cell).rounded())
            let n = nx * ny * nz
            vin = [UInt8](repeating: 0, count: n)
            vout = vin
            touched = vin
            tdir = [V3](repeating: .zero, count: n)
            tcell = 0.02 * scale
            tn = Int((2 * half / tcell).rounded())
            tableSeen = [UInt8](repeating: 0, count: tn * tn)
        }
        let top = Float(ny) * cell
        tableY = table.y
        frames += 1

        // 这张照片的每个像素是什么：0 不知道，1 桌面，2 面上的东西，3 范围外的背景。
        let lens = kf.lens.scaled(to: dw, dh)
        let r0 = lens.cam.direction(V3(-lens.cx / lens.fx, lens.cy / lens.fy, -1))
        let rx = lens.cam.direction(V3(1 / lens.fx, 0, 0)), ry = lens.cam.direction(V3(0, -1 / lens.fy, 0))
        var cls = [UInt8](repeating: 0, count: dw * dh)
        kf.depth.withUnsafeBufferPointer { depth in
            for v in 0..<dh {
                for u in 0..<dw {
                    let z = depth[v * dw + u]
                    if z <= 0 { continue }
                    let p = cam + (r0 + rx * (Float(u) + 0.5) + ry * (Float(v) + 0.5)) * z
                    let h = p.y - table.y
                    let dx = p.x - focus.x, dz = p.z - focus.z
                    let inside = abs(dx) < half && abs(dz) < half
                    if h <= 0.012 + 0.012 * z {
                        cls[v * dw + u] = 1
                        if inside, h >= -(0.012 + 0.012 * z) {
                            let tx = Int((dx + half) / tcell), tz = Int((dz + half) / tcell)
                            if tx >= 0, tz >= 0, tx < tn, tz < tn { tableSeen[tz * tn + tx] = 1 }
                        }
                    } else {
                        cls[v * dw + u] = inside && h < top ? 2 : 3
                    }
                }
            }
        }

        // 投票。格子在相机里的位置一格一格累加出来，省掉逐个做矩阵乘法。
        let m = kf.inverse
        func camSpace(_ p: V3) -> V3 { let c = m * SIMD4(p.x, p.y, p.z, 1); return V3(c.x, c.y, c.z) }
        let origin = V3(focus.x - half + cell / 2, table.y + cell / 2, focus.z - half + cell / 2)
        let o = camSpace(origin)
        let sx = camSpace(origin + V3(cell, 0, 0)) - o, sy = camSpace(origin + V3(0, cell, 0)) - o, sz = camSpace(origin + V3(0, 0, cell)) - o
        let fx = lens.fx, fy = lens.fy, cx = lens.cx, cy = lens.cy
        // 找「最先碰到的格子」用的粗画面：一个像素大约一个格子那么大。
        let dist = max(simd_length(cam - V3(focus.x, table.y, focus.z)), 0.15)
        let zs = max(1, Int((cell * fx / dist).rounded(.up)))
        let zw = dw / zs + 1, zh = dh / zs + 1
        var zmin = [Float](repeating: .infinity, count: zw * zh)
        var zid = [Int32](repeating: -1, count: zw * zh)
        kf.depth.withUnsafeBufferPointer { depth in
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
                        let pix = Int(v) * dw + Int(u)
                        let k = cls[pix]
                        if k == 0 { continue }
                        let d = depth[pix]
                        var yes = false
                        if k == 2 {
                            // 东西：离量到的表面很远、靠镜头这一侧的是空的；深度会把东西压扁（量得偏远），所以留足余量。
                            yes = zc >= d - (0.04 * scale + 0.08 * d)
                        } else if d < zc - (0.03 + 0.06 * zc) {
                            // 桌面 / 背景比这格子还近得多：被范围外的什么挡住了，不说明什么。
                            continue
                        }
                        if yes {
                            if vin[i] < 255 { vin[i] += 1 }
                            if Self.occupied(vin[i], vout[i]) {
                                let zp = (Int(v) / zs) * zw + Int(u) / zs
                                if zc < zmin[zp] { zmin[zp] = zc; zid[zp] = Int32(i) }
                            }
                        } else if vout[i] < 255 {
                            vout[i] += 1
                        }
                    }
                }
            }
        }
        // 每条视线最先碰到的格子 = 这张照片拍到的表面。
        for zp in zid.indices where zid[zp] >= 0 {
            let i = Int(zid[zp])
            touched[i] = 1
            let ix = i % nx, iz = (i / nx) % nz, iy = i / (nx * nz)
            let p = origin + V3(Float(ix), Float(iy), Float(iz)) * cell
            tdir[i] += simd_normalize(cam - p)
        }
        dirty = true
        findMain()
    }

    /// 主物件 = 离扫描中心（开始扫描时镜头正对的地方）最近的那一团。高度是相对桌面的。拿着 `lock` 读写。
    private var main: (lo: V3, hi: V3)?
    private var mainSince = 0

    /// 主物件现在估在哪（世界坐标的包围盒）；还没认出来返回 nil。哪个线程调都行。
    func mainBox() -> (lo: V3, hi: V3)? {
        lock.lock()
        defer { lock.unlock() }
        guard let m = main else { return nil }
        return (V3(m.lo.x, tableY + m.lo.y, m.lo.z), V3(m.hi.x, tableY + m.hi.y, m.hi.z))
    }

    /// 给扫描界面的小模型（ScanMini）用：主物件的包围盒（高度是相对桌面的）、这次扫描的范围（半边长、高度上限、缩放）。
    func mainLocal() -> (lo: V3, hi: V3, half: Float, top: Float, scale: Float)? {
        lock.lock()
        defer { lock.unlock() }
        guard let m = main, scale > 0 else { return nil }
        return (m.lo, m.hi, half, Float(ny) * cell, scale)
    }

    /// 从第几张照片起认出了主物件（0 = 还没有）。
    var mainFrame: Int { lock.lock(); defer { lock.unlock() }; return mainSince }

    private func findMain() {
        // 脚印（从上往下看哪些格子有东西）挨着的算一团。
        var top = [Int16](repeating: -1, count: nx * nz)
        for i in vin.indices where Self.occupied(vin[i], vout[i]) {
            let q = i % (nx * nz)
            top[q] = max(top[q], Int16(i / (nx * nz)))
        }
        var seen = [Bool](repeating: false, count: nx * nz)
        var best: (d: Float, x0: Int, x1: Int, z0: Int, z1: Int, y1: Int)?
        let cx = Float(nx) / 2, cz = Float(nz) / 2
        for start in top.indices where top[start] >= 0 && !seen[start] {
            var stack = [start]
            seen[start] = true
            var x0 = nx, x1 = -1, z0 = nz, z1 = -1, y1 = 0, count = 0
            var d = Float.infinity
            while let cur = stack.popLast() {
                let x = cur % nx, z = cur / nx
                count += 1
                x0 = min(x0, x); x1 = max(x1, x); z0 = min(z0, z); z1 = max(z1, z); y1 = max(y1, Int(top[cur]))
                d = min(d, hypot(Float(x) + 0.5 - cx, Float(z) + 0.5 - cz))
                for a in -1...1 {
                    for b in -1...1 where a != 0 || b != 0 {
                        let qx = x + a, qz = z + b
                        if qx < 0 || qz < 0 || qx >= nx || qz >= nz { continue }
                        let q = qz * nx + qx
                        if top[q] >= 0, !seen[q] { seen[q] = true; stack.append(q) }
                    }
                }
            }
            // 两三个格子的是噪声；离中心太远的（超过范围的三成）不是「对准的那样东西」。
            if count < 4 || d * cell > 0.3 * half { continue }
            if best == nil || d < best!.d { best = (d, x0, x1, z0, z1, y1) }
        }
        guard let b = best else { return }
        let ox = focus.x - half, oz = focus.z - half
        main = (V3(ox + Float(b.x0) * cell, 0, oz + Float(b.z0) * cell), V3(ox + Float(b.x1 + 1) * cell, Float(b.y1 + 1) * cell, oz + Float(b.z1 + 1) * cell))
        if mainSince == 0 { mainSince = frames }
    }

    /// 每帧调（主线程）：有新东西就重做一次网格，最多每 0.35 秒一次。投票那边正忙就下一帧再说，不等。
    @MainActor
    func refresh(force: Bool = false) {
        let now = CACurrentMediaTime()
        guard force || now - lastBuild > 0.35 else { return }
        if force { lock.lock() } else if !lock.try() { return }
        guard dirty, scale > 0 else { lock.unlock(); return }
        dirty = false
        let cell = self.cell, half = self.half, nx = self.nx, ny = self.ny, nz = self.nz, tn = self.tn, tcell = self.tcell
        let ty = tableY
        let vin = self.vin, vout = self.vout, touched = self.touched, tdir = self.tdir, tableSeen = self.tableSeen
        lock.unlock()
        lastBuild = now

        @inline(__always) func occ(_ x: Int, _ y: Int, _ z: Int) -> Bool {
            if y < 0 { return true }
            if x < 0 || z < 0 || x >= nx || z >= nz || y >= ny { return false }
            let i = (y * nz + z) * nx + x
            return Self.occupied(vin[i], vout[i])
        }
        // 要画的格子：有东西、被拍到过。
        var shown: [Int32] = []
        var foot = [Int32](repeating: 0, count: nx * nz)
        var solid = 0
        for i in vin.indices where Self.occupied(vin[i], vout[i]) {
            solid += 1
            if touched[i] != 0 {
                shown.append(Int32(i))
                foot[i % (nx * nz)] += 1
            }
        }
        // 分东西：脚印挨着的是同一样。
        var comp = [Int32](repeating: -1, count: nx * nz)
        var comps: [[Int32]] = []
        for start in foot.indices where foot[start] > 0 && comp[start] < 0 {
            let id = Int32(comps.count)
            var members = [Int32(start)], head = 0
            comp[start] = id
            while head < members.count {
                let cur = Int(members[head]); head += 1
                let x = cur % nx, z = cur / nx
                for a in -1...1 {
                    for b in -1...1 where a != 0 || b != 0 {
                        let qx = x + a, qz = z + b
                        if qx < 0 || qz < 0 || qx >= nx || qz >= nz { continue }
                        let q = qz * nx + qx
                        if foot[q] > 0, comp[q] < 0 { comp[q] = id; members.append(Int32(q)) }
                    }
                }
            }
            comps.append(members)
        }
        // 上色：尽量沿用上一次的颜色（大的先挑），没有的拿一种现在用得最少的。只有两三个格子的一团是噪声，不画。
        if prevColor.count != nx * nz { prevColor = [UInt8](repeating: 0, count: nx * nz) }
        var colorOf = [UInt8](repeating: 0, count: comps.count)
        var used = [Int](repeating: 0, count: Self.colors + 1)
        var things = 0
        for i in comps.indices.sorted(by: { comps[$0].count > comps[$1].count }) {
            let dots = comps[i].reduce(0) { $0 + Int(foot[Int($1)]) }
            if dots < 4 { continue }
            var tally = [Int](repeating: 0, count: Self.colors + 1)
            for q in comps[i] { tally[Int(prevColor[Int(q)])] += 1 }
            var pick = 0
            for c in 1...Self.colors where tally[c] > 0 && used[c] == 0 && (pick == 0 || tally[c] > tally[pick]) { pick = c }
            if pick == 0 { pick = (1...Self.colors).min { used[$0] < used[$1] } ?? 1 }
            used[pick] += 1
            colorOf[i] = UInt8(pick)
            things += 1
        }
        for q in prevColor.indices { prevColor[q] = comp[q] >= 0 ? colorOf[Int(comp[q])] : 0 }

        var pos: [V3] = [], nor: [V3] = [], uv: [V2] = [], idx: [UInt32] = []
        var cells = 0
        // 桌面 / 地面：扫到的格子铺成一整片（朝上）。边上按「周围扫到了多少」慢慢淡出去：
        // 一格一格硬邦邦地亮，边缘全是锯齿，零星扫到的几格还会像碎纸片一样散在外面。
        var cover = [Float](repeating: 0, count: tn * tn)
        for i in cover.indices where tableSeen[i] != 0 { cover[i] = 1; cells += 1 }
        for _ in 0..<2 {
            var next = cover
            for tz in 0..<tn {
                for tx in 0..<tn {
                    var sum: Float = 0
                    for dz in -1...1 { for dx in -1...1 {
                        let x = tx + dx, z = tz + dz
                        if x >= 0, z >= 0, x < tn, z < tn { sum += cover[z * tn + x] }
                    } }
                    next[tz * tn + tx] = sum / 9
                }
            }
            cover = next
        }
        // 格子角上的值 = 挨着它的四格的平均。
        func corner(_ vx: Int, _ vz: Int) -> Float {
            var sum: Float = 0
            for dz in -1...0 { for dx in -1...0 {
                let x = vx + dx, z = vz + dz
                if x >= 0, z >= 0, x < tn, z < tn { sum += cover[z * tn + x] }
            } }
            return smoothstep(0.3, 0.8, sum / 4)
        }
        let tlo = V3(focus.x - half, ty + 0.003 * scale, focus.z - half)
        for tz in 0..<tn {
            for tx in 0..<tn {
                let a = [corner(tx, tz), corner(tx + 1, tz), corner(tx, tz + 1), corner(tx + 1, tz + 1)]
                if a.max()! < 0.02 { continue }
                let i = UInt32(pos.count)
                for (k, (dx, dz)) in [(0, 0), (1, 0), (0, 1), (1, 1)].enumerated() {
                    pos.append(tlo + V3(Float(tx + dx) * tcell, 0, Float(tz + dz) * tcell))
                    nor.append(V3(0, 1, 0))
                    uv.append(V2(0.5, a[k]))
                }
                idx.append(contentsOf: [i, i + 2, i + 1, i + 1, i + 2, i + 3])
            }
        }
        // 东西：把「有东西」的格子抽成一张光滑的面（和建模时抽表面同一个办法），罩在东西上。四周各留一格空的，面才封得上口；
        // 桌面以下那一层照着最底下一层来，侧面直直地落到桌面上。
        let fx = nx + 2, fy = ny + 2, fz = nz + 2
        var field = [Float](repeating: 0, count: fx * fy * fz)
        for i in vin.indices where Self.occupied(vin[i], vout[i]) {
            let q = i % (nx * nz)
            guard comp[q] >= 0, colorOf[Int(comp[q])] != 0 else { continue }
            let x = q % nx, z = q / nx, y = i / (nx * nz)
            field[((z + 1) * fy + y + 1) * fx + x + 1] = 1
            if y == 0 { field[((z + 1) * fy) * fx + x + 1] = 1 }
        }
        FineModel.blur(&field, fx, fy, fz)
        let origin = V3(focus.x - half - cell / 2, ty - cell / 2, focus.z - half - cell / 2)
        // 取 0.3 而不是 0.5：薄膜稍微往外鼓一点，罩在东西外面，而不是切进东西里。
        var mesh = FineModel.surfaceNets(field, fx, fy, fz, origin: origin, cell: cell, iso: 0.3)
        // 三角形一律朝外（只画朝镜头的那一面）。
        var six: Float = 0
        for t in mesh.tris { six += simd_dot(mesh.positions[Int(t.x)], simd_cross(mesh.positions[Int(t.y)], mesh.positions[Int(t.z)])) }
        if six < 0 { mesh.tris = mesh.tris.map { SIMD3($0.x, $0.z, $0.y) } }
        var vn = [V3](repeating: .zero, count: mesh.positions.count)
        for t in mesh.tris {
            let a = mesh.positions[Int(t.x)], b = mesh.positions[Int(t.y)], c = mesh.positions[Int(t.z)]
            let n = simd_cross(b - a, c - a)
            vn[Int(t.x)] += n; vn[Int(t.y)] += n; vn[Int(t.z)] += n
        }
        // 只留被镜头拍到过的那一面（挨着「最先碰到」的格子的三角形）：没拍过的那一面空着，正好提示该往哪补。
        var near = [UInt8](repeating: 0, count: touched.count)
        for s in shown {
            let i = Int(s)
            let x = i % nx, z = (i / nx) % nz, y = i / (nx * nz)
            for dy in -1...1 where y + dy >= 0 && y + dy < ny {
                for dz in -1...1 where z + dz >= 0 && z + dz < nz {
                    for dx in -1...1 where x + dx >= 0 && x + dx < nx { near[((y + dy) * nz + z + dz) * nx + x + dx] = 1 }
                }
            }
        }
        var drawn = 0
        let lo = V3(focus.x - half, ty, focus.z - half)
        for t in mesh.tris {
            let a = mesh.positions[Int(t.x)], b = mesh.positions[Int(t.y)], c = mesh.positions[Int(t.z)]
            let g = ((a + b + c) / 3 - lo) / cell
            if g.y < -0.2 { continue }
            let x = min(nx - 1, max(0, Int(g.x))), y = min(ny - 1, max(0, Int(g.y))), z = min(nz - 1, max(0, Int(g.z)))
            if near[(y * nz + z) * nx + x] == 0 { continue }
            var color: UInt8 = 0
            search: for r in 0...1 {
                for dz in -r...r where z + dz >= 0 && z + dz < nz {
                    for dx in -r...r where x + dx >= 0 && x + dx < nx {
                        let q = comp[(z + dz) * nx + x + dx]
                        if q >= 0, colorOf[Int(q)] != 0 { color = colorOf[Int(q)]; break search }
                    }
                }
            }
            if color == 0 { continue }
            let i = UInt32(pos.count)
            pos.append(a); pos.append(b); pos.append(c)
            nor.append(safeNormalize(vn[Int(t.x)])); nor.append(safeNormalize(vn[Int(t.y)])); nor.append(safeNormalize(vn[Int(t.z)]))
            let u = V2(Float(color) * 2 + 0.5, 1)
            uv.append(u); uv.append(u); uv.append(u)
            idx.append(contentsOf: [i, i + 1, i + 2])
            drawn += 1
        }
        lastStats = "面 \(cells) 格；有东西的格子 \(solid)，薄膜 \(drawn) 个三角形、\(things) 样"
        guard !pos.isEmpty else { return }
        var desc = MeshDescriptor(name: "cloud")
        desc.positions = MeshBuffers.Positions(pos)
        desc.normals = MeshBuffers.Normals(nor)
        desc.textureCoordinates = MeshBuffers.TextureCoordinates(uv)
        desc.primitives = .triangles(idx)
        guard let mesh = try? MeshResource.generate(from: [desc]) else { return }
        if material == nil { material = Shaders.overlay() }
        guard let material else { return }
        entity.model = ModelComponent(mesh: mesh, materials: [material])
    }

    /// 上一次画的时候有多少（日志用）。
    @MainActor
    var summary: String { "\(frames) 张照片，" + lastStats }
}
