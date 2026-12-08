// 在 Mac 上跑手机本机多视角重建那份代码（YiDao/MVS/*.swift），拿一次真扫描的任务目录验证它。
//   swiftc -O -parse-as-library YiDao/MVS/*.swift tools/photo/mvstest.swift -o tools/photo/mvstest
//   tools/photo/mvstest <任务目录> [side=1536] [count=0] [stage=align]
// 对齐的相机写到 <任务目录>/mvspose.json（和 p<编号>.json 同样的 cam 格式），可以和苹果照片建模算的相机比。
import CoreGraphics
import Foundation
import ImageIO
import simd

@main
struct MVSTest {
    static func main() async {
        setvbuf(stdout, nil, _IOLBF, 0)
        let args = CommandLine.arguments
        guard args.count > 1 else { print("用法：mvstest <任务目录> [side=N] [count=N]"); exit(2) }
        let job = URL(fileURLWithPath: args[1], isDirectory: true)
        func option(_ name: String) -> String? { args.dropFirst(2).first { $0.hasPrefix(name + "=") }.map { String($0.dropFirst(name.count + 1)) } }
        let side = Int(option("side") ?? "") ?? 1536
        let count = Int(option("count") ?? "") ?? 0
        let t0 = Date()
        if let sdir = option("session") {
            // 拿一次「玩」的录像（f<编号>.jpg + meta.json）逐帧对这次扫描的地图，看 ARKit 漂了多少。
            guard let scene = MVS.readScene(job) else { print("没有 meta.json"); exit(1) }
            var views = MVS.readViews(job, side: side, count: count)
            let aligned = try! MVS.align(&views, scene: scene, say: { _ in })
            let map = MVS.RelocMap(aligned, views: views)
            let sd = URL(fileURLWithPath: sdir)
            let meta = try! JSONSerialization.jsonObject(with: Data(contentsOf: sd.appendingPathComponent("meta.json"))) as! [String: Any]
            let frames = meta["frames"] as! [[String: Any]]
            let step = Int(option("step") ?? "") ?? 10
            var fix = MVS.RelocResult(yaw: 0, t: .zero, inliers: 0, matches: 0, error: 0, note: "")
            func n(_ v: Any?) -> Double { (v as? NSNumber)?.doubleValue ?? 0 }
            // offyaw=度 offmm=毫米：给录像的相机加一个固定偏差（模拟 App 重开后 ARKit 换了世界），看能不能整张图找回来。
            let offYaw = Double(option("offyaw") ?? "") ?? 0, offMM = Double(option("offmm") ?? "") ?? 0
            let off = MVS.RelocResult(yaw: -offYaw * .pi / 180, t: SIMD3(-offMM, -offMM * 0.2, offMM * 0.5) / 1000, inliers: 0, matches: 0, error: 0, note: "")
            var got = 0, tried = 0
            for i in stride(from: 0, to: frames.count, by: step) {
                let f = frames[i]
                let m = (f["cam"] as! [Any]).map { n($0) }
                let r = simd_double3x3(columns: (SIMD3(m[0], m[1], m[2]), SIMD3(m[4], m[5], m[6]), SIMD3(m[8], m[9], m[10])))
                let cam = off.apply(MVS.Camera(r: MVS.orthonormalized(r), c: SIMD3(m[12], m[13], m[14]), fx: n(f["fx"]), fy: n(f["fy"]), cx: n(f["cx"]), cy: n(f["cy"]), w: Int(n(f["w"])), h: Int(n(f["h"]))))
                guard let (rgba, w, h) = MVS.decodeRGBA(sd.appendingPathComponent("f\(i).jpg"), side: 0) else { continue }
                var g = MVS.Gray(w: w, h: h)
                for k in 0..<(w * h) { g.px[k] = (0.299 * Float(rgba[k * 4]) + 0.587 * Float(rgba[k * 4 + 1]) + 0.114 * Float(rgba[k * 4 + 2])) / 255 }
                tried += 1
                let guess = fix.apply(cam)
                guard let r = MVS.relocate(map, image: g, cam: guess) else { print(String(format: "  %6.1f 秒：没对上", n(f["t"]))); continue }
                let total = MVS.RelocResult.then(fix, r)
                if r.inliers >= 25 { fix = total; got += 1 }
                print(String(format: "  %6.1f 秒：修正 转 %+.2f° 挪 (%+.1f, %+.1f, %+.1f) 毫米，%d 内点，误差 %.1f 像素", n(f["t"]), total.yaw * 180 / .pi, total.t.x * 1000, total.t.y * 1000, total.t.z * 1000, r.inliers, r.error))
            }
            print("对上 \(got)/\(tried) 帧")
            exit(0)
        }
        if option("reloc") == "1" {
            // 对准测试：全部照片对齐，地图只用 4/5 的照片建；剩下的照片相机加上已知偏差，看能不能找回来。
            guard let scene = MVS.readScene(job) else { print("没有 meta.json"); exit(1) }
            var views = MVS.readViews(job, side: side, count: count)
            let aligned = try! MVS.align(&views, scene: scene, say: { _ in })
            let held = Set(stride(from: 2, to: views.count, by: 5))
            let t1 = Date()
            let map = MVS.RelocMap(aligned, views: views, exclude: held)
            let data = map.data()
            print(String(format: "地图：%d 个点，%d KB（%.2f 秒）", map.count, data.count / 1024, Date().timeIntervalSince(t1)))
            let map2 = MVS.RelocMap(data: data)!
            let yawDeg = Double(option("yaw") ?? "") ?? 3, shift = Double(option("shift") ?? "") ?? 0.03
            let global = option("global") == "1"
            let scaleTo = Double(option("img") ?? "") ?? 0
            var errs: [Double] = [], yerrs: [Double] = [], ok = 0
            for k in held.sorted() {
                let v = views[k]
                var g = v.gray.float(), cam = v.cam
                if scaleTo > 0 {
                    let s = scaleTo / Double(max(g.w, g.h))
                    let w = Int(Double(g.w) * s), h = Int(Double(g.h) * s)
                    g = MVS.resampleGray(g, w, h); cam = cam.scaled(s)
                }
                // 偏差：真正的相机 = D × 以为的相机，所以以为的 = D⁻¹ × 真的。
                let D = MVS.RelocResult(yaw: yawDeg * .pi / 180, t: SIMD3(shift, shift * 0.3, -shift * 0.7), inliers: 0, matches: 0, error: 0, note: "")
                var wrong = cam
                wrong.r = MVS.rotY(-D.yaw) * cam.r
                wrong.c = MVS.rotY(-D.yaw) * (cam.c - D.t)
                guard let r = global ? MVS.relocate(map2, image: g, cam: wrong, radius: nil).flatMap({ a -> MVS.RelocResult? in
                    guard let b = MVS.relocate(map2, image: g, cam: a.apply(wrong), radius: 10) else { return a }
                    var c = MVS.RelocResult.then(a, b); c.inliers = b.inliers; c.note = a.note + "；" + b.note; return c
                }) : MVS.relocate(map2, image: g, cam: wrong) else { print("  照片 \(v.index)：没对上"); continue }
                let fixed = r.apply(wrong)
                let e = simd_length(fixed.c - cam.c) * 1000, ye = abs(r.yaw - D.yaw) * 180 / .pi
                errs.append(e); yerrs.append(ye)
                if e < 10 { ok += 1 }
                print(String(format: "  照片 %d：位置差 %.1f 毫米，转角差 %.2f°；%@", v.index, e, ye, r.note))
            }
            errs.sort(); yerrs.sort()
            print(String(format: "对上 %d/%d 张（10 毫米以内），位置差中位 %.1f 毫米，转角差中位 %.2f°", ok, held.count, errs.isEmpty ? -1 : errs[errs.count / 2], yerrs.isEmpty ? -1 : yerrs[yerrs.count / 2]))
            exit(0)
        }
        if option("run") == "1" {
            // App 里走的那条路（MVS.reconstruct），原样跑一遍。
            do {
                var o = MVS.Options()
                o.count = count
                if let v = option("iters").flatMap(Int.init) { o.depth.iterations = v }
                if let v = option("geo").flatMap(Int.init) { o.depth.geomIterations = v }
                if let v = option("src").flatMap(Int.init) { o.depth.sources = v }
                if let v = option("dside").flatMap(Int.init) { o.depth.side = v }
                if let v = option("grid").flatMap(Int.init) { o.grid = v }
                if let v = option("ba").flatMap(Int.init) { MVS.baIters = v }
                let out = try MVS.reconstruct(job: job, options: o, say: { print("  " + $0 + "  [\(footprintMB()) MB]") }, progress: { _ in })
                try? FileManager.default.createDirectory(at: job.appendingPathComponent("mvsdbg"), withIntermediateDirectories: true)
                writeTextured(out, job.appendingPathComponent("mvsdbg/tex.obj"))
                writeYDP(out, job.appendingPathComponent("mvsdbg/mvs.ydp"))
                print(out.note)
            } catch { print("没成：\(error)"); exit(1) }
            print(String(format: "一共 %.1f 秒", Date().timeIntervalSince(t0)))
            return
        }
        guard let scene = MVS.readScene(job) else { print("没有 meta.json"); exit(1) }
        var views = MVS.readViews(job, side: side, count: count)
        print(String(format: "读了 %d 张照片 %d×%d（%.1f 秒）", views.count, views.first?.gray.w ?? 0, views.first?.gray.h ?? 0, Date().timeIntervalSince(t0)))
        MVS.holdout = 0.2
        MVS.refineFocal = option("focal") != "0"
        let aligned: MVS.AlignResult
        do {
            aligned = try MVS.align(&views, scene: scene, say: { print("  " + $0) })
        } catch {
            print("没成：\(error)"); exit(1)
        }
        // 诊断：同一批轨迹，换不同的相机重新三角化，看重投影误差。
        func rms(_ cams: [MVS.Camera], _ name: String) {
            var errs: [Double] = []
            for t in MVS.heldOut {
                guard let x = MVS.triangulate(cams, t.obs, minAngle: 0.5) else { continue }
                for o in t.obs { let p = cams[o.view].project(x); errs.append(simd_length(SIMD2(p.u, p.v) - o.uv)) }
            }
            // 误差的径向分量（往外为正）按离画面中心多远分档：有镜头畸变的话会随半径系统性变大。
            var bins = [(Double, Int)](repeating: (0, 0), count: 6)
            for t in MVS.heldOut {
                guard let x = MVS.triangulate(cams, t.obs, minAngle: 0.5) else { continue }
                for o in t.obs {
                    let c = cams[o.view]
                    let p = cams[o.view].project(x)
                    let rv = SIMD2(o.uv.x - c.cx, o.uv.y - c.cy)
                    let rn = simd_length(rv) / (Double(max(c.w, c.h)) / 2)
                    let b = min(Int(rn * 4), 5)
                    bins[b].0 += simd_dot(o.uv - SIMD2(p.u, p.v), rv / max(simd_length(rv), 1)); bins[b].1 += 1
                }
            }
            print("    径向误差（观测 - 投影，往外为正）按半径：" + bins.map { String(format: "%.2f(%d)", $0.0 / Double(max($0.1, 1)), $0.1) }.joined(separator: " "))
            errs.sort()
            let r = (errs.map { $0 * $0 }.reduce(0, +) / Double(max(errs.count, 1))).squareRoot()
            print(String(format: "  [%@] 留出的轨迹重投影：均方根 %.2f、中位 %.2f、90%% %.2f 像素（%d 次）", name, r, errs[errs.count / 2], errs[errs.count * 9 / 10], errs.count))
        }
        rms(views.map { $0.prior }, "ARKit")
        rms(views.map { $0.cam }, "对齐后")
        if let d = try? Data(contentsOf: job.appendingPathComponent("applecam.json")), let arr = try? JSONSerialization.jsonObject(with: d) as? [[String: Any]] {
            var byIndex: [Int: [Double]] = [:]
            for a in arr { if let i = a["index"] as? Int, let m = a["cam"] as? [Double] { byIndex[i] = m } }
            let cams = views.map { v -> MVS.Camera in
                guard let m = byIndex[v.index] else { return v.prior }
                var c = v.prior
                c.r = MVS.orthonormalized(simd_double3x3(columns: (SIMD3(m[0], m[1], m[2]), SIMD3(m[4], m[5], m[6]), SIMD3(m[8], m[9], m[10]))))
                c.c = SIMD3(m[12], m[13], m[14])
                return c
            }
            rms(cams, "苹果")
        }
        if option("stage") != "align" {
            do {
                let gpu = try MVS.GPU()
                var dopt = MVS.DepthOptions()
                dopt.side = Int(option("mvs") ?? "") ?? dopt.side
                dopt.iterations = Int(option("iters") ?? "") ?? dopt.iterations
                dopt.geomIterations = Int(option("geo") ?? "") ?? dopt.geomIterations
                dopt.minAgree = Int(option("agree") ?? "") ?? dopt.minAgree
                dopt.relDepth = Float(option("rel") ?? "") ?? dopt.relDepth
                dopt.erode = Int(option("erode") ?? "") ?? dopt.erode
                dopt.sources = Int(option("src") ?? "") ?? dopt.sources
                let maps = try MVS.depthMaps(views, tracks: aligned.tracks, scene: scene, options: dopt, gpu: gpu, say: { print("  " + $0) }, progress: { _ in })
                dumpDepth(maps, views, job: job, scene: scene)
                var lo = SIMD3<Float>(scene.lo), hi = SIMD3<Float>(scene.hi)
                lo.y = max(lo.y, Float(scene.tableY - 0.012 * scene.scale))
                let masks = option("mask") == "0" ? nil : MVS.masks(views, cams: maps.cams, scene: scene, w: maps.w, h: maps.h, say: { print("  " + $0) })
                if let masks { dumpMasks(masks, maps, views, job: job) }
                var grid = try MVS.fuse(maps, lo: lo, hi: hi, maxDim: Int(option("grid") ?? "") ?? 200, truncVoxels: Float(option("trunc") ?? "") ?? 8, robust: Float(option("robust") ?? "") ?? 0.5, masks: masks, gpu: gpu, say: { print("  " + $0) })
                if option("hullonly") == "1" { for i in 0..<grid.tsdf.count { grid.weight[i] = 0; grid.tsdf[i] = 1 } }
                MVS.applyHull(&grid, tableY: Float(scene.tableY), margin: Float(0.002 * scene.scale), carve: Float(option("carve") ?? "") ?? 0.25)
                if !grid.hullNote.isEmpty { print("  " + grid.hullNote) }
                if option("fill") != "0" { MVS.fillUnseen(&grid, minSeen: Float(option("fill") ?? "") ?? 0.6) }
                if option("cav") != "0" { MVS.fillCavities(&grid, seal: Int(option("cav") ?? "") ?? 2) }
                MVS.blur(&grid, passes: Int(option("blur") ?? "") ?? 2)
                var mesh = MVS.surface(grid, minWeight: Float(option("minw") ?? "") ?? 0.5)
                mesh = MVS.keepLarge(mesh)
                MVS.smooth(&mesh, iterations: Int(option("smooth") ?? "") ?? 10)
                print("  网格：\(mesh.positions.count) 个顶点、\(mesh.tris.count) 个三角形")
                writeOBJ(mesh, job.appendingPathComponent("mvsdbg/mesh.obj"))
                let target = Int(option("tris") ?? "") ?? 50000
                if target > 0 {
                    let ts = Date()
                    let small = MVS.simplify(mesh, target: target)
                    print(String(format: "  减面：%d → %d 个三角形（%.1f 秒）", mesh.tris.count, small.tris.count, Date().timeIntervalSince(ts)))
                    let tex = try MVS.texture(small, views: views, say: { print("  " + $0) })
                    writeTextured(tex, job.appendingPathComponent("mvsdbg/tex.obj"))
                }
            } catch { print("深度图没成：\(error)"); exit(1) }
        }
        var out: [[String: Any]] = []
        for v in views {
            let r = v.cam.r, c = v.cam.c
            let m: [Double] = [r[0][0], r[0][1], r[0][2], 0, r[1][0], r[1][1], r[1][2], 0, r[2][0], r[2][1], r[2][2], 0, c.x, c.y, c.z, 1]
            out.append(["index": v.index, "cam": m])
        }
        try? JSONSerialization.data(withJSONObject: out).write(to: job.appendingPathComponent("mvspose.json"))
        print(String(format: "一共 %.1f 秒", Date().timeIntervalSince(t0)))
    }

    /// 调试：几张深度图存成灰度 PNG（和照片拼在一起），所有深度图的点存成 PLY。
    static func dumpDepth(_ maps: MVS.DepthMaps, _ views: [MVS.View], job: URL, scene: MVS.Scene) {
        let dir = job.appendingPathComponent("mvsdbg", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let w = maps.w, h = maps.h
        for k in stride(from: 0, to: views.count, by: max(1, views.count / 6)) {
            let d = Array(maps.depth(k))
            let vals = d.filter { $0 > 0 }.sorted()
            guard vals.count > 100 else { continue }
            let lo = vals[vals.count / 50], hi = vals[vals.count * 49 / 50]
            var px = [UInt8](repeating: 0, count: w * 2 * h * 4)
            let v = views[k]
            let sx = Double(v.sw) / Double(w)
            for y in 0..<h {
                for x in 0..<w {
                    let gi = (min(v.sh - 1, Int(Double(y) * sx)) * v.sw + min(v.sw - 1, Int(Double(x) * sx))) * 4
                    let o = (y * w * 2 + x) * 4
                    px[o] = v.small[gi]; px[o + 1] = v.small[gi + 1]; px[o + 2] = v.small[gi + 2]; px[o + 3] = 255
                    let dv = d[y * w + x]
                    let o2 = (y * w * 2 + w + x) * 4
                    if dv > 0 {
                        let t = 1 - min(max((dv - lo) / max(hi - lo, 1e-6), 0), 1)
                        px[o2] = UInt8(40 + 215 * t); px[o2 + 1] = UInt8(255 * t * t); px[o2 + 2] = UInt8(255 * (1 - t)); px[o2 + 3] = 255
                    } else { px[o2 + 3] = 255 }
                }
            }
            savePNG(px, w * 2, h, dir.appendingPathComponent("depth\(v.index).png"))
        }
        // 点云
        var lines: [String] = []
        for k in 0..<views.count {
            let c = maps.cams[k]
            let d = Array(maps.depth(k))
            let v = views[k]
            let sx = Double(v.sw) / Double(w)
            for y in stride(from: 0, to: h, by: 2) {
                for x in stride(from: 0, to: w, by: 2) {
                    let dv = Double(d[y * w + x])
                    if dv <= 0 { continue }
                    let p = c.c + c.ray(Double(x), Double(y)) * dv
                    let gi = (min(v.sh - 1, Int(Double(y) * sx)) * v.sw + min(v.sw - 1, Int(Double(x) * sx))) * 4
                    lines.append(String(format: "%.5f %.5f %.5f %d %d %d", p.x, p.y, p.z, v.small[gi], v.small[gi + 1], v.small[gi + 2]))
                }
            }
        }
        let head = "ply\nformat ascii 1.0\nelement vertex \(lines.count)\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        try? (head + lines.joined(separator: "\n") + "\n").write(to: dir.appendingPathComponent("points.ply"), atomically: true, encoding: .utf8)
        print("  调试图在 \(dir.path)，点云 \(lines.count) 个点")
    }

    static func dumpMasks(_ masks: [[UInt8]], _ maps: MVS.DepthMaps, _ views: [MVS.View], job: URL) {
        let dir = job.appendingPathComponent("mvsdbg", isDirectory: true)
        let w = maps.w, h = maps.h
        for k in stride(from: 0, to: views.count, by: max(1, views.count / 6)) {
            let v = views[k]
            let sx = Double(v.sw) / Double(w)
            var px = [UInt8](repeating: 255, count: w * h * 4)
            for y in 0..<h {
                for x in 0..<w {
                    let gi = (min(v.sh - 1, Int(Double(y) * sx)) * v.sw + min(v.sw - 1, Int(Double(x) * sx))) * 4
                    let o = (y * w + x) * 4
                    let m = masks[k][y * w + x]
                    let f: Double = m == 1 ? 1 : m == 0 ? 0.25 : 0.6
                    px[o] = UInt8(Double(v.small[gi]) * f); px[o + 1] = UInt8(Double(v.small[gi + 1]) * f); px[o + 2] = UInt8(min(255, Double(v.small[gi + 2]) * f + (m == 255 ? 80 : 0)))
                }
            }
            savePNG(px, w, h, dir.appendingPathComponent("mask\(v.index).png"))
        }
    }

    static func writeTextured(_ t: MVS.Textured, _ url: URL) {
        let base = url.deletingPathExtension().lastPathComponent
        try? t.jpeg.write(to: url.deletingLastPathComponent().appendingPathComponent(base + ".jpg"))
        try? "newmtl m\nKd 1 1 1\nmap_Kd \(base).jpg\n".write(to: url.deletingLastPathComponent().appendingPathComponent(base + ".mtl"), atomically: true, encoding: .utf8)
        var s = "mtllib \(base).mtl\nusemtl m\n"
        for p in t.positions { s += "v \(p.x) \(p.y) \(p.z)\n" }
        for uv in t.uvs { s += "vt \(uv.x) \(1 - uv.y)\n" }
        for (f, tri) in t.tris.enumerated() { s += "f \(tri.x + 1)/\(f * 3 + 1) \(tri.y + 1)/\(f * 3 + 2) \(tri.z + 1)/\(f * 3 + 3)\n" }
        try? s.write(to: url, atomically: true, encoding: .utf8)
    }

    static func writeOBJ(_ m: MVS.Mesh, _ url: URL) {
        var s = ""
        s.reserveCapacity(m.positions.count * 40 + m.tris.count * 30)
        for p in m.positions { s += "v \(p.x) \(p.y) \(p.z)\n" }
        for t in m.tris { s += "f \(t.x + 1) \(t.y + 1) \(t.z + 1)\n" }
        try? s.write(to: url, atomically: true, encoding: .utf8)
    }

    static func savePNG(_ px: [UInt8], _ w: Int, _ h: Int, _ url: URL) {
        var data = px
        data.withUnsafeMutableBytes { b in
            guard let ctx = CGContext(data: b.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue), let img = ctx.makeImage(),
                  let dst = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil) else { return }
            CGImageDestinationAddImage(dst, img, nil)
            CGImageDestinationFinalize(dst)
        }
    }
}

func footprintMB() -> Int {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) } }
    return kr == KERN_SUCCESS ? Int(info.phys_footprint >> 20) : -1
}

/// App 认的格式（PhotoModel.decode）："YDP1" 顶点数 三角形数 贴图字节数，位置、三角形、每角贴图坐标（左上为原点）、JPEG。
func writeYDP(_ t: MVS.Textured, _ url: URL) {
    var d = Data("YDP1".utf8)
    func u32(_ v: Int) { var x = UInt32(v).littleEndian; d.append(Data(bytes: &x, count: 4)) }
    func f32(_ v: Float) { var x = v.bitPattern.littleEndian; d.append(Data(bytes: &x, count: 4)) }
    u32(t.positions.count); u32(t.tris.count); u32(t.jpeg.count)
    for p in t.positions { f32(p.x); f32(p.y); f32(p.z) }
    for tr in t.tris { for v in [tr.x, tr.y, tr.z] { var x = v.littleEndian; d.append(Data(bytes: &x, count: 4)) } }
    for uv in t.uvs { f32(uv.x); f32(uv.y) }
    d.append(t.jpeg)
    try? d.write(to: url)
}
