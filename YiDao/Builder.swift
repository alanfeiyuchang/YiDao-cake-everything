import Foundation
import ImageIO
import QuartzCore
import UniformTypeIdentifiers
import simd

/// 一样东西建好的模型：能切的网格（世界坐标）、照片贴图、抹掉它用的补丁。
struct ObjectModel {
    var candidate: Candidate
    var mesh: CutMesh
    var atlas: Bitmap
    var mean: V3
    /// 罩在它外面的壳（比它大一圈），画「它身后的样子」用。
    var shellPositions: [V3]
    var shellNormals: [V3]
    var shellTris: [SIMD3<Int32>]
    /// 它压住的那块桌面（连影子），补好了的。
    var ground: (bitmap: Bitmap, center: V3, side: Float)?
    var volume: Float
    /// 表面有多大一部分是大平面（0…1）。方盒子一类的东西接近 1，手机上压平之后已经很准，不用再送去精修。
    var flat: Float = 0
}

/// 一次扫描处理完的全部结果。
final class SceneModel {
    let region: Region
    let kfs: [Keyframe]
    let core: [[UInt8]]
    let volume: CoarseVolume
    let table: TableMap
    let pano: Bitmap
    let panoRadius: Float
    /// 主物件（离扫描中心最近的那样东西）大概在哪；没认出来是 nil。
    let mainBox: (lo: V3, hi: V3)?
    /// 认出了主物件、只给它建了模：它的编号。玩的时候不用点选，直接切它。没认出主物件（每样都建了、要点选）是 nil。
    private(set) var soleID: Int?
    private(set) var models: [Int: ObjectModel] = [:]
    var candidates: [Candidate] { volume.candidates }

    /// 整个处理流程。在后台线程跑。`report` 报进度（给界面显示）。
    /// `early`：照片对齐、调好亮度之后马上叫一次（这时模型还没开始建）——精修靠它提前把照片传给电脑。
    /// `scale`：扫之前用户定的范围（米）；nil = 按拍摄距离自动定。
    init?(keyframes: [Keyframe], table plane: TablePlane, focus: V3, scale chosen: Float? = nil,
          early: (([Keyframe], Region, (lo: V3, hi: V3)?) -> Void)? = nil, report: @escaping (String) -> Void) {
        guard keyframes.count >= 3 else { return nil }
        let t0 = CACurrentMediaTime()
        let center = V3(focus.x, plane.y, focus.z)
        let scale = Region.scale(for: keyframes, center: center, chosen: chosen)
        region = Region(center: center, half: (Args.float("-regionHalf") ?? 0.5) * scale, height: 0.42 * scale, scale: scale)
        if chosen != nil { log(String(format: "范围是扫之前定的：%.1f 米见方、高 %.2f 米", 2 * region.half, region.height)) }
        else if scale > 1.05 { log(String(format: "东西离得远（大件）：范围放大到 %.1f 倍，%.1f 米见方、高 %.2f 米", scale, 2 * region.half, region.height)) }
        var kfs = keyframes
        report(tr("分出桌上的东西"))
        if !Args.flag("-noSettle") { DepthAligner.settle(&kfs, region: region) }
        Masks.compute(&kfs, region: region, oracle: Args.flag("-oracle"))
        // 先认主物件，按它把各张照片对齐（位姿前后会漂）。
        var mainBox: (lo: V3, hi: V3)?
        let ta = CACurrentMediaTime()
        if MainAlign.enabled, let r = MainAlign.run(&kfs, region: region) {
            mainBox = (r.lo, r.hi)
            let size = String(format: "主物件：大约 %.0f×%.0f×%.0f 厘米。", (r.hi.x - r.lo.x) * 100, (r.hi.y - r.lo.y) * 100, (r.hi.z - r.lo.z) * 100)
            if r.moved > 0 {
                log(size + String(format: "按它对齐照片：%d 张挪了（最多 %.1f 像素），轮廓重合 %.1f%% → %.1f%%，外形 %.0f → %.0f 立方厘米，用了 %.2f 秒",
                                  r.moved, r.most, r.iouBefore * 100, r.iouAfter * 100, r.volumeBefore, r.volumeAfter, CACurrentMediaTime() - ta))
            } else {
                log(size + String(format: "各张照片在它这里本来就对得上（轮廓重合 %.1f%%），没挪", r.iouBefore * 100))
            }
        } else {
            mainBox = MainAlign.findMain(kfs, region: region)
        }
        self.mainBox = mainBox
        if Args.flag("-detailLog") { Self.checkDetails(kfs) }
        Exposure.equalize(&kfs, region: region)
        self.kfs = kfs
        early?(kfs, region, mainBox)
        // 「里面」= 轮廓往里收几圈（这里的深度可信）；「外面一圈」= 轮廓往外放几圈（投桌面贴图时躲开物体的边）。
        let n = kfs.count
        var core = [[UInt8]](repeating: [], count: n), wide = [[UInt8]](repeating: [], count: n)
        core.withUnsafeMutableBufferPointer { cp in
            wide.withUnsafeMutableBufferPointer { wp in
                let c = cp, w = wp
                DispatchQueue.concurrentPerform(iterations: n) { i in
                    let kf = kfs[i]
                    var a = kf.mask, b = kf.mask
                    for _ in 0..<max(3, kf.w / 160) { a = Masks.erode(a, w: kf.w, h: kf.h) }
                    for _ in 0..<max(3, kf.w / 200) { b = Masks.dilate(b, w: kf.w, h: kf.h) }
                    c[i] = a
                    w[i] = b
                }
            }
        }
        self.core = core
        let t1 = CACurrentMediaTime()
        report(tr("雕出形状"))
        volume = CoarseVolume(region: region)
        volume.build(kfs, core: core)
        if Args.flag("-poseLog") {
            let off = PoseCheck.offsets(kfs, volume: volume)
            log("位姿偏移（像素）：" + off.enumerated().map { i, o in o.map { String(format: "%d:(%+.0f,%+.0f)", i, $0.x, $0.y) } ?? "\(i):—" }.joined(separator: " "))
        }
        let t2 = CACurrentMediaTime()
        report(tr("拼桌面"))
        table = TableMap(region: region)
        table.project(kfs, wide: wide)
        table.markFootprints(volume)
        table.markShadows(volume.candidates)
        table.inpaint()
        let t3 = CACurrentMediaTime()
        report(tr("拼背景"))
        let p = Panorama.build(kfs, region: region)
        pano = p.bitmap
        panoRadius = p.radius
        let t4 = CACurrentMediaTime()
        // 认出了主物件就只给它建模：别的东西不让选、不让切，建了也没用。
        // 没认出来（或者它没建成）才像以前那样每样都建，玩的时候点选。`-allObjects YES` = 一律每样都建。
        let cands = volume.candidates
        let mains = Args.flag("-allObjects") ? [] : cands.filter { isMain($0) }
        report(tr(mains.isEmpty ? "给每样东西建模" : "给它建模"))
        for group in [mains, mains.isEmpty ? cands : cands.filter { !isMain($0) }] where models.isEmpty && !group.isEmpty {
            var built = [ObjectModel?](repeating: nil, count: group.count)
            built.withUnsafeMutableBufferPointer { bp in
                let b = bp
                DispatchQueue.concurrentPerform(iterations: group.count) { i in
                    b[i] = self.makeModel(group[i])
                }
            }
            for m in built { if let m { models[m.candidate.id] = m } }
        }
        if !mains.isEmpty { soleID = mains.first { models[$0.id] != nil }?.id }
        if Args.flag("-fitLog") {
            var hull: [Int: [V3]] = [:]
            volume.forEachOccupied { p, id in hull[id, default: []].append(p) }
            PoseCheck.report("外形", kfs: kfs, points: hull, cell: volume.cell)
            PoseCheck.report("模型", kfs: kfs, points: models.mapValues { $0.mesh.positions }, cell: 0.004)
        }
        let t5 = CACurrentMediaTime()
        log(String(format: "处理 %d 张关键帧：轮廓 %.2fs 雕刻 %.2fs 桌面 %.2fs 背景 %.2fs 建模 %.2fs，共 %.2fs；物体 %d 个",
                   n, t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t5 - t0, cands.count))
        if Args.flag("-dump") { dump() }
        #if targetEnvironment(simulator)
        if Args.string("-replay") == nil { log(String(format: "桌面补洞离真值平均差 %.1f/255（本机）", holeError())) }
        #endif
        for c in cands {
            let m = models[c.id]
            if m == nil, soleID != nil {
                log(String(format: "物体%d 不是主物件，没建模（大小 %.3f×%.3f×%.3f 米）", c.id, c.hi.x - c.lo.x, c.hi.y - c.lo.y, c.hi.z - c.lo.z))
                continue
            }
            log(String(format: "物体%d%@ 中心 (%.3f, %.3f, %.3f) 大小 %.3f×%.3f×%.3f 米，%d 个三角形，体积 %.0f 立方厘米；%d 张照片拍全了它，绕了 %.0f°",
                       c.id, isMain(c) ? "（主物件）" : "", c.center.x, c.center.y, c.center.z, c.hi.x - c.lo.x, c.hi.y - c.lo.y, c.hi.z - c.lo.z,
                       m?.mesh.tris.count ?? 0, (m?.volume ?? 0) * 1e6, c.views, c.sweep))
        }
    }

    /// 换上一份新的模型（精修回来的）。
    func adopt(_ m: ObjectModel) { models[m.candidate.id] = m }

    /// 这一块是不是主物件（中心落在主物件的范围里）。主物件的格子切得更细。
    func isMain(_ c: Candidate) -> Bool {
        guard let b = mainBox, !Args.flag("-noMainFine") else { return false }
        let p = c.center
        return p.x > b.lo.x && p.x < b.hi.x && p.z > b.lo.z && p.z < b.hi.z
    }

    /// 调试（`-detailLog YES`）：特写和整张照片对不对得上——同一个位置两边取到的颜色应该差不多；
    /// 故意错开 3 个像素再比一次，差得明显更多才说明是对齐的（而不是整块都是一个颜色）。
    static func checkDetails(_ kfs: [Keyframe]) {
        var lines: [String] = []
        for (i, kf) in kfs.enumerated() {
            guard let d = kf.detail else { continue }
            var plain = kf
            plain.detail = nil
            var same: Float = 0, moved: Float = 0, n: Float = 0
            var rng = Rand(UInt64(i) &+ 9)
            for _ in 0..<600 {
                let du = rng.range(4, Float(d.w - 4)), dv = rng.range(4, Float(d.h - 4))
                let u = d.x + du / d.k, v = d.y + dv / d.k
                if u < 4 || v < 4 || u > Float(kf.w - 4) || v > Float(kf.h - 4) { continue }
                let a = d.color(du, dv)
                same += simd_reduce_add(simd_abs(a - plain.colorAt(u, v)))
                moved += simd_reduce_add(simd_abs(a - plain.colorAt(u + 3, v + 3)))
                n += 3
            }
            let fg = d.mask.isEmpty ? -1 : Float(d.mask.filter { $0 > 0 }.count) / Float(d.w * d.h)
            lines.append(String(format: "%d:%d×%d×%.1f 差%.1f/错开%.1f 前景%.0f%%", i, d.w, d.h, d.k, same / max(n, 1) * 255, moved / max(n, 1) * 255, fg * 100))
        }
        log("特写核对（" + "\(lines.count) 张）：" + lines.joined(separator: "  "))
    }

    #if targetEnvironment(simulator)
    /// 模拟器里才有标准答案：洞里补出来的颜色，离「把东西都拿走之后真的桌面」平均差多少（0…255）。
    /// 用来比几种补法（不用模型 / 本机小模型 / 电脑上的大模型）。回放真机的扫描时没有意义。
    func holeError() -> Float {
        var empty = SimWorld()
        empty.objects = []
        var sum: Float = 0
        var n = 0
        for y in stride(from: 0, to: table.size, by: 2) {
            for x in stride(from: 0, to: table.size, by: 2) where table.hole[y * table.size + x] != 0 {
                let hit = empty.trace(table.point(x, y) + V3(0, 0.3, 0), V3(0, -1, 0))
                guard hit.id == 1 else { continue }
                // 模拟的相机把线性值按 1/2.2 次方写成像素，这里一样转。
                let truth = V3(powf(hit.color.x, 1 / 2.2), powf(hit.color.y, 1 / 2.2), powf(hit.color.z, 1 / 2.2))
                let d = simd_abs(truth - table.color[y * table.size + x])
                sum += (d.x + d.y + d.z) / 3
                n += 1
            }
        }
        return n > 0 ? sum / Float(n) * 255 : 0
    }
    #endif

    /// 调试：把中间结果存成图（Documents/dump）。
    func dump() {
        let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("dump")
        try? FileManager.default.removeItem(at: dir)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        func save(_ b: Bitmap, _ name: String, alpha: Bool = false) {
            var copy = b
            if !alpha { for i in 0..<copy.w * copy.h { copy.px[i * 4 + 3] = 255 } }
            guard let img = copy.cgImage(), let dst = CGImageDestinationCreateWithURL(dir.appendingPathComponent(name + ".png") as CFURL, UTType.png.identifier as CFString, 1, nil) else { return }
            CGImageDestinationAddImage(dst, img, nil)
            CGImageDestinationFinalize(dst)
        }
        save(table.bitmap(), "table")
        if let raw = table.raw {
            var b = Bitmap(w: table.size, h: table.size)
            for i in 0..<raw.count { b.set(i % table.size, i / table.size, raw[i], alpha: 255) }
            save(b, "tableRaw")
        }
        var flags = Bitmap(w: table.size, h: table.size)
        for i in 0..<table.size * table.size {
            flags.px[i * 4] = table.seen[i] > 0 ? 255 : 0
            flags.px[i * 4 + 1] = table.table[i] > 0 ? 255 : 0
            flags.px[i * 4 + 2] = table.hole[i] > 0 ? 255 : 0
        }
        save(flags, "flags")
        save(pano, "pano")
        for (id, m) in models {
            save(m.atlas, "atlas\(id)")
            if let g = m.ground { save(g.bitmap, "ground\(id)") }
        }
        let dumpStep = max(1, Int(Args.float("-dumpStep") ?? 8))
        for (i, kf) in kfs.enumerated() where i % dumpStep == 0 {
            var b = Bitmap(w: kf.w, h: kf.h)
            for j in 0..<kf.w * kf.h {
                let m = kf.mask[j] > 0
                b.px[j * 4] = m ? 255 : kf.rgba[j * 4]
                b.px[j * 4 + 1] = kf.rgba[j * 4 + 1]
                b.px[j * 4 + 2] = m ? 255 : kf.rgba[j * 4 + 2]
            }
            save(b, "mask\(i)")
            // 深度认为每个像素离桌面多高：蓝 = 桌面以下 2 厘米，黑 = 正好在桌面上，往上由暗到亮，6 厘米到顶（黄）；范围外原样。
            var hb = Bitmap(w: kf.w, h: kf.h)
            let o = kf.position
            for v in 0..<kf.h {
                for u in 0..<kf.w {
                    let j = v * kf.w + u
                    let z = kf.depthAt(Float(u) + 0.5, Float(v) + 0.5)
                    let p = o + kf.lens.ray(Float(u) + 0.5, Float(v) + 0.5) * z
                    let inside = z > 0 && abs(p.x - region.center.x) < region.half && abs(p.z - region.center.z) < region.half && p.y - region.y > -0.05 && p.y - region.y < region.height
                    if inside {
                        let hgt = p.y - region.y
                        let up = clamp01(hgt / 0.06), down = clamp01(-hgt / 0.02)
                        hb.px[j * 4] = UInt8(255 * up)
                        hb.px[j * 4 + 1] = UInt8(255 * up * up)
                        hb.px[j * 4 + 2] = UInt8(255 * down)
                    } else {
                        hb.px[j * 4] = kf.rgba[j * 4] / 2 + 60; hb.px[j * 4 + 1] = kf.rgba[j * 4 + 1] / 2 + 60; hb.px[j * 4 + 2] = kf.rgba[j * 4 + 2] / 2 + 60
                    }
                }
            }
            save(hb, "height\(i)")
            // 特写上的前景（品红）和特写自己的系统抠图（绿边 = 抠出来的各块）。
            if let d = kf.detail {
                var db = Bitmap(w: d.w, h: d.h)
                for j in 0..<d.w * d.h {
                    let m = !d.mask.isEmpty && d.mask[j] > 0
                    let sub = !d.subject.isEmpty && d.subject[j] > 0
                    db.px[j * 4] = m ? 255 : d.rgba[j * 4]
                    db.px[j * 4 + 1] = sub ? UInt8(min(255, Int(d.rgba[j * 4 + 1]) + 90)) : d.rgba[j * 4 + 1] / 2
                    db.px[j * 4 + 2] = m ? 255 : d.rgba[j * 4 + 2]
                    db.px[j * 4 + 3] = 255
                }
                save(db, "detail\(i)")
            }
            // 雕出来的块投回这张照片：绿 = 模型盖到的地方，品红 = 这张照片自己认的前景。
            // 两者对不上的地方，要么是别的角度把它削掉了，要么是这张照片的位姿和别的对不齐。
            var vb = Bitmap(w: kf.w, h: kf.h)
            for j in 0..<kf.w * kf.h {
                let m = kf.mask[j] > 0
                vb.px[j * 4] = m ? UInt8(min(255, Int(kf.rgba[j * 4]) / 2 + 127)) : kf.rgba[j * 4]
                vb.px[j * 4 + 1] = m ? kf.rgba[j * 4 + 1] / 2 : kf.rgba[j * 4 + 1]
                vb.px[j * 4 + 2] = m ? UInt8(min(255, Int(kf.rgba[j * 4 + 2]) / 2 + 127)) : kf.rgba[j * 4 + 2]
            }
            volume.forEachOccupied { p, _ in
                guard let q = kf.project(p) else { return }
                let u = Int(q.u), v = Int(q.v)
                if u < 0 || v < 0 || u >= kf.w || v >= kf.h { return }
                let j = v * kf.w + u
                vb.px[j * 4] = 0; vb.px[j * 4 + 1] = 255; vb.px[j * 4 + 2] = 0
            }
            save(vb, "hull\(i)")
        }
        log("dump " + dir.path)
    }

    private func makeModel(_ c: Candidate) -> ObjectModel? {
        // 精细模型出来是空的、或者比粗外形小得离谱（不到 15%），说明有几张照片和别的对不齐、把它削没了：
        // 放宽容错再来，最多两次，取第一个像样的（都不像样就取最大的）。
        let hull = Float(c.voxels) * volume.cell * volume.cell * volume.cell
        var picked: FineModel.Result?
        var pickedVolume: Float = 0
        for skip in [FineModel.fineSkip, FineModel.fineSkip * 2, 0.2] as [Float] {
            if let f = FineModel.build(c, volume: volume, kfs: kfs, core: core, skip: skip, detailed: isMain(c)) {
                var probe = CutMesh()
                probe.positions = f.positions
                probe.tris = f.tris
                let v = abs(probe.massProperties().volume)
                if v > pickedVolume { pickedVolume = v; picked = f }
            }
            if pickedVolume >= 0.15 * hull { break }
            log(String(format: "物体%d 精细模型太小（%.0f / 外形 %.0f 立方厘米），容错 %.0f%% 不够，放宽再建", c.id, pickedVolume * 1e6, hull * 1e6, skip * 100))
        }
        guard var fine = picked else { return nil }
        // 三角形一律朝外（体积算出来是负的说明全朝里，翻过来）。
        var probe = CutMesh()
        probe.positions = fine.positions
        probe.tris = fine.tris
        if probe.massProperties().volume < 0 { fine.tris = fine.tris.map { SIMD3($0.x, $0.z, $0.y) } }
        // 盒子之类平面多的东西：面压平、棱收尖（圆的东西找不出大平面，不动）。贴图要按压平之后的形状投。
        var flat: Float = 0
        if PlaneSnap.enabled {
            let r = PlaneSnap.run(positions: &fine.positions, tris: fine.tris, floorY: region.y, refine: !PlaneRefine.enabled ? nil : { [kfs] plane, points, fixed in
                // 贴着桌面的那个面照片拍不到，不用对。
                plane.n.y < -0.8 ? nil : PlaneRefine.run(plane, points: points, kfs: kfs, fixed: fixed) { log("物体\(c.id) " + $0) }
            })
            flat = r.planes.reduce(0) { $0 + $1.share }
            if !r.planes.isEmpty {
                log(String(format: "物体%d 有 %d 个大平面（共占表面 %.0f%%），压平了：挪了 %d 个顶点，平均 %.1f 毫米，最多 %.1f 毫米",
                           c.id, r.planes.count, r.planes.reduce(0) { $0 + $1.share } * 100, r.moved, r.meanMove * 1000, r.maxMove * 1000))
            }
        }
        if isMain(c), let path = Args.string("-refinedMesh"), let r = Refined.readOBJ(URL(fileURLWithPath: path)) {
            // 调试：主物件换成一份现成的精修网格（tools/server/refine.py 的输出），后面的贴图、切都照常。
            fine.positions = r.positions
            fine.tris = r.tris
            log("物体\(c.id) 换成精修网格 \(path)：\(r.positions.count) 个顶点 \(r.tris.count) 个三角形")
        }
        return finishModel(c, positions: fine.positions, tris: fine.tris, flat: flat)
    }

    /// 形状定了之后的那一半：贴图、壳、桌面补丁。精修回来的网格也走这里。
    func finishModel(_ c: Candidate, positions: [V3], tris: [SIMD3<Int32>], flat: Float, byDetail: Bool = false, first: Int? = nil) -> ObjectModel? {
        let fine = (positions: positions, tris: tris)
        if Args.flag("-dumpMesh") {
            // 调试：把网格存成 OBJ（Documents/meshN.obj）。
            var text = ""
            for p in fine.positions { text += String(format: "v %.5f %.5f %.5f\n", p.x, p.y, p.z) }
            for t in fine.tris { text += "f \(t.x + 1) \(t.y + 1) \(t.z + 1)\n" }
            let url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("mesh\(c.id).obj")
            try? text.write(to: url, atomically: true, encoding: .utf8)
        }
        let atlas = Atlas.build(positions: fine.positions, tris: fine.tris, kfs: kfs, byDetail: byDetail && !Args.flag("-atlasPlain"), first: Args.flag("-atlasNoFirst") ? nil : first)
        var mesh = CutMesh()
        mesh.positions = fine.positions
        mesh.tris = fine.tris
        mesh.uvs = atlas.uvs
        mesh.kinds = [UInt8](repeating: 0, count: fine.tris.count)
        // 蛋糕按高度分层：记下这样东西从哪到哪。
        mesh.floorY = region.y
        mesh.height = max(mesh.bounds().hi.y - region.y, 0.01)
        return wrap(c, mesh: mesh, atlas: atlas.bitmap, mean: atlas.mean, flat: flat)
    }

    /// 自带贴图的网格（照片建模回来的）：贴图不用自己投，直接包成模型。
    func finishTextured(_ c: Candidate, mesh: CutMesh, atlas: Bitmap, flat: Float) -> ObjectModel? {
        guard !mesh.isEmpty else { return nil }
        var sum = V3(0, 0, 0)
        var n: Float = 0
        var i = 0
        while i < atlas.w * atlas.h {
            sum += V3(Float(atlas.px[i * 4]), Float(atlas.px[i * 4 + 1]), Float(atlas.px[i * 4 + 2]))
            n += 1
            i += 97
        }
        return wrap(c, mesh: mesh, atlas: atlas, mean: sum / max(n, 1) / 255, flat: flat)
    }

    private func wrap(_ c: Candidate, mesh: CutMesh, atlas: Bitmap, mean: V3, flat: Float) -> ObjectModel? {
        let fine = (positions: mesh.positions, tris: mesh.tris)
        // 壳：模型抹平以后沿法线往外鼓一圈，底下不往桌面里钻。
        // 模型是小方块堆出来的，原样的法线一格一个朝向；壳的边缘是按「法线和视线的夹角」淡出的，
        // 于是淡出的那一带成了一格亮一格暗的棋盘，镜头一动整片跟着闪（大件的格子有一厘米，看得很清楚）。
        // 所以先把位置抹平（去掉台阶），法线从抹平后的形状上算、再抹几遍。
        let tris = fine.tris
        func smooth(_ v: [V3], rounds: Int) -> [V3] {
            var cur = v
            for _ in 0..<rounds {
                var sum = cur
                var cnt = [Float](repeating: 1, count: cur.count)
                for t in tris {
                    let i = Int(t.x), j = Int(t.y), k = Int(t.z)
                    sum[i] += cur[j] + cur[k]; sum[j] += cur[i] + cur[k]; sum[k] += cur[i] + cur[j]
                    cnt[i] += 2; cnt[j] += 2; cnt[k] += 2
                }
                for i in cur.indices { cur[i] = sum[i] / cnt[i] }
            }
            return cur
        }
        var shell = Args.flag("-roughShell") ? fine.positions : smooth(fine.positions, rounds: 3)
        var normals = [V3](repeating: V3(0, 0, 0), count: shell.count)
        for t in tris {
            let a = shell[Int(t.x)], b = shell[Int(t.y)], cc = shell[Int(t.z)]
            let nn = simd_cross(b - a, cc - a)
            normals[Int(t.x)] += nn; normals[Int(t.y)] += nn; normals[Int(t.z)] += nn
        }
        normals = normals.map { safeNormalize($0) }
        if !Args.flag("-roughShell") { normals = smooth(normals, rounds: 6).map { safeNormalize($0) } }
        // 鼓多少：抹平会让它瘦掉大约一格，补回来再多 6 毫米。
        let puff = 0.006 + 0.006 * region.scale
        for i in 0..<shell.count {
            shell[i] += normals[i] * puff
            shell[i].y = max(shell[i].y, region.y)
        }
        let mass = mesh.massProperties()
        return ObjectModel(candidate: c, mesh: mesh, atlas: atlas, mean: mean, shellPositions: shell, shellNormals: normals,
                           shellTris: tris, ground: table.groundPatch(for: c.id), volume: mass.volume, flat: flat)
    }
}

/// 把各张关键帧的亮度、色温拉齐。
/// 扫描时曝光是锁住的，正常情况下每张都一样；但锁不住（或者中途灯光变了）的话，
/// 拼出来的桌面会一条亮一条暗，抹掉东西之后会留下一块颜色不对的印子。
/// 做法：桌面上撒一批点，每个点在各张照片里的颜色取中位数当「标准」，每张照片再算自己离标准差多少倍。
enum Exposure {
    static func equalize(_ kfs: inout [Keyframe], region: Region) {
        let n = kfs.count, grid = 28
        guard n >= 3 else { return }
        func lin(_ c: Float) -> Float { c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4) }
        // samples[点][照片] = 线性颜色（没看到是 nil）。
        var samples = [[V3?]](repeating: [V3?](repeating: nil, count: n), count: grid * grid)
        for (k, kf) in kfs.enumerated() {
            for gy in 0..<grid {
                for gx in 0..<grid {
                    let p = V3(region.center.x + (Float(gx) + 0.5 - Float(grid) / 2) / Float(grid) * 2 * region.half, region.y,
                               region.center.z + (Float(gy) + 0.5 - Float(grid) / 2) / Float(grid) * 2 * region.half)
                    guard let q = kf.project(p), q.u > 8, q.v > 8, q.u < Float(kf.w - 8), q.v < Float(kf.h - 8) else { continue }
                    // 得真的是桌面：不在东西的轮廓上（连旁边一圈），深度也对得上。
                    var clear = true
                    for (dx, dy) in [(0, 0), (6, 0), (-6, 0), (0, 6), (0, -6)] as [(Float, Float)] where kf.maskAt(q.u + dx, q.v + dy) >= 0.5 { clear = false }
                    if !clear { continue }
                    let d = kf.depthAt(q.u, q.v)
                    if d > 0, abs(d - q.z) > 0.03 + 0.04 * q.z { continue }
                    let c = kf.colorAt(q.u, q.v)
                    samples[gy * grid + gx][k] = V3(lin(c.x), lin(c.y), lin(c.z))
                }
            }
        }
        var ratios = [[[Float]]](repeating: [[], [], []], count: n)
        for row in samples {
            let seen = row.compactMap { $0 }
            guard seen.count >= 3 else { continue }
            var ref = V3(0, 0, 0)
            for c in 0..<3 { let s = seen.map { $0[c] }.sorted(); ref[c] = s[s.count / 2] }
            for k in 0..<n {
                guard let v = row[k] else { continue }
                for c in 0..<3 where v[c] > 0.02 && v[c] < 0.9 && ref[c] > 0.02 { ratios[k][c].append(ref[c] / v[c]) }
            }
        }
        var worst: Float = 1
        for k in 0..<n {
            var g = V3(1, 1, 1)
            for c in 0..<3 where ratios[k][c].count >= 12 {
                let s = ratios[k][c].sorted()
                g[c] = min(max(s[s.count / 2], 0.5), 2)
            }
            worst = max(worst, max(simd_reduce_max(g), 1 / simd_reduce_min(g)))
            if simd_reduce_max(simd_abs(g - V3(1, 1, 1))) < 0.015 { continue }
            // 在线性空间里乘，再转回 sRGB；每个通道一张 256 格的表。
            var lut = [[UInt8]](repeating: [UInt8](repeating: 0, count: 256), count: 3)
            for c in 0..<3 {
                for i in 0..<256 {
                    let v = min(lin(Float(i) / 255) * g[c], 1)
                    let e = v <= 0.0031308 ? v * 12.92 : 1.055 * pow(v, 1 / 2.4) - 0.055
                    lut[c][i] = UInt8(min(max(e, 0), 1) * 255 + 0.5)
                }
            }
            kfs[k].rgba.withUnsafeMutableBufferPointer { p in
                var i = 0
                while i < p.count { p[i] = lut[0][Int(p[i])]; p[i + 1] = lut[1][Int(p[i + 1])]; p[i + 2] = lut[2][Int(p[i + 2])]; i += 4 }
            }
            kfs[k].detail?.rgba.withUnsafeMutableBufferPointer { p in
                var i = 0
                while i < p.count { p[i] = lut[0][Int(p[i])]; p[i + 1] = lut[1][Int(p[i + 1])]; p[i + 2] = lut[2][Int(p[i + 2])]; i += 4 }
            }
        }
        if worst > 1.03 { log(String(format: "各张照片亮度不一样（最多差 %.0f%%），已经拉齐", (worst - 1) * 100)) }
    }
}
