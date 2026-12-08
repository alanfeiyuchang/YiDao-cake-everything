import Foundation
import simd

/// 对齐相机：找点 → 沿极线配对 → 连轨迹 → 平差，做两轮（第二轮按调好的相机在很窄的带子里重新配，点更多更准）。
extension MVS {
    struct AlignResult {
        var tracks: [Track]
        var note: String
        /// 每张照片的角点和描述子（建对准用的特征点地图要用，见 MVSReloc.swift）。
        var feats: [Features] = []
    }

    /// 验证用（tools/photo/mvstest）：留出这个比例的轨迹不参加最后一轮平差，放在 heldOut 里。
    nonisolated(unsafe) static var holdout = 0.0
    nonisolated(unsafe) static var heldOut: [Track] = []
    /// 平差时连焦距一起调（所有照片共用一个比例）。
    nonisolated(unsafe) static var refineFocal = true

    /// 每次平差最多几轮。30 → 12 和苹果比精度没差（2026-12-08 三个物件），对齐快一半。
    nonisolated(unsafe) static var baIters = 12

    static func align(_ views: inout [View], scene: Scene, say: (String) -> Void) throws -> AlignResult {
        let t0 = Date()
        let n = views.count
        // 主物件周围的球：主物件范围对角线那么大的半径（把周围的桌面 / 地面也带上，地面纹理对定相机很有用）。
        let sphere = (c: scene.center, r: max(scene.diag * 0.9, 0.2 * scene.scale))
        var feats = [Features](repeating: Features(), count: n)
        let vs = views
        let lock = NSLock()
        // 每张找角点要十来张整图大小的临时数组，同时跑太多张内存会冲很高，最多 3 张一起。
        let slots = DispatchSemaphore(value: 3)
        DispatchQueue.concurrentPerform(iterations: n) { k in
            slots.wait(); defer { slots.signal() }
            let cam = vs[k].cam
            // 重力「上」在图里的方向
            let d = cam.r.transpose * SIMD3<Double>(0, 1, 0)
            let up = SIMD2<Float>(Float(d.x), Float(-d.y))
            // 只要视线穿过那个球的点
            let mask: (Float, Float) -> Bool = { x, y in
                let r = simd_normalize(cam.ray(Double(x), Double(y)))
                let oc = cam.c - sphere.c
                let b = simd_dot(oc, r)
                return b * b - (simd_length_squared(oc) - sphere.r * sphere.r) > 0 && -b > 0
            }
            let f = detect(vs[k].gray.float(), up: up, maxPoints: 3000, mask: mask)
            lock.lock(); feats[k] = f; lock.unlock()
        }
        let avg = feats.reduce(0) { $0 + $1.pts.count } / max(n, 1)
        say(String(format: "角点：平均每张 %d 个（%.1f 秒）", avg, Date().timeIntervalSince(t0)))

        let prs = pairs(views, scene: scene)
        var tracks: [Track] = []
        var note = ""
        for round in 0..<2 {
            let band = round == 0 ? 36.0 : 5.0
            let cams = views.map { $0.cam }
            var results = [[(Int32, Int32, Float)]](repeating: [], count: prs.count)
            let vv = views
            DispatchQueue.concurrentPerform(iterations: prs.count) { k in
                let (i, j) = prs[k]
                let m = match(vv[i], feats[i], vv[j], feats[j], sphere: sphere, band: band)
                lock.lock(); results[k] = m; lock.unlock()
            }
            let total = results.reduce(0) { $0 + $1.count }
            let groups = MVS.tracks(feats, Array(zip(prs.map { ($0.0, $0.1) }, results)))
            // 三角化 + 粗筛
            tracks = []
            let gate = round == 0 ? 40.0 : 8.0
            for g in groups {
                let obs = g.map { (view: $0.view, uv: SIMD2<Double>(feats[$0.view].pts[Int($0.idx)])) }
                guard let x = triangulate(cams, obs, minAngle: 1.5) else { continue }
                if simd_length(x - sphere.c) > sphere.r * 1.3 { continue }
                let keep = obs.filter { o in
                    let p = cams[o.view].project(x)
                    return p.z > 0 && simd_length(SIMD2(p.u, p.v) - o.uv) < gate
                }
                if keep.count >= 2 { tracks.append(Track(obs: keep, x: x)) }
            }
            say(String(format: "第 %d 轮配对：%d 对照片、%d 对点 → %d 条轨迹（%.1f 秒）", round + 1, prs.count, total, tracks.count, Date().timeIntervalSince(t0)))
            var cs = views.map { $0.cam }
            let priors = views.map { $0.prior }
            // 验证用：最后一轮留出一部分轨迹不参加平差，平差完拿它们看相机是真的变准了还是只是迁就了参加的点。
            if round == 1, holdout > 0 {
                var keep: [Track] = []
                heldOut = []
                for (k, t) in tracks.enumerated() { if k % Int(1 / holdout) == 0 { heldOut.append(t) } else { keep.append(t) } }
                tracks = keep
            }
            // 先宽后严：鲁棒核从大到小，每次之后把误差大的观测去掉。
            let schedule: [(huber: Double, cut: Double)] = round == 0 ? [(6, 12), (2, 4)] : [(2, 3), (1, 2)]
            for (h, cut) in schedule {
                let st = adjust(cams: &cs, priors: priors, tracks: &tracks, iterations: Self.baIters, huber: h, sigmaC: 0.006 * scene.scale, sigmaR: 4, refineFocal: refineFocal)
                say("  平差：\(st)（\(String(format: "%.1f", Date().timeIntervalSince(t0))) 秒）")
                note = st.description
                var kept: [Track] = []
                for var t in tracks {
                    t.obs = t.obs.filter { o in
                        let p = cs[o.view].project(t.x)
                        return p.z > 0 && simd_length(SIMD2(p.u, p.v) - o.uv) < cut
                    }
                    if t.obs.count >= 2 { kept.append(t) }
                }
                tracks = kept
            }
            let st = adjust(cams: &cs, priors: priors, tracks: &tracks, iterations: Self.baIters * 2 / 3, huber: 1, sigmaC: 0.006 * scene.scale, sigmaR: 4, refineFocal: refineFocal)
            say("  收尾平差：\(st)")
            note = st.description
            for k in 0..<n { views[k].cam = cs[k] }
        }
        // 每张照片有多少观测（太少的这张照片的位置不可信）
        var per = [Int](repeating: 0, count: n)
        for t in tracks { for o in t.obs { per[o.view] += 1 } }
        say(String(format: "焦距：ARKit 记的 %.1f，调成 %.1f（%+.2f%%）", views[0].prior.fx, views[0].cam.fx, (views[0].cam.fx / views[0].prior.fx - 1) * 100))
        let weak = per.enumerated().filter { $0.element < 30 }.map { $0.offset }
        if !weak.isEmpty { say("观测太少的照片：\(weak.map { "\(views[$0].index)(\(per[$0]))" }.joined(separator: " "))") }
        var moved: [Double] = [], turned: [Double] = []
        for v in views { moved.append(simd_length(v.cam.c - v.prior.c) * 1000); turned.append(angle(v.cam.r, v.prior.r)) }
        moved.sort(); turned.sort()
        say(String(format: "相机比 ARKit 记的：位置中位挪了 %.1f 毫米（最多 %.1f），朝向中位转了 %.2f°（最多 %.2f°）",
                   moved[moved.count / 2], moved.last ?? 0, turned[turned.count / 2], turned.last ?? 0))
        return AlignResult(tracks: tracks, note: note, feats: feats)
    }
}
