import Foundation
import simd

/// 一条龙：任务目录（p<编号>.jpg/.json + meta.json）→ 带贴图的网格（手机世界坐标，和 PhotoEngine 的输出一样）。
///
/// 读照片 → 对齐相机（特征点 + 平差，ARKit 的位姿当先验）→ 每张照片一张深度图（GPU 上的 PatchMatch）
/// → 抠主物件 → 融合成体素场（按视线角度加权、剔离群；按轮廓挖空 / 填实；填看不见的底和里面）→ 抽面、平滑、减面 → 贴图。
/// 在 M3 Max 上 89 张照片约 10 秒；对同一次扫描，和苹果照片建模的结果比，表面误差中位约 1.2 毫米。
extension MVS {
    /// App 设的：在后台时挡住，回到前台才返回（GPU 那几步交之前调，见 `GPU.run`）。测试程序里没有。
    nonisolated(unsafe) static var waitForeground: (() -> Void)?
    /// App 设的：往日志里写一行（不在某一步的 `say` 里的零星消息）。
    nonisolated(unsafe) static var log: ((String) -> Void)?

    struct Options {
        /// 照片读进来的长边（对齐和贴图用）。
        var side = 1536
        /// > 0 时隔张取到这么多张。
        var count = 0
        var depth = DepthOptions()
        /// 体素网格最长边几格。
        var grid = 200
        var truncVoxels: Float = 8
        var masks = true
        var triangles = 50000
        var maxTexture = 4096
    }

    /// `onMap`：相机对齐好了就先给一份对准地图（玩的时候拿画面对它、去掉 ARKit 的漂移，见 YiDao/Reloc.swift），
    /// 同时存成任务目录里的 reloc.map。
    static func reconstruct(job: URL, options: Options = Options(), say: (String) -> Void, progress: (Double) -> Void,
                            onMap: ((RelocMap) -> Void)? = nil) throws -> Textured {
        let t0 = Date()
        func check() throws { if Task.isCancelled { throw CancellationError() } }
        guard let scene = readScene(job) else { throw Failure("没有 meta.json") }
        var views = readViews(job, side: options.side, count: options.count)
        guard views.count >= 8 else { throw Failure("照片太少（\(views.count) 张）") }
        say(String(format: "读了 %d 张照片（%.1f 秒）", views.count, Date().timeIntervalSince(t0)))
        progress(0.05)
        try check()
        let aligned = try align(&views, scene: scene, say: say)
        let map = RelocMap(aligned, views: views)
        try? map.data().write(to: job.appendingPathComponent(RelocMap.fileName))
        say("对准地图：\(map.count) 个点")
        onMap?(map)
        progress(0.3)
        try check()
        let gpu = try GPU()
        let maps = try depthMaps(views, tracks: aligned.tracks, scene: scene, options: options.depth, gpu: gpu, say: say, progress: { progress(0.3 + 0.4 * $0) })
        try check()
        // 亮度图后面用不到了（贴图从文件重新解码原图），扔掉省 150 MB 左右。
        for k in views.indices { views[k].gray.px = [] }
        // 抠图用的是系统的识别（要 GPU / 神经引擎），在后台也等回前台再做。
        if options.masks { waitForeground?() }
        let masks = options.masks ? self.masks(views, cams: maps.cams, scene: scene, w: maps.w, h: maps.h, say: say) : nil
        var lo = SIMD3<Float>(scene.lo), hi = SIMD3<Float>(scene.hi)
        lo.y = max(lo.y, Float(scene.tableY - 0.012 * scene.scale))
        var grid = try fuse(maps, lo: lo, hi: hi, maxDim: options.grid, truncVoxels: options.truncVoxels, masks: masks, gpu: gpu, say: say)
        applyHull(&grid, tableY: Float(scene.tableY), margin: Float(0.002 * scene.scale))
        if !grid.hullNote.isEmpty { say(grid.hullNote) }
        fillUnseen(&grid, minSeen: 0.6)
        fillCavities(&grid, seal: 2)
        blur(&grid, passes: 2)
        progress(0.8)
        try check()
        var mesh = surface(grid, minWeight: 0.5)
        mesh = keepLarge(mesh)
        smooth(&mesh, iterations: 10)
        guard mesh.tris.count > 100 else { throw Failure("网格几乎是空的（\(mesh.tris.count) 个三角形）") }
        let full = mesh.tris.count
        mesh = simplify(mesh, target: options.triangles)
        say("网格：\(full) → \(mesh.tris.count) 个三角形")
        progress(0.9)
        try check()
        var out = try texture(mesh, views: views, maxSide: options.maxTexture, say: say)
        progress(1)
        out.note = String(format: "本机多视角 %d 张照片、%.0f 秒；对齐：%@；%@", views.count, Date().timeIntervalSince(t0), aligned.note, out.note)
        return out
    }
}

extension MVS {
    /// 只做对齐、出一份对准地图（苹果照片建模那条路用：它不给相机对齐的结果）。隔张取 `count` 张，几秒钟。
    static func relocMap(job: URL, count: Int = 40, say: (String) -> Void) throws -> RelocMap {
        guard let scene = readScene(job) else { throw Failure("没有 meta.json") }
        var views = readViews(job, side: 1536, count: count)
        guard views.count >= 8 else { throw Failure("照片太少（\(views.count) 张）") }
        let aligned = try align(&views, scene: scene, say: say)
        let map = RelocMap(aligned, views: views)
        try? map.data().write(to: job.appendingPathComponent(RelocMap.fileName))
        return map
    }
}
