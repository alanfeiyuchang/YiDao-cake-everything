import CoreML
import Foundation
import QuartzCore
import simd

/// 一次扫描在手机上的精修（见 Gen.swift）：照片一对齐完就开始挑图、生成（这时手机自己的模型还没建，两边同时进行）；
/// 等模型建好，`finish` 把生成的形状摆上去、合成，交回一个更细的网格。全程不联网。
final class GenTicket: @unchecked Sendable {
    struct Prep {
        var choice: GenPick.Choice
        var cond: MLMultiArray
        var shape: Gen.Shape?
    }

    /// 同一张照片换随机种子最多生成这几个：第一个不像样（对不上轮廓、朝向歪了）就再来一个。
    static let seeds: [UInt64] = (Args.string("-genSeeds") ?? "1,7,3").split(separator: ",").compactMap { UInt64($0) }
    static let dump = Args.string("-genDump")

    private let lock = NSLock()
    private var task: Task<Prep?, Never>?
    private var dropped = false
    let born = CACurrentMediaTime()

    private var isDropped: Bool {
        lock.lock(); defer { lock.unlock() }
        return dropped
    }

    /// 照片对齐好了：挑一张、抠出来、看图、生成第一个（只认第一次）。
    func start(kfs: [Keyframe], box: (lo: V3, hi: V3), floor: Float) {
        lock.lock(); defer { lock.unlock() }
        guard task == nil, !dropped else { return }
        task = Task.detached(priority: .userInitiated) { [self] in
            Gen.mark(true)
            let t0 = CACurrentMediaTime()
            guard let choice = GenPick.choose(kfs, box: box, floor: floor), !isDropped else { Gen.mark(false); return nil }
            if let d = Self.dump, let png = choice.shown.pngData() { try? png.write(to: URL(fileURLWithPath: d + "/cutout.png")) }
            log(String(format: "手机生成：挑图抠图 %.2f 秒", CACurrentMediaTime() - t0))
            // 调试：`-genCache 目录` 里有这张照片、这个种子生成过的就直接用（之后要是再换种子生成，就没有图像特征可用了，不行）。
            let cache = Args.string("-genCache").map { "\($0)/k\(choice.k)-s\(Self.seeds.first ?? 1)-\(Gen.steps).bin" }
            if let cache, let shape = Gen.load(cache) {
                log("手机生成：用存下来的生成结果 \(cache)")
                return Prep(choice: choice, cond: Gen.array([1]), shape: shape)
            }
            guard let cond = Gen.encode(choice.image), !isDropped else { Gen.mark(false); return nil }
            let shape = Gen.sample(cond, seed: Self.seeds.first ?? 1, keep: true, cancelled: { self.isDropped })
            if let cache, let shape { Gen.save(shape, to: cache) }
            if shape == nil { Gen.mark(false) }
            return Prep(choice: choice, cond: cond, shape: shape)
        }
    }

    /// 不要了（重新扫了、主物件是方的）。
    func drop() {
        lock.lock()
        dropped = true
        lock.unlock()
        Gen.Engine.shared.release(Gen.names)
        Gen.mark(false)
    }

    /// 手机的模型建好了：生成的形状摆上去、合成。返回更细的网格；不合格（或者合成完和手机的差不多）返回 nil，`why` 里是原因。
    func finish(scene: SceneModel, model: ObjectModel, stage: @escaping @Sendable (String) -> Void) async -> (mesh: Refined.Mesh?, why: String, photo: Int?) {
        guard let task = { lock.lock(); defer { lock.unlock() }; return self.task }() else { return (nil, "没开始", nil) }
        stage("生成细节")
        guard let prep = await task.value, !isDropped else { return (nil, "没生成出来", nil) }
        defer {
            Gen.Engine.shared.release(Gen.names)
            Gen.mark(false)
        }
        let hull = Refined.hull(model)
        if let d = Self.dump { GenFuse.writeOBJ(hull.positions, hull.tris, d + "/hull.obj") }
        // 手机模型的网格有多密（圈主物件的时候按这个把点连成片）。
        var edge: Float = 0
        let some = Swift.stride(from: 0, to: hull.tris.count, by: max(1, hull.tris.count / 2000))
        for i in some { let t = hull.tris[i]; edge += simd_distance(hull.positions[Int(t.x)], hull.positions[Int(t.y)]) }
        edge /= Float(max(some.underestimatedCount, 1))
        var best: (a: GenAlign.Result, s: Gen.Shape)?
        var tried = 0
        for (i, seed) in Self.seeds.enumerated() {
            if isDropped { return (nil, "不要了", nil) }
            if i > 0 { stage("这个不太像，再生成一个") }
            guard let shape = i == 0 ? prep.shape : Gen.sample(prep.cond, seed: seed, keep: i + 1 < Self.seeds.count, cancelled: { self.isDropped }) else { continue }
            stage("对齐")
            let m = shape.n + 1
            let surface = FineModel.surfaceNets(shape.grid, m, m, m, origin: V3(repeating: -Gen.box), cell: shape.step, iso: 0)
            if let d = Self.dump { GenFuse.writeOBJ(surface.positions, surface.tris, d + "/gen\(i).obj") }
            guard let a = GenAlign.run(surface: surface.positions, hull: hull.positions, kfs: scene.kfs, cond: prep.choice.k, cell: max(edge, 0.001)) else { continue }
            tried += 1
            if let d = Self.dump { GenFuse.writeOBJ(surface.positions.map { a.world($0) }, surface.tris, d + "/gen\(i).world.obj") }
            // 先看轮廓对不对得上、合不合格，再看朝向偏多少。
            func key(_ r: GenAlign.Result) -> (Int, Int, Float) { (r.fits ? 0 : 1, r.good ? 0 : 1, abs(r.turn)) }
            if best == nil || key(a) < key(best!.a) { best = (a, shape) }
            if a.good { break }
        }
        Gen.Engine.shared.release(["dit", "vae"])
        guard let best else { return (nil, "没生成出来", nil) }
        guard best.a.good else {
            return (nil, String(format: "生成了 %d 个都不像样（最好的一个：轮廓 %.3f，手机的模型 %.3f，朝向偏 %+.0f°）", tried, best.a.loss, best.a.hullLoss, best.a.turn), nil)
        }
        stage("合成")
        guard let out = GenFuse.run(hull: hull, shape: best.s, align: best.a, kfs: scene.kfs, floor: scene.region.y) else { return (nil, "合成没成", nil) }
        if let d = Self.dump { GenFuse.writeOBJ(out.mesh.positions, out.mesh.tris, d + "/fused.obj") }
        let st = out.stats
        var bad: [String] = []
        if st.fusedCC < 0.45 * st.hullCC { bad.append(String(format: "削掉太多（%.0f → %.0f 立方厘米）", st.hullCC, st.fusedCC)) }
        if st.lostP90 > 0.08 { bad.append(String(format: "盖不住抠图（%.0f%%）", st.lostP90 * 100)) }
        // 生成的形状只在有凹陷的东西上比手机强（杯膛、敞口箱子）。没有凹陷的（带盖的杯子、瓶子），它只是把表面刮薄一两毫米，
        // 还会把吸管这种细东西削坏、边缘变毛、贴图多出接缝——真机上用户看着不如手机自己的。体积那条卡不住这种（带盖随行杯 89.9% / 91.7% 两次一换一不换），
        // 所以看削掉的里面有没有真凹进去的：离手机模型表面超过它大小 6% 的部分，不到手机模型体积的 1% 就不换。
        // 量过的：猫杯子 11.7%、敞口纸箱 2.0%、随行杯 0.3%、瓶子 0%。
        let deepLimit = (Args.float("-genDeep") ?? 1) / 100
        if bad.isEmpty, st.deepCC < deepLimit * st.hullCC {
            bad.append(String(format: "没有凹进去的地方（深处只削掉 %.1f%%），手机自己的模型更干净，不用换", st.deepCC / max(st.hullCC, 1e-6) * 100))
        }
        if !bad.isEmpty { return (nil, bad.joined(separator: "；"), nil) }
        return (out.mesh, String(format: "第 %d 张照片，生成了 %d 个，体积 %.0f → %.0f 立方厘米", prep.choice.k, tried, st.hullCC, st.fusedCC), prep.choice.k)
    }
}
