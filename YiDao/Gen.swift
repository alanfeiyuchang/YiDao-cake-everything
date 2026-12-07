import CoreML
import Foundation
import QuartzCore
import simd

/// 手机上的生成模型（Hunyuan3D-2mini-turbo，转成四个 Core ML 模型，见 tools/ondevice/convert.py）：
/// 照着主物件的一张抠图生成一个带细节的形状（杯口凹下去、浮雕凸出来），全程不联网。
///
///     enc  抠图 [1,3,518,518] → 图像特征 [1,1370,1536]
///     dit  带噪潜变量 [1,512,64] + 时刻 + 图像特征 → 速度（一步跑一次，共 5 步）
///     vae  潜变量 → 形状特征 [1,512,1024]
///     geo  任意一批点 [1,16384,3] + 形状特征 → 每个点在里面还是外面
///
/// 生成出来的形状不是网格，是一个「问哪个点就答哪个点」的场：正 = 在里面，表面附近约 0.0087 个单位从 0 变到 ±1。
/// 它自己的坐标：每个轴 -1.01 ~ 1.01，y 朝上，正面（照片拍到的那一面）朝 +z。
/// 这个文件只管算；挑照片抠图在 GenPick.swift，摆到照片上在 GenAlign.swift，和手机的模型合成在 GenFuse.swift。
enum Gen {
    static let side = 518
    static let tokens = 1370
    static let latents = 512
    static let batch = 16384
    static let box: Float = 1.01
    /// 值 = 带符号距离 ÷ band（生成模型自己的单位），封顶 ±1。实测斜率 110~120/单位。
    static let band: Float = 1 / 115
    static let names = ["enc", "dit", "vae", "geo"]

    /// 四个模型放哪：`-genDir 路径`（模拟器里直接指到 Mac 上的目录）、App 的 Documents/ml、或者包里的 mlc 目录。
    static let dir: URL? = {
        var places: [URL] = []
        if let p = Args.string("-genDir") { places.append(URL(fileURLWithPath: p)) }
        if let d = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first { places.append(d.appendingPathComponent("ml")) }
        if let b = Bundle.main.resourceURL { places.append(b.appendingPathComponent("mlc")) }
        return places.first { p in names.allSatisfy { FileManager.default.fileExists(atPath: p.appendingPathComponent($0 + ".mlmodelc").path) } }
    }()

    static func modelURL(_ name: String) -> URL? { dir?.appendingPathComponent(name + ".mlmodelc") }

    /// 能不能在手机上生成：模型在、没被关掉（`-noGen YES`）、上一次没有跑到一半把 App 撑崩。
    static var enabled: Bool { dir != nil && !Args.flag("-noGen") && !crashedLastTime }

    static func config(_ units: String? = nil) -> MLModelConfiguration {
        let c = MLModelConfiguration()
        #if targetEnvironment(simulator)
        c.computeUnits = .cpuOnly
        #else
        switch units ?? Args.string("-mlUnits") ?? "gpu" {
        case "all": c.computeUnits = .all
        case "cpu": c.computeUnits = .cpuOnly
        default: c.computeUnits = .cpuAndGPU
        }
        #endif
        return c
    }

    // MARK: 防崩：这几个模型加起来 3.5 GB，内存不够系统会直接把 App 杀掉，拦不住。
    // 所以开跑前在磁盘上记一笔，跑完擦掉；启动时发现还记着，就是上次没跑完 App 就没了。
    // 没跑完一次：可能只是用户自己把 App 划掉了，再试一次，但改成省内存的走法（模型用完一个放一个）。
    // 连着两次：这台手机带不动，以后不再试（删掉 App 重装才重置；-genRetry YES 强行再试）。

    private static let marker: URL? = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?.appendingPathComponent("gen.running")
    /// 启动时，之前连着有几次没跑完。
    static let unfinished: Int = {
        guard let m = marker, let d = try? Data(contentsOf: m), !Args.flag("-genRetry") else { return 0 }
        return max(1, Int(String(decoding: d, as: UTF8.self)) ?? 1)
    }()
    static let crashedLastTime: Bool = {
        if unfinished >= 2 { log("手机生成：连着两次跑到一半 App 就没了（多半是内存不够），这台手机上不再用它") }
        return unfinished >= 2
    }()
    /// 上次没跑完：这次省着用内存。
    static var careful: Bool { unfinished >= 1 }
    static func mark(_ on: Bool) {
        guard let m = marker else { return }
        if on { try? Data("\(unfinished + 1)".utf8).write(to: m) } else { try? FileManager.default.removeItem(at: m) }
    }

    // MARK: 模型

    /// 四个模型的句柄。装进内存要几秒（最大的 2 GB），所以扫描一开始就在后台装（`warm`），用完马上放掉大的三个。
    final class Engine: @unchecked Sendable {
        static let shared = Engine()
        private let lock = NSLock()
        private var models: [String: MLModel] = [:]
        private var loading: [String: DispatchGroup] = [:]
        private let queue = DispatchQueue(label: "gen.load", qos: .userInitiated, attributes: .concurrent)

        /// 后台开始装（已经在装 / 装好了的不重复）。
        func warm(_ names: [String] = Gen.names) {
            for name in names {
                lock.lock()
                if models[name] != nil || loading[name] != nil { lock.unlock(); continue }
                let g = DispatchGroup()
                g.enter()
                loading[name] = g
                lock.unlock()
                queue.async {
                    let t0 = CACurrentMediaTime()
                    let m = Gen.modelURL(name).flatMap { try? MLModel(contentsOf: $0, configuration: Gen.config()) }
                    self.lock.lock()
                    if let m { self.models[name] = m }
                    self.loading[name] = nil
                    self.lock.unlock()
                    log(String(format: "手机生成：%@ %@，%.1f 秒", name, m == nil ? "装不上" : "装好了", CACurrentMediaTime() - t0))
                    g.leave()
                }
            }
        }

        func model(_ name: String) -> MLModel? {
            warm([name])
            lock.lock()
            let g = loading[name]
            lock.unlock()
            g?.wait()
            lock.lock(); defer { lock.unlock() }
            return models[name]
        }

        func release(_ names: [String]) {
            lock.lock()
            for n in names { models[n] = nil }
            lock.unlock()
        }
    }

    static func array(_ shape: [Int]) -> MLMultiArray {
        try! MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float32)
    }

    private static func run(_ name: String, _ feed: [String: MLMultiArray]) -> MLMultiArray? {
        guard let m = Engine.shared.model(name), let input = try? MLDictionaryFeatureProvider(dictionary: feed),
              let out = try? m.prediction(from: input) else { return nil }
        return out.featureValue(for: "out")?.multiArrayValue
    }

    private static func floats(_ a: MLMultiArray) -> [Float] {
        if a.dataType == .float32 {
            return a.withUnsafeBufferPointer(ofType: Float.self) { Array($0) }
        }
        return (0..<a.count).map { a[$0].floatValue }
    }

    // MARK: 生成

    /// 生成出来的形状。`feats` 留着，之后随时可以问任意点（`query`）。
    final class Shape: @unchecked Sendable {
        let feats: MLMultiArray
        /// 粗格子（每边 n+1 个点，从 -box 到 box）上的值，下标 (k·(n+1) + j)·(n+1) + i ↔ (x_i, y_j, z_k)。
        let n: Int
        let grid: [Float]
        init(feats: MLMultiArray, n: Int, grid: [Float]) { self.feats = feats; self.n = n; self.grid = grid }

        var step: Float { 2 * Gen.box / Float(n) }

        /// 一批点（生成模型自己的坐标）各自的值。
        func query(_ pts: [V3]) -> [Float] { Gen.query(feats, pts) }
    }

    /// 标准正态的随机数（固定种子：同一张照片每次生成同一个形状）。
    private struct Normal {
        var s: UInt64
        mutating func next() -> UInt64 {
            s &+= 0x9E3779B97F4A7C15
            var z = s
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            return z ^ (z >> 31)
        }
        mutating func uniform() -> Double { (Double(next() >> 11) + 0.5) / 9007199254740992.0 }
        mutating func pair() -> (Float, Float) {
            let r = (-2 * Foundation.log(uniform())).squareRoot(), a = 2 * Double.pi * uniform()
            return (Float(r * cos(a)), Float(r * sin(a)))
        }
    }

    /// 看照片：`image` = `GenPick.cutout` 出来的 [3 × 518 × 518] → 图像特征。看完就把这个最大的模型放掉。
    static func encode(_ image: [Float]) -> MLMultiArray? {
        guard image.count == 3 * side * side else { return nil }
        let t0 = CACurrentMediaTime()
        let img = array([1, 3, side, side])
        img.withUnsafeMutableBufferPointer(ofType: Float.self) { p, _ in for i in 0..<image.count { p[i] = image[i] } }
        let cond = run("enc", ["image": img])
        Engine.shared.release(["enc"])
        log(String(format: "手机生成：看照片 %.2f 秒", CACurrentMediaTime() - t0))
        return cond
    }

    /// 照着图像特征生成一个形状：`steps` 步采样，解码，再在粗格子（每边 `n` 格）上把里外问一遍。
    /// 同一张照片换个 `seed` 会生成不一样的（第一个不像样的时候再来一个）。`keep` = 之后还可能再生成，生成用的两个模型先别放。
    static func sample(_ cond: MLMultiArray, seed: UInt64, steps: Int = Gen.steps, n: Int = 64, keep: Bool = false, cancelled: () -> Bool = { false }) -> Shape? {
        let t1 = CACurrentMediaTime()
        let x = array([1, latents, 64])
        var rng = Normal(s: seed &* 0x2545F4914F6CDD1D &+ 7)
        x.withUnsafeMutableBufferPointer(ofType: Float.self) { p, _ in
            var i = 0
            while i < p.count { let (a, b) = rng.pair(); p[i] = a; if i + 1 < p.count { p[i + 1] = b }; i += 2 }
        }
        // 官方的时刻表：1000 档里等间隔取（5 步 = 0、199/999、399/999、599/999、799/999），最后一步走到 1。
        let sig: [Float] = (0..<steps).map { max(Float($0) * 1000 / Float(steps) - 1, 0) / 999 } + [1]
        let t = array([1]), g = array([1])
        g[0] = 5
        for i in 0..<steps {
            if cancelled() { return nil }
            t[0] = NSNumber(value: sig[i])
            guard let v = run("dit", ["x": x, "t": t, "cond": cond, "guidance": g]) else { return nil }
            let d = sig[i + 1] - sig[i]
            let vv = floats(v)
            x.withUnsafeMutableBufferPointer(ofType: Float.self) { p, _ in for j in 0..<p.count { p[j] += d * vv[j] } }
        }
        let t2 = CACurrentMediaTime()
        guard let feats = run("vae", ["latents": x]) else { return nil }
        if !keep { Engine.shared.release(["dit", "vae"]) }
        let t3 = CACurrentMediaTime()
        let m = n + 1
        var pts = [V3](repeating: .zero, count: m * m * m)
        let h = 2 * box / Float(n)
        for k in 0..<m { for j in 0..<m { for i in 0..<m {
            pts[(k * m + j) * m + i] = V3(-box + Float(i) * h, -box + Float(j) * h, -box + Float(k) * h)
        } } }
        let grid = query(feats, pts)
        guard grid.count == pts.count else { return nil }
        let t4 = CACurrentMediaTime()
        var inside = 0
        for v in grid where v > 0 { inside += 1 }
        log(String(format: "手机生成：种子 %d，%d 步采样 %.2f 秒，解码 %.2f 秒，粗格子 %d³ 个点 %.2f 秒，共 %.2f 秒；里面占 %.1f%%",
                   Int(seed), steps, t2 - t1, t3 - t2, m, t4 - t3, t4 - t1, Float(inside) / Float(grid.count) * 100))
        return Shape(feats: feats, n: n, grid: grid)
    }

    /// 调试：生成结果存盘 / 读回（`-genCache 目录`），模拟器里反复调合成的时候不用每次等一分多钟的生成。
    static func save(_ s: Shape, to path: String) {
        var data = Data()
        var head = [Int32(s.feats.shape.count), Int32(s.n)] + s.feats.shape.map { Int32(truncating: $0) }
        head.withUnsafeMutableBytes { data.append(contentsOf: $0) }
        floats(s.feats).withUnsafeBytes { data.append(contentsOf: $0) }
        s.grid.withUnsafeBytes { data.append(contentsOf: $0) }
        try? data.write(to: URL(fileURLWithPath: path))
    }

    static func load(_ path: String) -> Shape? {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)), data.count > 8 else { return nil }
        return data.withUnsafeBytes { raw -> Shape? in
            let rank = Int(raw.loadUnaligned(fromByteOffset: 0, as: Int32.self)), n = Int(raw.loadUnaligned(fromByteOffset: 4, as: Int32.self))
            guard rank > 0, rank < 8 else { return nil }
            let dims = (0..<rank).map { Int(raw.loadUnaligned(fromByteOffset: 8 + 4 * $0, as: Int32.self)) }
            let count = dims.reduce(1, *), m = n + 1, off = 8 + 4 * rank
            guard data.count == off + 4 * (count + m * m * m) else { return nil }
            let feats = array(dims)
            feats.withUnsafeMutableBufferPointer(ofType: Float.self) { p, _ in
                for i in 0..<count { p[i] = raw.loadUnaligned(fromByteOffset: off + 4 * i, as: Float.self) }
            }
            let grid = (0..<m * m * m).map { raw.loadUnaligned(fromByteOffset: off + 4 * (count + $0), as: Float.self) }
            return Shape(feats: feats, n: n, grid: grid)
        }
    }

    static let steps = Int(Args.float("-genSteps") ?? 5)

    static func query(_ feats: MLMultiArray, _ pts: [V3]) -> [Float] {
        var out = [Float](repeating: -1, count: pts.count)
        let q = array([1, batch, 3])
        var s = 0
        while s < pts.count {
            let n = min(batch, pts.count - s)
            q.withUnsafeMutableBufferPointer(ofType: Float.self) { p, _ in
                for i in 0..<n { let v = pts[s + i]; p[i * 3] = v.x; p[i * 3 + 1] = v.y; p[i * 3 + 2] = v.z }
                for i in n * 3..<batch * 3 { p[i] = 0 }
            }
            guard let o = run("geo", ["queries": q, "feats": feats]) else { return [] }
            if o.dataType == .float32 {
                o.withUnsafeBufferPointer(ofType: Float.self) { p in for i in 0..<n { out[s + i] = p[i] } }
            } else {
                for i in 0..<n { out[s + i] = o[i].floatValue }
            }
            s += n
        }
        return out
    }
}
