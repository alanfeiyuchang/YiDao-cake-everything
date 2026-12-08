import CoreImage
import CoreVideo
import Foundation
import Metal
import os
import QuartzCore
import simd

/// 照片建模：苹果「物体拍摄」那一套（很多张原始分辨率的照片互相对像素、三角测量出真实的表面）。
///
/// 手机自己那套（轮廓雕刻 + 估的深度）二十几秒出一个能切的模型，但照片缩到了 720 宽、最多 72 张，细节和凹陷都是猜的。
/// 这里另走一条线：扫描时把相机的原图（能拍高清静帧的手机拍高清静帧）另存一套，最多 160 张，边扫边传给局域网里的 Mac
/// （tools/photo/，`tools/photo.sh` 开着才有）；扫完 Mac 用 `PhotogrammetrySession` 建模，按相机位置对回手机的坐标，
/// 回来一个带贴图的网格，像「精修」那样换上。连不上 Mac 就什么都不做，手机自己的模型照常用。
///
/// 有激光雷达的手机不用 Mac：苹果让它自己跑照片建模（见 PhotoEngine.swift），照片就留在手机上、扫完在本机算。
enum PhotoLocal {
    /// `-photoWhere auto`（默认）= 手机能自己算就自己算，不能就交给 Mac；`mac` = 一律交给 Mac；`phone` = 只自己算，不能就不做；
    /// `mvs` = 有激光雷达也不用苹果的，用自己写的多视角建模（YiDao/MVS/）。
    /// 不支持的机器上绝不能去建照片建模的会话：它不报错，直接崩（模拟器里实测）。
    /// 模拟器：`-photoWhere sim` 把本机这条线的流程走一遍，建模那一步由 Mac 上的 tools/photo/enginetest 代算（见 `standIn`）；
    /// `-photoWhere mvs` 在模拟器里直接跑多视角建模。
    private static let want = Args.string("-photoWhere") ?? "auto"

    /// 本机用哪种建模：苹果的照片建模（要激光雷达），或者自己写的多视角建模（有 GPU 就行，没激光雷达的手机走这个）。
    enum Engine { case apple, mvs }
    static let engine: Engine? = {
        #if targetEnvironment(simulator)
        return want == "sim" ? .apple : want == "mvs" ? .mvs : nil
        #else
        let e: Engine?
        if want == "mac" { e = nil }
        else if want != "mvs" && PhotoEngine.supported { e = .apple }
        else { e = MTLCreateSystemDefaultDevice() != nil ? .mvs : nil }
        log("照片建模：这台手机" + (e == .apple ? "用苹果的照片建模" : e == .mvs ? "用本机多视角建模" : "不在本机算") + (want == "auto" ? "" : "，-photoWhere \(want)"))
        return e
        #endif
    }()
    static var enabled: Bool { engine != nil }
    static var forcedMVS: Bool { want == "mvs" }
    static let macAllowed = want == "auto" || want == "mac"

    #if targetEnvironment(simulator)
    /// 模拟器跑不了苹果的照片建模：把要跑的命令打在日志里，等 Mac 上跑完把结果（local<后缀>.ydp）放进任务目录。
    static func standIn(job: URL, options: PhotoEngine.Options) async throws -> PhotoModel {
        log("照片建模：模拟器等 Mac 代算：tools/photo/enginetest \(job.path) side=\(options.side) count=\(options.count) tag=\(options.tag.isEmpty ? "-" : options.tag)")
        let file = job.appendingPathComponent("local" + options.tag + ".ydp")
        for _ in 0..<1200 {
            try await Task.sleep(nanoseconds: 500_000_000)
            if let data = try? Data(contentsOf: file), let model = PhotoModel.decode(data, note: "Mac 代算") { return model }
        }
        throw PhotoEngine.Failure("Mac 没来代算")
    }
    #endif
    /// 多视角建模：快速版隔张取到这么多张，完整版最多这么多张（再多内存和时间都涨，模型几乎不变）。
    static let mvsFastCount = 40, mvsMaxCount = Int(Args.float("-mvsCount") ?? 90)

    /// 多视角建模跑一遍（同步的活放到后台线程，取消会传过去）。`count` 按手机剩的内存再往下压。
    static func runMVS(job: URL, count: Int, name: String, progress: @escaping @Sendable (String) -> Void,
                       onMap: (@Sendable (MVS.RelocMap) -> Void)? = nil, fraction: (@Sendable (Double) -> Void)? = nil, save: Bool = false) async throws -> PhotoModel {
        var options = MVS.Options()
        // 大约：固定 0.6 GB（找角点、体素、贴图）+ 每张照片 10 MB（照片、深度图、平面）。
        let free = Double(os_proc_available_memory()) / 1e6
        let fits = free > 0 ? Int((free * 0.8 - 600) / 10) : count
        options.count = min(count, fits)
        log(String(format: "照片建模（本机%@）：多视角，剩 %.0f MB 内存，用 %d 张", name, free, options.count))
        guard options.count >= 16 else { throw MVS.Failure("内存不够（剩 \(Int(free)) MB）") }
        let opts = options
        let work = Task.detached(priority: .utility) { () throws -> MVS.Textured in
            try MVS.reconstruct(job: job, options: opts, say: { log("照片建模（本机\(name)）：" + $0) },
                                progress: { progress(name + String(format: " %.0f%%", $0 * 100)); fraction?($0) }, onMap: onMap)
        }
        let out = try await withTaskCancellationHandler { try await work.value } onCancel: { work.cancel() }
        guard let texture = Bitmap(image: out.jpeg) else { throw MVS.Failure("贴图读不出来") }
        if save { try? ydp(positions: out.positions, tris: out.tris, uvs: out.uvs, image: out.jpeg).write(to: job.appendingPathComponent(savedName)) }
        return PhotoModel(positions: out.positions, tris: out.tris, uvs: out.uvs, texture: texture, note: out.note)
    }

    /// 算好的完整版存在任务目录里的这个文件（App 被关掉以后再打开，「继续上次」直接用它，不用重算）。
    static let savedName = "final.ydp"
    /// 网格 + 贴图（JPEG/PNG 文件内容）存成 YDP（`PhotoModel.decode` 读的那种）。
    static func ydp(positions: [SIMD3<Float>], tris: [SIMD3<Int32>], uvs: [SIMD2<Float>], image: Data) -> Data {
        var d = Data("YDP1".utf8)
        d.reserveCapacity(16 + positions.count * 12 + tris.count * 36 + image.count)
        func u32(_ v: Int) { var x = UInt32(v).littleEndian; d.append(Data(bytes: &x, count: 4)) }
        func f32(_ v: Float) { var x = v.bitPattern.littleEndian; d.append(Data(bytes: &x, count: 4)) }
        u32(positions.count); u32(tris.count); u32(image.count)
        for p in positions { f32(p.x); f32(p.y); f32(p.z) }
        for t in tris { for v in [t.x, t.y, t.z] { var x = v.littleEndian; d.append(Data(bytes: &x, count: 4)) } }
        for uv in uvs { f32(uv.x); f32(uv.y) }
        d.append(image)
        return d
    }

    /// 先用缩小的、隔张取的照片出一个快速版（`-photoLocalFast off` 不要）。
    static let fast = Args.string("-photoLocalFast") != "off"
    static let fastSide = 1536, fastCount = 40
    /// 完整版用的照片缩到长边这么大（和 Mac 上一样是 2048；`-photoLocalSide 0` 用原图）。
    static let side = Int(Args.float("-photoLocalSide") ?? 2048)
    /// 本机算的照片放这里（每次扫描一个子目录，只留最新的一次；`tools/device.sh pull photos` 能拉回电脑）。
    static let root = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("photos", isDirectory: true)
}

final class PhotoRoll: @unchecked Sendable {
    static let maxPhotos = Int(Args.float("-maxPhotos") ?? 120)
    /// 照片最长的一边最多多少像素（高清静帧有 4032，传和算都慢；缩到这么大）。
    static let maxSide = Int(Args.float("-photoSide") ?? 3072)
    static var enabled: Bool { (PhotoLocal.enabled || (PhotoLocal.macAllowed && !PhotoRemote.hosts.isEmpty)) && !Args.flag("-noPhotos") }

    struct Shot: Sendable {
        var index: Int
        var file: URL
        var pose: String
    }

    let sid: String
    /// 照片在本机算（不传给 Mac）。「优先 Mac」的连不上 Mac 时才变成本机算，所以要等 `uploads` 完了才作数。
    var local: Bool { localFlag.isSet }
    private let localFlag: Flag
    private let focus: V3
    let dir: URL
    private let lock = NSLock()
    private var views: [(dir: V3, dist: Float)] = []
    private var prev: (position: V3, forward: V3, time: Double)?
    private var lastTime = 0.0
    private var taken = 0
    private var stills = 0
    private var encoding = 0
    private var dead = false
    private let queue = DispatchQueue(label: "photo.encode", qos: .utility)
    private let ci = CIContext(options: [.cacheIntermediates: false])
    private let pipe: AsyncStream<Shot>.Continuation
    /// 传上去了几张（等它 = 等全部传完）。
    let uploads: Task<Int, Never>
    weak var source: FrameSource?

    /// `preferMac`：这台手机能自己算，但这次交给 Mac（大件：手机上苹果只给最低一档精度，车身的字和车牌会糊），
    /// 连不上 Mac 再自己算。照片先按本机的样子存着，连上了再一张张传。
    init(focus: V3, source: FrameSource, local: Bool, preferMac: Bool = false) {
        self.focus = focus
        self.source = source
        let preferMac = local && preferMac
        let localFlag = Flag()
        self.localFlag = localFlag
        if local && !preferMac { localFlag.set() }
        let sid = String(UUID().uuidString.prefix(8)).lowercased()
        self.sid = sid
        if local {
            // 以前扫的不留（一次一百多 MB）。
            for old in (try? FileManager.default.contentsOfDirectory(at: PhotoLocal.root, includingPropertiesForKeys: nil)) ?? [] { try? FileManager.default.removeItem(at: old) }
            dir = PhotoLocal.root.appendingPathComponent(sid, isDirectory: true)
        } else {
            dir = FileManager.default.temporaryDirectory.appendingPathComponent("photos-\(sid)")
        }
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let (stream, cont) = AsyncStream<Shot>.makeStream()
        pipe = cont
        let dead = Flag()
        deadFlag = dead
        uploads = Task.detached(priority: .utility) {
            func keepHere() async -> Int {
                // 本机算：照片留着，旁边写一份拍它时的相机（和 Mac 上的任务目录一个样子）。
                var ok = 0
                for await shot in stream {
                    let pose = shot.file.deletingPathExtension().appendingPathExtension("json")
                    if (try? Data(shot.pose.utf8).write(to: pose)) != nil { ok += 1 }
                }
                return ok
            }
            if local && !preferMac { return await keepHere() }
            if preferMac, !(await PhotoRemote.shared.reach(force: true)) {
                log("照片建模：大件本来交给 Mac 算，连不上，改在这台手机上算")
                localFlag.set()
                return await keepHere()
            }
            if preferMac { log("照片建模：大件交给 Mac 算（手机上只有最低一档精度）") }
            guard await PhotoRemote.shared.reach(force: !preferMac) else {
                dead.set()
                for await shot in stream { try? FileManager.default.removeItem(at: shot.file) }
                return 0
            }
            var ok = 0
            for await shot in stream {
                if await PhotoRemote.shared.send(sid, shot) { ok += 1 }
                try? FileManager.default.removeItem(at: shot.file)
            }
            return ok
        }
    }

    /// 已经拍好、存在本机的一次（「继续上次」用）：不拍、不删别的，照片原样留着。
    init?(existing dir: URL) {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []
        let n = names.filter { $0.hasPrefix("p") && $0.hasSuffix(".json") }.count
        guard n >= 12 else { return nil }
        focus = .zero
        self.dir = dir
        sid = dir.lastPathComponent
        let localFlag = Flag()
        localFlag.set()
        self.localFlag = localFlag
        deadFlag = Flag()
        let (_, cont) = AsyncStream<Shot>.makeStream()
        cont.finish()
        pipe = cont
        taken = n
        uploads = Task { n }
    }

    private final class Flag: @unchecked Sendable {
        private let lock = NSLock()
        private var on = false
        func set() { lock.lock(); on = true; lock.unlock() }
        var isSet: Bool { lock.lock(); defer { lock.unlock() }; return on }
    }

    private let deadFlag: Flag

    var count: Int { lock.lock(); defer { lock.unlock() }; return taken }
    var summary: String {
        lock.lock(); defer { lock.unlock() }
        return deadFlag.isSet ? "Mac 连不上，没拍" : "\(taken) 张（其中高清静帧 \(stills) 张）" + (local ? "，在这台手机上算" : "")
    }

    /// 每帧调（主线程）：从没拍过的角度、手机又没在快动，就留一张。
    func feed(_ f: CameraFrame) {
        guard f.tracking, !deadFlag.isSet else { return }
        let cam = f.lens.cam
        var fast = false
        if let p = prev {
            let dt = Float(max(f.time - p.time, 1e-3))
            let turned = acos(min(1, max(-1, simd_dot(p.forward, cam.forward))))
            // 走得快不快按「离主物件多远」折算：糊不糊看的是画面挪得多快，桌上 0.4 米外的东西 0.45 米/秒就糊，
            // 3 米外的车人正常走路（1 米/秒上下）也不糊。原来死定 0.45 米/秒，扫车时绕到一半全被当成太快，
            // 一圈只拍到 17 张、大段空着，照片建模对不上（2026-12-07 第 19 次）。
            let away = max(simd_length(cam.position - focus), 0.4)
            fast = simd_distance(p.position, cam.position) / dt > max(0.45, 1.1 * away) || turned / dt > 0.9
        }
        prev = (cam.position, cam.forward, f.time)
        if fast || f.time - lastTime < 0.25 || taken >= Self.maxPhotos { return }
        guard let q = f.lens.project(focus, inverse: cam.inverse), q.u > 0, q.v > 0, q.u < Float(f.lens.w), q.v < Float(f.lens.h) else { return }
        // 方向差 5° 以上、或者远近差一成半以上才算新的角度（比建模用的关键帧密：照片之间要有七八成重叠才对得上）。
        let to = cam.position - focus
        let dist = max(simd_length(to), 1e-3)
        let dir = to / dist
        for v in views where simd_dot(v.dir, dir) > 0.9962 && abs(log(dist / v.dist)) < 0.15 { return }
        // 后台还压着好几张没存完（存得比拍得慢）：先不拍，免得原图在内存里越堆越多。
        lock.lock()
        let busy = encoding >= 3
        if !busy { encoding += 1 }
        lock.unlock()
        if busy { return }
        views.append((dir, dist))
        lastTime = f.time
        let index = taken
        lock.lock(); taken += 1; lock.unlock()
        let turns = f.uiTurns
        // 这一帧的原图先抄一份（相机的缓冲不能留着，见 `CameraFrame.raw`）。
        let src = f.raw ?? f.pixels
        let lens = f.lens.scaled(to: CVPixelBufferGetWidth(src), CVPixelBufferGetHeight(src))
        guard let copy = Self.copy(src) else {
            lock.lock(); encoding -= 1; lock.unlock()
            return
        }
        // 能拍高清静帧的手机：再要一张高清的，拿到了就用它，拿不到（不支持、上一张还没拍完、出错）用上面那份。
        let asked = source?.captureStill { [weak self] still in
            guard let self else { return }
            self.queue.async {
                if let still { self.store(index, still.pixels, still.lens, turns, still: true) } else { self.store(index, copy, lens, turns, still: false) }
            }
        } ?? false
        if !asked { queue.async { self.store(index, copy, lens, turns, still: false) } }
    }

    private func store(_ index: Int, _ pixels: CVPixelBuffer, _ lens: Pinhole, _ turns: Int, still: Bool) {
        defer { lock.lock(); encoding -= 1; lock.unlock() }
        var image = CIImage(cvPixelBuffer: pixels)
        var lens = lens
        let side = max(lens.w, lens.h)
        if side > Self.maxSide {
            let s = CGFloat(Self.maxSide) / CGFloat(side)
            image = image.transformed(by: CGAffineTransform(scaleX: s, y: s))
            lens = lens.scaled(to: Int(image.extent.width.rounded()), Int(image.extent.height.rounded()))
        }
        let srgb = CGColorSpace(name: CGColorSpace.sRGB)!
        let options = [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.9]
        guard let jpeg = ci.jpegRepresentation(of: image, colorSpace: srgb, options: options) else { return }
        let file = dir.appendingPathComponent("p\(index).jpg")
        guard (try? jpeg.write(to: file)) != nil else { return }
        let c = lens.cam
        let cam = (0..<4).flatMap { col in (0..<4).map { String(format: "%.6f", c[col][$0]) } }.joined(separator: ",")
        let pose = String(format: "{\"cam\":[%@],\"fx\":%.3f,\"fy\":%.3f,\"cx\":%.3f,\"cy\":%.3f,\"w\":%d,\"h\":%d,\"turns\":%d,\"still\":%d}",
                          cam, lens.fx, lens.fy, lens.cx, lens.cy, lens.w, lens.h, turns, still ? 1 : 0)
        if still { lock.lock(); stills += 1; lock.unlock() }
        pipe.yield(Shot(index: index, file: file, pose: pose))
    }

    /// 不再拍了：等后台存完，把队列收口（`uploads` 传完剩下的就结束）。
    func close() async {
        while true {
            lock.lock(); let n = encoding; lock.unlock()
            if n == 0 { break }
            try? await Task.sleep(nanoseconds: 30_000_000)
        }
        pipe.finish()
    }

    #if targetEnvironment(simulator)
    /// 模拟器回放用：`-photoJob 目录` 把一次真机扫描时拍的照片（p<编号>.jpg/.json，和任务目录一个样子）当成这次拍的。
    static let seedJob = Args.string("-photoJob").map { URL(fileURLWithPath: $0) }
    func seed(from job: URL) {
        var n = 0
        for name in ((try? FileManager.default.contentsOfDirectory(atPath: job.path)) ?? []).sorted() where name.hasPrefix("p") && name.hasSuffix(".json") {
            guard let index = Int(name.dropFirst().dropLast(5)),
                  let pose = try? String(contentsOf: job.appendingPathComponent(name), encoding: .utf8) else { continue }
            let file = dir.appendingPathComponent("p\(index).jpg")
            guard (try? FileManager.default.copyItem(at: job.appendingPathComponent("p\(index).jpg"), to: file)) != nil else { continue }
            pipe.yield(Shot(index: index, file: file, pose: pose))
            n += 1
        }
        lock.lock(); taken += n; lock.unlock()
        log("照片建模：回放用 \(job.lastPathComponent) 的 \(n) 张照片")
    }
    #endif

    /// 整个不要了。
    func discard() {
        pipe.finish()
        let dir = self.dir, uploads = self.uploads
        Task.detached(priority: .utility) {
            _ = await uploads.value
            try? FileManager.default.removeItem(at: dir)
        }
    }

    /// 原样抄一份像素（相机给的是两个平面的 YCbCr，模拟器是 BGRA）。
    static func copy(_ src: CVPixelBuffer) -> CVPixelBuffer? {
        let w = CVPixelBufferGetWidth(src), h = CVPixelBufferGetHeight(src)
        var out: CVPixelBuffer?
        let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary
        CVPixelBufferCreate(nil, w, h, CVPixelBufferGetPixelFormatType(src), attrs, &out)
        guard let out else { return nil }
        CVPixelBufferLockBaseAddress(src, .readOnly)
        CVPixelBufferLockBaseAddress(out, [])
        defer { CVPixelBufferUnlockBaseAddress(out, []); CVPixelBufferUnlockBaseAddress(src, .readOnly) }
        let planes = CVPixelBufferGetPlaneCount(src)
        if planes == 0 {
            guard let a = CVPixelBufferGetBaseAddress(src), let b = CVPixelBufferGetBaseAddress(out) else { return nil }
            let ra = CVPixelBufferGetBytesPerRow(src), rb = CVPixelBufferGetBytesPerRow(out)
            for y in 0..<h { memcpy(b + y * rb, a + y * ra, min(ra, rb)) }
        } else {
            for p in 0..<planes {
                guard let a = CVPixelBufferGetBaseAddressOfPlane(src, p), let b = CVPixelBufferGetBaseAddressOfPlane(out, p) else { return nil }
                let ra = CVPixelBufferGetBytesPerRowOfPlane(src, p), rb = CVPixelBufferGetBytesPerRowOfPlane(out, p)
                for y in 0..<CVPixelBufferGetHeightOfPlane(src, p) { memcpy(b + y * rb, a + y * ra, min(ra, rb)) }
            }
        }
        // 颜色的说明（哪种 YCbCr 矩阵、色域）跟着走，转 JPEG 时颜色才对。
        CVBufferPropagateAttachments(src, out)
        return out
    }
}

/// 一张高清静帧和拍它时的相机。
struct StillFrame {
    var pixels: CVPixelBuffer
    var lens: Pinhole
}

/// Mac 回来的模型：网格（已经在手机的世界坐标里）、每个三角形三个角的贴图坐标、贴图。
struct PhotoModel {
    var positions: [V3]
    var tris: [SIMD3<Int32>]
    var uvs: [V2]
    var texture: Bitmap
    var note: String

    /// "YDP1" [顶点数 u32][三角形数 u32][贴图字节数 u32] 位置 float32×3… 三角形 int32×3… 贴图坐标 float32×2×3… 贴图（JPEG）
    static func decode(_ data: Data, note: String) -> PhotoModel? {
        guard data.count > 16, data.prefix(4) == Data("YDP1".utf8) else { return nil }
        return data.withUnsafeBytes { raw -> PhotoModel? in
            func u32(_ o: Int) -> Int { Int(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: o, as: UInt32.self))) }
            let nv = u32(4), nt = u32(8), nb = u32(12)
            guard nv >= 4, nt >= 4, nv < 2_000_000, nt < 2_000_000, raw.count == 16 + nv * 12 + nt * 12 + nt * 24 + nb else { return nil }
            var o = 16
            var positions = [V3](), tris = [SIMD3<Int32>](), uvs = [V2]()
            positions.reserveCapacity(nv); tris.reserveCapacity(nt); uvs.reserveCapacity(nt * 3)
            for _ in 0..<nv {
                let p = V3(raw.loadUnaligned(fromByteOffset: o, as: Float.self), raw.loadUnaligned(fromByteOffset: o + 4, as: Float.self),
                           raw.loadUnaligned(fromByteOffset: o + 8, as: Float.self))
                guard p.x.isFinite, p.y.isFinite, p.z.isFinite else { return nil }
                positions.append(p)
                o += 12
            }
            for _ in 0..<nt {
                let t = SIMD3<Int32>(raw.loadUnaligned(fromByteOffset: o, as: Int32.self), raw.loadUnaligned(fromByteOffset: o + 4, as: Int32.self),
                                     raw.loadUnaligned(fromByteOffset: o + 8, as: Int32.self))
                guard t.x >= 0, t.y >= 0, t.z >= 0, t.x < nv, t.y < nv, t.z < nv else { return nil }
                tris.append(t)
                o += 12
            }
            for _ in 0..<nt * 3 {
                uvs.append(V2(raw.loadUnaligned(fromByteOffset: o, as: Float.self), raw.loadUnaligned(fromByteOffset: o + 4, as: Float.self)))
                o += 8
            }
            guard let texture = Bitmap(image: Data(bytes: raw.baseAddress! + o, count: nb)) else { return nil }
            return PhotoModel(positions: positions, tris: tris, uvs: uvs, texture: texture, note: note)
        }
    }

    /// 变成能切的网格：朝外、贴着桌面那一圈切齐封底、只留最大的一块、补上剩下的窟窿。
    /// 和手机自己的模型差得离谱（位置对不上、体积差好几倍、封不上口）就不要，返回 nil 和原因。
    /// `main`：扫描时认出的主物件范围。大件（车）拿它（并上手机模型）来核对，不只拿手机模型：没有激光雷达的手机
    /// 扫车，自己的模型可能只建出车的一角（第 20 次的头一回只建出 1.15 米一块），照片模型是对的，反倒被当成「对不上」扔掉。
    func fit(to model: ObjectModel, region: Region, main: (lo: V3, hi: V3)? = nil) -> (mesh: CutMesh, why: String, ground: (a: Float, b: Float, c: Float)?) {
        var m = CutMesh()
        m.positions = positions
        m.tris = tris
        m.uvs = uvs
        m.kinds = [UInt8](repeating: 0, count: tris.count)
        m.floorY = region.y
        let c = model.candidate
        let byMain = region.big && main != nil
        let ref: (lo: V3, hi: V3) = byMain ? (simd_min(c.lo, main!.lo), simd_max(c.hi, main!.hi)) : (c.lo, c.hi)
        // 照片建模会把物体脚下那一圈桌面也建出来，而且它的桌面和手机认的桌面可能差几毫米。
        // 所以先看它自己的桌面在哪：物体脚印之外的那些顶点（就是桌面那片）有多高；再从那上面一点点切齐，
        // 切口封上就是底，最后把底压回手机认的桌面高度（底下那几毫米变成直上直下的一小圈）。
        // 地面不一定是平的：车停在有坡的车道上，照片建模的地面横跨车身高低差了 20 厘米（第 20 次扫车），
        // 按一个高度水平切，低的那头把轮胎切掉一截、高的那头留下一片地面粘在车上。
        // 所以拿脚印外面一圈的那片地拟合一个斜面（剔掉草丛、路沿这些离群点），顺着这个斜面切。
        // 桌上的小东西照旧：脚印外面所有贴着桌面的点、按水平面切（和以前一模一样）。只有大件拟斜面、只看脚印外一圈。
        let margin = 0.012 * region.scale, ringOut: Float = region.big ? 0.15 * region.scale : .infinity
        var ring: [V3] = []
        for p in positions where p.x < ref.lo.x - margin || p.x > ref.hi.x + margin || p.z < ref.lo.z - margin || p.z > ref.hi.z + margin {
            guard p.x > ref.lo.x - ringOut, p.x < ref.hi.x + ringOut, p.z > ref.lo.z - ringOut, p.z < ref.hi.z + ringOut else { continue }
            if abs(p.y - region.y) < 0.03 * region.scale { ring.append(p) }
        }
        let ground = region.big ? Self.groundPlane(ring, fallback: region.y) : (a: Float(0), b: Float(0), c: region.y)
        func groundY(_ p: V3) -> Float { ground.a * p.x + ground.b * p.z + ground.c }
        // 照片里的地面有起伏和噪声：从它九成的点之上再切（和原来水平切时取九成高度一样），免得留下一层地皮。
        var above = ring.map { $0.y - groundY($0) }
        above.sort()
        let lift = (above.count >= 20 ? max(0, above[above.count * 9 / 10]) : 0) + max(0.003, 0.004 * region.scale)
        let up = simd_normalize(V3(-ground.a, 1, -ground.b))
        let len = simd_length(V3(-ground.a, 1, -ground.b))
        if let cut = m.split(normal: up, d: (ground.c + lift) / len) {
            m = cut.front
            // 底压到地面上：桌上的小东西压回手机认的桌面（底下几毫米变成直上直下的一小圈）；
            // 大件（车）贴着照片里真实的地面，不然有坡的时候车会一头悬空、一头埋进地里。
            for i in 0..<m.positions.count {
                let p = m.positions[i], gy = groundY(p)
                guard p.y < gy + lift + 1e-4 else { continue }
                m.positions[i].y = region.big ? gy : region.y
            }
            // 封上的那片是按「切面」（画蛋糕）记的，这里它是物体的底：改回表皮，颜色用底边一圈各点自己的。
            var skin: [Int32: V2] = [:]
            for (ti, t) in m.tris.enumerated() where m.kinds[ti] == 0 {
                for k in 0..<3 { skin[t[k]] = m.uvs[ti * 3 + k] }
            }
            for (ti, t) in m.tris.enumerated() where m.kinds[ti] != 0 {
                let first = skin[t.x] ?? skin[t.y] ?? skin[t.z] ?? V2(0.5, 0.5)
                for k in 0..<3 { m.uvs[ti * 3 + k] = first }
                m.kinds[ti] = 0
            }
        }
        // 只留和手机模型重叠得最多的那一块（旁边的东西、飘着的碎片都不要）。
        let parts = m.components()
        func overlap(_ p: CutMesh) -> Float {
            let b = p.bounds()
            let lo = simd_max(b.lo, ref.lo), hi = simd_min(b.hi, ref.hi)
            let d = simd_max(hi - lo, V3(0, 0, 0))
            return d.x * d.y * d.z
        }
        guard var best = parts.max(by: { overlap($0) < overlap($1) }), best.tris.count >= 200 else { return (CutMesh(), "切掉桌面以后没剩下像样的一块", nil) }
        let open0 = best.openEdges()
        if open0 > 0 { best.closeHoles() }
        let open = best.openEdges()
        var mass = best.massProperties()
        if mass.volume < 0 {
            best.tris = best.tris.map { SIMD3($0.x, $0.z, $0.y) }
            for i in 0..<best.tris.count { best.uvs.swapAt(i * 3 + 1, i * 3 + 2) }
            mass = best.massProperties()
        }
        let b = best.bounds()
        let inter = overlap(best)
        let mine = (ref.hi.x - ref.lo.x) * (ref.hi.y - ref.lo.y) * (ref.hi.z - ref.lo.z), theirs = (b.hi.x - b.lo.x) * (b.hi.y - b.lo.y) * (b.hi.z - b.lo.z)
        // 和手机模型本身的包围盒也比一下，取好的那个：有激光雷达的手机，手机模型本身就准，
        // 而扫描时认的主物件范围可能连旁边的地面、灌木一起框进去（第 21 次：范围 5.6×8.2 米，车 2.3×5.6 米），只和它比会把对的照片模型拒掉。
        func iouWith(_ lo: V3, _ hi: V3) -> Float {
            let d = simd_max(simd_min(b.hi, hi) - simd_max(b.lo, lo), V3(0, 0, 0))
            let i = d.x * d.y * d.z, v = (hi.x - lo.x) * (hi.y - lo.y) * (hi.z - lo.z)
            return i / max(v + theirs - i, 1e-9)
        }
        let iou = max(inter / max(mine + theirs - inter, 1e-9), byMain ? iouWith(c.lo, c.hi) : 0)
        let ratio = mass.volume / max(model.volume, 1e-9)
        // 大件按主物件范围核对时，体积不和手机模型比（它可能差好几倍），改成「占范围盒子的多少」：车大约两三成。
        let fill = mass.volume / max(mine, 1e-9)
        let facts = String(format: "%d 个三角形，体积是手机模型的 %.2f 倍，包围盒重合 %.0f%%%@，没封上的边 %d 条（补之前 %d）", best.tris.count, ratio, iou * 100, byMain ? String(format: "（和主物件范围比，占它 %.0f%%）", fill * 100) : "", open, open0)
        if iou < (Args.float("-photoIoU") ?? 0.3) { return (CutMesh(), "位置对不上：" + facts, nil) }
        if (ratio < 0.25 || ratio > 3) && (!byMain || fill < 0.05 || fill > 1.2) { return (CutMesh(), "大小差太多：" + facts, nil) }
        if open * 200 > best.tris.count { return (CutMesh(), "模型有窟窿封不上：" + facts, nil) }
        best.height = max(b.hi.y - region.y, 0.01)
        return (best, region.big ? facts + String(format: "；地面斜 %.1f°（%d 个点）", atan(hypot(ground.a, ground.b)) * 180 / .pi, ring.count) : facts, region.big ? ground : nil)
    }

    /// 地面 y = a·x + b·z + c。最小二乘拟合，剔掉离得远的点（草、路沿、物体的边）再拟几遍。
    /// 点太少、或者拟出来斜得离谱（超过 8°，多半拟到了别的东西上）就当它是平的：手机认的桌面高度。
    static func groundPlane(_ pts: [V3], fallback: Float) -> (a: Float, b: Float, c: Float) {
        let flat = (a: Float(0), b: Float(0), c: fallback)
        guard pts.count >= 30, !Args.flag("-flatGround") else { return flat }   // -flatGround YES：老办法，水平切（对比用）
        var keep = [Bool](repeating: true, count: pts.count)
        var plane = flat
        for _ in 0..<4 {
            // 3×3 正规方程（坐标减去均值，数值稳一点）。
            var mx = 0.0, mz = 0.0, my = 0.0, n = 0.0
            for (i, p) in pts.enumerated() where keep[i] { mx += Double(p.x); mz += Double(p.z); my += Double(p.y); n += 1 }
            guard n >= 30 else { return flat }
            mx /= n; mz /= n; my /= n
            var sxx = 0.0, sxz = 0.0, szz = 0.0, sxy = 0.0, szy = 0.0
            for (i, p) in pts.enumerated() where keep[i] {
                let x = Double(p.x) - mx, z = Double(p.z) - mz, y = Double(p.y) - my
                sxx += x * x; sxz += x * z; szz += z * z; sxy += x * y; szy += z * y
            }
            let det = sxx * szz - sxz * sxz
            guard abs(det) > 1e-12 else { return flat }
            let a = (sxy * szz - szy * sxz) / det, b = (szy * sxx - sxy * sxz) / det
            plane = (Float(a), Float(b), Float(my - a * mx - b * mz))
            var res: [Float] = []
            for (i, p) in pts.enumerated() where keep[i] { res.append(abs(p.y - (plane.a * p.x + plane.b * p.z + plane.c))) }
            res.sort()
            let cut = max(0.02, 3 * res[res.count / 2])
            for (i, p) in pts.enumerated() { keep[i] = abs(p.y - (plane.a * p.x + plane.b * p.z + plane.c)) < cut }
        }
        return hypot(plane.a, plane.b) > tan(8 * Float.pi / 180) ? flat : plane
    }
}

extension CutMesh {
    /// 只属于一个三角形的边有几条（封闭的网格是 0）。
    func openEdges() -> Int {
        var count: [UInt64: Int] = [:]
        for t in tris {
            for e in 0..<3 {
                let a = UInt64(t[e]), b = UInt64(t[(e + 1) % 3])
                count[min(a, b) << 32 | max(a, b), default: 0] += 1
            }
        }
        return count.values.filter { $0 == 1 }.count
    }

    /// 补窟窿：把没封上的边连成圈，每一圈从中心拉一把伞盖上（颜色用圈上那一点的）。
    mutating func closeHoles() {
        // 有方向的边：三角形 (a, b, c) 给出 a→b、b→c、c→a；窟窿的边只有一个方向，补的三角形要反着走它。
        var half: [UInt64: (tri: Int, corner: Int)] = [:]
        for (ti, t) in tris.enumerated() {
            for e in 0..<3 { half[UInt64(t[e]) << 32 | UInt64(t[(e + 1) % 3])] = (ti, e) }
        }
        var next: [Int32: (to: Int32, tri: Int, corner: Int)] = [:]
        for (key, v) in half {
            let a = Int32(key >> 32), b = Int32(key & 0xffff_ffff)
            if half[UInt64(b) << 32 | UInt64(a)] == nil { next[b] = (a, v.tri, v.corner) }   // 反着走：b → a
        }
        var used = Set<Int32>()
        for start in next.keys.sorted() where !used.contains(start) {
            var loop: [(v: Int32, uv: V2)] = []
            var cur = start
            while let n = next[cur], !used.contains(cur), loop.count < 100_000 {
                used.insert(cur)
                // 这条边在原三角形里是 corner → corner+1 = n.to → cur；cur 那个角的贴图坐标：
                loop.append((cur, uvs[n.tri * 3 + (n.corner + 1) % 3]))
                cur = n.to
            }
            guard loop.count >= 3, cur == start else { continue }
            var centre = V3(0, 0, 0)
            for p in loop { centre += positions[Int(p.v)] }
            let ci = Int32(positions.count)
            positions.append(centre / Float(loop.count))
            for i in 0..<loop.count {
                let a = loop[i], b = loop[(i + 1) % loop.count]
                tris.append(SIMD3(a.v, b.v, ci))
                uvs += [a.uv, b.uv, a.uv]
                kinds.append(0)
            }
        }
    }
}

/// 局域网里跑照片建模的那台 Mac（tools/photo/server.py，端口 8791）。
/// 地址：`-photoServer 地址:端口[,…]`；没给就读包里的 photo.txt（tools/device.sh 装机时写的：这台 Mac 的名字.local 和当时的局域网地址）。
/// `-photoServer off` = 不用。模拟器的包里没有 photo.txt，不给参数就不做。
actor PhotoRemote {
    static let shared = PhotoRemote()
    static let port = 8791

    static let hosts: [String] = {
        var text = Args.string("-photoServer")
        if text == nil, let url = Bundle.main.url(forResource: "photo", withExtension: "txt") { text = try? String(contentsOf: url, encoding: .utf8) }
        guard let text, text != "off" else { return [] }
        return text.split(whereSeparator: { $0 == "," || $0.isNewline }).map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty && !$0.hasPrefix("#") }.map { $0.contains(":") ? $0 : "\($0):\(port)" }
    }()

    private var base: URL?
    private var probe: Task<URL?, Never>?
    private let session: URLSession = {
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = 60
        c.waitsForConnectivity = false
        return URLSession(configuration: c)
    }()

    /// 找一个连得上的地址（同时试）。`force` = 重新找（每次扫描开始时找一次）。
    func reach(force: Bool = false) async -> Bool {
        if force || probe == nil {
            let session = self.session
            let hosts = Self.hosts.compactMap { URL(string: "http://" + $0) }
            probe = Task {
                // 试两轮（第一轮每个等 3 秒，第二轮 6 秒）：刚开始扫描时手机正忙，头一次连接偶尔会慢。
                for wait in [3.0, 6.0] {
                    let found = await withTaskGroup(of: (Int, Bool).self) { group -> URL? in
                        for (i, u) in hosts.enumerated() {
                            group.addTask {
                                var req = URLRequest(url: u.appendingPathComponent("health"))
                                req.timeoutInterval = wait
                                guard let (data, resp) = try? await session.data(for: req), (resp as? HTTPURLResponse)?.statusCode == 200 else { return (i, false) }
                                return (i, String(data: data, encoding: .utf8)?.hasPrefix("yidao-photo") == true)
                            }
                        }
                        var ok = [Bool](repeating: false, count: hosts.count)
                        for await (i, v) in group { ok[i] = v }
                        return ok.firstIndex(of: true).map { hosts[$0] }
                    }
                    if let found { return found }
                }
                return nil
            }
            base = await probe?.value
            log("照片建模：" + (base.map { "Mac 连上了（\($0.host ?? "")）" } ?? "Mac 连不上（\(Self.hosts.count) 个地址），这次不做"))
        } else {
            base = await probe?.value
        }
        return base != nil
    }

    func send(_ sid: String, _ shot: PhotoRoll.Shot) async -> Bool {
        guard let base else { return false }
        var req = URLRequest(url: base.appendingPathComponent("photo/\(sid)/\(shot.index)"))
        req.httpMethod = "POST"
        req.setValue("image/jpeg", forHTTPHeaderField: "Content-Type")
        req.setValue(shot.pose, forHTTPHeaderField: "X-Pose")
        for attempt in 0..<2 {
            if let (_, resp) = try? await session.upload(for: req, fromFile: shot.file), (resp as? HTTPURLResponse)?.statusCode == 200 { return true }
            if attempt == 0 { try? await Task.sleep(nanoseconds: 300_000_000) }
        }
        return false
    }

    func post(_ path: String, _ body: Data) async -> Bool {
        guard let base else { return false }
        var req = URLRequest(url: base.appendingPathComponent(path))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        guard let (_, resp) = try? await session.upload(for: req, from: body) else { return false }
        return (resp as? HTTPURLResponse)?.statusCode == 200
    }

    func get(_ path: String, timeout: Double = 20) async -> Data? {
        guard let base else { return nil }
        var req = URLRequest(url: base.appendingPathComponent(path))
        req.timeoutInterval = timeout
        guard let (data, resp) = try? await session.data(for: req), (resp as? HTTPURLResponse)?.statusCode == 200 else { return nil }
        return data
    }
}

/// 一次扫描的照片建模任务：扫描时拍照、上传；扫完交上范围，等 Mac 算完拿回模型。
final class PhotoTicket: @unchecked Sendable {
    let roll: PhotoRoll
    let born = CACurrentMediaTime()
    private let lock = NSLock()
    private var started: Task<Bool, Never>?
    private var dropped = false
    private var main: (lo: V3, hi: V3)?
    /// 扫描时认出的主物件范围（没放大的那个）。
    var mainBox: (lo: V3, hi: V3)? {
        get { lock.lock(); defer { lock.unlock() }; return main }
        set { main = newValue }   // 只在 start 里、已经拿着锁的时候写
    }

    init(roll: PhotoRoll) { self.roll = roll }

    /// App 被关掉以后再打开：接着用上次本机算的那个任务目录（照片、meta.json 都在；算好了的话还有 final.ydp）。
    static func resume(dir: URL) -> PhotoTicket? {
        guard let data = try? Data(contentsOf: dir.appendingPathComponent("meta.json")),
              let meta = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let roll = PhotoRoll(existing: dir) else { return nil }
        let t = PhotoTicket(roll: roll)
        func v(_ k: String) -> V3? {
            guard let a = meta[k] as? [NSNumber], a.count == 3 else { return nil }
            return V3(a[0].floatValue, a[1].floatValue, a[2].floatValue)
        }
        t.lock.lock()
        if let lo = v("mainLo"), let hi = v("mainHi") { t.main = (lo, hi) }
        // 地图「继续上次」时已经直接读进来了，别再给一遍。
        t.mapped = FileManager.default.fileExists(atPath: dir.appendingPathComponent(MVS.RelocMap.fileName).path)
        t.started = Task { true }
        t.lock.unlock()
        return t
    }

    /// 照片对齐好了就给一份对准地图（「镜头对模型」用，见 Reloc.swift）。本机算的才有：交给 Mac 的照片传完就删了。
    var onMap: (@Sendable (MVS.RelocMap) -> Void)?
    /// 算到哪了（0…1，后台继续算的那个系统进度条用）。
    var onFraction: (@Sendable (Double) -> Void)?
    private var mapped = false

    /// 这次到底在哪算（「优先 Mac」的要等连没连上 Mac 才知道）：等照片都交出去以后再看。
    func isLocal() async -> Bool {
        // 没开始（扫描时没认出主物件，没交范围）就不等：照片没关上，`uploads` 永远等不完。
        guard let started = current() else { return roll.local }
        _ = await started.value
        return roll.local
    }

    /// 扫完了、主物件在哪也知道了：等照片传完，叫 Mac 开始算（只认第一次）。
    /// 大件（车）：先不开始，等手机自己的模型建完（几秒）再按它的大小框范围（`release`）。
    /// 扫描时粗估的主物件范围连旁边的地面、灌木一起框进去（第 21 次 5.6×8.2 米，车 2.3×5.6 米），
    /// 照片建模的三角形和贴图是按整个范围分的，车只分到不到三成。
    private var pending: (tableY: Float, focus: V3, box: (lo: V3, hi: V3), main: (lo: V3, hi: V3), scale: Float)?
    func hold(tableY: Float, focus: V3, box: (lo: V3, hi: V3), main: (lo: V3, hi: V3), scale: Float) {
        lock.lock(); defer { lock.unlock() }
        if started == nil { pending = (tableY, focus, box, main, scale) }
    }
    /// 手机模型建好了：它的范围（`model`，没认出主物件是 nil）够大就拿它框，太小（只建出一角）就还用扫描时估的。
    func release(model: (lo: V3, hi: V3)?) {
        lock.lock()
        guard let p = pending else { lock.unlock(); return }
        pending = nil
        lock.unlock()
        func vol(_ b: (lo: V3, hi: V3)) -> Float { let d = simd_max(b.hi - b.lo, V3(0, 0, 0)); return d.x * d.y * d.z }
        if let m = model, vol(m) >= 0.15 * vol(p.main) {
            let pad = (m.hi - m.lo) * 0.1 + V3(repeating: 0.04 * p.scale)
            var box = (lo: m.lo - pad, hi: m.hi + pad)
            box.lo.y = min(box.lo.y, p.box.lo.y)   // 底下照旧留到地面以下，照片建模要拿地面来对齐、切底
            log(String(format: "照片建模：范围按手机模型框（%.1f×%.1f×%.1f 米，原来估的 %.1f×%.1f×%.1f 米）",
                       box.hi.x - box.lo.x, box.hi.y - box.lo.y, box.hi.z - box.lo.z, p.box.hi.x - p.box.lo.x, p.box.hi.y - p.box.lo.y, p.box.hi.z - p.box.lo.z))
            start(tableY: p.tableY, focus: p.focus, box: box, main: m, scale: p.scale)
        } else {
            if model != nil { log("照片建模：手机模型太小（多半只建出一角），范围还按扫描时估的") }
            start(tableY: p.tableY, focus: p.focus, box: p.box, main: p.main, scale: p.scale)
        }
    }

    func start(tableY: Float, focus: V3, box: (lo: V3, hi: V3), main: (lo: V3, hi: V3), scale: Float) {
        lock.lock(); defer { lock.unlock() }
        guard started == nil, !dropped else { return }
        mainBox = main
        let roll = self.roll
        started = Task.detached(priority: .userInitiated) {
            await roll.close()
            let sent = await roll.uploads.value
            guard sent >= 12 else {
                if sent > 0 { log("照片建模：只传上去 \(sent) 张，太少，不做") }
                return false
            }
            func arr(_ v: V3) -> [Double] { [Double(v.x), Double(v.y), Double(v.z)] }
            let meta: [String: Any] = ["tableY": Double(tableY), "focus": arr(focus), "lo": arr(box.lo), "hi": arr(box.hi), "scale": Double(scale), "photos": sent,
                                       "mainLo": arr(main.lo), "mainHi": arr(main.hi)]
            if roll.local {
                let ok = (try? JSONSerialization.data(withJSONObject: meta).write(to: roll.dir.appendingPathComponent("meta.json"))) != nil
                log("照片建模：\(sent) 张照片存好了，等手机自己的模型建完就在本机算")
                return ok
            }
            let ok = await PhotoRemote.shared.post("photo/\(roll.sid)/finish", (try? JSONSerialization.data(withJSONObject: meta)) ?? Data())
            log(String(format: "照片建模：%d 张照片传完了（扫完之后 %.1f 秒），%@", sent, CACurrentMediaTime() - self.born, ok ? "Mac 开始算" : "但 Mac 没接这个任务"))
            return ok
        }
    }

    private func current() -> Task<Bool, Never>? { lock.lock(); defer { lock.unlock() }; return started }

    private var gotFast = false
    #if targetEnvironment(simulator)
    static let inject: [URL]? = Args.string("-photoInject").map { $0.split(separator: ",").map { URL(fileURLWithPath: String($0)) } }
    private var injected = 0
    #endif
    private var finished = false
    private var waitStart = 0.0

    /// 等 Mac 的下一个结果。Mac 先用缩小的照片出一个快速版（十几二十秒），再出完整版（一两分钟）：
    /// 第一次调多半拿到快速版（`final` = false），再调拿到完整版。没开始、失败、都拿完了、等太久返回 nil。
    /// `progress` 报它做到哪一步了。
    func next(progress: @escaping @Sendable (String) -> Void) async -> (model: PhotoModel, final: Bool)? {
        #if targetEnvironment(simulator)
        // 测试：`-photoInject 快速版.ydp,完整版.ydp` 回放真机扫描时直接拿 Mac 那次算好的结果（~/yidao-photo/jobs/<编号>/fast.ydp、result.ydp）。
        if let files = Self.inject {
            guard injected < files.count else { return nil }
            injected += 1
            try? await Task.sleep(nanoseconds: 1_000_000_000)
            guard let data = try? Data(contentsOf: files[injected - 1]), let model = PhotoModel.decode(data, note: "（塞进来的 \(files[injected - 1].lastPathComponent)）") else {
                log("照片建模：塞进来的 \(files[injected - 1].path) 读不出来"); return nil
            }
            return (model, injected == files.count)
        }
        #endif
        guard !finished, let started = current(), await started.value else { return nil }
        if roll.local { return await nextLocal(progress: progress) }
        let sid = roll.sid
        if waitStart == 0 { waitStart = CACurrentMediaTime() }
        let t0 = waitStart
        var misses = 0, last = ""
        while CACurrentMediaTime() - t0 < 1200 {
            // 头半分钟问得勤一点：快速版就在这段时间里到。
            try? await Task.sleep(nanoseconds: CACurrentMediaTime() - t0 < 40 ? 600_000_000 : 1_500_000_000)
            if Task.isCancelled { return nil }
            guard let data = await PhotoRemote.shared.get("photo/\(sid)"), let st = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                misses += 1
                if misses >= 20 { log("照片建模：中途连不上 Mac 了"); finished = true; return nil }
                continue
            }
            misses = 0
            let state = st["state"] as? String ?? "", stage = st["stage"] as? String ?? "", note = st["note"] as? String ?? ""
            if stage != last { last = stage; progress(stage) }
            if state == "done" {
                finished = true
                guard let bin = await PhotoRemote.shared.get("photo/\(sid)/result", timeout: 120), let model = PhotoModel.decode(bin, note: note) else {
                    log("照片建模：结果没拿到")
                    return nil
                }
                log(String(format: "照片建模：完整版算完了，%d 个三角形，贴图 %d×%d，%.1f MB，等了 %.0f 秒。%@", model.tris.count, model.texture.w, model.texture.h,
                           Double(bin.count) / 1e6, CACurrentMediaTime() - t0, note))
                return (model, true)
            }
            if !gotFast, st["fast"] as? Bool == true {
                gotFast = true
                let fastNote = st["fastNote"] as? String ?? ""
                if let bin = await PhotoRemote.shared.get("photo/\(sid)/fast", timeout: 60), let model = PhotoModel.decode(bin, note: fastNote) {
                    log(String(format: "照片建模：快速版到了，%d 个三角形，贴图 %d×%d，%.1f MB，等了 %.0f 秒。%@", model.tris.count, model.texture.w, model.texture.h,
                               Double(bin.count) / 1e6, CACurrentMediaTime() - t0, fastNote))
                    return (model, false)
                }
                log("照片建模：快速版没拿到，等完整版")
            }
            if state == "failed" {
                finished = true
                log("照片建模：" + (gotFast ? "完整版没成（\(note)），留着快速版" : "这次不成（\(note)），还是用手机自己的模型"))
                return nil
            }
        }
        finished = true
        log("照片建模：等了 20 分钟还没好，不等了")
        return nil
    }

    private var localStage = 0

    /// 本机算：第一次调出快速版（照片缩小、隔张取），再调出完整版。哪一步不成就跳到下一步。
    /// 外面的任务取消了（重新扫了）这里的建模也跟着停。
    private func nextLocal(progress: @escaping @Sendable (String) -> Void) async -> (model: PhotoModel, final: Bool)? {
        if waitStart == 0 { waitStart = CACurrentMediaTime() }
        // 上次已经算完、存着（App 被关掉后「继续上次」）：直接用，不重算。
        if localStage == 0, let data = try? Data(contentsOf: roll.dir.appendingPathComponent(PhotoLocal.savedName)),
           let model = PhotoModel.decode(data, note: "上次算好存着的") {
            localStage = 2
            finished = true
            if !mapped, let m = try? Data(contentsOf: roll.dir.appendingPathComponent(MVS.RelocMap.fileName)), let map = MVS.RelocMap(data: m) {
                mapped = true
                onMap?(map)
            }
            log(String(format: "照片建模：用上次存着的完整版（%d 个三角形）", model.tris.count))
            return (model, true)
        }
        while localStage < 2 {
            let fast = localStage == 0
            localStage += 1
            if fast && !PhotoLocal.fast { continue }
            let name = fast ? "快速版" : "完整版"
            if PhotoLocal.engine == .mvs {
                // 照片不多的时候快速版和完整版差不多，只算一遍。
                let shots = ((try? FileManager.default.contentsOfDirectory(atPath: roll.dir.path)) ?? []).filter { $0.hasPrefix("p") && $0.hasSuffix(".json") }.count
                if fast && shots <= PhotoLocal.mvsFastCount * 3 / 2 { continue }
                let t0 = CACurrentMediaTime()
                do {
                    let onMap = self.onMap
                    let model = try await PhotoLocal.runMVS(job: roll.dir, count: fast ? PhotoLocal.mvsFastCount : PhotoLocal.mvsMaxCount, name: name, progress: progress, onMap: { m in
                        onMap?(m)
                    }, fraction: self.onFraction, save: !fast)
                    if fast { gotFast = true } else { finished = true }
                    log(String(format: "照片建模：本机%@算完了，%d 个三角形，贴图 %d×%d，用了 %.0f 秒（从能开始算起 %.0f 秒）。%@", name, model.tris.count, model.texture.w, model.texture.h,
                               CACurrentMediaTime() - t0, CACurrentMediaTime() - waitStart, model.note))
                    return (model, !fast)
                } catch {
                    if Task.isCancelled || error is CancellationError { return nil }
                    log("照片建模：本机\(name)没成（\(error)）" + (fast ? "，接着算完整版" : gotFast ? "，留着快速版" : "，还是用手机自己的模型"))
                    continue
                }
            }
            // 苹果的照片建模不给对齐好的相机：先自己对齐一遍（隔张取 40 张，几秒）出对准地图。
            if !mapped, let onMap {
                mapped = true
                let dir = roll.dir
                let t0 = CACurrentMediaTime()
                let map = await Task.detached(priority: .utility) { try? MVS.relocMap(job: dir, say: { _ in }) }.value
                if let map { onMap(map); log(String(format: "照片建模：对准地图 %d 个点（%.1f 秒）", map.count, CACurrentMediaTime() - t0)) }
                else { log("照片建模：对准地图没建成") }
            }
            var options = PhotoEngine.Options()
            options.tag = fast ? "-fast" : ""
            options.side = fast ? PhotoLocal.fastSide : PhotoLocal.side
            options.count = fast ? PhotoLocal.fastCount : 0
            let t0 = CACurrentMediaTime()
            do {
                #if targetEnvironment(simulator)
                progress(name + " 等 Mac 代算")
                let model = try await PhotoLocal.standIn(job: roll.dir, options: options)
                #else
                let out = try await PhotoEngine.run(job: roll.dir, options: options, say: { log("照片建模（本机\(name)）：" + $0) }, progress: { progress(name + " " + $0) })
                guard let texture = Bitmap(image: out.texture) else {
                    log("照片建模：本机\(name)的贴图读不出来")
                    continue
                }
                let model = PhotoModel(positions: out.positions, tris: out.tris, uvs: out.uvs, texture: texture, note: out.note)
                if !fast { try? PhotoLocal.ydp(positions: out.positions, tris: out.tris, uvs: out.uvs, image: out.texture).write(to: roll.dir.appendingPathComponent(PhotoLocal.savedName)) }
                #endif
                if fast { gotFast = true } else { finished = true }
                log(String(format: "照片建模：本机%@算完了，%d 个三角形，贴图 %d×%d，用了 %.0f 秒（从能开始算起 %.0f 秒）。%@", name, model.tris.count, model.texture.w, model.texture.h,
                           CACurrentMediaTime() - t0, CACurrentMediaTime() - waitStart, model.note))
                return (model, !fast)
            } catch {
                if Task.isCancelled || error is CancellationError { return nil }
                log("照片建模：本机\(name)没成（\(error)）" + (fast ? "，接着算完整版" : gotFast ? "，留着快速版" : "，还是用手机自己的模型"))
            }
        }
        finished = true
        return nil
    }

    /// 不要了（重新扫了）。
    func drop() {
        lock.lock()
        let first = !dropped
        dropped = true
        lock.unlock()
        guard first else { return }
        roll.discard()
        if roll.local { return }
        let sid = roll.sid
        Task.detached(priority: .utility) { _ = await PhotoRemote.shared.post("photo/\(sid)/cancel", Data("{}".utf8)) }
    }
}
