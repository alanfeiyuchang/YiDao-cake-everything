import CoreImage
import CoreVideo
import Foundation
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
    /// `-photoWhere auto`（默认）= 手机能自己算就自己算，不能就交给 Mac；`mac` = 一律交给 Mac；`phone` = 只自己算，不能就不做。
    /// 不支持的机器上绝不能去建照片建模的会话：它不报错，直接崩（模拟器里实测）。
    /// 模拟器：`-photoWhere sim` 把本机这条线的流程走一遍，建模那一步由 Mac 上的 tools/photo/enginetest 代算（见 `standIn`）。
    private static let want = Args.string("-photoWhere") ?? "auto"
    static let enabled: Bool = {
        #if targetEnvironment(simulator)
        let can = want == "sim"
        #else
        let can = PhotoEngine.supported
        log("照片建模：这台手机" + (can ? "能自己算" : "不能自己算（苹果要求有激光雷达）") + (want == "auto" ? "" : "，-photoWhere \(want)"))
        #endif
        return want != "mac" && can
    }()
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
    /// 照片在本机算（不传给 Mac）。
    let local: Bool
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

    init(focus: V3, source: FrameSource, local: Bool) {
        self.focus = focus
        self.source = source
        self.local = local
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
            if local {
                // 本机算：照片留着，旁边写一份拍它时的相机（和 Mac 上的任务目录一个样子）。
                var ok = 0
                for await shot in stream {
                    let pose = shot.file.deletingPathExtension().appendingPathExtension("json")
                    if (try? Data(shot.pose.utf8).write(to: pose)) != nil { ok += 1 }
                }
                return ok
            }
            guard await PhotoRemote.shared.reach(force: true) else {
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
    func fit(to model: ObjectModel, region: Region) -> (mesh: CutMesh, why: String) {
        var m = CutMesh()
        m.positions = positions
        m.tris = tris
        m.uvs = uvs
        m.kinds = [UInt8](repeating: 0, count: tris.count)
        m.floorY = region.y
        let c = model.candidate
        // 照片建模会把物体脚下那一圈桌面也建出来，而且它的桌面和手机认的桌面可能差几毫米。
        // 所以先看它自己的桌面在哪：物体脚印之外的那些顶点（就是桌面那片）有多高；再从那上面一点点切齐，
        // 切口封上就是底，最后把底压回手机认的桌面高度（底下那几毫米变成直上直下的一小圈）。
        var around: [Float] = []
        let margin = 0.012 * region.scale
        for p in positions where p.x < c.lo.x - margin || p.x > c.hi.x + margin || p.z < c.lo.z - margin || p.z > c.hi.z + margin {
            if abs(p.y - region.y) < 0.03 * region.scale { around.append(p.y) }
        }
        around.sort()
        let sheet = around.count >= 20 ? around[around.count * 9 / 10] : region.y
        let cutY = max(sheet, region.y) + max(0.003, 0.004 * region.scale)
        if let cut = m.split(normal: V3(0, 1, 0), d: cutY) {
            m = cut.front
            for i in 0..<m.positions.count where m.positions[i].y < cutY + 1e-4 { m.positions[i].y = region.y }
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
            let lo = simd_max(b.lo, c.lo), hi = simd_min(b.hi, c.hi)
            let d = simd_max(hi - lo, V3(0, 0, 0))
            return d.x * d.y * d.z
        }
        guard var best = parts.max(by: { overlap($0) < overlap($1) }), best.tris.count >= 200 else { return (CutMesh(), "切掉桌面以后没剩下像样的一块") }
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
        let mine = (c.hi.x - c.lo.x) * (c.hi.y - c.lo.y) * (c.hi.z - c.lo.z), theirs = (b.hi.x - b.lo.x) * (b.hi.y - b.lo.y) * (b.hi.z - b.lo.z)
        let iou = inter / max(mine + theirs - inter, 1e-9)
        let ratio = mass.volume / max(model.volume, 1e-9)
        let facts = String(format: "%d 个三角形，体积是手机模型的 %.2f 倍，包围盒重合 %.0f%%，没封上的边 %d 条（补之前 %d）", best.tris.count, ratio, iou * 100, open, open0)
        if iou < (Args.float("-photoIoU") ?? 0.3) { return (CutMesh(), "位置对不上：" + facts) }
        if ratio < 0.25 || ratio > 3 { return (CutMesh(), "大小差太多：" + facts) }
        if open * 200 > best.tris.count { return (CutMesh(), "模型有窟窿封不上：" + facts) }
        best.height = max(b.hi.y - region.y, 0.01)
        return (best, facts)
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

    init(roll: PhotoRoll) { self.roll = roll }

    /// 扫完了、主物件在哪也知道了：等照片传完，叫 Mac 开始算（只认第一次）。
    func start(tableY: Float, focus: V3, box: (lo: V3, hi: V3), scale: Float) {
        lock.lock(); defer { lock.unlock() }
        guard started == nil, !dropped else { return }
        let roll = self.roll
        started = Task.detached(priority: .userInitiated) {
            await roll.close()
            let sent = await roll.uploads.value
            guard sent >= 12 else {
                if sent > 0 { log("照片建模：只传上去 \(sent) 张，太少，不做") }
                return false
            }
            func arr(_ v: V3) -> [Double] { [Double(v.x), Double(v.y), Double(v.z)] }
            let meta: [String: Any] = ["tableY": Double(tableY), "focus": arr(focus), "lo": arr(box.lo), "hi": arr(box.hi), "scale": Double(scale), "photos": sent]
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
    private var finished = false
    private var waitStart = 0.0

    /// 等 Mac 的下一个结果。Mac 先用缩小的照片出一个快速版（十几二十秒），再出完整版（一两分钟）：
    /// 第一次调多半拿到快速版（`final` = false），再调拿到完整版。没开始、失败、都拿完了、等太久返回 nil。
    /// `progress` 报它做到哪一步了。
    func next(progress: @escaping @Sendable (String) -> Void) async -> (model: PhotoModel, final: Bool)? {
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
        while localStage < 2 {
            let fast = localStage == 0
            localStage += 1
            if fast && !PhotoLocal.fast { continue }
            let name = fast ? "快速版" : "完整版"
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
