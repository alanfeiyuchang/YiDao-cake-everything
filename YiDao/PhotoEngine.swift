import CoreGraphics
import Foundation
import ImageIO
import ModelIO
import RealityKit
import UniformTypeIdentifiers
import simd

/// 手机本机的照片建模：和 Mac 上的 tools/photo/pgjob.swift 是同一套做法，只是在手机上跑。
///
/// 苹果只让有激光雷达的手机跑 `PhotogrammetrySession`（`isSupported`），而且手机上只有「低精度」一档、
/// 结果只能写成 USDZ（Mac 上能定面数和贴图大小、能写 OBJ）。所以这里：照片建模 → USDZ → 用 ModelIO 读出网格、
/// 从 USDZ（就是个不压缩的 zip）里把颜色贴图抠出来 → 顶点按相机位置对回手机的坐标。
///
/// 这个文件只用系统框架、不碰 App 里别的东西，Mac 上也能编：`tools/photo/enginetest.swift` 拿真照片在 Mac 上跑的就是它。
enum PhotoEngine {
    struct Options: Sendable {
        /// 中间文件的后缀（快速版和完整版各放各的）。
        var tag = ""
        /// 照片先缩到长边这么大再算（0 = 原图）。
        var side = 2048
        /// 最多用多少张（多了就隔张取）。0 = 全用。
        var count = 0
    }

    struct Output: Sendable {
        var positions: [SIMD3<Float>]
        var tris: [SIMD3<Int32>]
        /// 每个三角形三个角的贴图坐标，原点在左上。
        var uvs: [SIMD2<Float>]
        /// 贴图（PNG 或 JPEG 文件的内容，最长边不超过 4096）。
        var texture: Data
        var note: String
    }

    struct Failure: Error, CustomStringConvertible {
        var why: String
        init(_ why: String) { self.why = why }
        var description: String { why }
    }

    /// 这台机器能不能跑（手机要有激光雷达；模拟器不能）。
    static var supported: Bool { PhotogrammetrySession.isSupported }

    // MARK: 流程

    /// `job` 目录里有 p<编号>.jpg + p<编号>.json（拍的时候的相机）和 meta.json（桌面高度、主物件范围），和 Mac 上的任务目录一样。
    static func run(job: URL, options: Options, say: @escaping @Sendable (String) -> Void,
                    progress: @escaping @Sendable (String) -> Void) async throws -> Output {
        let t0 = Date()
        // 不支持的机器上建会话不是报错，是直接崩（模拟器里实测）：先问清楚。
        guard supported else { throw Failure("这台机器跑不了照片建模（苹果要求有激光雷达）") }
        guard let meta = json(job.appendingPathComponent("meta.json")) else { throw Failure("没有 meta.json") }
        let scene = Scene(tableY: num(meta["tableY"]), lo: vec(meta["lo"]), hi: vec(meta["hi"]), scale: max(num(meta["scale"]), 0.1))
        var shots = readShots(job)
        if options.count > 0, shots.count > options.count {
            let every = Int((Double(shots.count) / Double(options.count)).rounded())
            if every > 1 { shots = shots.enumerated().filter { $0.offset % every == 0 }.map { $0.element } }
        }
        guard shots.count >= 12 else { throw Failure("照片太少（\(shots.count) 张）") }

        progress("准备照片")
        let inDir = job.appendingPathComponent("in" + options.tag, isDirectory: true)
        let prepared = prepare(shots, into: inDir, side: options.side)
        say("照片 \(shots.count) 张，\(prepared.w)×\(prepared.h)，等效焦距 \(Int(shots[0].f35.rounded())) mm")
        // 缩小过的那一份只在算的时候用，算完（成不成都）删掉；原图留着。
        defer { try? FileManager.default.removeItem(at: inDir) }
        try Task.checkCancellation()

        var cfg = PhotogrammetrySession.Configuration()
        cfg.sampleOrdering = .sequential
        cfg.featureSensitivity = .normal
        // 范围我们自己给（手机认出来的主物件），不用它自己猜哪个是主体。
        cfg.isObjectMaskingEnabled = false
        let session: PhotogrammetrySession
        do { session = try PhotogrammetrySession(input: inDir, configuration: cfg) } catch { throw Failure("照片建模起不来：\(error.localizedDescription)") }
        let limits = PhotogrammetrySession.limits
        say("这台机器的上限：\(limits.maximumNumberOfInputImages) 张、长边 \(limits.maximumInputImageDimension)")

        let file = job.appendingPathComponent("model" + options.tag + ".usdz")
        try? FileManager.default.removeItem(at: file)
        let box = Box(session)
        return try await withTaskCancellationHandler {
            var fitted = Similarity(), posed = 0, residual = 0.0, skipped = 0, shrunk = false
            var modelling = false, lastPercent = -1
            progress("对齐照片 0%")
            do { try session.process(requests: [.poses]) } catch { throw Failure("照片建模起不来：\(error.localizedDescription)") }
            for try await out in session.outputs {
                switch out {
                case .requestProgress(_, let f):
                    let pct = Int(f * 100)
                    if pct != lastPercent, pct % 5 == 0 {
                        lastPercent = pct
                        progress((modelling ? "建模 " : "对齐照片 ") + "\(pct)%")
                    }
                case .requestComplete(_, let result):
                    if case .poses(let poses) = result {
                        let a = try align(poses, shots: shots, names: prepared.names, scene: scene, say: say)
                        fitted = a.fit; posed = a.posed; residual = a.rms
                        saveAlignment(a, shots: shots, to: job.appendingPathComponent("align" + options.tag + ".json"))
                        say(String(format: "相机位置对上了（%.0f 秒），开始建模", Date().timeIntervalSince(t0)))
                        modelling = true
                        lastPercent = -1
                        progress("建模 0%")
                        try session.process(requests: [.modelFile(url: file, detail: .reduced, geometry: a.geometry)])
                    } else if case .modelFile(let url) = result {
                        progress("整理模型")
                        let mesh = try load(url, fit: fitted)
                        var lo = mesh.positions[0], hi = mesh.positions[0]
                        var inside = 0
                        for p in mesh.positions {
                            lo = simd_min(lo, p); hi = simd_max(hi, p)
                            let d = SIMD3<Double>(p)
                            if d.x >= scene.lo.x && d.x <= scene.hi.x && d.y >= scene.lo.y && d.y <= scene.hi.y && d.z >= scene.lo.z && d.z <= scene.hi.z { inside += 1 }
                        }
                        let note = String(format: "%d 张照片对上 %d 张（跳过 %d%@），和手机坐标差 %.1f 毫米；模型 %d 个三角形，%.0f×%.0f×%.0f 毫米，%d%% 的顶点在主物件范围里；贴图 %d×%d（%@）；本机算了 %.0f 秒",
                                          shots.count, posed, skipped, shrunk ? "，内存不够照片被系统缩小过" : "", residual * 1000, mesh.tris.count,
                                          (hi.x - lo.x) * 1000, (hi.y - lo.y) * 1000, (hi.z - lo.z) * 1000, inside * 100 / mesh.positions.count,
                                          mesh.textureSize.0, mesh.textureSize.1, mesh.textureName, Date().timeIntervalSince(t0))
                        return Output(positions: mesh.positions, tris: mesh.tris, uvs: mesh.uvs, texture: mesh.texture, note: note)
                    }
                case .requestError(_, let e): throw Failure("照片建模出错：\(e.localizedDescription)（\(e)）")
                case .invalidSample(let id, let reason): say("照片 \(id) 不能用：\(reason)")
                case .skippedSample: skipped += 1
                case .automaticDownsampling: shrunk = true
                case .processingCancelled: throw CancellationError()
                default: break
                }
            }
            throw Failure("照片建模没出结果就结束了")
        } onCancel: {
            box.session.cancel()
        }
    }

    /// 取消的时候要从别的线程喊停，会话本身没标「可以跨线程用」。
    private final class Box: @unchecked Sendable {
        let session: PhotogrammetrySession
        init(_ s: PhotogrammetrySession) { session = s }
    }

    // MARK: 读照片和手机记的相机

    struct Shot {
        var index: Int
        var file: URL
        var center: SIMD3<Double>
        var f35: Double
    }

    struct Scene {
        var tableY: Double
        var lo: SIMD3<Double>
        var hi: SIMD3<Double>
        var scale: Double
    }

    private static func json(_ url: URL) -> [String: Any]? { (try? Data(contentsOf: url)).flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } }
    private static func num(_ v: Any?) -> Double { (v as? NSNumber)?.doubleValue ?? 0 }
    private static func vec(_ v: Any?) -> SIMD3<Double> {
        let a = (v as? [Any] ?? []).map { num($0) }
        return a.count == 3 ? SIMD3(a[0], a[1], a[2]) : .zero
    }

    static func readShots(_ job: URL) -> [Shot] {
        var shots: [Shot] = []
        for name in (try? FileManager.default.contentsOfDirectory(atPath: job.path)) ?? [] where name.hasPrefix("p") && name.hasSuffix(".json") {
            guard let index = Int(name.dropFirst().dropLast(5)), let p = json(job.appendingPathComponent(name)) else { continue }
            let c = (p["cam"] as? [Any] ?? []).map { num($0) }
            let file = job.appendingPathComponent("p\(index).jpg")
            guard c.count == 16, FileManager.default.fileExists(atPath: file.path) else { continue }
            let w = num(p["w"]), h = num(p["h"]), fx = num(p["fx"])
            let f35 = fx > 0 && w > 0 ? fx * 43.2666 / (w * w + h * h).squareRoot() : 0
            shots.append(Shot(index: index, file: file, center: SIMD3(c[12], c[13], c[14]), f35: f35))
        }
        return shots.sorted { $0.index < $1.index }
    }

    /// 照片按拍摄顺序改名放进一个目录，补上焦距（照片建模靠它起步），要缩小的缩小。
    private static func prepare(_ shots: [Shot], into dir: URL, side: Int) -> (names: [String: Int], w: Int, h: Int) {
        try? FileManager.default.removeItem(at: dir)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var names: [String: Int] = [:]
        var size = (0, 0)
        for (k, s) in shots.enumerated() {
            let name = String(format: "p%04d.jpg", k)
            let out = dir.appendingPathComponent(name)
            names[name] = k
            var done = false
            guard let src = CGImageSourceCreateWithURL(s.file as CFURL, nil) else { continue }
            let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any]
            let w = (props?[kCGImagePropertyPixelWidth] as? Int) ?? 0, h = (props?[kCGImagePropertyPixelHeight] as? Int) ?? 0
            if side > 0, max(w, h) > side {
                let opt: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: side, kCGImageSourceCreateThumbnailWithTransform: false]
                if let small = CGImageSourceCreateThumbnailAtIndex(src, 0, opt as CFDictionary),
                   let dst = CGImageDestinationCreateWithURL(out as CFURL, UTType.jpeg.identifier as CFString, 1, nil) {
                    if k == 0 { size = (small.width, small.height) }
                    let exif: [CFString: Any] = [kCGImagePropertyExifFocalLenIn35mmFilm: Int(s.f35.rounded())]
                    CGImageDestinationAddImage(dst, small, [kCGImageDestinationLossyCompressionQuality: 0.92, kCGImagePropertyExifDictionary: exif] as CFDictionary)
                    done = CGImageDestinationFinalize(dst)
                }
            }
            if !done, s.f35 > 0, let type = CGImageSourceGetType(src), let dst = CGImageDestinationCreateWithURL(out as CFURL, type, 1, nil) {
                if k == 0 { size = (w, h) }
                // 不重新压缩，只往文件头里加一条焦距。
                let md = CGImageMetadataCreateMutable()
                CGImageMetadataSetValueMatchingImageProperty(md, kCGImagePropertyExifDictionary, kCGImagePropertyExifFocalLenIn35mmFilm, Int(s.f35.rounded()) as CFNumber)
                let opts: [CFString: Any] = [kCGImageDestinationMetadata: md, kCGImageDestinationMergeMetadata: true]
                done = CGImageDestinationCopyImageSource(dst, src, opts as CFDictionary, nil)
            }
            if !done {
                try? FileManager.default.removeItem(at: out)
                try? FileManager.default.copyItem(at: s.file, to: out)
            }
        }
        return (names, size.0, size.1)
    }

    // MARK: 相似变换（Horn 的四元数解法）

    struct Similarity: Sendable {
        var s = 1.0
        var r = simd_quatd(ix: 0, iy: 0, iz: 0, r: 1)
        var t = SIMD3<Double>.zero
        func apply(_ p: SIMD3<Double>) -> SIMD3<Double> { r.act(p) * s + t }
        func invert(_ a: SIMD3<Double>) -> SIMD3<Double> { r.inverse.act(a - t) / s }
    }

    /// 对称矩阵的特征分解（Jacobi 旋转），返回最大特征值对应的特征向量。
    private static func topEigenvector(_ a0: [[Double]]) -> [Double] {
        let n = a0.count
        var a = a0
        var v = (0..<n).map { i in (0..<n).map { $0 == i ? 1.0 : 0.0 } }
        for _ in 0..<60 {
            var off = 0.0
            for i in 0..<n { for j in (i + 1)..<n { off += a[i][j] * a[i][j] } }
            if off < 1e-22 { break }
            for p in 0..<(n - 1) {
                for q in (p + 1)..<n where abs(a[p][q]) > 1e-300 {
                    let theta = (a[q][q] - a[p][p]) / (2 * a[p][q])
                    let t = (theta >= 0 ? 1.0 : -1.0) / (abs(theta) + (theta * theta + 1).squareRoot())
                    let c = 1 / (t * t + 1).squareRoot(), s = t * c
                    for k in 0..<n {
                        let akp = a[k][p], akq = a[k][q]
                        a[k][p] = c * akp - s * akq
                        a[k][q] = s * akp + c * akq
                    }
                    for k in 0..<n {
                        let apk = a[p][k], aqk = a[q][k]
                        a[p][k] = c * apk - s * aqk
                        a[q][k] = s * apk + c * aqk
                    }
                    for k in 0..<n {
                        let vkp = v[k][p], vkq = v[k][q]
                        v[k][p] = c * vkp - s * vkq
                        v[k][q] = s * vkp + c * vkq
                    }
                }
            }
        }
        let best = (0..<n).max { a[$0][$0] < a[$1][$1] }!
        return (0..<n).map { v[$0][best] }
    }

    /// 求 a ≈ s·R·p + t。
    static func fitSimilarity(_ p: [SIMD3<Double>], _ a: [SIMD3<Double>]) -> Similarity {
        let n = Double(p.count)
        let pc = p.reduce(.zero, +) / n, ac = a.reduce(.zero, +) / n
        var m = [[Double]](repeating: [0, 0, 0], count: 3)
        var pp = 0.0
        for i in 0..<p.count {
            let x = p[i] - pc, y = a[i] - ac
            for r in 0..<3 { for c in 0..<3 { m[r][c] += x[r] * y[c] } }
            pp += simd_length_squared(x)
        }
        let (sxx, sxy, sxz) = (m[0][0], m[0][1], m[0][2]), (syx, syy, syz) = (m[1][0], m[1][1], m[1][2]), (szx, szy, szz) = (m[2][0], m[2][1], m[2][2])
        let nm: [[Double]] = [
            [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
            [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
            [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
            [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
        ]
        let q = topEigenvector(nm)
        let rot = simd_quatd(ix: q[1], iy: q[2], iz: q[3], r: q[0]).normalized
        var num = 0.0
        for i in 0..<p.count { num += simd_dot(a[i] - ac, rot.act(p[i] - pc)) }
        let s = pp > 0 ? num / pp : 1
        return Similarity(s: s, r: rot, t: ac - rot.act(pc) * s)
    }

    struct Alignment {
        var fit: Similarity
        var posed: Int
        var rms: Double
        var spread: Double
        var kind: String
        /// 每张对上的照片：第几张（shots 里的下标）、照片建模算的相机位置换到手机坐标之后在哪。
        var cams: [(k: Int, at: SIMD3<Double>)]
        var geometry: PhotogrammetrySession.Request.Geometry?
    }

    /// 相机位置回来了：对到手机坐标上，再把主物件范围换算成照片建模坐标里的方盒子。
    private static func align(_ poses: PhotogrammetrySession.Poses, shots: [Shot], names: [String: Int], scene: Scene,
                              say: (String) -> Void) throws -> Alignment {
        var pairs: [(k: Int, pose: PhotogrammetrySession.Pose)] = []
        for (id, pose) in poses.posesBySample {
            guard let url = poses.urlsBySample[id], let k = names[url.lastPathComponent] else { continue }
            pairs.append((k, pose))
        }
        pairs.sort { $0.k < $1.k }
        let posed = pairs.count
        guard posed >= max(10, shots.count * 2 / 5) else { throw Failure("只有 \(posed)/\(shots.count) 张照片对上了，太少（照片里纹理不够，或者拍糊了）") }
        let a = pairs.map { shots[$0.k].center }
        // 它给的「位置」是相机在世界里的位置，还是世界到相机那个变换的平移？两种都试，取对得上的那种（Mac 上实测是前一种）。
        let asCenter = pairs.map { SIMD3<Double>($0.pose.translation) }
        let asInverse = pairs.map { p -> SIMD3<Double> in SIMD3<Double>(-(p.pose.rotation.inverse.act(p.pose.translation))) }
        var best = (rms: Double.infinity, fit: Similarity(), kind: "", centers: asCenter)
        for (kind, p) in [("相机位置", asCenter), ("世界到相机", asInverse)] {
            var keep = Array(0..<p.count)
            var fit = fitSimilarity(p, a)
            // 大件（车，范围 > 3 米）绕一圈要走几十米，ARKit 刚开始那段常常还没稳（第 21 次：开头 10 张位置漂了 5～25 厘米，
            // 一起平均把整个模型拉偏 6 厘米）。所以大件剔得狠一点、多剔几轮（至少留一半）；桌上的小东西照旧。
            let big = scene.scale > 3
            for _ in 0..<(big ? 6 : 2) {
                let err = keep.map { simd_length(fit.apply(p[$0]) - a[$0]) }
                let median = err.sorted()[err.count / 2]
                let next = zip(keep, err).filter { $0.1 <= max(median * (big ? 2.5 : 3), 0.004 * scene.scale) }.map { $0.0 }
                guard next.count >= 8, next.count < keep.count, !big || next.count * 2 >= p.count else { break }
                keep = next
                fit = fitSimilarity(keep.map { p[$0] }, keep.map { a[$0] })
            }
            let err = keep.map { simd_length(fit.apply(p[$0]) - a[$0]) }
            let rms = (err.map { $0 * $0 }.reduce(0, +) / Double(err.count)).squareRoot()
            say(String(format: "对齐（按「%@」）：缩放 %.4f，误差均方根 %.1f 毫米、最大 %.1f 毫米，用了 %d/%d 张", kind, fit.s, rms * 1000, (err.max() ?? 0) * 1000, keep.count, p.count))
            if rms < best.rms { best = (rms, fit, kind, p) }
        }
        let fitted = best.fit
        // 相机绕着物体转的那一圈有多大：误差拿它来比。
        let ac = a.reduce(.zero, +) / Double(a.count)
        let spread = (a.map { simd_length_squared($0 - ac) }.reduce(0, +) / Double(a.count)).squareRoot()
        guard best.rms < max(spread * 0.08, 0.006) else {
            throw Failure(String(format: "照片建模的相机位置和手机记的对不上（差 %.0f 毫米，相机圈半径 %.0f 毫米）", best.rms * 1000, spread * 1000))
        }
        var out = Alignment(fit: fitted, posed: posed, rms: best.rms, spread: spread, kind: best.kind,
                            cams: pairs.enumerated().map { ($0.element.k, fitted.apply(best.centers[$0.offset])) }, geometry: nil)
        // 主物件范围（手机坐标里的轴对齐盒子）→ 照片建模坐标里的斜盒子。底面压到桌面下一点点：桌子不用建，之后会在桌面上切平。
        var lo = scene.lo, hi = scene.hi
        lo.y = max(lo.y, scene.tableY - 0.012 * scene.scale)
        guard hi.x > lo.x, hi.y > lo.y, hi.z > lo.z else { return out }
        let half = (hi - lo) / 2 / fitted.s
        let center = fitted.invert((lo + hi) / 2)
        // 斜盒子 = 一个轴对齐的盒子绕它自己的中心转 orientation。手机坐标的轴在照片建模坐标里是 R⁻¹·轴，所以 orientation = R⁻¹，
        // 盒子中心就写照片建模坐标里的中心。（原来写成 R·中心，以为盒子是绕原点转的：实测不是，转角大的时候范围会偏出去好几厘米。）
        let inv = fitted.r.inverse
        let bb = BoundingBox(min: SIMD3<Float>(center - half), max: SIMD3<Float>(center + half))
        let q = simd_quatf(ix: Float(inv.imag.x), iy: Float(inv.imag.y), iz: Float(inv.imag.z), r: Float(inv.real))
        out.geometry = PhotogrammetrySession.Request.Geometry(orientedBounds: OrientedBoundingBox(orientation: q, boundingBox: bb), transform: .identity)
        return out
    }

    /// 对齐的结果留一份在任务目录里（出了问题拉回电脑看）。
    private static func saveAlignment(_ a: Alignment, shots: [Shot], to url: URL) {
        let f = a.fit
        var info: [String: Any] = ["s": f.s, "r": [f.r.imag.x, f.r.imag.y, f.r.imag.z, f.r.real], "t": [f.t.x, f.t.y, f.t.z],
                                   "rms": a.rms, "posed": a.posed, "kind": a.kind, "spread": a.spread]
        info["cams"] = a.cams.map { c -> [Double] in
            let t = shots[c.k].center
            return [Double(shots[c.k].index), c.at.x, c.at.y, c.at.z, t.x, t.y, t.z]
        }
        try? JSONSerialization.data(withJSONObject: info).write(to: url)
    }

    // MARK: 读 USDZ

    struct Loaded {
        var positions: [SIMD3<Float>]
        var tris: [SIMD3<Int32>]
        var uvs: [SIMD2<Float>]
        var texture: Data
        var textureName: String
        var textureSize: (Int, Int)
    }

    /// 读出网格（顶点转到手机坐标）和颜色贴图。
    static func load(_ file: URL, fit: Similarity) throws -> Loaded {
        // 让 ModelIO 把顶点排成我们要的样子：位置 3 个 float，紧跟贴图坐标 2 个 float。
        let layout = MDLVertexDescriptor()
        layout.attributes[0] = MDLVertexAttribute(name: MDLVertexAttributePosition, format: .float3, offset: 0, bufferIndex: 0)
        layout.attributes[1] = MDLVertexAttribute(name: MDLVertexAttributeTextureCoordinate, format: .float2, offset: 12, bufferIndex: 0)
        layout.layouts[0] = MDLVertexBufferLayout(stride: 20)
        let asset = MDLAsset(url: file, vertexDescriptor: layout, bufferAllocator: nil)
        let meshes = (asset.childObjects(of: MDLMesh.self) as? [MDLMesh]) ?? []
        // 贴图坐标一样、位置一样的顶点在文件里是分开存的（贴图接缝两边各一份）：位置一样的并成一个，
        // 不然模型在接缝处是断开的，之后切桌面、找最大的一块、数窟窿都会错。
        var welded: [SIMD3<UInt32>: Int32] = [:]
        var positions: [SIMD3<Float>] = [], tris: [SIMD3<Int32>] = [], uvs: [SIMD2<Float>] = []
        var hint = ""
        for mesh in meshes {
            guard let buffer = mesh.vertexBuffers.first, let l = mesh.vertexDescriptor.layouts[0] as? MDLVertexBufferLayout, l.stride >= 20 else { continue }
            let world = MDLTransform.globalTransform(with: mesh, atTime: 0)
            let map = buffer.map()
            let base = map.bytes, stride = l.stride, count = mesh.vertexCount
            guard buffer.length >= count * stride else { continue }
            var remap = [Int32](repeating: 0, count: count), uv = [SIMD2<Float>](repeating: .zero, count: count)
            for i in 0..<count {
                let p = base + i * stride
                let raw = SIMD3<Float>(p.loadUnaligned(as: Float.self), p.loadUnaligned(fromByteOffset: 4, as: Float.self), p.loadUnaligned(fromByteOffset: 8, as: Float.self))
                // USD 的贴图坐标原点在左下，我们的在左上。
                uv[i] = SIMD2(p.loadUnaligned(fromByteOffset: 12, as: Float.self), 1 - p.loadUnaligned(fromByteOffset: 16, as: Float.self))
                let key = SIMD3<UInt32>(raw.x.bitPattern, raw.y.bitPattern, raw.z.bitPattern)
                if let known = welded[key] {
                    remap[i] = known
                } else {
                    let w = world * SIMD4<Float>(raw, 1)
                    remap[i] = Int32(positions.count)
                    welded[key] = remap[i]
                    positions.append(SIMD3<Float>(fit.apply(SIMD3<Double>(Double(w.x), Double(w.y), Double(w.z)))))
                }
            }
            for sub in (mesh.submeshes as? [MDLSubmesh]) ?? [] where sub.geometryType == .triangles {
                let ib = sub.indexBuffer.map().bytes
                let n = sub.indexCount
                func index(_ i: Int) -> Int {
                    switch sub.indexType {
                    case .uInt8: return Int(ib.loadUnaligned(fromByteOffset: i, as: UInt8.self))
                    case .uInt16: return Int(ib.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self))
                    default: return Int(ib.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self))
                    }
                }
                var t = 0
                while t + 2 < n {
                    let a = index(t), b = index(t + 1), c = index(t + 2)
                    t += 3
                    guard a < count, b < count, c < count else { continue }
                    let tri = SIMD3<Int32>(remap[a], remap[b], remap[c])
                    // 并完顶点以后缩成一条线的三角形不要。
                    if tri.x == tri.y || tri.y == tri.z || tri.x == tri.z { continue }
                    tris.append(tri)
                    uvs += [uv[a], uv[b], uv[c]]
                }
                if hint.isEmpty, let prop = sub.material?.property(with: .baseColor) {
                    hint = prop.stringValue ?? prop.urlValue?.absoluteString ?? prop.textureSamplerValue?.texture?.name ?? ""
                }
            }
        }
        guard positions.count >= 30, tris.count >= 30 else { throw Failure("照片建模出来的模型是空的（\(positions.count) 个顶点）") }
        let tex = try texture(in: file, hint: hint)
        return Loaded(positions: positions, tris: tris, uvs: uvs, texture: tex.data, textureName: tex.name, textureSize: tex.size)
    }

    /// USDZ 是个不压缩的 zip：把里面的颜色贴图找出来。`hint` = 材质里写的那张图的名字（有就按它找）。
    static func texture(in file: URL, hint: String) throws -> (data: Data, name: String, size: (Int, Int)) {
        guard let zip = try? Data(contentsOf: file, options: .mappedIfSafe), zip.count > 22 else { throw Failure("模型文件读不出来") }
        var entries: [(name: String, offset: Int, size: Int, stored: Bool)] = []
        zip.withUnsafeBytes { raw in
            func u16(_ o: Int) -> Int { Int(UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: o, as: UInt16.self))) }
            func u32(_ o: Int) -> Int { Int(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: o, as: UInt32.self))) }
            // 文件末尾的「目录结束」记录，从后往前找。
            var end = raw.count - 22
            while end >= 0, u32(end) != 0x0605_4b50 { end -= 1 }
            guard end >= 0 else { return }
            var o = u32(end + 16)
            for _ in 0..<u16(end + 10) {
                guard o + 46 <= raw.count, u32(o) == 0x0201_4b50 else { break }
                let n = u16(o + 28), extra = u16(o + 30), comment = u16(o + 32), local = u32(o + 42)
                guard o + 46 + n <= raw.count else { break }
                let name = String(decoding: UnsafeRawBufferPointer(rebasing: raw[(o + 46)..<(o + 46 + n)]), as: UTF8.self)
                if local + 30 <= raw.count, u32(local) == 0x0403_4b50 {
                    let start = local + 30 + u16(local + 26) + u16(local + 28), size = u32(o + 24)
                    if start + size <= raw.count { entries.append((name, start, size, u16(o + 10) == 0)) }
                }
                o += 46 + n + extra + comment
            }
        }
        let images = entries.filter { e in e.stored && [".png", ".jpg", ".jpeg"].contains { e.name.lowercased().hasSuffix($0) } }
        let wanted = hint.split(whereSeparator: { "/[]".contains($0) }).last.map { String($0).lowercased() } ?? ""
        func base(_ n: String) -> String { (n.split(separator: "/").last.map(String.init) ?? n).lowercased() }
        let other = ["norm", "ao", "occlusion", "rough", "metal", "disp", "height", "opacity"]
        let pick = images.first { !wanted.isEmpty && base($0.name) == wanted }
            ?? images.first { n in base(n.name).contains("tex") || base(n.name).contains("diffuse") || base(n.name).contains("color") || base(n.name).contains("albedo") }
            ?? images.filter { n in !other.contains { base(n.name).contains($0) } }.max { $0.size < $1.size }
        guard let pick else { throw Failure("模型里没找到贴图（里面有：\(entries.map { $0.name }.joined(separator: "、"))）") }
        var data = zip.subdata(in: pick.offset..<(pick.offset + pick.size))
        guard let src = CGImageSourceCreateWithData(data as CFData, nil), let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any] else {
            throw Failure("贴图读不出来（\(pick.name)）")
        }
        var w = (props[kCGImagePropertyPixelWidth] as? Int) ?? 0, h = (props[kCGImagePropertyPixelHeight] as? Int) ?? 0
        if max(w, h) > 4096 {
            // 太大的缩到 4096（App 里的贴图最大就这么大）。
            let opt: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: 4096, kCGImageSourceCreateThumbnailWithTransform: false]
            let small = NSMutableData()
            guard let image = CGImageSourceCreateThumbnailAtIndex(src, 0, opt as CFDictionary),
                  let dst = CGImageDestinationCreateWithData(small, UTType.jpeg.identifier as CFString, 1, nil) else { throw Failure("贴图缩不了") }
            CGImageDestinationAddImage(dst, image, [kCGImageDestinationLossyCompressionQuality: 0.9] as CFDictionary)
            guard CGImageDestinationFinalize(dst) else { throw Failure("贴图缩不了") }
            data = small as Data
            w = image.width; h = image.height
        }
        return (data, pick.name, (w, h))
    }
}
