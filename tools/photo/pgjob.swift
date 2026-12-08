// 一次照片建模：tools/photo/server.py 收齐一次扫描的照片后起这个程序。
//   pgjob <任务目录> [nobox] [mask] [poly=50000] [tex=4] [detail=custom|preview|reduced|medium|full] [side=1536] [every=2] [quick]
// `quick` = 快速版：结果写 fast.ydp（不写「done」，后面还有完整版），中间文件放 in-fast / model-fast。
// 任务目录里有：p<编号>.jpg + p<编号>.json（手机拍照时的相机位置和内参）、meta.json（桌面高度、主物件范围）。
// 做的事：照片补上焦距信息 → 苹果的 PhotogrammetrySession 先求每张照片的相机位置 →
// 拿这些位置和手机（ARKit）记的位置求「照片建模坐标 → 手机坐标」的缩放 + 旋转 + 平移 →
// 把主物件范围换算过去，只建这个范围里的模型 → 顶点转回手机坐标，写成 result.ydp（格式见 YiDao/Photos.swift）。
// 进度写在 status.json 里，server.py 原样转给手机。
import CoreGraphics
import Foundation
import ImageIO
import RealityKit
import UniformTypeIdentifiers
import simd

setvbuf(stdout, nil, _IOLBF, 0)
let args = CommandLine.arguments
guard args.count > 1 else { print("用法：pgjob <任务目录> [nobox] [mask] [poly=N] [tex=1|2|4|8] [detail=…]"); exit(2) }
let job = URL(fileURLWithPath: args[1], isDirectory: true)
let flags = Set(args.dropFirst(2))
func option(_ name: String) -> String? { args.dropFirst(2).first { $0.hasPrefix(name + "=") }.map { String($0.dropFirst(name.count + 1)) } }
let t0 = Date()
func since() -> String { String(format: "%.0f 秒", Date().timeIntervalSince(t0)) }

let quick = flags.contains("quick")
let tag = quick ? "-fast" : ""
func status(_ state: String, _ stage: String, _ note: String = "") {
    // 快速版只报进度：成了、不成都不算这次任务的结论，后面还有完整版。
    let d: [String: Any] = ["state": quick ? "running" : state, "stage": quick ? (state == "running" ? "快速版 " + stage : "") : stage, "note": quick ? "" : note]
    if let data = try? JSONSerialization.data(withJSONObject: d) {
        let tmp = job.appendingPathComponent("status.tmp")
        try? data.write(to: tmp)
        _ = try? FileManager.default.replaceItemAt(job.appendingPathComponent("status.json"), withItemAt: tmp)
    }
    print("[\(since())] \(state) \(stage) \(note)")
    if quick, state == "done", let data = try? JSONSerialization.data(withJSONObject: ["note": note]) { try? data.write(to: job.appendingPathComponent("fast.json")) }
}
func fail(_ why: String) -> Never { status("failed", "", why); exit(1) }

// MARK: 读照片和手机记的相机

struct Shot {
    var index: Int
    var file: URL
    var center: SIMD3<Double>
    var cam: simd_double4x4
    var f35: Double
}

func json(_ url: URL) -> [String: Any]? { (try? Data(contentsOf: url)).flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } }
func num(_ v: Any?) -> Double { (v as? NSNumber)?.doubleValue ?? 0 }
func vec(_ v: Any?) -> SIMD3<Double> {
    let a = (v as? [Any] ?? []).map { num($0) }
    return a.count == 3 ? SIMD3(a[0], a[1], a[2]) : .zero
}

guard let meta = json(job.appendingPathComponent("meta.json")) else { fail("没有 meta.json") }
let tableY = num(meta["tableY"]), boxLo = vec(meta["lo"]), boxHi = vec(meta["hi"]), sceneScale = max(num(meta["scale"]), 0.1)

var shots: [Shot] = []
for name in (try? FileManager.default.contentsOfDirectory(atPath: job.path)) ?? [] where name.hasPrefix("p") && name.hasSuffix(".json") {
    guard let index = Int(name.dropFirst().dropLast(5)), let p = json(job.appendingPathComponent(name)) else { continue }
    let c = (p["cam"] as? [Any] ?? []).map { num($0) }
    let file = job.appendingPathComponent("p\(index).jpg")
    guard c.count == 16, FileManager.default.fileExists(atPath: file.path) else { continue }
    let m = simd_double4x4(columns: (SIMD4(c[0], c[1], c[2], c[3]), SIMD4(c[4], c[5], c[6], c[7]), SIMD4(c[8], c[9], c[10], c[11]), SIMD4(c[12], c[13], c[14], c[15])))
    let w = num(p["w"]), h = num(p["h"]), fx = num(p["fx"])
    let f35 = fx > 0 && w > 0 ? fx * 43.2666 / (w * w + h * h).squareRoot() : 0
    shots.append(Shot(index: index, file: file, center: SIMD3(c[12], c[13], c[14]), cam: m, f35: f35))
}
shots.sort { $0.index < $1.index }
// 试速度用：`every=2` 隔一张用一张，`side=2048` 照片先缩到长边这么大。
if let every = Int(option("every") ?? ""), every > 1 { shots = shots.enumerated().filter { $0.offset % every == 0 }.map { $0.element } }
let shrink = Int(option("side") ?? "") ?? 0
guard shots.count >= 12 else { fail("照片太少（\(shots.count) 张）") }

// MARK: 给照片补上焦距（不重新压缩），按拍摄顺序改名

status("running", "准备照片")
let inDir = job.appendingPathComponent("in" + tag, isDirectory: true)
try? FileManager.default.removeItem(at: inDir)
try? FileManager.default.createDirectory(at: inDir, withIntermediateDirectories: true)
var byName: [String: Int] = [:]
var pixels = (0, 0)
for (k, s) in shots.enumerated() {
    let name = String(format: "p%04d.jpg", k)
    let out = inDir.appendingPathComponent(name)
    byName[name] = k
    var done = false
    if shrink > 0, let src = CGImageSourceCreateWithURL(s.file as CFURL, nil),
       let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
       max((props[kCGImagePropertyPixelWidth] as? Int) ?? 0, (props[kCGImagePropertyPixelHeight] as? Int) ?? 0) > shrink {
        let opt: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: shrink, kCGImageSourceCreateThumbnailWithTransform: false]
        if let small = CGImageSourceCreateThumbnailAtIndex(src, 0, opt as CFDictionary),
           let dst = CGImageDestinationCreateWithURL(out as CFURL, UTType.jpeg.identifier as CFString, 1, nil) {
            if k == 0 { pixels = (small.width, small.height) }
            let exif: [CFString: Any] = [kCGImagePropertyExifFocalLenIn35mmFilm: Int(s.f35.rounded())]
            CGImageDestinationAddImage(dst, small, [kCGImageDestinationLossyCompressionQuality: 0.92, kCGImagePropertyExifDictionary: exif] as CFDictionary)
            done = CGImageDestinationFinalize(dst)
        }
    }
    if !done, s.f35 > 0, let src = CGImageSourceCreateWithURL(s.file as CFURL, nil), let type = CGImageSourceGetType(src),
       let dst = CGImageDestinationCreateWithURL(out as CFURL, type, 1, nil) {
        if k == 0, let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any] {
            pixels = ((props[kCGImagePropertyPixelWidth] as? Int) ?? 0, (props[kCGImagePropertyPixelHeight] as? Int) ?? 0)
        }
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
print("照片 \(shots.count) 张，\(pixels.0)×\(pixels.1)，等效焦距 \(Int(shots[0].f35.rounded())) mm")

// MARK: 相似变换（Horn 的四元数解法）

/// 对称矩阵的特征分解（Jacobi 旋转），返回最大特征值对应的特征向量。
func topEigenvector(_ a0: [[Double]]) -> [Double] {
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

struct Similarity {
    var s = 1.0
    var r = simd_quatd(ix: 0, iy: 0, iz: 0, r: 1)
    var t = SIMD3<Double>.zero
    func apply(_ p: SIMD3<Double>) -> SIMD3<Double> { r.act(p) * s + t }
    func invert(_ a: SIMD3<Double>) -> SIMD3<Double> { r.inverse.act(a - t) / s }
}

/// 求 a ≈ s·R·p + t。
func fitSimilarity(_ p: [SIMD3<Double>], _ a: [SIMD3<Double>]) -> Similarity {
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

// MARK: 跑苹果的照片建模

var cfg = PhotogrammetrySession.Configuration()
cfg.sampleOrdering = .sequential
cfg.featureSensitivity = flags.contains("high") ? .high : .normal
// 范围我们自己给（手机认出来的主物件），不用它自己猜哪个是主体。`mask` = 还是让它猜。
cfg.isObjectMaskingEnabled = flags.contains("mask")
let detailName = option("detail") ?? "custom"
var spec = PhotogrammetrySession.Configuration.CustomDetailSpecification()
spec.maximumPolygonCount = UInt(option("poly") ?? "") ?? 50000
spec.maximumTextureDimension = ["1": .oneK, "2": .twoK, "4": .fourK, "8": .eightK][option("tex") ?? "4"] ?? .fourK
spec.outputTextureMaps = .diffuseColor
spec.textureFormat = .jpeg(compressionQuality: 0.9)
cfg.customDetailSpecification = spec
let detail: PhotogrammetrySession.Request.Detail = ["custom": .custom, "preview": .preview, "reduced": .reduced, "medium": .medium, "full": .full, "raw": .raw][detailName] ?? .custom

let session: PhotogrammetrySession
do { session = try PhotogrammetrySession(input: inDir, configuration: cfg) } catch { fail("照片建模起不来：\(error.localizedDescription)") }

let modelDir = job.appendingPathComponent("model" + tag, isDirectory: true)
try? FileManager.default.removeItem(at: modelDir)
try? FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)

var skipped = 0
var fitted = Similarity()
var posed = 0
var residual = 0.0

/// 相机位置回来了：对到手机坐标上。返回主物件范围在照片建模坐标里的方盒子。
func align(_ poses: PhotogrammetrySession.Poses) -> PhotogrammetrySession.Request.Geometry? {
    var pairs: [(k: Int, pose: PhotogrammetrySession.Pose)] = []
    for (id, pose) in poses.posesBySample {
        guard let url = poses.urlsBySample[id], let k = byName[url.lastPathComponent] else { continue }
        pairs.append((k, pose))
    }
    pairs.sort { $0.k < $1.k }
    posed = pairs.count
    guard posed >= max(10, shots.count * 2 / 5) else { fail("只有 \(posed)/\(shots.count) 张照片对上了，太少（照片里纹理不够，或者拍糊了）") }
    let a = pairs.map { shots[$0.k].center }
    // 它给的「位置」是相机在世界里的位置，还是世界到相机那个变换的平移？两种都试，取对得上的那种。
    let asCenter = pairs.map { SIMD3<Double>($0.pose.translation) }
    let asInverse = pairs.map { p -> SIMD3<Double> in SIMD3<Double>(-(p.pose.rotation.inverse.act(p.pose.translation))) }
    var best = (rms: Double.infinity, fit: Similarity(), kind: "", worst: 0.0, kept: 0)
    for (kind, p) in [("相机位置", asCenter), ("世界到相机", asInverse)] {
        var keep = Array(0..<p.count)
        var fit = fitSimilarity(p, a)
        // 大件（车，范围 > 3 米）绕一圈要走几十米，ARKit 刚开始那段常常还没稳（第 21 次：开头 10 张位置漂了 5～25 厘米，
        // 一起平均把整个模型拉偏 6 厘米）。所以大件剔得狠一点、多剔几轮（至少留一半）；桌上的小东西照旧。
        let big = sceneScale > 3
        for _ in 0..<(big ? 6 : 2) {
            let err = keep.map { simd_length(fit.apply(p[$0]) - a[$0]) }
            let median = err.sorted()[err.count / 2]
            let next = zip(keep, err).filter { $0.1 <= max(median * (big ? 2.5 : 3), 0.004 * sceneScale) }.map { $0.0 }
            guard next.count >= 8, next.count < keep.count, !big || next.count * 2 >= p.count else { break }
            keep = next
            fit = fitSimilarity(keep.map { p[$0] }, keep.map { a[$0] })
        }
        let err = keep.map { simd_length(fit.apply(p[$0]) - a[$0]) }
        let rms = (err.map { $0 * $0 }.reduce(0, +) / Double(err.count)).squareRoot()
        print(String(format: "对齐（按「%@」）：缩放 %.4f，误差均方根 %.1f 毫米、最大 %.1f 毫米，用了 %d/%d 张", kind, fit.s, rms * 1000, (err.max() ?? 0) * 1000, keep.count, p.count))
        if rms < best.rms { best = (rms, fit, kind, err.max() ?? 0, keep.count) }
    }
    fitted = best.fit
    residual = best.rms
    // 相机绕着物体转的那一圈有多大：误差拿它来比。
    let ac = a.reduce(.zero, +) / Double(a.count)
    let spread = (a.map { simd_length_squared($0 - ac) }.reduce(0, +) / Double(a.count)).squareRoot()
    guard best.rms < max(spread * 0.08, 0.006) else {
        fail(String(format: "照片建模的相机位置和手机记的对不上（差 %.0f 毫米，相机圈半径 %.0f 毫米）", best.rms * 1000, spread * 1000))
    }
    // 朝向也核一下：两边的相机朝向经过这个旋转应该一致（差一个固定的轴约定），这里只打印，不拦。
    var info: [String: Any] = ["s": fitted.s, "r": [fitted.r.imag.x, fitted.r.imag.y, fitted.r.imag.z, fitted.r.real], "t": [fitted.t.x, fitted.t.y, fitted.t.z],
                               "rms": best.rms, "posed": posed, "kind": best.kind, "spread": spread]
    info["cams"] = pairs.map { p -> [Double] in
        let c = fitted.apply(best.kind == "相机位置" ? SIMD3<Double>(p.pose.translation) : SIMD3<Double>(-(p.pose.rotation.inverse.act(p.pose.translation))))
        let t = shots[p.k].center
        return [Double(shots[p.k].index), c.x, c.y, c.z, t.x, t.y, t.z]
    }
    try? JSONSerialization.data(withJSONObject: info).write(to: job.appendingPathComponent("align" + tag + ".json"))
    if flags.contains("nobox") { return nil }
    // 主物件范围（手机坐标里的轴对齐盒子）→ 照片建模坐标里的斜盒子。底面压到桌面下一点点：桌子不用建，手机那边会在桌面上切平。
    var lo = boxLo, hi = boxHi
    lo.y = max(lo.y, tableY - 0.012 * sceneScale)
    guard hi.x > lo.x, hi.y > lo.y, hi.z > lo.z else { return nil }
    let half = (hi - lo) / 2 / fitted.s
    let center = fitted.invert((lo + hi) / 2)
    // 斜盒子 = 一个轴对齐的盒子绕它自己的中心转 orientation。手机坐标的轴在照片建模坐标里是 R⁻¹·轴，所以 orientation = R⁻¹，
    // 盒子中心就写照片建模坐标里的中心。（原来写成 R·中心，以为盒子是绕原点转的：实测不是，转角大的时候范围会偏出去好几厘米。）
    let inv = fitted.r.inverse
    let bb = BoundingBox(min: SIMD3<Float>(center - half), max: SIMD3<Float>(center + half))
    let q = simd_quatf(ix: Float(inv.imag.x), iy: Float(inv.imag.y), iz: Float(inv.imag.z), r: Float(inv.real))
    return PhotogrammetrySession.Request.Geometry(orientedBounds: OrientedBoundingBox(orientation: q, boundingBox: bb), transform: .identity)
}

// MARK: 读 OBJ，转回手机坐标，写结果

func finish() -> Never {
    status("running", "整理模型")
    let files = (try? FileManager.default.contentsOfDirectory(atPath: modelDir.path)) ?? []
    guard let objName = files.first(where: { $0.hasSuffix(".obj") }), let text = try? String(contentsOf: modelDir.appendingPathComponent(objName), encoding: .utf8) else {
        fail("照片建模没产出模型")
    }
    var v: [SIMD3<Float>] = [], vt: [SIMD2<Float>] = []
    var tris: [Int32] = [], uvs: [Float] = []
    text.enumerateLines { line, _ in
        if line.hasPrefix("v ") {
            let p = line.split(separator: " ").dropFirst().compactMap { Double($0) }
            if p.count >= 3 { v.append(SIMD3<Float>(fitted.apply(SIMD3(p[0], p[1], p[2])))) }
        } else if line.hasPrefix("vt ") {
            let p = line.split(separator: " ").dropFirst().compactMap { Float($0) }
            if p.count >= 2 { vt.append(SIMD2(p[0], p[1])) }
        } else if line.hasPrefix("f ") {
            let corners = line.split(separator: " ").dropFirst().map { c -> (Int, Int) in
                let parts = c.split(separator: "/", omittingEmptySubsequences: false)
                return ((Int(parts[0]) ?? 0) - 1, parts.count > 1 ? (Int(parts[1]) ?? 0) - 1 : -1)
            }
            guard corners.count >= 3 else { return }
            for i in 1..<(corners.count - 1) {
                for c in [corners[0], corners[i], corners[i + 1]] {
                    tris.append(Int32(c.0))
                    let uv = c.1 >= 0 && c.1 < vt.count ? vt[c.1] : SIMD2<Float>(0, 0)
                    // OBJ 的贴图坐标原点在左下，手机那边在左上。
                    uvs.append(uv.x)
                    uvs.append(1 - uv.y)
                }
            }
        }
    }
    guard v.count >= 30, tris.count >= 90, !tris.contains(where: { $0 < 0 || Int($0) >= v.count }) else { fail("照片建模出来的模型是空的（\(v.count) 个顶点）") }
    guard let texName = files.first(where: { $0.contains("tex") && ($0.hasSuffix(".jpg") || $0.hasSuffix(".png")) }) ?? files.first(where: { $0.hasSuffix(".jpg") || $0.hasSuffix(".png") }),
          let src = CGImageSourceCreateWithURL(modelDir.appendingPathComponent(texName) as CFURL, nil) else { fail("照片建模没产出贴图") }
    let thumb: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: 4096, kCGImageSourceCreateThumbnailWithTransform: false]
    guard let image = CGImageSourceCreateThumbnailAtIndex(src, 0, thumb as CFDictionary) else { fail("贴图读不出来") }
    let jpeg = NSMutableData()
    guard let dst = CGImageDestinationCreateWithData(jpeg, UTType.jpeg.identifier as CFString, 1, nil) else { fail("贴图写不出来") }
    CGImageDestinationAddImage(dst, image, [kCGImageDestinationLossyCompressionQuality: 0.9] as CFDictionary)
    guard CGImageDestinationFinalize(dst) else { fail("贴图写不出来") }

    var lo = v[0], hi = v[0]
    var inside = 0
    for p in v {
        lo = simd_min(lo, p); hi = simd_max(hi, p)
        let d = SIMD3<Double>(p)
        if d.x >= boxLo.x && d.x <= boxHi.x && d.y >= boxLo.y && d.y <= boxHi.y && d.z >= boxLo.z && d.z <= boxHi.z { inside += 1 }
    }
    var out = Data("YDP1".utf8)
    func put<T>(_ x: T) { withUnsafeBytes(of: x) { out.append(contentsOf: $0) } }
    put(UInt32(v.count).littleEndian); put(UInt32(tris.count / 3).littleEndian); put(UInt32(jpeg.length).littleEndian)
    v.withUnsafeBufferPointer { b in b.forEach { put($0.x); put($0.y); put($0.z) } }
    tris.withUnsafeBytes { out.append(contentsOf: $0) }
    uvs.withUnsafeBytes { out.append(contentsOf: $0) }
    out.append(jpeg as Data)
    do {
        // 先写到旁边再改名：手机来取的时候看到的要么没有、要么是完整的。
        let tmp = job.appendingPathComponent("result" + tag + ".tmp")
        try out.write(to: tmp)
        _ = try FileManager.default.replaceItemAt(job.appendingPathComponent(quick ? "fast.ydp" : "result.ydp"), withItemAt: tmp)
    } catch { fail("结果写不下来") }
    let note = String(format: "%d 张照片对上 %d 张（跳过 %d），和手机坐标差 %.1f 毫米；模型 %d 个三角形，%.0f×%.0f×%.0f 毫米，%d%% 的顶点在主物件范围里；贴图 %d×%d；Mac 上算了 %@",
                      shots.count, posed, skipped, residual * 1000, tris.count / 3, (hi.x - lo.x) * 1000, (hi.y - lo.y) * 1000, (hi.z - lo.z) * 1000,
                      inside * 100 / v.count, image.width, image.height, since())
    status("done", "", note)
    exit(0)
}

// MARK: 流程

enum Step { case poses, model }
var step = Step.poses
var lastPercent = -1
var retried = false
var bounds: PhotogrammetrySession.Request.Geometry?

Task {
    do {
        for try await out in session.outputs {
            switch out {
            case .requestProgress(_, let f):
                let pct = Int(f * 100)
                if pct != lastPercent, pct % 5 == 0 {
                    lastPercent = pct
                    status("running", step == .poses ? "对齐照片 \(pct)%" : "建模 \(pct)%")
                }
            case .requestComplete(_, let result):
                if case .poses(let poses) = result {
                    let geometry = align(poses)
                    bounds = geometry
                    step = .model
                    lastPercent = -1
                    status("running", "建模 0%")
                    try session.process(requests: [.modelFile(url: modelDir, detail: detail, geometry: geometry)])
                } else if case .modelFile = result {
                    finish()
                }
            case .requestError(_, let e):
                // 预览档在主物件太小的照片上会直接报错（实测）：换低精度档再来一次。
                if step == .model, !retried, detailName == "preview" {
                    retried = true
                    print("预览档没成（\(e.localizedDescription)），换低精度档")
                    lastPercent = -1
                    try session.process(requests: [.modelFile(url: modelDir, detail: .reduced, geometry: bounds)])
                } else {
                    fail("照片建模出错：\(e.localizedDescription)")
                }
            case .invalidSample(let id, let reason): print("照片 \(id) 不能用：\(reason)")
            case .skippedSample: skipped += 1
            case .automaticDownsampling: print("内存不够，照片被自动缩小了")
            case .processingCancelled: fail("被取消了")
            default: break
            }
        }
    } catch { fail("照片建模出错：\(error.localizedDescription)") }
}
status("running", "对齐照片 0%")
do { try session.process(requests: [.poses]) } catch { fail("照片建模起不来：\(error.localizedDescription)") }
RunLoop.main.run()
