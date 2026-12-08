import CoreGraphics
import Foundation
import ImageIO
import simd

/// 本机多视角重建（没有激光雷达的手机用；见 MVSEngine.swift）用到的照片和相机。
///
/// 这一组文件只用系统框架、不碰 App 里别的东西，Mac 上也能编（tools/photo/mvstest.swift 拿真照片在 Mac 上跑同一份代码）。
enum MVS {
    struct Failure: Error, CustomStringConvertible {
        var why: String
        init(_ why: String) { self.why = why }
        var description: String { why }
    }

    /// 一张照片的相机：ARKit 的约定（相机看 -Z，y 朝上），像素 v 朝下。位置、朝向会被「对齐相机」改准。
    struct Camera {
        /// 相机到世界的旋转。
        var r: simd_double3x3
        /// 相机在世界里的位置。
        var c: SIMD3<Double>
        var fx: Double, fy: Double, cx: Double, cy: Double
        var w: Int, h: Int

        /// 世界点 → 相机坐标。
        @inline(__always) func local(_ p: SIMD3<Double>) -> SIMD3<Double> { r.transpose * (p - c) }
        /// 世界点 → 像素和深度（沿光轴，看得见的是正的）。
        @inline(__always) func project(_ p: SIMD3<Double>) -> (u: Double, v: Double, z: Double) {
            let q = local(p)
            let z = -q.z
            return (cx + fx * q.x / z, cy - fy * q.y / z, z)
        }
        /// 像素 → 世界里的视线方向（光轴分量是 1：乘上深度就是点）。
        @inline(__always) func ray(_ u: Double, _ v: Double) -> SIMD3<Double> {
            r * SIMD3((u - cx) / fx, -(v - cy) / fy, -1)
        }
        /// 看的方向（光轴，世界里）。
        var forward: SIMD3<Double> { -r.columns.2 }

        /// 缩放到另一个分辨率（像素中心对齐）。
        func scaled(_ s: Double) -> Camera {
            var o = self
            o.fx = fx * s; o.fy = fy * s
            o.cx = (cx + 0.5) * s - 0.5; o.cy = (cy + 0.5) * s - 0.5
            o.w = Int((Double(w) * s).rounded()); o.h = Int((Double(h) * s).rounded())
            return o
        }
    }

    /// 一张单通道的图（亮度 0…1）。
    struct Gray {
        var w: Int, h: Int
        var px: [Float]
        init(w: Int, h: Int, px: [Float]) { self.w = w; self.h = h; self.px = px }
        init(w: Int, h: Int) { self.init(w: w, h: h, px: [Float](repeating: 0, count: w * h)) }
        @inline(__always) subscript(x: Int, y: Int) -> Float { px[y * w + x] }
        /// 双线性取样（出界的夹到边上）。
        @inline(__always) func sample(_ x: Float, _ y: Float) -> Float {
            let xf = min(max(x, 0), Float(w - 1) - 0.001), yf = min(max(y, 0), Float(h - 1) - 0.001)
            let x0 = Int(xf), y0 = Int(yf)
            let ax = xf - Float(x0), ay = yf - Float(y0)
            let i = y0 * w + x0
            let a = px[i], b = px[i + 1], c = px[i + w], d = px[i + w + 1]
            return (a + (b - a) * ax) + ((c + (d - c) * ax) - (a + (b - a) * ax)) * ay
        }
    }

    /// 8 位亮度图（照片存成这个省内存：1536 的一张 1.7 MB，浮点要 7 MB）。
    struct Gray8 {
        var w: Int, h: Int
        var px: [UInt8]
        func float() -> Gray {
            var g = [Float](repeating: 0, count: px.count)
            for i in 0..<px.count { g[i] = Float(px[i]) * (1 / 255) }
            return Gray(w: w, h: h, px: g)
        }
    }

    /// 一张照片：相机、亮度图（找特征点、对齐、深度图用；用完可以扔掉 `px`，只留尺寸）、
    /// 一张小彩图（抠图、挑贴图照片用）。贴图要的原图到时候再从文件解码（`decodeRGBA`），一次一张。
    struct View {
        var index: Int
        var file: URL
        var cam: Camera
        /// ARKit 记的原始相机（对齐前），对齐时当先验。
        var prior: Camera
        var gray: Gray8
        /// 小彩图 RGBA8，长边 `smallSide`。
        var small: [UInt8]
        var sw: Int, sh: Int
    }
    static let smallSide = 512

    /// 任务目录里记的场景（和 PhotoEngine 的一样）。
    struct Scene {
        var tableY: Double
        var lo: SIMD3<Double>
        var hi: SIMD3<Double>
        var scale: Double
        /// 主物件底面中心（桌面上）。
        var focus: SIMD3<Double>
        var center: SIMD3<Double> { (lo + hi) / 2 }
        var diag: Double { simd_length(hi - lo) }
    }

    private static func json(_ url: URL) -> [String: Any]? { (try? Data(contentsOf: url)).flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } }
    private static func num(_ v: Any?) -> Double { (v as? NSNumber)?.doubleValue ?? 0 }
    private static func vec(_ v: Any?) -> SIMD3<Double> {
        let a = (v as? [Any] ?? []).map { num($0) }
        return a.count == 3 ? SIMD3(a[0], a[1], a[2]) : .zero
    }

    static func readScene(_ job: URL) -> Scene? {
        guard let meta = json(job.appendingPathComponent("meta.json")) else { return nil }
        let lo = vec(meta["lo"]), hi = vec(meta["hi"]), ty = num(meta["tableY"])
        let focus = meta["focus"] != nil ? vec(meta["focus"]) : SIMD3((lo.x + hi.x) / 2, ty, (lo.z + hi.z) / 2)
        return Scene(tableY: ty, lo: lo, hi: hi, scale: max(num(meta["scale"]), 0.1), focus: focus)
    }

    /// 读任务目录里的照片：p<编号>.jpg + p<编号>.json。照片缩到长边 `side`。`count` > 0 时隔张取到这么多张。
    static func readViews(_ job: URL, side: Int, count: Int = 0) -> [View] {
        var items: [(index: Int, file: URL, cam: Camera)] = []
        for name in (try? FileManager.default.contentsOfDirectory(atPath: job.path)) ?? [] where name.hasPrefix("p") && name.hasSuffix(".json") {
            guard let index = Int(name.dropFirst().dropLast(5)), let p = json(job.appendingPathComponent(name)) else { continue }
            let m = (p["cam"] as? [Any] ?? []).map { num($0) }
            let file = job.appendingPathComponent("p\(index).jpg")
            guard m.count == 16, FileManager.default.fileExists(atPath: file.path) else { continue }
            // 列主序的 4×4（相机到世界）。
            let r = simd_double3x3(columns: (SIMD3(m[0], m[1], m[2]), SIMD3(m[4], m[5], m[6]), SIMD3(m[8], m[9], m[10])))
            let cam = Camera(r: orthonormalized(r), c: SIMD3(m[12], m[13], m[14]), fx: num(p["fx"]), fy: num(p["fy"]), cx: num(p["cx"]), cy: num(p["cy"]),
                             w: Int(num(p["w"])), h: Int(num(p["h"])))
            items.append((index, file, cam))
        }
        items.sort { $0.index < $1.index }
        if count > 0, items.count > count {
            let step = Double(items.count) / Double(count)
            items = (0..<count).map { items[Int(Double($0) * step)] }
        }
        var views = [View?](repeating: nil, count: items.count)
        let lock = NSLock()
        DispatchQueue.concurrentPerform(iterations: items.count) { k in
            let it = items[k]
            guard let (rgba, w, h) = decodeRGBA(it.file, side: side) else { return }
            var g = [UInt8](repeating: 0, count: w * h)
            rgba.withUnsafeBufferPointer { p in
                for i in 0..<(w * h) {
                    g[i] = UInt8(min(255, (0.299 * Float(p[i * 4]) + 0.587 * Float(p[i * 4 + 1]) + 0.114 * Float(p[i * 4 + 2])).rounded()))
                }
            }
            let (small, sw, sh) = downscale(rgba, w, h, side: smallSide)
            let cam = it.cam.scaled(Double(w) / Double(it.cam.w))
            let v = View(index: it.index, file: it.file, cam: cam, prior: cam, gray: Gray8(w: w, h: h, px: g), small: small, sw: sw, sh: sh)
            lock.lock(); views[k] = v; lock.unlock()
        }
        return views.compactMap { $0 }
    }

    static func orthonormalized(_ m: simd_double3x3) -> simd_double3x3 {
        let x = simd_normalize(m.columns.0)
        var y = m.columns.1 - simd_dot(m.columns.1, x) * x
        y = simd_normalize(y)
        return simd_double3x3(columns: (x, y, simd_cross(x, y)))
    }

    /// 解码 + 缩小到长边 `side`：RGBA8。
    static func decodeRGBA(_ file: URL, side: Int) -> ([UInt8], Int, Int)? {
        guard let src = CGImageSourceCreateWithURL(file as CFURL, nil) else { return nil }
        let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any]
        let w0 = (props?[kCGImagePropertyPixelWidth] as? Int) ?? 0, h0 = (props?[kCGImagePropertyPixelHeight] as? Int) ?? 0
        let image: CGImage?
        if side > 0, max(w0, h0) > side {
            let opt: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: side, kCGImageSourceCreateThumbnailWithTransform: false]
            image = CGImageSourceCreateThumbnailAtIndex(src, 0, opt as CFDictionary)
        } else {
            image = CGImageSourceCreateImageAtIndex(src, 0, nil)
        }
        guard let img = image else { return nil }
        return draw(img, img.width, img.height).map { ($0, img.width, img.height) }
    }

    private static func draw(_ img: CGImage, _ w: Int, _ h: Int) -> [UInt8]? {
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let ok = rgba.withUnsafeMutableBytes { buf -> Bool in
            guard let ctx = CGContext(data: buf.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                      space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
            ctx.interpolationQuality = .high
            ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        return ok ? rgba : nil
    }

    /// RGBA 缩到长边 `side`。
    static func downscale(_ rgba: [UInt8], _ w: Int, _ h: Int, side: Int) -> ([UInt8], Int, Int) {
        let s = Double(side) / Double(max(w, h))
        if s >= 1 { return (rgba, w, h) }
        let sw = max(1, Int((Double(w) * s).rounded())), sh = max(1, Int((Double(h) * s).rounded()))
        guard let img = cgImage(rgba, w, h), let out = draw(img, sw, sh) else { return (rgba, w, h) }
        return (out, sw, sh)
    }

    // MARK: 小工具

    /// 旋转向量 → 旋转矩阵（Rodrigues）。
    static func rotation(_ w: SIMD3<Double>) -> simd_double3x3 {
        let t = simd_length(w)
        if t < 1e-12 { return matrix_identity_double3x3 }
        let k = w / t
        let K = simd_double3x3(columns: (SIMD3(0, k.z, -k.y), SIMD3(-k.z, 0, k.x), SIMD3(k.y, -k.x, 0)))
        return matrix_identity_double3x3 + sin(t) * K + (1 - cos(t)) * (K * K)
    }

    /// 两个旋转差多少度。
    static func angle(_ a: simd_double3x3, _ b: simd_double3x3) -> Double {
        let m = a.transpose * b
        let tr = m.columns.0.x + m.columns.1.y + m.columns.2.z
        return acos(min(max((tr - 1) / 2, -1), 1)) * 180 / .pi
    }
}
