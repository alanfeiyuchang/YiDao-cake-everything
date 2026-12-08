import CoreGraphics
import Foundation
import ImageIO
import simd
import Vision

/// 每张照片抠出主物件（系统的前景分割，和 Device.swift 里 SubjectMasks 用的是同一个），
/// 融合时用来「挖空」：一个体素在好几张照片里都落在背景上，它就不是东西的一部分。
/// 白纸巾、纯色杯子这种匹配不出深度的地方，靠轮廓也能有个形状。
extension MVS {
    /// 抠图的值：1 = 主物件，0 = 背景，255 = 这张没认出（不参加）。
    static let maskUnknown: UInt8 = 255

    /// 每张照片一张 w×h 的抠图（和深度图一样大，相机是 `cams`）。
    static func masks(_ views: [View], cams: [Camera], scene: Scene, w: Int, h: Int, say: (String) -> Void) -> [[UInt8]] {
        let t0 = Date()
        var out = [[UInt8]](repeating: [UInt8](repeating: maskUnknown, count: w * h), count: views.count)
        let lock = NSLock()
        var found = 0
        // 主物件身上的几个点：底面中心往上 15%、40%、65% 的高度。抠图里落在这几个点上的那块就是它。
        let height = max(scene.hi.y - scene.tableY, 0.02)
        let probes = [0.15, 0.4, 0.65].map { SIMD3(scene.focus.x, scene.tableY + height * $0, scene.focus.z) }
        DispatchQueue.concurrentPerform(iterations: views.count) { k in
            guard let m = mask(views[k], cam: cams[k], probes: probes, w: w, h: h) else { return }
            lock.lock(); out[k] = m; found += 1; lock.unlock()
        }
        say(String(format: "抠图：%d/%d 张认出了主物件（%.1f 秒）", found, views.count, Date().timeIntervalSince(t0)))
        return out
    }

    private static func mask(_ v: View, cam: Camera, probes: [SIMD3<Double>], w: Int, h: Int) -> [UInt8]? {
        guard let cg = cgImage(v.small, v.sw, v.sh) else { return nil }
        // 照片是传感器方向的，告诉 Vision 哪边朝上（世界的「上」投到图里的方向）。
        let d = cam.r.transpose * SIMD3<Double>(0, 1, 0)
        let ux = d.x, uy = -d.y
        let orientation: CGImagePropertyOrientation
        if abs(ux) > abs(uy) { orientation = ux < 0 ? .right : .left } else { orientation = uy < 0 ? .up : .down }
        let request = VNGenerateForegroundInstanceMaskRequest()
        let handler = VNImageRequestHandler(cgImage: cg, orientation: orientation)
        guard (try? handler.perform([request])) != nil, let obs = request.results?.first else { return nil }
        let pb = obs.instanceMask
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb)?.assumingMemoryBound(to: UInt8.self) else { return nil }
        let mw = CVPixelBufferGetWidth(pb), mh = CVPixelBufferGetHeight(pb), rowBytes = CVPixelBufferGetBytesPerRow(pb)
        func label(_ u: Double, _ vv: Double) -> UInt8 {
            let fu = (u + 0.5) / Double(w), fv = (vv + 0.5) / Double(h)
            let mx: Double, my: Double
            switch orientation {
            case .right: mx = 1 - fv; my = fu
            case .down: mx = 1 - fu; my = 1 - fv
            case .left: mx = fv; my = 1 - fu
            default: mx = fu; my = fv
            }
            let x = min(mw - 1, max(0, Int(mx * Double(mw)))), y = min(mh - 1, max(0, Int(my * Double(mh))))
            return base[y * rowBytes + x]
        }
        // 哪几块是主物件：探针点投到图上，周围一小圈里出现的标签。
        let c = cam.scaled(Double(w) / Double(cam.w))
        var keep = Set<UInt8>()
        for p in probes {
            let q = c.project(p)
            guard q.z > 0, q.u >= 0, q.v >= 0, q.u < Double(w), q.v < Double(h) else { continue }
            for dy in stride(from: -4.0, through: 4.0, by: 2.0) {
                for dx in stride(from: -4.0, through: 4.0, by: 2.0) {
                    let l = label(q.u + dx, q.v + dy)
                    if l > 0 { keep.insert(l) }
                }
            }
        }
        if keep.isEmpty { return nil }
        var m = [UInt8](repeating: 0, count: w * h)
        for y in 0..<h { for x in 0..<w where keep.contains(label(Double(x), Double(y))) { m[y * w + x] = 1 } }
        // 往外放宽一圈（抠图边缘不准，宁可多留一点）。
        // 只放宽一两个像素：放多了物体脚下会留一圈桌面（马克杯底多出 3～4 毫米的「裙边」，进 App 切掉桌面后成一圈白边）。
        let r = max(1, w / 250)
        var grown = m
        for pass in 0..<2 {
            let src = grown
            for y in 0..<h {
                for x in 0..<w where src[y * w + x] == 1 {
                    for d in 1...r {
                        if pass == 0 {
                            if x - d >= 0 { grown[y * w + x - d] = 1 }
                            if x + d < w { grown[y * w + x + d] = 1 }
                        } else {
                            if y - d >= 0 { grown[(y - d) * w + x] = 1 }
                            if y + d < h { grown[(y + d) * w + x] = 1 }
                        }
                    }
                }
            }
        }
        return grown
    }

    static func cgImage(_ rgba: [UInt8], _ w: Int, _ h: Int) -> CGImage? {
        guard let provider = CGDataProvider(data: Data(rgba) as CFData) else { return nil }
        return CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue), provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }

    /// 按抠图挖空 / 填实（在 fuse 之后、fillUnseen 之前用）。只管桌面以上（桌面本身在抠图里是背景）。
    /// - 好几张照片里落在背景上（至少 2 张、且占抠出来的照片的 `carve` 比例）：挖空。飘着的碎渣、背景配错的深度都这样没了。
    /// - 没真深度、但所有抠出来的照片里都落在主物件上（且至少一半看到它的照片抠出来了）：填实。没纹理、配不出深度的地方靠这个。
    /// 抠图不一定每张都抠的同一样东西（远景抠出了整台笔记本、近景只抠了上面的手柄）：
    /// 要是挖空会削掉真深度看到的实心的 `maxLoss` 以上，就当抠图不可靠，整个不用。
    @discardableResult
    static func applyHull(_ g: inout Grid, tableY: Float, margin: Float, carve: Float = 0.25, maxLoss: Float = 0.35) -> Bool {
        guard let bg = g.hullBG, let fg = g.hullFG else { return false }
        let y0 = max(0, Int(((tableY + margin - g.origin.y) / g.voxel).rounded(.up)))
        guard y0 < g.ny else { return false }
        func carves(_ i: Int) -> Bool { let b = bg[i], n = b + fg[i]; return n >= 3 && b >= 2 && b >= carve * n }
        var solid = 0, lost = 0
        for z in 0..<g.nz { for y in y0..<g.ny { for x in 0..<g.nx {
            let i = g.index(x, y, z)
            // 只算至少一半抠图说是主物件的实心：背景墙、柜子这种大多数抠图都说是背景的（只在被主物件挡住的那几张里落在它身上），
            // 本来就该挖掉，不算「削掉」。
            if g.weight[i] >= 1 && g.tsdf[i] < 0 && fg[i] >= 2 && fg[i] >= bg[i] { solid += 1; if carves(i) { lost += 1 } }
        } } }
        let loss = Float(lost) / Float(max(solid, 1))
        if loss > maxLoss {
            g.hullNote = String(format: "抠图和深度对不上（按轮廓挖会削掉 %.0f%% 看到的实心），不用抠图", loss * 100)
            return false
        }
        var carved = 0, filled = 0
        for z in 0..<g.nz {
            for y in y0..<g.ny {
                for x in 0..<g.nx {
                    let i = g.index(x, y, z)
                    let b = bg[i], n = b + fg[i]
                    if n < 3 { continue }
                    if carves(i) {
                        if g.tsdf[i] <= 0 || g.weight[i] < 0.5 { carved += 1 }
                        g.tsdf[i] = 1
                        g.weight[i] = max(g.weight[i], 0.5)
                    } else if b <= 0.05 * n && n >= 0.5 * Float(g.nviews) * g.seen[i] && g.weight[i] < 1 {
                        g.tsdf[i] = -1
                        g.weight[i] = 0.5
                        filled += 1
                    }
                }
            }
        }
        g.hullNote = String(format: "轮廓挖空 %d 格、填实 %d 格（削掉看到的实心 %.1f%%）", carved, filled, loss * 100)
        return true
    }
}
