import Foundation
import Metal
import simd

/// 每张照片一张深度图：PatchMatch 立体匹配（每个像素猜一个「小平面」= 深度 + 朝向，拿周围一小块去别的照片里比像不像；
/// 好的猜测传给邻居，再随机抖一抖找更好的）。在 GPU 上算（Metal，手机和 Mac 同一份）。
///
/// 相机在这里换成「x 右、y 下、z 朝前」的约定（OpenCV 那种），世界 → 相机：x_c = R·x_w + t。
extension MVS {
    struct DepthOptions {
        /// 深度图的长边（照片读进来是 1536）。Mac 上量过：512 和 768 精度一样，快 5 倍。
        var side = 512
        /// 2026-12-08 提速：5 张邻图 / 5 轮 / 几何 2 轮 → 4 / 3 / 1，三个物件和苹果比精度不变，深度这一步快约 40%。
        var sources = 4
        var iterations = 3
        /// 带几何一致性的第二轮迭代几次（0 = 不做）。
        var geomIterations = 1
        /// 一致性过滤：至少几张别的照片同意。
        var minAgree = 2
        /// 一致性过滤：深度差多少算对得上（相对）。
        var relDepth: Float = 0.008
        /// 深度图边缘往里收几圈（量过：收了反而更差，默认不收）。
        var erode = 0
    }

    struct DepthMaps {
        var w: Int, h: Int
        /// 所有照片的深度接在一起（第 k 张从 k×w×h 开始；沿光轴，米；0 = 没有，-1 = 一路看穿）。
        /// 直接放在 GPU 也能读的共享缓冲里，融合不用再拷一份。
        var depthBuf: MTLBuffer
        /// 法线，每像素 4 个有符号字节（x y z ×127，第 4 个不用；相机坐标 x 右 y 下 z 前）。
        var normalBuf: MTLBuffer
        var cams: [Camera]
        var count: Int { cams.count }
        var depthPtr: UnsafeMutablePointer<Float> { depthBuf.contents().bindMemory(to: Float.self, capacity: w * h * count) }
        func depth(_ k: Int) -> [Float] { Array(UnsafeBufferPointer(start: depthPtr + k * w * h, count: w * h)) }
    }

    /// GPU 上用的相机（和 Metal 里的结构体一一对应，按 16 字节对齐）。
    struct GPUCam {
        var K: simd_float3x3
        var Kinv: simd_float3x3
        var R: simd_float3x3
        var t: SIMD3<Float>
        var C: SIMD3<Float>
        var size: SIMD2<Float>
        var pad: SIMD2<Float> = .zero
    }

    static func gpuCam(_ c: Camera) -> GPUCam {
        // ARKit：相机到世界 r，相机看 -z、y 朝上。换成 y 下、z 前：flip = diag(1,-1,-1)。
        let flip = simd_double3x3(diagonal: SIMD3(1, -1, -1))
        let R = flip * c.r.transpose
        let t = -(R * c.c)
        let K = simd_double3x3(rows: [SIMD3(c.fx, 0, c.cx), SIMD3(0, c.fy, c.cy), SIMD3(0, 0, 1)])
        func f(_ m: simd_double3x3) -> simd_float3x3 { simd_float3x3(columns: (SIMD3<Float>(m.columns.0), SIMD3<Float>(m.columns.1), SIMD3<Float>(m.columns.2))) }
        return GPUCam(K: f(K), Kinv: f(K.inverse), R: f(R), t: SIMD3<Float>(t), C: SIMD3<Float>(c.c), size: SIMD2(Float(c.w), Float(c.h)))
    }

    /// 给每张照片挑参照照片：看到的共同点多、夹角适中（太小定不准深度，太大长得不像）。
    static func sources(_ views: [View], tracks: [Track], scene: Scene, count: Int) -> [[Int]] {
        let n = views.count
        var shared = [[Int]](repeating: [Int](repeating: 0, count: n), count: n)
        for t in tracks {
            for a in t.obs { for b in t.obs where a.view != b.view { shared[a.view][b.view] += 1 } }
        }
        let x = scene.center
        return (0..<n).map { r in
            var cand: [(Double, Int)] = []
            for s in 0..<n where s != r {
                let a = simd_normalize(views[r].cam.c - x), b = simd_normalize(views[s].cam.c - x)
                let ang = acos(min(max(simd_dot(a, b), -1), 1)) * 180 / .pi
                if ang < 3 || ang > 55 { continue }
                // 夹角 10°～30° 最好
                let fa = ang < 10 ? ang / 10 : ang > 30 ? max(0, 1 - (ang - 30) / 25) : 1
                let ratio = simd_length(views[r].cam.c - x) / simd_length(views[s].cam.c - x)
                let fd = ratio > 1 ? 1 / ratio : ratio
                let score = (Double(shared[r][s]) + 5) * fa * fd
                if score > 0 { cand.append((score, s)) }
            }
            cand.sort { $0.0 > $1.0 }
            return cand.prefix(count).map { $0.1 }
        }
    }

    final class GPU {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let lib: MTLLibrary
        private var pipes: [String: MTLComputePipelineState] = [:]
        init() throws {
            guard let d = MTLCreateSystemDefaultDevice(), let q = d.makeCommandQueue() else { throw Failure("没有 GPU") }
            device = d; queue = q
            do { lib = try d.makeLibrary(source: MVS.metalSource, options: nil) } catch { throw Failure("GPU 程序编不过：\(error)") }
        }
        func pipe(_ name: String) throws -> MTLComputePipelineState {
            if let p = pipes[name] { return p }
            guard let f = lib.makeFunction(name: name) else { throw Failure("没有 \(name)") }
            let p = try device.makeComputePipelineState(function: f)
            pipes[name] = p
            return p
        }
        /// 交一个命令缓冲区并等它跑完。App 在后台时系统不让用 GPU（没有后台 GPU 的权限）：先等回到前台再交；
        /// 交的那一下刚好切走、被拒了，等回前台重交一次（每次交的活都是从头算的，重来不会算重）。
        func run(_ encode: (MTLCommandBuffer) throws -> Void) throws {
            for attempt in 0..<4 {
                MVS.waitForeground?()
                guard let cb = queue.makeCommandBuffer() else { throw Failure("GPU 起不来") }
                try encode(cb)
                cb.commit()
                cb.waitUntilCompleted()
                guard let e = cb.error else { return }
                if attempt < 3, MVS.waitForeground != nil { MVS.log?("GPU 这一步被拒了（\(e.localizedDescription)），等回到前台重来"); continue }
                throw Failure("GPU 出错：\(e)")
            }
        }
        func dispatch(_ enc: MTLComputeCommandEncoder, _ p: MTLComputePipelineState, _ w: Int, _ h: Int, _ d: Int = 1) {
            enc.setComputePipelineState(p)
            let tw = p.threadExecutionWidth, th = max(1, p.maxTotalThreadsPerThreadgroup / tw / (d > 1 ? 4 : 1))
            enc.dispatchThreads(MTLSize(width: w, height: h, depth: d), threadsPerThreadgroup: MTLSize(width: tw, height: min(th, 8), depth: 1))
        }
    }

    /// 所有照片的深度图（已经过一致性过滤）。
    static func depthMaps(_ views: [View], tracks: [Track], scene: Scene, options: DepthOptions, gpu: GPU,
                          say: (String) -> Void, progress: (Double) -> Void) throws -> DepthMaps {
        let t0 = Date()
        let n = views.count
        let s0 = Double(options.side) / Double(max(views[0].gray.w, views[0].gray.h))
        let cams = views.map { $0.cam.scaled(s0) }
        let w = cams[0].w, h = cams[0].h
        // 照片缩到深度图大小，放进一个纹理数组（每像素一字节）。
        let td = MTLTextureDescriptor()
        td.textureType = .type2DArray
        td.pixelFormat = .r8Unorm
        td.width = w; td.height = h; td.arrayLength = n
        td.usage = [.shaderRead]
        td.storageMode = .shared
        guard let images = gpu.device.makeTexture(descriptor: td) else { throw Failure("显存不够") }
        for (k, v) in views.enumerated() {
            let small = resample(v.gray.float(), w, h)
            images.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, slice: k, withBytes: small, bytesPerRow: w, bytesPerImage: w * h)
        }
        let gcams = cams.map { gpuCam($0) }
        guard let camBuf = gpu.device.makeBuffer(bytes: gcams, length: MemoryLayout<GPUCam>.stride * n, options: .storageModeShared) else { throw Failure("显存不够") }
        let srcs = sources(views, tracks: tracks, scene: scene, count: options.sources)
        let npx = w * h
        // 所有照片的平面（法线 + 深度）和代价，过滤要用别的照片的深度。
        guard let planes = gpu.device.makeBuffer(length: npx * n * 16, options: .storageModeShared),
              let costs = gpu.device.makeBuffer(length: npx * n * 4, options: .storageModeShared),
              let filtered = gpu.device.makeBuffer(length: npx * n * 4, options: .storageModeShared) else { throw Failure("显存不够") }
        var params = PMParams()
        params.width = UInt32(w); params.height = UInt32(h)
        params.lo = SIMD3<Float>(scene.lo); params.hi = SIMD3<Float>(scene.hi)
        let pInit = try gpu.pipe("pm_init"), pStep = try gpu.pipe("pm_step"), pFilter = try gpu.pipe("pm_filter")
        params.npx = UInt32(npx)
        // 第二遍（带几何一致）直接读所有照片当前的平面：排在前面的照片已经是第二遍的结果，
        // 省掉一整份平面的拷贝（89 张 512 的就是 280 MB）。
        let prev = planes
        let passes = options.geomIterations > 0 ? 2 : 1
        for pass in 0..<passes {
            params.geom = UInt32(pass)
            let iters = pass == 0 ? options.iterations : options.geomIterations
            for r in 0..<n {
                params.ref = UInt32(r)
                params.nsrc = UInt32(srcs[r].count)
                withUnsafeMutableBytes(of: &params.src) { b in
                    let p = b.bindMemory(to: UInt32.self)
                    for k in 0..<8 { p[k] = k < srcs[r].count ? UInt32(srcs[r][k]) : 0 }
                }
                try gpu.run { cb in
                guard let enc = cb.makeComputeCommandEncoder() else { throw Failure("GPU 起不来") }
                enc.setTexture(images, index: 0)
                enc.setBuffer(camBuf, offset: 0, index: 0)
                enc.setBuffer(planes, offset: npx * 16 * r, index: 2)
                enc.setBuffer(costs, offset: npx * 4 * r, index: 3)
                enc.setBuffer(prev, offset: 0, index: 4)
                params.seed = UInt32(r * 7919 + 17 + pass * 99991)
                enc.setBytes(&params, length: MemoryLayout<PMParams>.stride, index: 1)
                gpu.dispatch(enc, pInit, w, h)
                for it in 0..<iters {
                    for color in 0..<2 {
                        params.color = UInt32(color)
                        params.iteration = UInt32(pass == 0 ? it : it + 3)
                        params.seed = UInt32(r * 7919 + it * 131 + color * 7 + 1 + pass * 99991)
                        enc.setBytes(&params, length: MemoryLayout<PMParams>.stride, index: 1)
                        gpu.dispatch(enc, pStep, (w + 1) / 2, h)
                    }
                }
                enc.endEncoding()
                }
                progress((Double(pass) + Double(r + 1) / Double(n)) / Double(passes) * 0.9)
            }
            say(String(format: "  第 %d 遍匹配 %.1f 秒", pass + 1, Date().timeIntervalSince(t0)))
        }
        params.costMax = passes == 2 ? 0.8 : 0.5
        let tMatch = Date().timeIntervalSince(t0)
        // 一致性过滤：每张深度图的点拿去别的照片的深度图里核对。
        for r in 0..<n {
            params.ref = UInt32(r)
            params.nsrc = UInt32(srcs[r].count)
            params.minAgree = UInt32(options.minAgree)
            params.relDepth = options.relDepth
            withUnsafeMutableBytes(of: &params.src) { b in
                let p = b.bindMemory(to: UInt32.self)
                for k in 0..<8 { p[k] = k < srcs[r].count ? UInt32(srcs[r][k]) : 0 }
            }
            try gpu.run { cb in
            guard let enc = cb.makeComputeCommandEncoder() else { throw Failure("GPU 起不来") }
            enc.setBuffer(camBuf, offset: 0, index: 0)
            enc.setBytes(&params, length: MemoryLayout<PMParams>.stride, index: 1)
            enc.setBuffer(planes, offset: 0, index: 2)
            enc.setBuffer(costs, offset: 0, index: 3)
            enc.setBuffer(filtered, offset: npx * 4 * r, index: 4)
            gpu.dispatch(enc, pFilter, w, h)
            enc.endEncoding()
            }
        }
        progress(1)
        guard let normalBuf = gpu.device.makeBuffer(length: npx * n * 4, options: .storageModeShared) else { throw Failure("显存不够") }
        var kept = 0, total = 0
        let depth = filtered.contents().bindMemory(to: Float.self, capacity: npx * n)
        let normal = normalBuf.contents().bindMemory(to: SIMD4<Int8>.self, capacity: npx * n)
        let pp = planes.contents().bindMemory(to: SIMD4<Float>.self, capacity: npx * n)
        for r in 0..<n {
            let base = npx * r
            // 深度图的边往里收一圈：物体轮廓边上的窗口一半是物体、一半是背景，深度最不可信。
            if options.erode > 0 {
                for _ in 0..<options.erode {
                    let src = Array(UnsafeBufferPointer(start: depth + base, count: npx))
                    for y in 1..<(h - 1) {
                        for x in 1..<(w - 1) {
                            let i = y * w + x
                            let c = src[i]
                            if c <= 0 { continue }
                            for j in [i - 1, i + 1, i - w, i + w] where src[j] <= 0 || abs(src[j] - c) > 0.02 * c { depth[base + i] = 0; break }
                        }
                    }
                }
            }
            for i in 0..<npx {
                let p = pp[base + i]
                normal[base + i] = SIMD4<Int8>(Int8(clamping: Int((p.x * 127).rounded())), Int8(clamping: Int((p.y * 127).rounded())), Int8(clamping: Int((p.z * 127).rounded())), 0)
                if p.w > 0 { total += 1 }
                if depth[base + i] > 0 { kept += 1 }
            }
        }
        say(String(format: "深度图：%d 张 %d×%d，匹配 %.1f 秒，过滤后留下 %.0f%% 的点（%.1f 秒）", n, w, h, tMatch, Double(kept) * 100 / Double(max(total, 1)), Date().timeIntervalSince(t0)))
        return DepthMaps(w: w, h: h, depthBuf: filtered, normalBuf: normalBuf, cams: cams)
    }

    /// 和 Metal 里的 PMParams 一致。
    struct PMParams {
        var width: UInt32 = 0, height: UInt32 = 0, ref: UInt32 = 0, nsrc: UInt32 = 0
        var src: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32) = (0, 0, 0, 0, 0, 0, 0, 0)
        var color: UInt32 = 0, iteration: UInt32 = 0, seed: UInt32 = 0, minAgree: UInt32 = 2
        var geom: UInt32 = 0
        var costMax: Float = 0.5
        var npx: UInt32 = 0
        var relDepth: Float = 0.004
        var lo: SIMD3<Float> = .zero
        var hi: SIMD3<Float> = .zero
    }

    /// 缩到 w×h（面积平均），转成一字节。
    static func resample(_ g: Gray, _ w: Int, _ h: Int) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: w * h)
        let sx = Float(g.w) / Float(w), sy = Float(g.h) / Float(h)
        for y in 0..<h {
            for x in 0..<w {
                let x0 = Int(Float(x) * sx), x1 = max(x0 + 1, Int(Float(x + 1) * sx)), y0 = Int(Float(y) * sy), y1 = max(y0 + 1, Int(Float(y + 1) * sy))
                var s: Float = 0
                for yy in y0..<min(y1, g.h) { for xx in x0..<min(x1, g.w) { s += g.px[yy * g.w + xx] } }
                s /= Float((min(y1, g.h) - y0) * (min(x1, g.w) - x0))
                out[y * w + x] = UInt8(min(max(s * 255 + 0.5, 0), 255))
            }
        }
        return out
    }
}
