import CoreGraphics
import Foundation
import ImageIO
import QuartzCore
import UniformTypeIdentifiers
import simd

extension Bitmap {
    /// 存成 PNG。`alpha` = 带不带透明度（不带的话一律不透明）。
    func pngData(alpha: Bool = false) -> Data? {
        let info = alpha ? CGImageAlphaInfo.last : CGImageAlphaInfo.noneSkipLast
        guard let provider = CGDataProvider(data: Data(px) as CFData),
              let img = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: info.rawValue),
                                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else { return nil }
        let out = NSMutableData()
        guard let dst = CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(dst, img, nil)
        return CGImageDestinationFinalize(dst) ? out as Data : nil
    }

    /// 存成 JPEG（不带透明度）。
    func jpegData(quality: Double) -> Data? {
        guard let provider = CGDataProvider(data: Data(px) as CFData),
              let img = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else { return nil }
        let out = NSMutableData()
        guard let dst = CGImageDestinationCreateWithData(out, UTType.jpeg.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(dst, img, [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        return CGImageDestinationFinalize(dst) ? out as Data : nil
    }

    /// 读一张图（PNG / JPEG），不要透明度。`side` 给了就缩放到这么大的方图。
    init?(image data: Data, side: Int? = nil) {
        guard let src = CGImageSourceCreateWithData(data as CFData, nil), let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
        let w = side ?? img.width, h = side ?? img.height
        guard w > 0, h > 0, w <= 4096, h <= 4096 else { return nil }
        var px = [UInt8](repeating: 255, count: w * h * 4)
        let ok = px.withUnsafeMutableBytes { raw -> Bool in
            guard let ctx = CGContext(data: raw.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                      space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            ctx.interpolationQuality = .high
            ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard ok else { return nil }
        self.init(w: w, h: h)
        self.px = px
        for i in 0..<w * h { self.px[i * 4 + 3] = 255 }
    }
}

/// 局域网里的一台电脑（tools/server/yidao_server.py）。连得上就让它把主物件精修一遍（见 Refine.swift）；
/// 连不上就全在手机上算，什么都不少。
/// 地址：启动参数 `-server 地址:端口[,地址:端口…]`；没给就读包里的 server.txt（tools/device.sh 装机时写的，一行一个）。
/// `-server off` = 不连。
actor Remote {
    static let shared = Remote()
    static let defaultPort = 8790

    static let hosts: [String] = {
        var text = Args.string("-server")
        if text == nil, let url = Bundle.main.url(forResource: "server", withExtension: "txt") { text = try? String(contentsOf: url, encoding: .utf8) }
        guard let text, text != "off" else { return [] }
        return text.split(whereSeparator: { $0 == "," || $0.isNewline }).map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty && !$0.hasPrefix("#") }
    }()

    private var base: URL?
    private var probed = false
    private let session: URLSession = {
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = 150
        c.waitsForConnectivity = false
        return URLSession(configuration: c)
    }()

    private static func url(_ host: String) -> URL? {
        URL(string: "http://" + (host.contains(":") ? host : "\(host):\(defaultPort)"))
    }

    /// 找一个连得上的地址（每个只等 2 秒，同时试，按填的顺序挑第一个通的）。
    func probe(force: Bool = false) async -> Bool {
        if probed && !force { return base != nil }
        probed = true
        base = nil
        let hosts = Self.hosts.compactMap(Self.url)
        guard !hosts.isEmpty else { return false }
        let session = self.session
        let alive = await withTaskGroup(of: (Int, Bool).self) { group -> [Bool] in
            for (i, u) in hosts.enumerated() {
                group.addTask {
                    var req = URLRequest(url: u.appendingPathComponent("health"))
                    req.timeoutInterval = 2
                    let ok = (try? await session.data(for: req)).map { ($0.1 as? HTTPURLResponse)?.statusCode == 200 } ?? false
                    return (i, ok)
                }
            }
            var out = [Bool](repeating: false, count: hosts.count)
            for await (i, ok) in group { out[i] = ok }
            return out
        }
        if let i = alive.firstIndex(of: true) { base = hosts[i] }
        log("电脑：" + (base.map { "连上了 \($0.host ?? "")" } ?? "连不上（\(Self.hosts.count) 个地址），只用本机的"))
        return base != nil
    }

    private func post(_ path: String, _ body: Data) async -> Data? {
        guard let base else { return nil }
        var req = URLRequest(url: base.appendingPathComponent(path))
        req.httpMethod = "POST"
        req.setValue("image/png", forHTTPHeaderField: "Content-Type")
        do {
            let (data, resp) = try await session.upload(for: req, from: body)
            guard (resp as? HTTPURLResponse)?.statusCode == 200 else {
                log("电脑：\(path) 出错：\(String(data: data.prefix(200), encoding: .utf8) ?? "")")
                return nil
            }
            return data
        } catch {
            log("电脑：\(path) 没通：\(error.localizedDescription)")
            return nil
        }
    }

    private func get(_ path: String) async -> Data? {
        guard let base else { return nil }
        var req = URLRequest(url: base.appendingPathComponent(path))
        req.timeoutInterval = 20
        guard let (data, resp) = try? await session.data(for: req), (resp as? HTTPURLResponse)?.statusCode == 200 else { return nil }
        return data
    }

    /// 要开始扫描了：叫电脑把精修的大模型先装进内存（闲久了会被放掉，现装要二十来秒；扫描的这半分钟正好够）。
    func warm() async {
        guard await probe(force: true) else { return }
        if let reply = await get("warm"), String(data: reply, encoding: .utf8) == "warming" { log("电脑：开始预热大模型") }
    }

    /// 精修第一步：照片传上去（`Refined.payload`，不带手机的模型），电脑马上开始生成。返回任务编号。
    func refineStart(_ payload: Data) async -> String? {
        let t0 = CACurrentMediaTime()
        guard let reply = await post("refine", payload),
              let id = (try? JSONSerialization.jsonObject(with: reply) as? [String: Any])?["id"] as? String else { return nil }
        log(String(format: "电脑：精修任务 %@ 交上去了（%.1f MB，传了 %.1f 秒）", id, Double(payload.count) / 1e6, CACurrentMediaTime() - t0))
        return id
    }

    /// 精修第二步：手机的模型建好了，补交上去，等电脑算完，拿回网格。`progress` 报电脑做到哪一步了。
    /// 电脑不肯用这次的结果（对不齐、生成失败）或者中途断了，返回 nil。
    func refineFinish(id: String, hull: Data, progress: @escaping @Sendable (String) -> Void) async -> Refined.Mesh? {
        guard await post("refine/\(id)/hull", hull) != nil else { return nil }
        let t0 = CACurrentMediaTime()
        var misses = 0
        var last = ""
        while CACurrentMediaTime() - t0 < 600 {
            try? await Task.sleep(nanoseconds: 1_000_000_000)
            if Task.isCancelled { return nil }
            guard let data = await get("refine/\(id)"), let st = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                misses += 1
                if misses >= 12 { log("电脑：精修中途连不上了"); return nil }
                continue
            }
            misses = 0
            let state = st["state"] as? String ?? "", stage = st["stage"] as? String ?? ""
            if stage != last { last = stage; progress(stage) }
            if state == "done" {
                guard let bin = await get("refine/\(id)/mesh"), let mesh = Refined.decode(bin) else { log("电脑：精修的网格没拿到"); return nil }
                log(String(format: "电脑：精修好了，%d 个三角形，交了模型之后等了 %.0f 秒。%@", mesh.tris.count, CACurrentMediaTime() - t0, st["note"] as? String ?? ""))
                return mesh
            }
            if state == "failed" {
                log("电脑：这次精修不用（\(st["note"] as? String ?? "")），还是用手机自己的模型")
                return nil
            }
        }
        log("电脑：精修等了 10 分钟还没好，不等了")
        return nil
    }

    /// 这个任务不要了。电脑上它已经算完（或者被新任务顶掉）的话什么也不会发生。
    func refineCancel(_ id: String) async {
        guard let base else { return }
        var req = URLRequest(url: base.appendingPathComponent("refine/\(id)/cancel"))
        req.httpMethod = "POST"
        req.timeoutInterval = 5
        let ok = (try? await session.upload(for: req, from: Data("x".utf8))).map { ($0.1 as? HTTPURLResponse)?.statusCode == 200 } ?? false
        if ok { log("电脑：精修任务 \(id) 叫停了") }
    }

    /// 俯视的桌面图（alpha = 0 的地方是洞）→ 补好的。
    func table(_ map: Bitmap) async -> Bitmap? {
        guard let png = map.pngData(alpha: true), let data = await post("table", png) else { return nil }
        return Bitmap(image: data, side: map.w)
    }
}
