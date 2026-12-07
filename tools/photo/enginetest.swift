// 在 Mac 上跑手机本机用的那份照片建模代码（YiDao/PhotoEngine.swift），拿一次真扫描的任务目录验证它。
//   swiftc -O -parse-as-library YiDao/PhotoEngine.swift tools/photo/enginetest.swift -o tools/photo/enginetest
//   tools/photo/enginetest <任务目录> [side=2048] [count=0] [tag=-local] [load]
// 结果写成 <任务目录>/local<tag>.ydp（和 Mac 那条线的 result.ydp 同一个格式，能直接比）。
// `load` = 不重新建模，只把上次留下的 model<tag>.usdz 重新读一遍（改读文件那段代码时用）。
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import simd

@main
struct EngineTest {
    static func main() async {
        setvbuf(stdout, nil, _IOLBF, 0)
        let args = CommandLine.arguments
        guard args.count > 1 else { print("用法：enginetest <任务目录> [side=N] [count=N] [tag=-x] [load]"); exit(2) }
        let job = URL(fileURLWithPath: args[1], isDirectory: true)
        func option(_ name: String) -> String? { args.dropFirst(2).first { $0.hasPrefix(name + "=") }.map { String($0.dropFirst(name.count + 1)) } }
        var options = PhotoEngine.Options()
        options.tag = option("tag") ?? "-local"
        if options.tag == "-" { options.tag = "" }
        options.side = Int(option("side") ?? "") ?? 2048
        options.count = Int(option("count") ?? "") ?? 0
        let t0 = Date()
        print("这台机器能跑照片建模：\(PhotoEngine.supported)")
        do {
            if args.contains("load") {
                guard let data = try? Data(contentsOf: job.appendingPathComponent("align" + options.tag + ".json")),
                      let a = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                      let r = a["r"] as? [Double], let t = a["t"] as? [Double], let s = a["s"] as? Double else { print("没有上次的对齐结果"); exit(1) }
                let fit = PhotoEngine.Similarity(s: s, r: simd_quatd(ix: r[0], iy: r[1], iz: r[2], r: r[3]), t: SIMD3(t[0], t[1], t[2]))
                let m = try PhotoEngine.load(job.appendingPathComponent("model" + options.tag + ".usdz"), fit: fit)
                print("读出来 \(m.positions.count) 个顶点、\(m.tris.count) 个三角形，贴图 \(m.textureName) \(m.textureSize.0)×\(m.textureSize.1)")
                write(job.appendingPathComponent("local" + options.tag + ".ydp"), m.positions, m.tris, m.uvs, m.texture)
            } else {
                let out = try await PhotoEngine.run(job: job, options: options, say: { print("  " + $0) }, progress: { print(String(format: "[%.0f 秒] %@", Date().timeIntervalSince(t0), $0)) })
                print(out.note)
                write(job.appendingPathComponent("local" + options.tag + ".ydp"), out.positions, out.tris, out.uvs, out.texture)
            }
            print(String(format: "一共 %.1f 秒", Date().timeIntervalSince(t0)))
        } catch {
            print("没成：\(error)")
            exit(1)
        }
    }

    /// YDP1（格式见 YiDao/Photos.swift）。贴图转成 JPEG。
    static func write(_ url: URL, _ v: [SIMD3<Float>], _ tris: [SIMD3<Int32>], _ uvs: [SIMD2<Float>], _ texture: Data) {
        guard let src = CGImageSourceCreateWithData(texture as CFData, nil), let image = CGImageSourceCreateImageAtIndex(src, 0, nil) else { print("贴图读不出来"); exit(1) }
        let jpeg = NSMutableData()
        let dst = CGImageDestinationCreateWithData(jpeg, UTType.jpeg.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(dst, image, [kCGImageDestinationLossyCompressionQuality: 0.9] as CFDictionary)
        CGImageDestinationFinalize(dst)
        var out = Data("YDP1".utf8)
        func put<T>(_ x: T) { withUnsafeBytes(of: x) { out.append(contentsOf: $0) } }
        put(UInt32(v.count).littleEndian); put(UInt32(tris.count).littleEndian); put(UInt32(jpeg.length).littleEndian)
        for p in v { put(p.x); put(p.y); put(p.z) }
        for t in tris { put(t.x); put(t.y); put(t.z) }
        for u in uvs { put(u.x); put(u.y) }
        out.append(jpeg as Data)
        try? out.write(to: url)
        print("写了 \(url.lastPathComponent)（\(out.count / 1024) KB）")
    }
}
