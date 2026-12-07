import Foundation
import simd

/// 精修：手机自己雕出来的模型只有轮廓（杯口凹不下去、浮雕出不来）。局域网里有电脑的话，把照片和这个模型传过去，
/// 电脑上的大模型照一张照片生成细节，再和这个轮廓取交集（见 tools/server/refine.py），回来一个更细的网格。
/// 贴图、切、物理还是手机自己做；电脑连不上、或者电脑觉得结果不可信，就一直用手机自己的模型。
enum Refined {
    struct Mesh {
        var positions: [V3]
        var tris: [SIMD3<Int32>]
    }

    /// 方盒子一类的东西（大平面占表面的比例超过这个数）手机压平之后已经很准，大模型反而会把棱角做圆，不送。
    static let flatLimit: Float = Args.float("-refineFlat") ?? 0.6

    static var enabled: Bool { !Remote.hosts.isEmpty && !Args.flag("-noRefine") }

    // MARK: 上传的包

    /// 一个包 = "YDR1" + 若干条 [名字长度 u32][名字][数据长度 u32][数据]（小端）。
    /// 里面有：meta.json（相机、桌面高度、物体范围）、每张照片 kfN.jpg + kfN.mask（前景，压缩过），
    /// 有特写的再加 kfN.detail.jpg + kfN.detail.mask；`hull` 给了的话还有 hull.bin（手机的模型）。
    ///
    /// 平时不带 `hull`：照片一对齐完就先传上去（这时手机自己的模型还没建），电脑那边先开始生成，
    /// 等手机建完再用 `Remote.refineFinish` 把模型补交上去——生成和手机建模同时进行，省掉十几二十秒。
    static func payload(kfs: [Keyframe], tableY: Float, focus: V3, box: (lo: V3, hi: V3), id: Int = -1, hull: Mesh? = nil) -> Data {
        struct Part { var jpg = Data(); var mask = Data(); var detail = Data(); var detailMask = Data() }
        var parts = [Part](repeating: Part(), count: kfs.count)
        parts.withUnsafeMutableBufferPointer { bp in
            let b = bp
            DispatchQueue.concurrentPerform(iterations: kfs.count) { i in
                let kf = kfs[i]
                var p = Part()
                var bmp = Bitmap(w: kf.w, h: kf.h)
                bmp.px = kf.rgba
                p.jpg = bmp.jpegData(quality: 0.7) ?? Data()      // 整张的只用来对轮廓、认朝向，不用太清楚
                p.mask = deflate(kf.mask)
                // 特写电脑只用一张（它挑中的那张照片的），相邻两张照片角度差不多，隔一张带一张就够它挑了，包小一半。
                if let d = kf.detail, i % 2 == 0 || kfs.count < 24 {
                    var db = Bitmap(w: d.w, h: d.h)
                    db.px = d.rgba
                    p.detail = db.jpegData(quality: 0.85) ?? Data()   // 特写是给大模型看的
                    if !d.mask.isEmpty { p.detailMask = deflate(d.mask) }
                }
                b[i] = p
            }
        }
        var frames: [[String: Any]] = []
        for (i, kf) in kfs.enumerated() {
            let c = kf.lens.cam
            var f: [String: Any] = [
                "cam": (0..<4).flatMap { col in (0..<4).map { Double(c[col][$0]) } },
                "fx": Double(kf.lens.fx), "fy": Double(kf.lens.fy), "cx": Double(kf.lens.cx), "cy": Double(kf.lens.cy),
                "w": kf.w, "h": kf.h, "uiTurns": kf.uiTurns,
            ]
            if let d = kf.detail, !parts[i].detail.isEmpty {
                f["detail"] = [Double(d.x), Double(d.y), Double(d.k), Double(d.w), Double(d.h), parts[i].detailMask.isEmpty ? 0.0 : 1.0]
            }
            frames.append(f)
        }
        func arr(_ v: V3) -> [Double] { [Double(v.x), Double(v.y), Double(v.z)] }
        let meta: [String: Any] = [
            "tableY": Double(tableY), "focus": arr(focus),
            "object": ["id": id, "lo": arr(box.lo), "hi": arr(box.hi)],
            "frames": frames,
        ]
        var out = Data("YDR1".utf8)
        func u32(_ v: Int) -> Data { withUnsafeBytes(of: UInt32(v).littleEndian) { Data($0) } }
        func add(_ name: String, _ data: Data) {
            guard !data.isEmpty else { return }
            let n = Data(name.utf8)
            out.append(u32(n.count)); out.append(n)
            out.append(u32(data.count)); out.append(data)
        }
        add("meta.json", (try? JSONSerialization.data(withJSONObject: meta)) ?? Data())
        if let hull { add("hull.bin", encode(hull)) }
        for (i, p) in parts.enumerated() {
            add("kf\(i).jpg", p.jpg)
            add("kf\(i).mask", p.mask)
            add("kf\(i).detail.jpg", p.detail)
            add("kf\(i).detail.mask", p.detailMask)
        }
        return out
    }

    /// 带着手机模型的整包（调试 `-dumpRefine 路径` 用，可以拿去电脑上离线重跑）。
    static func payload(scene: SceneModel, model: ObjectModel) -> Data {
        let c = model.candidate
        return payload(kfs: scene.kfs, tableY: scene.region.y, focus: scene.region.center, box: (c.lo, c.hi), id: c.id, hull: hull(model))
    }

    static func hull(_ model: ObjectModel) -> Mesh { Mesh(positions: model.mesh.positions, tris: model.mesh.tris) }

    private static func deflate(_ bytes: [UInt8]) -> Data {
        guard !bytes.isEmpty else { return Data() }
        return (try? (Data(bytes) as NSData).compressed(using: .zlib) as Data) ?? Data()
    }

    // MARK: 网格的二进制格式：[顶点数 u32][三角形数 u32][xyz float32…][abc int32…]，小端

    static func encode(_ m: Mesh) -> Data {
        var out = Data()
        withUnsafeBytes(of: UInt32(m.positions.count).littleEndian) { out.append(contentsOf: $0) }
        withUnsafeBytes(of: UInt32(m.tris.count).littleEndian) { out.append(contentsOf: $0) }
        var flat = [Float]()
        flat.reserveCapacity(m.positions.count * 3)
        for p in m.positions { flat.append(p.x); flat.append(p.y); flat.append(p.z) }
        flat.withUnsafeBytes { out.append(contentsOf: $0) }
        var idx = [Int32]()
        idx.reserveCapacity(m.tris.count * 3)
        for t in m.tris { idx.append(t.x); idx.append(t.y); idx.append(t.z) }
        idx.withUnsafeBytes { out.append(contentsOf: $0) }
        return out
    }

    static func decode(_ data: Data) -> Mesh? {
        guard data.count >= 8 else { return nil }
        return data.withUnsafeBytes { raw -> Mesh? in
            let nv = Int(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: 0, as: UInt32.self)))
            let nt = Int(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: 4, as: UInt32.self)))
            guard nv >= 4, nt >= 4, nv < 2_000_000, nt < 4_000_000, raw.count == 8 + nv * 12 + nt * 12 else { return nil }
            var m = Mesh(positions: [], tris: [])
            m.positions.reserveCapacity(nv)
            m.tris.reserveCapacity(nt)
            for i in 0..<nv {
                let o = 8 + i * 12
                let p = V3(raw.loadUnaligned(fromByteOffset: o, as: Float.self), raw.loadUnaligned(fromByteOffset: o + 4, as: Float.self),
                           raw.loadUnaligned(fromByteOffset: o + 8, as: Float.self))
                guard p.x.isFinite, p.y.isFinite, p.z.isFinite else { return nil }
                m.positions.append(p)
            }
            let base = 8 + nv * 12
            for i in 0..<nt {
                let o = base + i * 12
                let t = SIMD3<Int32>(raw.loadUnaligned(fromByteOffset: o, as: Int32.self), raw.loadUnaligned(fromByteOffset: o + 4, as: Int32.self),
                                     raw.loadUnaligned(fromByteOffset: o + 8, as: Int32.self))
                guard t.x >= 0, t.y >= 0, t.z >= 0, t.x < nv, t.y < nv, t.z < nv else { return nil }
                m.tris.append(t)
            }
            return outward(m)
        }
    }

    /// 三角形一律朝外（体积算出来是负的说明全朝里，翻过来）。
    private static func outward(_ mesh: Mesh) -> Mesh {
        var m = mesh
        var probe = CutMesh()
        probe.positions = m.positions
        probe.tris = m.tris
        if probe.massProperties().volume < 0 { m.tris = m.tris.map { SIMD3($0.x, $0.z, $0.y) } }
        return m
    }

    // MARK: OBJ（调试：`-refinedMesh 路径` 直接换上一份现成的）

    static func parseOBJ(_ data: Data) -> Mesh? {
        var m = Mesh(positions: [], tris: [])
        guard let text = String(data: data, encoding: .utf8) else { return nil }
        text.enumerateLines { line, _ in
            if line.hasPrefix("v ") {
                let p = line.split(separator: " ").dropFirst().prefix(3).compactMap { Float($0) }
                if p.count == 3 { m.positions.append(V3(p[0], p[1], p[2])) }
            } else if line.hasPrefix("f ") {
                let f = line.split(separator: " ").dropFirst().compactMap { Int32($0.split(separator: "/")[0]) }
                if f.count >= 3 { for i in 1..<f.count - 1 { m.tris.append(SIMD3(f[0] - 1, f[i] - 1, f[i + 1] - 1)) } }
            }
        }
        let n = Int32(m.positions.count)
        guard n >= 4, m.tris.count >= 4, m.tris.allSatisfy({ $0.x >= 0 && $0.y >= 0 && $0.z >= 0 && $0.x < n && $0.y < n && $0.z < n }) else { return nil }
        return outward(m)
    }

    static func readOBJ(_ url: URL) -> Mesh? {
        (try? Data(contentsOf: url)).flatMap(parseOBJ)
    }
}

/// 一次扫描交给电脑的精修任务：照片一对齐完就开始传（见 `Game.process`），之后谁要用就等它的编号。
/// 没连上电脑、没认出主物件，编号就是 nil。
final class RefineTicket: @unchecked Sendable {
    private let lock = NSLock()
    private var task: Task<String?, Never>?
    private var dropped = false
    /// 电脑连不连得上（一拿到这张票就开始试，不等照片）。
    let reach = Task.detached(priority: .userInitiated) { await Remote.shared.probe(force: true) }

    /// 照片的包交上去（只认第一次）。
    func start(_ payload: Data) {
        lock.lock(); defer { lock.unlock() }
        guard task == nil, !dropped else { return }
        let reach = self.reach
        task = Task.detached(priority: .userInitiated) {
            guard await reach.value else { return nil }
            return await Remote.shared.refineStart(payload)
        }
    }

    private func current() -> Task<String?, Never>? {
        lock.lock(); defer { lock.unlock() }
        return task
    }

    /// 电脑那边的任务编号（还在上传就等它传完）。
    func id() async -> String? { await current()?.value }

    /// 不要了（重新扫了、主物件是方的）：电脑那边还在算的话叫它停。
    func drop() {
        lock.lock()
        let t = task
        let first = !dropped
        dropped = true
        lock.unlock()
        guard first, let t else { return }
        Task.detached(priority: .utility) {
            if let id = await t.value { await Remote.shared.refineCancel(id) }
        }
    }
}
