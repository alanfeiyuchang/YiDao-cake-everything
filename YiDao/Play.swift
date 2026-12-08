import RealityKit
import UIKit
import simd

/// 把算出来的网格做成能画的。
@MainActor
enum MeshMaker {
    /// 顶点共用、带平滑法线（壳、高亮用）。
    static func shared(positions: [V3], normals: [V3], tris: [SIMD3<Int32>]) -> MeshResource? {
        var d = MeshDescriptor(name: "shell")
        d.positions = MeshBuffers.Positions(positions)
        d.normals = MeshBuffers.Normals(normals)
        var idx = [UInt32]()
        idx.reserveCapacity(tris.count * 3)
        for t in tris { idx.append(UInt32(t.x)); idx.append(UInt32(t.y)); idx.append(UInt32(t.z)) }
        d.primitives = .triangles(idx)
        return try? MeshResource.generate(from: [d])
    }

    /// 碎块：每个三角形自己三个顶点（贴图坐标是按角存的），表皮用第 0 个材质，切面用第 1 个。
    static func piece(_ m: CutMesh) -> MeshResource? {
        let n = m.tris.count
        var pos = [V3](), nor = [V3](), uv = [V2](), mats = [UInt32]()
        pos.reserveCapacity(n * 3); nor.reserveCapacity(n * 3); uv.reserveCapacity(n * 3); mats.reserveCapacity(n)
        for (i, t) in m.tris.enumerated() {
            let a = m.positions[Int(t.x)], b = m.positions[Int(t.y)], c = m.positions[Int(t.z)]
            let fn = safeNormalize(simd_cross(b - a, c - a))
            pos.append(a); pos.append(b); pos.append(c)
            nor.append(fn); nor.append(fn); nor.append(fn)
            uv.append(m.uvs[i * 3]); uv.append(m.uvs[i * 3 + 1]); uv.append(m.uvs[i * 3 + 2])
            mats.append(UInt32(m.kinds[i]))
        }
        var d = MeshDescriptor(name: "piece")
        d.positions = MeshBuffers.Positions(pos)
        d.normals = MeshBuffers.Normals(nor)
        d.textureCoordinates = MeshBuffers.TextureCoordinates(uv)
        d.primitives = .triangles(Array(0..<UInt32(n * 3)))
        d.materials = .perFace(mats)
        return try? MeshResource.generate(from: [d])
    }

    /// 平放的圆环（瞄准时标出桌上的落点）。
    static func ring(inner: Float, outer: Float, segments: Int = 56) -> MeshResource? {
        var pos = [V3](), idx = [UInt32]()
        for i in 0...segments {
            let a = Float(i) / Float(segments) * 2 * .pi
            pos.append(V3(cos(a) * inner, 0, sin(a) * inner))
            pos.append(V3(cos(a) * outer, 0, sin(a) * outer))
        }
        for i in 0..<segments {
            let b = UInt32(i * 2)
            idx += [b, b + 2, b + 1, b + 1, b + 2, b + 3, b, b + 1, b + 2, b + 1, b + 3, b + 2]
        }
        var d = MeshDescriptor(name: "ring")
        d.positions = MeshBuffers.Positions(pos)
        d.primitives = .triangles(idx)
        return try? MeshResource.generate(from: [d])
    }
}

/// 一块切出来的东西：会掉、会滚、还能再切。
@MainActor
final class Piece {
    let entity: ModelEntity
    let shadow: ModelEntity
    /// 自己坐标系里的网格（重心在原点）。
    let mesh: CutMesh
    let objectID: Int
    let volume: Float
    let radius: Float
    /// 切面材质的参数：这块碎块的原点在整样东西里的位置（相对物体中心）+ 这样东西是哪种蛋糕。
    var cake = SIMD4<Float>(0, 0, 0, 0)

    init(entity: ModelEntity, shadow: ModelEntity, mesh: CutMesh, objectID: Int, volume: Float, radius: Float) {
        self.entity = entity
        self.shadow = shadow
        self.mesh = mesh
        self.objectID = objectID
        self.volume = volume
        self.radius = radius
    }
}

/// 桌上的一样东西在玩的时候的状态。
@MainActor
final class LiveObject {
    var model: ObjectModel
    var rim: ModelEntity?
    /// 复原用的「没切过的整样东西」：碎块拼回原位之后换成它再淡掉（碎块自己淡的话，会透出里面的切面）。
    var whole: ModelEntity?
    var wholeMesh: (mesh: MeshResource, centroid: V3, home: V3)?
    var patches: [ModelEntity] = []
    /// patches 里的两种：罩在物体外面的壳、铺在桌上的那块。
    var hullPatch: ModelEntity?
    var groundPatch: ModelEntity?
    var skin: CustomMaterial?
    var cap: CustomMaterial?
    /// 这样东西是哪种蛋糕（每次切开随机一种；复原之后再切又是另一种）。
    var cakeSeed: Float = 0
    var isCut = false
    /// 它的补丁周围一圈桌面上的取样点（位置 + 扫描时的线性颜色）：补丁的亮度跟着这一圈现在的样子走。
    var ring: [(p: V3, ref: V3)] = []
    /// 补丁现在用的亮度（nil = 还没量到，先用整体的）。
    var patchGain: V3?
    init(model: ObjectModel) { self.model = model }
}

struct CutResult {
    var cutPieces = 0
    var newPieces = 0
    var firstCut = false
}

/// 扫描处理完之后的玩法：高亮、选中、切、物理、抹除真物体。
@MainActor
final class Play {
    let stage: Stage
    let scene: SceneModel
    let root = Entity()
    private(set) var objects: [Int: LiveObject] = [:]
    private(set) var pieces: [Piece] = []
    private(set) var selected: Int?
    /// 从左到右排好的候选（剧本里按这个编号）。
    let ordered: [Candidate]
    private var tableTex: TextureResource?
    private let panoTex: TextureResource?
    private let sortGroup = ModelSortGroup(depthPass: nil)
    private let physicsMaterial = PhysicsMaterialResource.generate(staticFriction: 0.9, dynamicFriction: 0.7, restitution: 0.04)
    private let shadowMesh = MeshResource.generatePlane(width: 1, depth: 1)
    private let shadowMaterial = Shaders.shadow()
    private var time: Float = 0
    /// 罩层现在有多显眼（1 = 还没选，全都罩着；选中之后淡到 0，画面上只剩真东西）。
    private var rimShow: Float = 1
    /// 选中之后过了多久（被选中的那样多亮一小会儿再淡掉，算是「选到了」的回应）。
    private var selectAge: Float = 10
    /// 正在复原：碎块从各自躺着的地方飞回原位拼成整样东西，停一下，再连同补丁一起淡掉，露出真东西。
    private var restoring: (age: Float, starts: [(piece: Piece, position: V3, rotation: simd_quatf)])?
    /// 调试用：把复原动画放慢几倍（`-restoreSlow 5`），好截到中间的样子。
    private static let slow = Args.float("-restoreSlow") ?? 1
    static let gatherTime: Float = 0.8 * slow
    static let holdTime: Float = 0.15 * slow
    static let fadeTime: Float = 0.45 * slow
    var isRestoring: Bool { restoring != nil }
    /// 碎块拼回原样的那一下（给声音、震动用）。
    var onAssembled: (() -> Void)?
    private var assembledFired = false
    /// 相机现在的亮度、色温相对扫描时的比值；照片来的颜色都乘上它。
    private(set) var gain = V3(1, 1, 1)
    var light = simd_normalize(V3(0.45, 1, 0.35))
    static let maxPieces = 30
    /// 碎块落的那块板子，和它顶面那个平面 y = a·x + b·z + c（平常是水平的桌面；大件换上照片模型后顺着真实地面斜，见 `setGround`）。
    private var floor = Entity()
    private(set) var ground: (a: Float, b: Float, c: Float) = (0, 0, 0)
    func groundY(_ x: Float, _ z: Float) -> Float { ground.a * x + ground.b * z + ground.c }
    /// 车停在坡上：照片模型的底贴着斜的地面，碎块也该落在斜面上，不然坡低的那头悬着、高的那头陷进地里。
    func setGround(a: Float, b: Float, c: Float) {
        ground = (a, b, c)
        let n = simd_normalize(V3(-a, 1, -b))
        let x = scene.region.center.x, z = scene.region.center.z
        floor.orientation = simd_quatf(from: V3(0, 1, 0), to: n)
        floor.position = V3(x, groundY(x, z), z) - n * 0.5
        log(String(format: "碎块落的地面顺着坡斜 %.1f°", atan(hypot(a, b)) * 180 / .pi))
    }
    static let density: Float = 650

    init(stage: Stage, scene: SceneModel) {
        self.stage = stage
        self.scene = scene
        ordered = scene.candidates.filter { scene.models[$0.id] != nil }.sorted { $0.center.x < $1.center.x }
        tableTex = Shaders.texture(scene.table.bitmap())
        panoTex = Shaders.texture(scene.pano)
        // 桌面：一块看不见的大板子，碎块掉在它上面。原来写死 4 米见方：桌上够了，扫车（范围 8 米、车 5.6 米长）
        // 车头车尾的碎块落在板子外面直接掉下去（第 21 次）。所以按扫描范围放大（1.5 倍），桌上的小东西还是 4 米。
        let table = Entity()
        let side = Args.float("-floorSide") ?? max(4, scene.region.half * 3)   // `-floorSide 4` = 老的，对比用
        let size = V3(side, 1, side)
        table.position = V3(scene.region.center.x, scene.region.y - 0.5, scene.region.center.z)
        floor = table
        ground = (0, 0, scene.region.y)
        table.components.set(CollisionComponent(shapes: [.generateBox(size: size)]))
        table.components.set(PhysicsBodyComponent(massProperties: .default, material: physicsMaterial, mode: .static))
        root.addChild(table)
        for c in ordered {
            guard let m = scene.models[c.id] else { continue }
            let ob = LiveObject(model: m)
            objects[c.id] = ob
            addRim(ob)
        }
        stage.world.addChild(root)
    }

    func tearDown() { root.removeFromParent() }

    // MARK: 高亮

    /// 还没选的时候，每样能选的东西罩一层半透明的浅色（一样一种颜色）；选中之后全都淡掉，画面上只剩真东西。
    private func addRim(_ ob: LiveObject) {
        guard ob.rim == nil, let mesh = MeshMaker.shared(positions: ob.model.shellPositions, normals: ob.model.shellNormals, tris: ob.model.shellTris),
              let mat = Shaders.tint(color: tintColor(ob.model.candidate.id)) else { return }
        let e = ModelEntity(mesh: mesh, materials: [mat])
        e.components.set(ModelSortGroupComponent(group: sortGroup, order: 3))
        e.components.set(OpacityComponent(opacity: rimShow))
        e.isEnabled = rimShow > 0.01
        root.addChild(e)
        ob.rim = e
    }

    private static let tints: [V3] = [V3(1.0, 0.80, 0.62), V3(0.66, 0.84, 1.0), V3(1.0, 0.70, 0.80), V3(0.80, 0.74, 1.0),
                                      V3(1.0, 0.92, 0.60), V3(0.66, 0.94, 0.80), V3(1.0, 0.72, 0.66)]

    private func tintColor(_ id: Int) -> V3 { Self.tints[(ordered.firstIndex { $0.id == id } ?? 0) % Self.tints.count] }

    /// 点一下：选中视线上最近的那样东西。返回选中了谁。
    @discardableResult
    func tap(at p: CGPoint) -> Int? {
        // 已经选中了就不再换（罩层都收起来了，点哪儿都不知道会选到谁）：要换先「重新选择」。
        if isRestoring || selected != nil { return nil }
        let ray = stage.ray(through: p)
        // 视线穿过好几样东西的时候，先挑绕着拍过的（≥ 90°），再挑近的。
        // 只被一两张照片从一侧看到的杂物，外形是沿视线拖出来的一长条，常常挡在主角前面，按远近挑会把点主角的那一下截走。
        var best: (id: Int, t: Float, around: Bool)?
        for (id, ob) in objects where !ob.isCut {
            let c = ob.model.candidate
            let pad = V3(repeating: 0.012)
            guard let t = Self.rayBox(ray.origin, ray.direction, c.lo - pad, c.hi + pad) else { continue }
            let around = c.sweep >= 90
            if let b = best, b.around != around ? b.around : b.t <= t { continue }
            best = (id, t, around)
        }
        guard let best else { return nil }
        select(best.id)
        return best.id
    }

    func select(_ id: Int?) {
        selected = id
        selectAge = 0
    }

    static func rayBox(_ o: V3, _ d: V3, _ lo: V3, _ hi: V3) -> Float? {
        var t0: Float = 0, t1: Float = .infinity
        for a in 0..<3 {
            if abs(d[a]) < 1e-7 {
                if o[a] < lo[a] || o[a] > hi[a] { return nil }
                continue
            }
            var x0 = (lo[a] - o[a]) / d[a], x1 = (hi[a] - o[a]) / d[a]
            if x0 > x1 { swap(&x0, &x1) }
            t0 = max(t0, x0)
            t1 = min(t1, x1)
            if t0 > t1 { return nil }
        }
        return t0
    }

    // MARK: 切

    /// 屏幕上从 a 划到 b：过镜头和这两点的平面就是刀面。划过的（选中的那样东西、已有的碎块）都切开。
    func cut(from a: CGPoint, to b: CGPoint) -> CutResult {
        var result = CutResult()
        if isRestoring { return result }
        let ra = stage.ray(through: a), rb = stage.ray(through: b)
        let cross = simd_cross(ra.direction, rb.direction)
        guard simd_length(cross) > 1e-4 else { return result }
        let n = simd_normalize(cross)
        let d = simd_dot(n, ra.origin)
        let swipe = safeNormalize(rb.direction - ra.direction)
        // 选中的东西还是「真的」：刀面确实切得到它，才把它换成虚拟的。
        if let id = selected, let ob = objects[id], !ob.isCut, crosses(ob.model.candidate.center, ob.model.candidate.radius, a, b),
           ob.model.mesh.split(normal: n, d: d) != nil {
            materialize(ob)
            result.firstCut = true
        }
        for p in pieces {
            let m = p.entity.transformMatrix(relativeTo: nil)
            guard crosses(m.position, p.radius, a, b), pieces.count + result.newPieces < Self.maxPieces else { continue }
            let rot = simd_float3x3(m.columns.0.xyz, m.columns.1.xyz, m.columns.2.xyz)
            let nl = rot.transpose * n
            let dl = d - simd_dot(n, m.position)
            guard let ob = objects[p.objectID], let halves = p.mesh.split(normal: nl, d: dl) else { continue }
            let vf = halves.front.massProperties().volume, vb = halves.back.massProperties().volume
            // 只蹭掉一点点的不算。
            if min(vf, vb) < max(0.02 * p.volume, 1.5e-7) { continue }
            let motion = p.entity.components[PhysicsMotionComponent.self]
            let v0 = motion?.linearVelocity ?? .zero, w0 = motion?.angularVelocity ?? .zero
            remove(p)
            let horizontal = abs(n.y) > 0.6
            for (side, half) in [(Float(1), halves.front), (Float(-1), halves.back)] {
                for part in half.components() {
                    let dir = n * side
                    // 两半各往自己那边弹开一点、带点往外倒的转动；桌面摩擦大，不离地的话一下就停了，所以给一点向上的速度。
                    var v = v0 + dir * 0.34 + swipe * 0.18
                    var w = w0 + simd_cross(V3(0, 1, 0), dir) * 3.2 + swipe * 0.8
                    if horizontal {
                        // 横着削：上面那半块顺着刀滑出去，下面那半块基本不动。
                        if dir.y > 0 { v = v0 + swipe * 0.55 + V3(0, 0.25, 0); w = w0 + simd_cross(V3(0, 1, 0), swipe) * 2.2 }
                        else { v = v0; w = w0 }
                    } else {
                        v.y = max(v.y, 0) + 0.38
                    }
                    if spawn(part, parent: m, object: ob, velocity: v, angular: w) != nil { result.newPieces += 1 }
                }
            }
            result.cutPieces += 1
        }
        return result
    }

    /// 屏幕上的线段有没有划过这个球。
    private func crosses(_ center: V3, _ radius: Float, _ a: CGPoint, _ b: CGPoint) -> Bool {
        guard let c = stage.project(center) else { return false }
        let dist = simd_distance(stage.view.position, center)
        let r = CGFloat(radius / max(dist, 0.05) * stage.focalPoints) * 0.8
        let ab = CGPoint(x: b.x - a.x, y: b.y - a.y), ac = CGPoint(x: c.x - a.x, y: c.y - a.y)
        let len2 = ab.x * ab.x + ab.y * ab.y
        let t = len2 > 0 ? min(max((ac.x * ab.x + ac.y * ab.y) / len2, 0), 1) : 0
        let dx = ac.x - ab.x * t, dy = ac.y - ab.y * t
        return dx * dx + dy * dy < r * r
    }

    /// 把一样真东西换成虚拟的：盖上抹除补丁，原地放一块一模一样的。
    private func materialize(_ ob: LiveObject, eraseOnly: Bool = false) {
        let model = ob.model
        if ob.skin == nil, var m = Shaders.photo(), let tex = Shaders.texture(model.atlas) {
            m.baseColor.texture = .init(tex)
            Shaders.setGain(&m, gain)
            ob.skin = m
        }
        if ob.cap == nil, var m = Shaders.cap() {
            Shaders.setGain(&m, gain)
            ob.cap = m
            // 哪种蛋糕：随机。`-cakeSeed 数字` 可以定死（截图对比用）。
            ob.cakeSeed = Args.float("-cakeSeed").map { $0 + Float(model.candidate.id) * 7.3 } ?? Float.random(in: 0..<1000)
            log(String(format: "物体%d 是蛋糕 %.1f", model.candidate.id, ob.cakeSeed))
        }
        // 壳：画「它身后本来的样子」。
        if var m = Shaders.patch(mode: 0), let tableTex, let panoTex,
           let mesh = MeshMaker.shared(positions: model.shellPositions, normals: model.shellNormals, tris: model.shellTris) {
            m.custom.texture = .init(tableTex)
            m.baseColor.texture = .init(panoTex)
            m.custom.value = SIMD4(scene.region.center.x, scene.region.y, scene.region.center.z, 2 * scene.region.half)
            m.metallic = .init(scale: scene.panoRadius / 10)
            Shaders.setGain(&m, gain)
            let e = ModelEntity(mesh: mesh, materials: [m])
            e.components.set(ModelSortGroupComponent(group: sortGroup, order: 1))
            root.addChild(e)
            ob.patches.append(e)
            ob.hullPatch = e
            if Args.flag("-noShellPatch") { e.isEnabled = false }
        }
        // 它压着的那块桌面和它的影子。
        if let g = model.ground, var m = Shaders.patch(mode: 1), let tex = Shaders.texture(g.bitmap) {
            m.custom.texture = .init(tex)
            m.custom.value = SIMD4(g.center.x, scene.region.y, g.center.z, g.side)
            Shaders.setGain(&m, gain)
            let e = ModelEntity(mesh: .generatePlane(width: g.side, depth: g.side), materials: [m])
            e.position = V3(g.center.x, scene.region.y + 0.0004, g.center.z)
            e.components.set(ModelSortGroupComponent(group: sortGroup, order: 0))
            root.addChild(e)
            ob.patches.append(e)
            ob.groundPatch = e
            if Args.flag("-noGroundPatch") { e.isEnabled = false }
        }
        ob.ring = scene.table.ringSamples(for: model.candidate.id)
        ob.patchGain = nil
        ob.rim?.removeFromParent()
        ob.rim = nil
        ob.isCut = true
        if !eraseOnly { spawn(model.mesh, parent: matrix_identity_float4x4, object: ob, velocity: .zero, angular: .zero) }
    }

    /// 调试：选中的东西换成虚拟的、定在原地不掉，绕竖轴转过去（再朝镜头仰一点）看别的面。比较两种模型的形状和贴图用。
    func show(turn: Float, tilt: Float) {
        guard let id = selected, let ob = objects[id] else { return }
        if !ob.isCut { materialize(ob) }
        let toCam = stage.view.position - ob.model.candidate.center
        let side = safeNormalize(simd_cross(V3(0, 1, 0), toCam))
        for p in pieces where p.objectID == id {
            p.entity.components.remove(PhysicsMotionComponent.self)
            p.entity.components.remove(PhysicsBodyComponent.self)
            p.entity.components.remove(CollisionComponent.self)
            p.entity.orientation = simd_quatf(angle: tilt * .pi / 180, axis: side) * simd_quatf(angle: turn * .pi / 180, axis: V3(0, 1, 0))
        }
    }

    func erase(_ index: Int) {
        guard index < ordered.count, let ob = objects[ordered[index].id], !ob.isCut else { return }
        materialize(ob, eraseOnly: true)
    }

    @discardableResult
    private func spawn(_ source: CutMesh, parent: simd_float4x4, object ob: LiveObject, velocity: V3, angular: V3) -> Piece? {
        var mesh = source
        let mass = mesh.massProperties()
        guard mass.volume > 1e-7, let skin = ob.skin, let cap = ob.cap else { return nil }
        mesh.translate(-mass.centroid)
        guard let res = MeshMaker.piece(mesh) else { return nil }
        let off = mesh.home - ob.model.candidate.center
        let cake = SIMD4(off.x, off.y, off.z, ob.cakeSeed)
        let e = ModelEntity(mesh: res, materials: [skin, Self.cap(cap, cake)])
        var t = matrix_identity_float4x4
        t.columns.3 = SIMD4(mass.centroid.x, mass.centroid.y, mass.centroid.z, 1)
        e.transform = Transform(matrix: parent * t)
        // 碰撞用凸包：挑一部分顶点就够了。
        let stride = max(1, mesh.positions.count / 240)
        var pts = [V3]()
        var radius: Float = 0
        for (i, p) in mesh.positions.enumerated() {
            radius = max(radius, simd_length(p))
            if i % stride == 0 { pts.append(p) }
        }
        let shape = ShapeResource.generateConvex(from: pts)
        e.components.set(CollisionComponent(shapes: [shape]))
        var body = PhysicsBodyComponent(massProperties: .init(shape: shape, mass: max(0.004, mass.volume * Self.density)), material: physicsMaterial, mode: .dynamic)
        body.angularDamping = 0.5
        body.linearDamping = 0.08
        e.components.set(body)
        e.components.set(PhysicsMotionComponent(linearVelocity: velocity, angularVelocity: angular))
        root.addChild(e)
        let shadow = ModelEntity(mesh: shadowMesh, materials: shadowMaterial.map { [$0] } ?? [])
        shadow.components.set(ModelSortGroupComponent(group: sortGroup, order: 2))
        shadow.components.set(OpacityComponent(opacity: 0))
        if Args.flag("-noPieceShadow") { shadow.isEnabled = false }
        root.addChild(shadow)
        let piece = Piece(entity: e, shadow: shadow, mesh: mesh, objectID: ob.model.candidate.id, volume: mass.volume, radius: radius)
        piece.cake = cake
        pieces.append(piece)
        return piece
    }

    /// 每块碎块自己的一份切面材质（只差那个参数）。
    private static func cap(_ base: CustomMaterial, _ cake: SIMD4<Float>) -> CustomMaterial {
        var m = base
        m.custom.value = cake
        return m
    }

    private func remove(_ p: Piece) {
        p.entity.removeFromParent()
        p.shadow.removeFromParent()
        pieces.removeAll { $0 === p }
    }

    /// 全部复原：碎块先飞回原位拼好，再和补丁一起淡掉，真东西又露出来。
    func restore() {
        guard restoring == nil else { return }
        if pieces.isEmpty { finishRestore(); return }
        var starts: [(piece: Piece, position: V3, rotation: simd_quatf)] = []
        for p in pieces {
            // 不再归物理管：接下来的位置是动画给的，碎块之间也不用再互相挡。
            let m = p.entity.transformMatrix(relativeTo: nil)
            p.entity.components.remove(PhysicsMotionComponent.self)
            p.entity.components.remove(PhysicsBodyComponent.self)
            p.entity.components.remove(CollisionComponent.self)
            starts.append((p, m.position, simd_quatf(simd_float3x3(m.columns.0.xyz, m.columns.1.xyz, m.columns.2.xyz))))
        }
        // 每样切开过的东西备一份没切过的整样：拼回原位之后换成它来淡。
        for ob in objects.values where ob.isCut && ob.whole == nil {
            let id = ob.model.candidate.id
            guard pieces.contains(where: { $0.objectID == id }), let skin = ob.skin, let cap = ob.cap else { continue }
            // 和碎块一个做法：网格挪到自己的重心上、东西放在重心那儿。半透明的东西是按「东西的原点离镜头多远」排先后的，
            // 原点留在世界原点的话，它会排到抹除补丁前面先画，被补丁整个盖住（淡的那一段就看不见它了）。
            if ob.wholeMesh == nil {
                var m = ob.model.mesh
                let c = m.massProperties().centroid
                m.translate(-c)
                if let res = MeshMaker.piece(m) { ob.wholeMesh = (res, c, m.home) }
            }
            guard let w = ob.wholeMesh else { continue }
            let off = w.home - ob.model.candidate.center
            let e = ModelEntity(mesh: w.mesh, materials: [skin, Self.cap(cap, SIMD4(off.x, off.y, off.z, ob.cakeSeed))])
            e.position = w.centroid
            e.isEnabled = false
            root.addChild(e)
            ob.whole = e
        }
        assembledFired = false
        restoring = (0, starts)
    }

    /// 复原动画的一帧。
    private func stepRestore(_ dt: Float) {
        guard var r = restoring else { return }
        r.age += dt
        restoring = r
        let t = clamp01(r.age / Self.gatherTime)
        // 先快后慢地归位，路上稍微抬起来一点（从桌上「吸」回去）。
        let e = 1 - (1 - t) * (1 - t) * (1 - t)
        for s in r.starts where s.piece.entity.parent != nil {
            // 碎块自己的坐标只是整样东西平移过的（没转过），所以原位 = 不转、原点放回 home。
            let home = s.piece.mesh.home
            let lift = min(0.08, 0.35 * simd_distance(s.position, home)) * sin(.pi * e)
            s.piece.entity.transform = Transform(scale: V3(1, 1, 1), rotation: simd_slerp(s.rotation, simd_quatf(angle: 0, axis: V3(0, 1, 0)), e),
                                                 translation: simd_mix(s.position, home, V3(repeating: e)) + V3(0, lift, 0))
        }
        if t >= 1, !assembledFired {
            assembledFired = true
            // 拼好了：整样的那份先垫上（和碎块的表皮一模一样、位置也一样，叠着看不出来）。
            for ob in objects.values { ob.whole?.isEnabled = true }
            onAssembled?()
        }
        let fade = clamp01((r.age - Self.gatherTime - Self.holdTime) / Self.fadeTime)
        if fade > 0 {
            // 淡的是整样的那份。碎块在开始淡的那一刻就撤掉：一块块各自变透明的话，
            // 里面的切面（蛋糕）会透出来，看着像还原前闪了一下内部。
            // 分两步：先把补丁淡掉（整样的那份还是实的，挡着真东西，只有它周围一圈和影子在变），再把整样的那份淡掉
            // （底下就是真东西，一模一样，看不出在变）。两样一起淡的话，中间那一刻三层各占一点，东西会发白一下。
            let alpha = OpacityComponent(opacity: 1 - fade)
            let first = OpacityComponent(opacity: 1 - clamp01(fade * 2)), second = OpacityComponent(opacity: 1 - clamp01(fade * 2 - 1))
            for p in pieces {
                if objects[p.objectID]?.whole != nil { p.entity.isEnabled = false } else { p.entity.components.set(alpha) }
            }
            for ob in objects.values {
                if let w = ob.whole {
                    if fade > 0.5 { w.components.set(second) }
                    for e in ob.patches { e.components.set(first) }
                } else {
                    for e in ob.patches { e.components.set(alpha) }
                }
            }
        }
        if fade >= 1 {
            restoring = nil
            finishRestore()
        }
    }

    /// 精修回来、但当时那样东西正切开着的模型：等复原完再换。
    private var pending: [Int: ObjectModel] = [:]

    /// 换上一份新模型（精修回来的）。还没切开的直接换，返回 true；切开着、或者正在复原，先记着，复原完再换，返回 false。
    @discardableResult
    func replace(_ m: ObjectModel) -> Bool {
        guard let ob = objects[m.candidate.id] else { return false }
        if ob.isCut || isRestoring {
            pending[m.candidate.id] = m
            return false
        }
        install(m, on: ob)
        addRim(ob)
        return true
    }

    private func install(_ m: ObjectModel, on ob: LiveObject) {
        ob.model = m
        ob.skin = nil        // 贴图换了，表皮材质下次切的时候重做
        ob.wholeMesh = nil
        ob.rim?.removeFromParent()
        ob.rim = nil
    }

    private func finishRestore() {
        for p in pieces { p.entity.removeFromParent(); p.shadow.removeFromParent() }
        pieces = []
        for ob in objects.values {
            if let m = pending.removeValue(forKey: ob.model.candidate.id) {
                install(m, on: ob)
                log("物体\(m.candidate.id) 复原完了，换上精修模型")
            }
            ob.whole?.removeFromParent()
            ob.whole = nil
            for e in ob.patches { e.removeFromParent() }
            ob.patches = []
            ob.hullPatch = nil
            ob.groundPatch = nil
            ob.ring = []
            ob.patchGain = nil
            ob.isCut = false
            ob.cap = nil   // 下次切开换一种蛋糕
            addRim(ob)
        }
        let after = afterRestore
        afterRestore = []
        for f in after { f() }
    }

    /// 复原完了再做的事（切开着的时候不能换的东西，比如桌面贴图：补丁正盖在上面）。没切开就马上做。
    private var afterRestore: [() -> Void] = []
    func whenWhole(_ f: @escaping () -> Void) {
        if anyCut || isRestoring { afterRestore.append(f) } else { f() }
    }

    var anyCut: Bool { objects.values.contains { $0.isCut } }

    // MARK: 每帧

    func update(_ dt: Float) {
        time += dt
        selectAge += dt
        let target: Float = selected == nil ? 1 : 0
        rimShow += max(-dt * 3.5, min(dt * 3.5, target - rimShow))
        for (id, ob) in objects {
            guard let rim = ob.rim else { continue }
            let pulse = 0.5 + 0.5 * sin(time * 2.4 + Float(id))
            var a = (0.8 + 0.2 * pulse) * rimShow
            // 被选中的那样：别的都淡了它还亮一小会儿，再跟着淡掉。
            if id == selected { a = max(a, 1 - smoothstep(0.2, 0.7, selectAge)) }
            rim.isEnabled = a > 0.01
            rim.components.set(OpacityComponent(opacity: a))
        }
        stepRestore(dt)
        let fading = restoring.map { 1 - clamp01(2 * ($0.age - Self.gatherTime - Self.holdTime) / Self.fadeTime) } ?? 1
        let tilt = simd_quatf(from: V3(0, 1, 0), to: simd_normalize(V3(-ground.a, 1, -ground.b)))
        for p in pieces {
            let pos = p.entity.position(relativeTo: nil)
            guard pos.x.isFinite else { remove(p); continue }
            let y = groundY(pos.x, pos.z)
            if pos.y < y - 1.5 {
                log(String(format: "有一块掉到地面以下了，拿掉（离范围中心 %.1f 米）", hypot(pos.x - scene.region.center.x, pos.z - scene.region.center.z)))
                remove(p); continue
            }
            let lift = max(0, pos.y - y - p.radius)
            let size = p.radius * 2.5 * (1 + lift * 4)
            p.shadow.transform = Transform(scale: V3(size, 1, size), rotation: tilt,
                                           translation: V3(pos.x - light.x * 0.3 * (pos.y - y), y + 0.0009, pos.z - light.z * 0.3 * (pos.y - y)))
            p.shadow.components.set(OpacityComponent(opacity: 0.5 * clamp01(1 - lift / 0.2) * fading))
        }
    }

    /// 相机曝光变了：照片来的颜色跟着变。
    func setGain(_ g: V3) {
        if simd_reduce_max(simd_abs(g - gain)) < 0.006 { return }
        gain = g
        for ob in objects.values {
            if var m = ob.skin { Shaders.setGain(&m, g); ob.skin = m }
            if var m = ob.cap { Shaders.setGain(&m, g); ob.cap = m }
            // 补丁有自己量的亮度的话用自己的（见 setPatchGain）。
            if ob.patchGain == nil { applyPatchGain(ob, g) }
        }
        for p in pieces {
            guard let ob = objects[p.objectID], let skin = ob.skin, let cap = ob.cap else { continue }
            p.entity.model?.materials = [skin, Self.cap(cap, p.cake)]
        }
    }

    private func applyPatchGain(_ ob: LiveObject, _ g: V3) {
        for e in ob.patches {
            guard var m = e.model?.materials.first as? CustomMaterial else { continue }
            Shaders.setGain(&m, g)
            e.model?.materials = [m]
        }
    }

    /// 切开了的东西，各自补丁周围的取样点和它自己的包围盒（量的时候要跳过被真东西挡住的点）。
    var patchRings: [(id: Int, ring: [(p: V3, ref: V3)], lo: V3, hi: V3)] {
        var out: [(id: Int, ring: [(p: V3, ref: V3)], lo: V3, hi: V3)] = []
        for (id, ob) in objects where ob.isCut && !ob.ring.isEmpty {
            out.append((id, ob.ring, ob.model.candidate.lo, ob.model.candidate.hi))
        }
        return out
    }

    /// 某样东西的补丁周围这一圈，现在的画面比扫描时亮/暗多少（`measured`；nil = 这一帧量不出来）。
    /// 补丁跟着自己周围走，而不是跟着整张桌面的平均：反光的桌面、地板换个角度亮度差一成多，
    /// 用整体的值补丁会比旁边忽亮忽暗（真机上看着就是地面在闪）。
    private static let gainLog = Args.flag("-gainLog")
    private static let patchRate: Float = Args.float("-patchRate") ?? 0.1

    func setPatchGain(_ id: Int, measured: V3?) {
        guard let ob = objects[id], ob.isCut else { return }
        guard let measured else { return }
        let old = ob.patchGain
        let g = old.map { $0 + (measured - $0) * Play.patchRate } ?? measured
        if Play.gainLog { log(String(format: "补丁%d 颜色跟随 量到 %.3f %.3f %.3f → 用 %.3f %.3f %.3f", id, measured.x, measured.y, measured.z, g.x, g.y, g.z)) }
        if let old, simd_reduce_max(simd_abs(g - old)) < 0.003 { return }
        ob.patchGain = g
        applyPatchGain(ob, g)
    }

    static func blocked(_ from: V3, _ to: V3, lo: V3, hi: V3) -> Bool {
        let d = to - from
        let len = simd_length(d)
        guard len > 1e-4, let t = rayBox(from, d / len, lo, hi) else { return false }
        return t < len - 0.01
    }

    // MARK: 换上更好的桌面

    /// 桌面贴图换了（scene.table 的颜色已经改好）。已经盖上去的补丁跟着换。
    func tableChanged() {
        tableTex = Shaders.texture(scene.table.bitmap())
        for ob in objects.values {
            ob.model.ground = scene.table.groundPatch(for: ob.model.candidate.id)
            if let e = ob.hullPatch, var m = e.model?.materials.first as? CustomMaterial, let tableTex {
                m.custom.texture = .init(tableTex)
                e.model?.materials = [m]
            }
            if let e = ob.groundPatch, var m = e.model?.materials.first as? CustomMaterial, let g = ob.model.ground, let tex = Shaders.texture(g.bitmap) {
                m.custom.texture = .init(tex)
                e.model?.materials = [m]
            }
        }
    }

    /// 调试/剧本用：碎块现在的位置。
    func describe() -> String {
        pieces.map { p in
            let q = p.entity.position(relativeTo: nil)
            return String(format: "[%.0fcm³ (%.3f, %.3f, %.3f)]", p.volume * 1e6, q.x, q.y - scene.region.y, q.z)
        }.joined(separator: " ")
    }
}

extension SIMD4 where Scalar == Float {
    var xyz: V3 { V3(x, y, z) }
}
