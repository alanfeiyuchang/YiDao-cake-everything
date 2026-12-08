import CoreVideo
import Metal
import RealityKit
import UIKit
import simd

/// 相机画面：一张贴在镜头正前方很远处的大片子，贴图每帧换成最新的相机画面。
///
/// 画在场景里面（而不是场景后面另放一层视频）是为了对时：这一帧的画面和这一帧的相机位姿在同一次渲染里一起生效，
/// 镜头转动时虚拟的东西才不会相对画面晃——抹除真物体的那块补丁尤其怕这个。
@MainActor
final class Backdrop {
    let entity = ModelEntity()
    private let device = MTLCreateSystemDefaultDevice()!
    private lazy var queue = device.makeCommandQueue()!
    private var cache: CVMetalTextureCache?
    private var lowLevel: LowLevelTexture?
    private var staging: MTLTexture?
    private var size = (w: 0, h: 0)
    private var layoutKey: [Float] = []
    private static let distance: Float = 60

    init() {
        CVMetalTextureCacheCreate(nil, nil, device, nil, &cache)
    }

    /// 把一帧 BGRA 画面拷进贴图。
    func update(_ pixels: CVPixelBuffer) {
        let w = CVPixelBufferGetWidth(pixels), h = CVPixelBufferGetHeight(pixels)
        if lowLevel == nil || size.w != w || size.h != h {
            let d = LowLevelTexture.Descriptor(pixelFormat: .bgra8Unorm_srgb, width: w, height: h, textureUsage: [.shaderRead])
            guard let t = try? LowLevelTexture(descriptor: d), let res = try? TextureResource(from: t) else { return }
            lowLevel = t
            size = (w, h)
            staging = nil
            guard var m = Shaders.photo(transparent: Args.flag("-bgTransparent")) else { return }
            m.baseColor.texture = .init(res)
            entity.model = ModelComponent(mesh: entity.model?.mesh ?? .generatePlane(width: 1, height: 1), materials: [m])
            layoutKey = []
        }
        guard let lowLevel, let cb = queue.makeCommandBuffer() else { return }
        var source: MTLTexture?
        var held: CVMetalTexture?
        if let cache {
            var cv: CVMetalTexture?
            CVMetalTextureCacheCreateTextureFromImage(nil, cache, pixels, nil, .bgra8Unorm_srgb, w, h, 0, &cv)
            if let cv, let t = CVMetalTextureGetTexture(cv) {
                source = t
                held = cv
            }
        }
        if source == nil {
            // 没法零拷贝（比如这块内存不是 IOSurface）：从内存拷一份。
            if staging == nil {
                let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm_srgb, width: w, height: h, mipmapped: false)
                staging = device.makeTexture(descriptor: d)
            }
            CVPixelBufferLockBaseAddress(pixels, .readOnly)
            if let base = CVPixelBufferGetBaseAddress(pixels), let staging {
                staging.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: base,
                                bytesPerRow: CVPixelBufferGetBytesPerRow(pixels))
                source = staging
            }
            CVPixelBufferUnlockBaseAddress(pixels, .readOnly)
        }
        guard let source, let blit = cb.makeBlitCommandEncoder() else { return }
        let target = lowLevel.replace(using: cb)
        blit.copy(from: source, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: w, height: h, depth: 1),
                  to: target, destinationSlice: 0, destinationLevel: 0, destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        blit.endEncoding()
        // 画面那块内存要留到拷完。
        cb.addCompletedHandler { _ in _ = held }
        cb.commit()
    }

    /// 按镜头的内参和界面的方向摆好片子，返回屏幕上可见范围的半角正切（横、竖）。
    /// 片子的每个角都放在那个像素的视线上，所以主点不在正中、界面转了都是准的；铺满屏幕，多出来的裁掉。
    func layout(lens: Pinhole, uiTurns: Int, viewAspect a: Float) -> (tanH: Float, tanV: Float) {
        let theta = Float(1 + uiTurns) * .pi / 2
        // 界面相机坐标 = 传感器相机坐标绕视线转 -θ。
        let rot = simd_quatf(angle: -theta, axis: V3(0, 0, 1))
        let w = Float(lens.w), h = Float(lens.h)
        func corner(_ u: Float, _ v: Float) -> V3 { rot.act(V3((u - lens.cx) / lens.fx, -(v - lens.cy) / lens.fy, -1)) }
        let c00 = corner(0, 0), c10 = corner(w, 0), c01 = corner(0, h), c11 = corner(w, h)
        let xs = [c00.x, c10.x, c01.x, c11.x], ys = [c00.y, c10.y, c01.y, c11.y]
        let availH = min(-xs.min()!, xs.max()!), availV = min(-ys.min()!, ys.max()!)
        let tanV = min(availV, availH / a), tanH = tanV * a
        let key = [lens.fx, lens.fy, lens.cx, lens.cy, w, h, Float(uiTurns), a]
        if key != layoutKey, entity.model != nil {
            layoutKey = key
            let d = Self.distance
            var desc = MeshDescriptor(name: "backdrop")
            desc.positions = MeshBuffers.Positions([c00 * d, c10 * d, c01 * d, c11 * d])
            // 着色器按「原点在左上」取，和图像一致。
            desc.textureCoordinates = MeshBuffers.TextureCoordinates([V2(0, 0), V2(1, 0), V2(0, 1), V2(1, 1)])
            desc.primitives = .triangles([0, 2, 1, 1, 2, 3])
            if let mesh = try? MeshResource.generate(from: [desc]) { entity.model?.mesh = mesh }
        }
        return (tanH, tanV)
    }
}

/// 自己写的几种材质（着色器在 Patch.metal）。颜色来自照片的东西都用它们，原因见着色器里的说明。
@MainActor
enum Shaders {
    private static let library: MTLLibrary? = MTLCreateSystemDefaultDevice()?.makeDefaultLibrary()

    private static func make(_ name: String, transparent: Bool, geometry: String? = nil) -> CustomMaterial? {
        guard let library else { return nil }
        let shader = CustomMaterial.SurfaceShader(named: name, in: library)
        let modifier = geometry.map { CustomMaterial.GeometryModifier(named: $0, in: library) }
        guard var m = try? CustomMaterial(surfaceShader: shader, geometryModifier: modifier, lightingModel: .unlit) else { return nil }
        if transparent { m.blending = .transparent(opacity: .init(scale: 1)) }
        setGain(&m, V3(1, 1, 1))
        return m
    }

    static func setGain(_ m: inout CustomMaterial, _ g: V3) {
        m.specular = .init(scale: g.x / 2)
        m.clearcoat = .init(scale: g.y / 2)
        m.clearcoatRoughness = .init(scale: g.z / 2)
    }

    /// 贴图原样显示。
    static func photo(transparent: Bool = false) -> CustomMaterial? { make("photoSurface", transparent: transparent) }
    /// 切面。
    static func cap() -> CustomMaterial? { make("capSurface", transparent: false) }
    /// 抹除补丁。mode：0 罩在物体外面的壳，1 贴在桌面上的一片。
    static func patch(mode: Float) -> CustomMaterial? {
        guard var m = make("patchSurface", transparent: true, geometry: mode > 0.5 ? "patchGeometryFar" : "patchGeometry") else { return nil }
        m.roughness = .init(scale: mode)
        m.faceCulling = .none
        // 不写深度。壳的每个顶点都被推到离镜头一样远的地方，正面和背面两层的深度于是一模一样：
        // 要是写深度，后画的那层过不过得了深度测试全看舍入，一块一块（显卡按 32 像素的小块处理）时有时无，
        // 镜头一动，淡出的那一带就整块整块地闪。壳后面本来也没有要靠它来挡的东西。
        m.writesDepth = false
        return m
    }
    /// 碎块底下的影子。
    /// 不写深度：每块碎片一片影子，全都贴在桌面上同一个高度，写了深度就互相挡——重叠的地方谁挡谁全看舍入，
    /// 一块一块（显卡按 32 像素的小块处理）时有时无，镜头一动地面上就整块整块地闪。
    static func shadow() -> CustomMaterial? {
        guard var m = make("shadowSurface", transparent: true) else { return nil }
        m.writesDepth = false
        return m
    }
    /// 扫描覆盖视图的薄膜。不写深度：半透明的东西之间不互相挡。只画朝镜头的那一面（不然前后两层叠在一起，中间比边上还实）。
    static func overlay() -> CustomMaterial? {
        guard var m = make("overlaySurface", transparent: true) else { return nil }
        m.writesDepth = false
        m.faceCulling = .back
        return m
    }
    /// 玩的时候罩在每样能选的东西上的薄膜。
    static func tint(color: V3) -> CustomMaterial? {
        guard var m = make("tintSurface", transparent: true) else { return nil }
        m.writesDepth = false
        m.faceCulling = .back
        setGain(&m, color)
        return m
    }
    /// 高亮用的一圈光。
    static func rim(color: V3) -> CustomMaterial? {
        guard var m = make("rimSurface", transparent: true) else { return nil }
        setGain(&m, color)
        return m
    }

    private static let device = MTLCreateSystemDefaultDevice()
    private static let queue = device?.makeCommandQueue()

    /// 把一张图做成贴图。走的是和相机画面同一种贴图（原样的 sRGB 值），颜色才对得上。
    static func texture(_ b: Bitmap) -> TextureResource? {
        guard let device, let queue else { return nil }
        let d = LowLevelTexture.Descriptor(pixelFormat: .rgba8Unorm_srgb, width: b.w, height: b.h, textureUsage: [.shaderRead])
        guard let low = try? LowLevelTexture(descriptor: d), let cb = queue.makeCommandBuffer() else { return nil }
        let sd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm_srgb, width: b.w, height: b.h, mipmapped: false)
        guard let staging = device.makeTexture(descriptor: sd), let blit = cb.makeBlitCommandEncoder() else { return nil }
        b.px.withUnsafeBytes { staging.replace(region: MTLRegionMake2D(0, 0, b.w, b.h), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: b.w * 4) }
        let target = low.replace(using: cb)
        blit.copy(from: staging, to: target)
        blit.endEncoding()
        cb.commit()
        return try? TextureResource(from: low)
    }
}

/// 渲染舞台：RealityKit 的画面、镜头、相机画面的片子，和屏幕 ↔ 世界的换算。
/// 真机和模拟器走同一条路：不用系统的 AR 画面，自己把相机图贴在镜头前面，自己摆镜头。
@MainActor
final class Stage {
    let arView: ARView
    let world = AnchorEntity(world: .zero)
    let cameraEntity = PerspectiveCamera()
    let backdrop = Backdrop()
    private(set) var view = matrix_identity_float4x4
    private(set) var tanH: Float = 0.5
    private(set) var tanV: Float = 0.67
    private let keyLight = DirectionalLight()

    init() {
        arView = ARView(frame: .zero, cameraMode: .nonAR, automaticallyConfigureSession: false)
        arView.environment.background = .color(.black)
        arView.renderOptions = [.disableMotionBlur, .disableDepthOfField, .disableCameraGrain,
                                .disableGroundingShadows, .disableAREnvironmentLighting, .disableFaceMesh,
                                .disablePersonOcclusion]
        if Args.flag("-noHDR") { arView.renderOptions.insert(.disableHDR) }
        cameraEntity.camera.near = 0.02
        cameraEntity.camera.far = 200
        cameraEntity.addChild(backdrop.entity)
        // 一盏固定的主光：从上方偏一侧打下来，切面才有明暗。
        keyLight.light.intensity = 2200
        keyLight.look(at: .zero, from: V3(0.45, 1, 0.35), relativeTo: nil)
        world.addChild(keyLight)
        world.addChild(cameraEntity)
        arView.scene.addAnchor(world)
    }

    /// 藏 / 显示场景里的东西（镜头和相机画面不动）。
    /// 只把原来开着的藏起来，显示时也只还原这些（瞄准框、范围框这类本来就关着的不动）。
    func setContentVisible(_ v: Bool) {
        if v {
            for c in hiddenContent { c.isEnabled = true }
            hiddenContent.removeAll()
        } else {
            for c in world.children where c !== cameraEntity && c !== keyLight && c.isEnabled {
                c.isEnabled = false
                hiddenContent.append(c)
            }
        }
    }
    private var hiddenContent: [Entity] = []

    var viewSize: CGSize { arView.bounds.size }
    /// 一米远处的一米，在屏幕上是多少点。
    var focalPoints: Float { Float(arView.bounds.height) / 2 / max(tanV, 1e-4) }

    func apply(_ f: CameraFrame) {
        backdrop.update(f.pixels)
        let size = arView.bounds.size
        if size.width > 0, size.height > 0 {
            let t = backdrop.layout(lens: f.lens, uiTurns: f.uiTurns, viewAspect: Float(size.width / size.height))
            tanH = t.tanH
            tanV = t.tanV
            cameraEntity.camera.fieldOfViewInDegrees = 2 * atan(tanV) * 180 / .pi
        }
        view = f.view
        cameraEntity.transform = Transform(matrix: view)
    }

    /// 屏幕上一点对应的视线（世界坐标，归一化）。
    func ray(through p: CGPoint) -> (origin: V3, direction: V3) {
        let size = arView.bounds.size
        let nx = Float(p.x / max(size.width, 1)) * 2 - 1
        let ny = 1 - Float(p.y / max(size.height, 1)) * 2
        return (view.position, simd_normalize(view.direction(V3(nx * tanH, ny * tanV, -1))))
    }

    /// 世界里一点在屏幕上的位置；在镜头后面返回 nil。
    func project(_ p: V3) -> CGPoint? {
        let c = view.inverse.point(p)
        if c.z > -0.02 { return nil }
        let size = arView.bounds.size
        let nx = c.x / (-c.z) / tanH, ny = c.y / (-c.z) / tanV
        return CGPoint(x: CGFloat(nx + 1) / 2 * size.width, y: CGFloat(1 - ny) / 2 * size.height)
    }
}
