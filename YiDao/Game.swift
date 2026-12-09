import Combine
import Metal
import QuartzCore
import RealityKit
import SwiftUI
import UIKit
import simd

enum Phase { case loading, aim, scanning, processing, play }

@MainActor
final class HUDModel: ObservableObject {
    @Published var phase: Phase = .loading
    @Published var hint = ""
    @Published var message: String?
    @Published var canStart = false
    /// 上次扫过的东西还在（App 被关掉以后再打开）：给一个「继续上次」。
    @Published var canContinue = false
    @Published var canFinish = false
    /// 绕了哪些方向（一圈分 24 份）。
    @Published var covered: [Bool] = []
    /// 扫描时圈中间的小模型（认出主物件之后才有），和手机现在在扫描中心的哪个方向（和覆盖圈的扇区同一套角度）。
    @Published var mini: CGImage?
    @Published var heading: Float = 0
    @Published var shots = 0
    @Published var canRestore = false
    /// 已经选中了一样东西（罩层都收起来了）：给一个「重新选择」。
    @Published var canReselect = false
    /// 刀光：屏幕上的一条线，和它出现了多久。
    @Published var slash: (a: CGPoint, b: CGPoint, start: Date)?
    @Published var trail: [CGPoint] = []
    @Published var debug = ""
    /// 右下角的小字：电脑那边补全到哪了。
    @Published var note = ""
    /// 同上，照片建模（Mac 上跑的那一路）到哪了。
    @Published var photoNote = ""
    /// 瞄准时画在地上的范围框有多大（边长，米），是不是自动定的（按离得多远）。
    @Published var rangeEdge: Float = 1
    @Published var rangeAuto = true
}

@MainActor
final class Game {
    let stage = Stage()
    let hud = HUDModel()
    var arView: ARView { stage.arView }
    private var source: FrameSource?
    private var update: Cancellable?
    private var running = false
    private let sound = Sound()
    private let started = CACurrentMediaTime()

    private var aim: (plane: TablePlane, point: V3)?
    private let reticle = ModelEntity()
    /// 扫之前用户定的范围（边长，米）；nil = 自动（按拍的时候离多远，1～3 米）。`-range 米` 启动时就定好。
    private var rangeEdge: Float? = Args.float("-range").map { min(max($0, 1), Region.maxScale) }
    /// 这次扫描用的范围（按下「开始扫描」那一刻定下来）。
    private var scanRange: Float?
    /// 瞄准时画出来的范围框（线框），和它现在画的是多大。
    private let rangeBox = Entity()
    private var boxEdge: Float = 0
    private var scan: ScanSession?
    private var scanStart: Double = 0
    private var play: Play?
    private var playStart: Double = 0
    private var replay: ReplaySource?
    /// 真机上「玩」的那一段自动录下来（`-noRecord YES` 关掉；模拟器里要 `-record YES` 才录）。
    private var recorder: SessionRecorder?
    /// 回放录像时还没轮到的操作。
    private var sessionEvents: [SessionStore.Meta.Event] = []
    private var enhanceTask: Task<Void, Never>?
    /// 这次扫描交给电脑的精修任务（建模的时候就开始传照片了）。
    private var ticket: RefineTicket?
    /// 手机上自己生成细节（包里带着模型的话，就不找电脑了）。
    private var genTicket: GenTicket?
    /// 照片建模（有激光雷达的手机本机跑，别的在局域网里的 Mac 上跑，见 Photos.swift）：扫描时另拍的那一套照片，和扫完之后等结果用的票。
    private var photos: PhotoRoll?
    private var photoTicket: PhotoTicket?
    private var photoTask: Task<Void, Never>?
    /// 镜头对模型（见 Reloc.swift）：每一帧的相机都按它修正过，`source` 就是套了它的那一层。
    private let reloc = Relocalizer()

    // 剧本（模拟器里自动走流程用）
    private let auto = Args.flag("-auto")
    private var script: [(t: Double, words: [String])] = []

    init() {
        if let s = Args.string("-script") {
            for part in s.split(separator: ";") {
                let w = part.split(separator: " ").map(String.init)
                if let t = w.first.flatMap({ Double($0) }), w.count >= 2 { script.append((t, Array(w.dropFirst()))) }
            }
        }
        Task { await self.prepare() }
    }

    private func prepare() async {
        if let dir = Args.string("-replay") {
            // 回放一次存下来的扫描（真机上扫的拉回来，在模拟器里重跑后面的处理）。
            let url = dir == "last" ? ScanStore.defaultURL : URL(fileURLWithPath: dir)
            if let r = ReplaySource(dir: url) { source = r; replay = r } else { log("回放读不出来：\(url.path)") }
        }
        if source == nil {
            #if targetEnvironment(simulator)
            source = SimSource()
            #else
            source = Args.flag("-simSource") ? SimSource() : DeviceSource()
            #endif
        }
        if let inner = source { source = RelocSource(inner, reloc: reloc) }
        // 照片建模在后台算的时候，GPU 那几步等回到前台（见 Background.swift）。
        MVS.waitForeground = { AppActive.shared.wait() }
        MVS.log = { log($0) }
        if let mesh = MeshMaker.ring(inner: 0.05, outer: 0.056) {
            reticle.model = ModelComponent(mesh: mesh, materials: [UnlitMaterial(color: .white)])
            reticle.isEnabled = false
            stage.world.addChild(reticle)
        }
        rangeBox.isEnabled = false
        stage.world.addChild(rangeBox)
        hud.rangeAuto = rangeEdge == nil
        if let e = rangeEdge { hud.rangeEdge = e }
        setPhase(.aim)
        if replay == nil, let meta = ScanStore.peek(), !meta.frames.isEmpty {
            hud.canContinue = true
            log("上次的扫描还在（\(meta.frames.count) 张关键帧，照片建模任务 \(meta.photoJob ?? "无")），可以继续上次")
        }
        log("ready")
        update = arView.scene.subscribe(to: SceneEvents.Update.self) { [weak self] e in
            MainActor.assumeIsolated { self?.tick(Float(e.deltaTime)) }
        }
        resume()
        if let replay {
            setPhase(.processing)
            if Args.flag("-cloud") {
                // 调试：把存下来的关键帧（可以只放前几张，`-cloudCount`）全放进覆盖视图，留在画面上看效果。
                let cloud = ScanCloud(focus: replay.focus, scale: replay.scale)
                stage.world.addChild(cloud.entity)
                let n = Int(Args.float("-cloudCount") ?? 1000)
                // 存下来的深度是按「当时的桌面」校的，当时的桌面没存：先按最后的桌面重校一遍，才和扫描时的情形对得上。
                var kfs = Array(replay.kfs.prefix(n))
                let scale = Region.scale(for: kfs, center: replay.focus, chosen: replay.scale)
                var center = replay.focus
                center.y = replay.table.y
                DepthAligner.settle(&kfs, region: Region(center: center, half: 0.5 * scale, height: 0.42 * scale, scale: scale))
                let t0 = CACurrentMediaTime()
                for kf in kfs { cloud.add(kf, table: replay.table) }
                log(String(format: "覆盖视图：每张照片投票 %.1f 毫秒", (CACurrentMediaTime() - t0) * 1000 / Double(max(kfs.count, 1))))
                cloud.refresh(force: true)
                log("覆盖视图：" + cloud.summary)
                self.cloud = cloud
            }
            #if targetEnvironment(simulator)
            // 测试「继续上次」：不按回放的关键帧重建，走 App 重开后的那条路（读 Documents/scan 和照片建模任务目录），回放的画面当相机。
            if Args.flag("-resumeTest") {
                setPhase(.aim)
                continueLast()
                return
            }
            #endif
            process(replay.kfs, table: replay.table, focus: replay.focus, scale: replay.scale)
        }
    }

    // MARK: 范围

    /// 界面上拖滑条定范围（米）；nil = 回到自动。
    func setRange(_ edge: Float?) {
        rangeEdge = edge.map { min(max(($0 * 10).rounded() / 10, 1), Region.maxScale) }
        hud.rangeAuto = rangeEdge == nil
        if let e = rangeEdge, hud.rangeEdge != e { hud.rangeEdge = e }
    }

    /// 把范围画出来：地上一个方框、四角四根柱子、顶上一个方框，和建模用的范围一样大（边长 edge，高 0.42 × edge）。
    private func showRange(_ edge: Float, at p: V3) {
        rangeBox.isEnabled = true
        rangeBox.position = p
        let e = (edge * 20).rounded() / 20
        guard abs(e - boxEdge) > 0.001 else { return }
        boxEdge = e
        for c in Array(rangeBox.children) { c.removeFromParent() }
        let half = e / 2, h = 0.42 * e, t = 0.004 * e
        let material = UnlitMaterial(color: UIColor.white.withAlphaComponent(0.9))
        func bar(_ size: V3, _ at: V3) {
            let m = ModelEntity(mesh: .generateBox(size: size), materials: [material])
            m.position = at
            rangeBox.addChild(m)
        }
        // 地上铺一层很淡的白：站得近的时候近处那条边在镜头后面，光看线框分不出范围到哪。
        var faint = UnlitMaterial(color: .white)
        faint.blending = .transparent(opacity: 0.13)
        let tile = ModelEntity(mesh: .generatePlane(width: e, depth: e), materials: [faint])
        tile.position = V3(0, 0.0015, 0)
        rangeBox.addChild(tile)
        for y in [t / 2 + 0.002, h] {
            bar(V3(e, t, t), V3(0, y, -half)); bar(V3(e, t, t), V3(0, y, half))
            bar(V3(t, t, e), V3(-half, y, 0)); bar(V3(t, t, e), V3(half, y, 0))
        }
        for (x, z) in [(-half, -half), (half, -half), (-half, half), (half, half)] { bar(V3(t, h, t), V3(x, h / 2, z)) }
    }

    func resume() {
        AppActive.shared.set(true)
        guard !running, let source else { return }
        running = true
        source.start()
        // 切走过：ARKit 重启了，世界可能整个换了原点，镜头先整张图找一次。
        if hud.phase == .play || hud.phase == .processing { reloc.resumed() }
        UIApplication.shared.isIdleTimerDisabled = true
    }

    func pause() {
        AppActive.shared.set(false)
        guard running else { return }
        running = false
        recorder?.flush()
        source?.stop()
        UIApplication.shared.isIdleTimerDisabled = false
    }

    private func setPhase(_ p: Phase) {
        hud.phase = p
        reloc.active = p == .play || p == .processing
        if p == .play { (source as? RelocSource)?.startDrift() }
        switch p {
        case .loading: hud.hint = ""
        case .aim: hud.hint = tr("对准桌上的东西")
        case .scanning: hud.hint = tr("绕着它们慢慢走一圈，扫到的地方会亮起来")
        case .processing: hud.hint = tr("正在建模")
        case .play: hud.hint = tr("点一样东西选中它")
        }
        reticle.isEnabled = false
        rangeBox.isEnabled = false
    }

    // MARK: 每帧

    private var attached = false

    private func tick(_ dt: Float) {
        guard let source else { return }
        // 画面进了窗口，才问得到界面朝哪（见 DeviceSource.attach）。
        if !attached, arView.window != nil, let device = (source as? RelocSource)?.inner as? DeviceSource {
            attached = true
            device.attach(previewLayer: arView.layer)
        }
        if let f = source.takeFrame() {
            stage.apply(f)
            onFrame(f)
        }
        play?.update(dt)
        revealIfAligned()
        cloud?.refresh()
        runScript()
        runSession()
        if hud.phase == .play { recorder?.shotIfDue(arView) }
    }

    private static let mainHint = tr("认出主物件了，继续绕着它走；凑近一点能拍到更多细节")
    private static let aroundHint = tr("一圈够了。还可以凑近、从上面补拍细节，拿稳不动就开始建模")

    private func onFrame(_ f: CameraFrame) {
        switch hud.phase {
        case .aim:
            aim = findTable(f)
            if hud.canStart != (aim != nil) { hud.canStart = aim != nil }
            if let aim {
                reticle.isEnabled = true
                reticle.position = aim.point + V3(0, 0.002, 0)
                // 范围框：定了就是定的那么大；没定就按现在离得多远来（和扫完之后自动定范围是同一个算法）。
                let edge = rangeEdge ?? min(max(simd_length(f.lens.cam.position - aim.point) / 0.7, 1), 3)
                showRange(edge, at: aim.point)
                let shown = (edge * 10).rounded() / 10
                if hud.rangeEdge != shown { hud.rangeEdge = shown }
            } else {
                reticle.isEnabled = false
                rangeBox.isEnabled = false
            }
            let wanted = aim != nil ? tr("让白框罩住要扫的东西，然后开始扫描；框不合适就拖下面的滑条") : (f.tracking ? tr("正在找桌面，慢慢移动手机") : tr("%@，慢慢移动手机", tr(source?.statusLine ?? "正在定位")))
            if hud.hint != wanted { hud.hint = wanted }
            if auto, aim != nil, CACurrentMediaTime() - started > 0.3 { startScan() }
        case .scanning:
            guard let scan else { return }
            scan.feed(f)
            photos?.feed(f)
            let n = scan.count
            if hud.shots != n {
                hud.shots = n
                hud.covered = scan.covered
                hud.canFinish = n >= 6
            }
            // 圈中间的小模型：每秒画十几次，视角跟着手机走。
            let nowT = CACurrentMediaTime()
            if nowT - miniDrawn > 0.066 {
                miniDrawn = nowT
                let to = f.lens.cam.position - scan.focus
                let az = atan2(to.x, to.z)
                if abs(az - hud.heading) > 0.02 { hud.heading = az }
                if let mini, let img = mini.render(eye: f.lens.cam.position, tableY: scan.table.y, spin: miniSpin, side: 360) { hud.mini = img }
            }
            let elapsed = CACurrentMediaTime() - scanStart
            // 绕完一圈不马上结束：还能凑近、从上面补拍细节。两秒没有拍到新角度（手机停住了，或者在拍过的地方转）才开始建模。
            let around = scan.coverage > 0.96 && n >= 14
            let settled = around && f.time - scan.lastAdded > 2
            if around, hud.hint != Self.aroundHint { hud.hint = Self.aroundHint }
            // 认出主物件了：告诉一声，之后的照片都会给它留特写，凑近拍细节更多。
            if !around, n >= 4, hud.hint != Self.mainHint, let cloud, cloud.mainFrame > 0 { hud.hint = Self.mainHint }
            if settled || n >= ScanSession.maxKeyframes || (auto && elapsed > Double(Args.float("-autoFinish") ?? 10.2)) { finishScan() }
        case .play:
            updateGain(f)
            recorder?.frame(f)
        default: break
        }
    }

    /// 屏幕正中的视线落在哪张桌面上。
    private func findTable(_ f: CameraFrame) -> (plane: TablePlane, point: V3)? {
        let size = stage.viewSize
        guard size.width > 0 else { return nil }
        let ray = stage.ray(through: CGPoint(x: size.width / 2, y: size.height * 0.52))
        var best: (plane: TablePlane, point: V3, t: Float)?
        // 定了大范围（大件）：东西站在地上，中心在它底下——系统看不到那块地面，也可能把车顶、引擎盖认成一张「桌面」。
        // 所以瞄得可以远一些，落点不必在系统认出来的那块平面里面（离它的边不超过半个范围就行），几张平面都对得上时取最矮的（地面）。
        let fixed = rangeEdge ?? 0
        let far = max(2.5, 1.5 * fixed)
        let margin: Float = fixed > 1.5 ? fixed / 2 : 0.03
        for p in f.planes {
            guard ray.direction.y < -0.05 else { continue }
            let t = (p.y - ray.origin.y) / ray.direction.y
            guard t > 0.15, t < far else { continue }
            let hit = ray.origin + ray.direction * t
            guard p.contains(hit, margin: margin) else { continue }
            if fixed >= 2.5 {
                if p.y < (best?.plane.y ?? .infinity) { best = (p, hit, t) }
            } else if t < (best?.t ?? .infinity) { best = (p, hit, t) }
        }
        return best.map { ($0.plane, $0.point) }
    }

    // MARK: 扫描

    func startScan() {
        guard hud.phase == .aim, let aim, let source else { return }
        hud.canContinue = false
        hiddenUntil = nil
        stage.setContentVisible(true)
        enhanceTask?.cancel()
        dropTicket()
        dropPhotos()
        play?.tearDown()
        play = nil
        source.lockExposure(true)
        reloc.reset()
        #if targetEnvironment(simulator)
        let width = 640
        #else
        let width = 800
        #endif
        scan = ScanSession(table: aim.plane, focus: aim.point, source: source, maxWidth: width)
        scanRange = rangeEdge
        scan?.planeMargin = max(0.1, (scanRange ?? 0) / 2)
        clearCloud()
        if !Args.flag("-noCloud") {
            let cloud = ScanCloud(focus: aim.point, scale: scanRange)
            stage.world.addChild(cloud.entity)
            let mini = Args.flag("-noMini") ? nil : ScanMini(focus: aim.point)
            self.mini = mini
            scan?.onKeyframe = { [weak cloud] kf, table in
                guard let cloud else { return }
                cloud.add(kf, table: table)
                mini?.add(kf, table: table, cloud: cloud)
            }
            // 覆盖视图认出主物件在哪以后，之后的每张照片都给它单独留一张特写。
            scan?.mainBox = { [weak cloud] in cloud?.mainBox() }
            source.keepRaw(true)
            self.cloud = cloud
        }
        if PhotoRoll.enabled {
            source.keepRaw(true)
            // 大件（定的范围超过 3 米，扫车）：能自己算的手机也优先交给 Mac，手机上苹果只给最低一档精度。
            let big = (scanRange ?? 0) > 3 && !Args.flag("-noBig")
            // 本机多视角建模扫车还不行（车身大片反光、没纹理，出来全是洞），大件不用它（`-photoWhere mvs` 硬要用除外）：有 Mac 交给 Mac，没有就不拍。
            let local = PhotoLocal.enabled && !(big && PhotoLocal.engine == .mvs && !PhotoLocal.forcedMVS)
            let mac = PhotoLocal.macAllowed && !PhotoRemote.hosts.isEmpty
            if local || mac {
                photos = PhotoRoll(focus: aim.point, source: source, local: local, preferMac: big && mac)
            }
        }
        scanStart = CACurrentMediaTime()
        if Gen.enabled {
            // 生成用的模型装进内存要好几秒，趁扫描的这半分钟先装上。内存宽裕就四个全装，不然只装第一个用的（其余的用到再装）。
            let free = Double(os_proc_available_memory()) / 1e9
            let all = Args.string("-genWarm").map { $0 == "all" } ?? (!Gen.careful && (free == 0 || free > 5.5))
            log(String(format: "手机生成：可用内存 %.1f GB，%@", free, all ? "四个模型都先装上" : "先只装看图的模型"))
            Gen.Engine.shared.warm(all ? Gen.names : ["enc", "geo"])
        } else if Refined.enabled { Task.detached(priority: .utility) { await Remote.shared.warm() } }
        hud.shots = 0
        hud.mini = nil
        miniSpin = 0
        hud.covered = [Bool](repeating: false, count: ScanSession.sectors)
        hud.canFinish = false
        hud.message = nil
        setPhase(.scanning)
        sound.play("sword_summon", volume: 0.5)
        log(String(format: "开始扫描，桌面高度 %.3f，中心 (%.2f, %.2f)，范围 %@", aim.plane.y, aim.point.x, aim.point.z,
                   scanRange.map { String(format: "定的 %.1f 米见方", $0) } ?? "自动"))
    }

    /// 扫描时的彩色覆盖视图（扫完、建模的时候还留着，进入玩的阶段才收掉）。
    private var cloud: ScanCloud?
    /// 扫描界面圈中间的小模型，和用户拖着它多转的角度。
    private var mini: ScanMini?
    var miniSpin: Float = 0
    private var miniDrawn = 0.0

    private func clearCloud() {
        cloud?.entity.removeFromParent()
        cloud = nil
    }

    func finishScan() {
        guard hud.phase == .scanning, let scan else { return }
        setPhase(.processing)
        hud.message = tr("整理照片")
        self.scan = nil
        Task {
            let kfs = await scan.finish()
            if let mini = self.mini { log("扫描界面：" + mini.summary) }
            self.mini = nil
            if let cloud = self.cloud {
                log("覆盖视图：" + cloud.summary)
                if let b = cloud.mainBox() {
                    log(String(format: "主物件：第 %d 张照片起认出来，大约 %.0f×%.0f×%.0f 厘米；%@", cloud.mainFrame, (b.hi.x - b.lo.x) * 100, (b.hi.y - b.lo.y) * 100, (b.hi.z - b.lo.z) * 100, scan.detailSummary))
                } else {
                    log("主物件：没认出来（扫描中心附近没有东西）")
                }
            }
            self.source?.keepRaw(false)
            if let photos = self.photos {
                log("照片建模：扫描时另拍了 " + photos.summary)
                self.photoTicket = PhotoTicket(roll: photos)
                self.wireTicket()
                self.photos = nil
            }
            log("扫描结束：\(kfs.count) 张关键帧，丢了 \(scan.rejected) 张，绕了 \(Int(scan.coverage * 100))%；深度：\(scan.lastStatus)；抠图 \(kfs.filter { !$0.subject.isEmpty }.count) 张")
            self.process(kfs, table: scan.table, focus: scan.focus, scale: self.scanRange)
        }
    }

    /// App 被关掉以后再打开：用存下来的扫描重建一遍（手机自己的模型，二三十秒），照片建模算好了的直接换上、没算完的接着算。
    /// 新开的 ARKit 世界和上次的不是一个（原点、朝向都可能不同）：镜头对模型先整张图找，找到之前东西会摆歪，提示用户对着它。
    func continueLast() {
        guard hud.phase == .aim, let source else { return }
        let url = ScanStore.defaultURL
        guard let meta = ScanStore.peek(url) else { hud.canContinue = false; return }
        hud.canContinue = false
        enhanceTask?.cancel()
        dropTicket()
        dropPhotos()
        play?.tearDown()
        play = nil
        reloc.reset()
        var ticket: PhotoTicket?
        if let name = meta.photoJob {
            let dir = PhotoLocal.root.appendingPathComponent(name, isDirectory: true)
            if let data = try? Data(contentsOf: dir.appendingPathComponent(MVS.RelocMap.fileName)), let map = MVS.RelocMap(data: data) { reloc.setMap(map) }
            ticket = PhotoTicket.resume(dir: dir)
        }
        reloc.resumed()
        // 对上之前先不显示东西（摆的位置是上次那个世界的，和这次的对不上）。没有地图就没法对，直接显示。
        if reloc.map != nil {
            stage.setContentVisible(false)
            hiddenUntil = CACurrentMediaTime() + 40
        }
        if reloc.map == nil { log("继续上次：没有对准地图（照片建模没在本机算、或者还没对齐完），东西可能摆不回原处") }
        photoTicket = ticket
        wireTicket()
        source.lockExposure(true)
        setPhase(.processing)
        hud.hint = Self.findHint
        hud.message = tr("恢复上次")
        log("继续上次：照片建模" + (ticket == nil ? "没有可接着用的" : "接着用 \(ticket!.roll.sid)"))
        Task {
            guard let saved = await Task.detached(priority: .userInitiated, operation: { ScanStore.load(url) }).value, !saved.kfs.isEmpty else {
                self.hud.message = tr("上次的扫描读不出来")
                self.setPhase(.aim)
                return
            }
            self.resuming = true
            self.process(saved.kfs, table: saved.table, focus: saved.focus, scale: saved.scale)
        }
    }
    private var resuming = false
    /// 「继续上次」：镜头对上之前藏着东西，最多藏到这个时候。
    private var hiddenUntil: Double?

    private func revealIfAligned() {
        guard let until = hiddenUntil else { return }
        let ok = !reloc.isLost
        guard ok || CACurrentMediaTime() > until else {
            stage.setContentVisible(false)   // 期间新加进来的（模型、桌面）也藏着
            return
        }
        hiddenUntil = nil
        stage.setContentVisible(true)
        log(ok ? "继续上次：镜头对上了，" + reloc.note : "继续上次：40 秒还没对上，先照原样显示")
        if !ok { hud.message = tr("没对上上次的位置，东西可能摆歪了") }
        if hud.phase == .play, hud.hint == Self.findHint { hud.hint = Self.cutHint }
    }
    private static let findHint = tr("把镜头对着刚才那样东西")

    private func process(_ kfs: [Keyframe], table: TablePlane, focus: V3, scale: Float?) {
        let hud = self.hud
        #if targetEnvironment(simulator)
        let save = Args.flag("-saveScan")
        #else
        let save = true
        #endif
        let fromReplay = replay != nil || resuming
        resuming = false
        // 存档里记下本机算的照片建模任务，App 被关掉以后能接着用。
        let photoJob = self.photoTicket.flatMap { $0.roll.local ? $0.roll.dir.lastPathComponent : nil }
        // 精修不等手机建完模：照片一对齐好就传给电脑，那边先生成着，手机这边建模照常（见 Refine.swift）。
        dropTicket()
        let genTicket = Gen.enabled && !Args.flag("-remoteTable") ? GenTicket() : nil
        self.genTicket = genTicket
        let ticket = genTicket == nil && Refined.enabled && !Args.flag("-remoteTable") ? RefineTicket() : nil
        self.ticket = ticket
        #if targetEnvironment(simulator)
        if fromReplay, PhotoTicket.inject != nil, self.photoTicket == nil, let source = self.source {
            self.photoTicket = PhotoTicket(roll: PhotoRoll(focus: focus, source: source, local: false))
        } else if fromReplay, let job = PhotoRoll.seedJob, PhotoLocal.enabled, self.photoTicket == nil, let source = self.source {
            let roll = PhotoRoll(focus: focus, source: source, local: true)
            roll.seed(from: job)
            self.photoTicket = PhotoTicket(roll: roll)
            wireTicket()
        }
        #endif
        let photoTicket = self.photoTicket
        Task {
            let model = await Task.detached(priority: .userInitiated) {
                // 真机上每次扫完都存一份，出了问题可以拉回电脑重跑。
                if save && !fromReplay { ScanStore.save(kfs, table: table, focus: focus, scale: scale, photoJob: photoJob) }
                return SceneModel(keyframes: kfs, table: table, focus: focus, scale: scale, early: { kfs, region, box in
                    guard let box else { return }
                    // 照片建模：主物件在哪知道了，叫 Mac 开始算（照片扫描时已经在传了）。范围比估的放大一圈，宁大勿小。
                    if let photoTicket {
                        let pad = (box.hi - box.lo) * 0.2 + V3(repeating: 0.02 * region.scale)
                        if region.big {
                            photoTicket.hold(tableY: region.y, focus: region.center, box: (box.lo - pad, box.hi + pad), main: (box.lo, box.hi), scale: region.scale)
                        } else {
                            photoTicket.start(tableY: region.y, focus: region.center, box: (box.lo - pad, box.hi + pad), main: (box.lo, box.hi), scale: region.scale)
                        }
                    }
                    if let genTicket { genTicket.start(kfs: kfs, box: box, floor: region.y); return }
                    guard let ticket else { return }
                    // 就在这里把包打好（几十张照片压成 JPEG，各个核一起上，零点几秒）再往下建模：
                    // 放到后台慢慢打的话，建模把核全占了，包要拖七八秒才打完，电脑那边白等。
                    ticket.start(Refined.payload(kfs: kfs, tableY: region.y, focus: region.center, box: box))
                }) { s in
                    Task { @MainActor in hud.message = s }
                }
            }.value
            self.finishProcessing(model)
        }
    }

    private func finishProcessing(_ model: SceneModel?) {
        hud.message = nil
        if !Args.flag("-cloud") { clearCloud() }
        guard let model, !model.models.isEmpty else {
            log("没找到东西")
            setPhase(.aim)
            hud.message = model == nil ? tr("照片太少了，再绕着多拍一会儿") : tr("没在桌上找到能切的东西，换个角度再扫一次")
            source?.lockExposure(false)
            dropTicket()
            dropPhotos()
            return
        }
        play = Play(stage: stage, scene: model)
        playStart = CACurrentMediaTime()
        recorder?.finish()
        recorder = nil
        if let session = replay?.session {
            session.begin()
            sessionEvents = session.meta.events
        } else if replay == nil {
            #if targetEnvironment(simulator)
            let record = Args.flag("-record")
            #else
            let record = !Args.flag("-noRecord")
            #endif
            if record { recorder = SessionRecorder(viewSize: stage.viewSize) }
        }
        hud.canRestore = false
        hud.canReselect = false
        setPhase(.play)
        // 认出了主物件：不用点选，直接就是它。
        if let id = model.soleID, let play {
            play.select(id)
            hud.hint = Self.cutHint
        }
        if hiddenUntil != nil { hud.hint = Self.findHint }
        // 大件：照片建模等到现在才开始，范围按手机模型框（见 `PhotoTicket.hold`）。
        if let photoTicket {
            let c = model.soleID.flatMap { model.models[$0]?.candidate }
            photoTicket.release(model: c.map { ($0.lo, $0.hi) })
        }
        // 大件（车）等照片建模的结果到了再让切：手机自己的模型（尤其没有激光雷达的）对车很不准，先切出来是一坨。
        // 等不到（Mac 连不上、照片建模没成）就放开，用手机自己的模型。最多等 150 秒。
        cutHoldUntil = nil
        if model.region.big, photoTicket != nil, !Args.flag("-noHold") {
            cutHoldUntil = CACurrentMediaTime() + 150
            hud.hint = Self.holdHint
            log("大件：等照片建模好了再让切")
        }
        log(String(format: "play %.2f 秒，%d 样东西", playStart - started, model.models.count))
        enhance()
    }

    /// 局域网里有电脑的话：把主物件送去精修，回来之后换上（见 Refine.swift）。
    /// 另有调试用的 `-remoteTable YES`：让电脑把桌面被挡住的部分重画一遍，和本机补的对比（和精修抢显存，平时不开）。
    private func enhance() {
        enhanceTask?.cancel()
        hud.note = ""
        photoTask?.cancel()
        photoTask = nil
        if let play, let photoTicket { photoTask = Task { [weak self] in await self?.photoModel(play, photoTicket) } }
        guard let play, genTicket != nil || !Remote.hosts.isEmpty else { return }
        let scene = play.scene
        enhanceTask = Task { [weak self] in
            if !Args.flag("-remoteTable") {
                if self?.genTicket != nil { await self?.refineOnDevice(play) } else { await self?.refine(play) }
                return
            }
            guard await Remote.shared.probe(force: true) else { return }
            self?.hud.note = tr("电脑补桌面…")
            let t0 = CACurrentMediaTime()
            if let filled = await Remote.shared.table(scene.table.holeImage()), !Task.isCancelled, self?.play === play,
               scene.table.apply(filled: filled) {
                play.tableChanged()
                log(String(format: "电脑：桌面补好了，%.1f 秒", CACurrentMediaTime() - t0))
                #if targetEnvironment(simulator)
                if Args.string("-replay") == nil { log(String(format: "桌面补洞离真值平均差 %.1f/255（电脑）", scene.holeError())) }
                #endif
            }
            if self?.play === play { self?.hud.note = "" }
        }
    }

    private func dropTicket() {
        ticket?.drop()
        ticket = nil
        genTicket?.drop()
        genTicket = nil
    }

    private func dropPhotos() {
        photoTask?.cancel()
        photoTask = nil
        photos?.discard()
        photos = nil
        photoTicket?.drop()
        photoTicket = nil
    }

    /// 照片建模：对齐好了的地图交给「镜头对模型」，进度报给后台继续算的那个系统进度条。
    private func wireTicket() {
        guard let t = photoTicket else { return }
        let reloc = self.reloc
        t.onMap = { m in Task { @MainActor in reloc.setMap(m) } }
        t.onFraction = { BackgroundWork.shared.update($0) }
    }

    /// 照片建模的结果回来了就换上：等 Mac 算完，切掉桌面、封底、核对和手机模型对得上，交给 Play（切开着的话等复原）。
    /// 它比「精修」晚得多（一两分钟），也准得多：回来以后盖掉精修换上的那一份，精修之后再回来的不许盖它。
    private func photoModel(_ play: Play, _ ticket: PhotoTicket) async {
        let scene = play.scene
        guard let c = scene.candidates.first(where: { scene.isMain($0) && scene.models[$0.id] != nil }), let model = scene.models[c.id] else {
            log("照片建模：没认出主物件，这次不做")
            ticket.drop()
            releaseHold("没认出主物件")
            return
        }
        let hud = self.hud
        hud.photoNote = ticket.roll.local ? tr("照片建模：准备在手机上算…") : tr("照片建模：上传照片…")
        // 「优先 Mac」的要等照片都交出去才知道最后在哪算。
        let local = await ticket.isLocal()
        guard !Task.isCancelled, self.play === play else { return }
        if local {
            hud.photoNote = tr("照片建模：准备在手机上算…")
            // 本机算：等手机上的精修先做完（一般一两秒），把生成用的那几个模型从内存里放掉再开始——
            // 两样一起跑，内存和显卡都不够分。下次扫描开始时它们会重新装上。
            if genTicket != nil {
                await enhanceTask?.value
                guard !Task.isCancelled, self.play === play else { return }
            }
            if Gen.enabled { Gen.Engine.shared.release(Gen.names) }
        }
        var swapped = false
        // 本机算的：切走 App 也接着算（系统给个进度条）。
        if local { BackgroundWork.shared.begin() }
        defer { if local { BackgroundWork.shared.end(success: swapped) } }
        // Mac 先出快速版、再出完整版，来一个换一个。
        while let (result, final) = await ticket.next(progress: { stage in
            Task { @MainActor in if !stage.isEmpty { hud.photoNote = tr("照片建模：%@…", trStage(stage)) } }
        }) {
            guard !Task.isCancelled, self.play === play else { return }
            let name = final ? "完整版" : "快速版"
            let main = ticket.mainBox
            // 大件：补地面的洞按照片模型重新定（见 TableMap.refit）。在主线程抄一份桌面给后台算。
            let snap = scene.region.big ? scene.table.copy() : nil
            let done = await Task.detached(priority: .userInitiated) { () -> (model: ObjectModel, table: TableMap?, ground: (a: Float, b: Float, c: Float)?)? in
                let fit = result.fit(to: model, region: scene.region, main: main)
                guard !fit.mesh.isEmpty else {
                    log("照片建模：\(name)不用（\(fit.why)）")
                    return nil
                }
                log("照片建模：\(name) " + fit.why)
                guard var m = scene.finishTextured(c, mesh: fit.mesh, atlas: result.texture, flat: model.flat) else { return nil }
                var table: TableMap?
                if let snap, let r = snap.refit(id: c.id, mesh: fit.mesh) {
                    log("照片建模：" + r.note)
                    m.ground = r.table.groundPatch(for: c.id)
                    table = r.table
                }
                return (m, table, fit.ground)
            }.value
            guard !Task.isCancelled, self.play === play else { return }
            guard let done else { continue }
            let built = done.model
            if !swapped {
                // 从这以后精修的结果不许再盖上来。
                enhanceTask?.cancel()
                dropTicket()
                hud.note = ""
            }
            swapped = true
            scene.adopt(built)
            let now = play.replace(built)
            if let g = done.ground {
                // 碎块落的地面也顺着真实地面斜（切开着就等复原完）。
                play.whenWhole { [weak play] in play?.setGround(a: g.a, b: g.b, c: g.c) }
            }
            if let table = done.table {
                // 切开着的时候补丁正盖在上面，等复原了再换桌面。
                play.whenWhole { [weak play] in
                    guard let play else { return }
                    play.scene.table.take(table)
                    play.tableChanged()
                }
            }
            releaseHold("照片模型到了")
            log(String(format: "照片建模：物体%d 换成照片建模的%@（%d → %d 个三角形，体积 %.0f → %.0f 立方厘米），扫完之后 %.0f 秒%@",
                       c.id, name, model.mesh.tris.count, built.mesh.tris.count, model.volume * 1e6, built.volume * 1e6, CACurrentMediaTime() - ticket.born,
                       now ? "" : "；它现在切开着，复原之后换上"))
            hud.photoNote = final ? (now ? tr("已换上照片建模的完整版") : tr("照片建模完整版好了，复原后换上")) : (now ? tr("已换上照片建模的快速版，完整版还在算…") : tr("照片建模快速版好了，复原后换上"))
        }
        guard !Task.isCancelled, self.play === play else { return }
        releaseHold("照片建模没成，用手机自己的模型")
        try? await Task.sleep(nanoseconds: 5_000_000_000)
        if !Task.isCancelled, self.play === play { hud.photoNote = "" }
    }

    /// 主物件的精修，全在手机上：建模的时候生成模型已经在后台照着一张照片生成细节了（见 Gen.swift），
    /// 这里等它，摆到手机建好的模型上、合成，贴好图，交给 Play 换上（切开着的话等复原）。
    private func refineOnDevice(_ play: Play) async {
        let scene = play.scene
        guard let ticket = genTicket else { return }
        guard let c = scene.candidates.first(where: { scene.isMain($0) && scene.models[$0.id] != nil }), let model = scene.models[c.id] else {
            dropTicket()
            return
        }
        if model.flat >= Refined.flatLimit {
            log(String(format: "精修：主物件是方的（大平面占 %.0f%%），手机量出来的就够准，不用生成的", model.flat * 100))
            dropTicket()
            return
        }
        let t0 = CACurrentMediaTime()
        let hud = self.hud
        hud.note = tr("精修：生成细节…")
        let result = await Task.detached(priority: .userInitiated) {
            await ticket.finish(scene: scene, model: model) { stage in
                Task { @MainActor in hud.note = tr("精修：%@…", trStage(stage)) }
            }
        }.value
        guard !Task.isCancelled, self.play === play else { return }
        guard let mesh = result.mesh else {
            log("精修：这次不用（\(result.why)），还是用手机自己量的模型")
            hud.note = ""
            return
        }
        hud.note = tr("精修：贴图…")
        let t1 = CACurrentMediaTime()
        let built = await Task.detached(priority: .userInitiated) {
            scene.finishModel(c, positions: mesh.positions, tris: mesh.tris, flat: model.flat, byDetail: true, first: result.photo)
        }.value
        guard !Task.isCancelled, self.play === play, let built else { hud.note = ""; return }
        scene.adopt(built)
        let now = play.replace(built)
        log(String(format: "精修：物体%d 换成手机上生成的精修模型（%@；%d → %d 个三角形，体积 %.0f → %.0f 立方厘米），贴图 %.1f 秒，开始玩之后等了 %.1f 秒，扫完之后 %.1f 秒%@",
                   c.id, result.why, model.mesh.tris.count, built.mesh.tris.count, model.volume * 1e6, built.volume * 1e6, CACurrentMediaTime() - t1,
                   CACurrentMediaTime() - t0, CACurrentMediaTime() - ticket.born, now ? "" : "；它现在切开着，复原之后换上"))
        let said = now ? tr("已换上精修模型") : tr("精修好了，复原后换上")
        hud.note = said
        // 提示留 4 秒再收，但不占着这个任务：本机照片建模在等它结束才开始（真机实测白等了 4 秒）。
        Task { [weak self] in
            try? await Task.sleep(nanoseconds: 4_000_000_000)
            if let self, self.play === play, self.hud.note == said { self.hud.note = "" }
        }
    }

    /// 主物件的精修（交给电脑的那一路）：照片在建模的时候已经传给电脑了，这里把手机建好的模型补交上去，等回来的网格，
    /// 在后台贴好图，再交给 Play 换上（切开着的话等复原）。
    private func refine(_ play: Play) async {
        let scene = play.scene
        guard let ticket else { return }
        guard let c = scene.candidates.first(where: { scene.isMain($0) && scene.models[$0.id] != nil }), let model = scene.models[c.id] else {
            dropTicket()
            return
        }
        if model.flat >= Refined.flatLimit {
            log(String(format: "精修：主物件是方的（大平面占 %.0f%%），手机自己的就够准，不要电脑的", model.flat * 100))
            dropTicket()
            return
        }
        if let path = Args.string("-dumpRefine") {
            let whole = await Task.detached(priority: .utility) { Refined.payload(scene: scene, model: model) }.value
            try? whole.write(to: URL(fileURLWithPath: path))
        }
        hud.note = tr("精修：上传照片…")
        let t0 = CACurrentMediaTime()
        guard let id = await ticket.id(), !Task.isCancelled, self.play === play else {
            if self.play === play { hud.note = "" }
            return
        }
        hud.note = tr("精修：大模型生成细节…")
        let hud = self.hud
        let mesh = await Remote.shared.refineFinish(id: id, hull: Refined.encode(Refined.hull(model))) { stage in
            Task { @MainActor in if !stage.isEmpty { hud.note = tr("精修：%@…", trStage(stage)) } }
        }
        guard !Task.isCancelled, self.play === play else { return }
        guard let mesh else { hud.note = ""; return }
        hud.note = tr("精修：贴图…")
        let built = await Task.detached(priority: .userInitiated) {
            scene.finishModel(c, positions: mesh.positions, tris: mesh.tris, flat: model.flat)
        }.value
        guard !Task.isCancelled, self.play === play, let built else { hud.note = ""; return }
        scene.adopt(built)
        let now = play.replace(built)
        log(String(format: "精修：物体%d 换成精修模型（%d → %d 个三角形，体积 %.0f → %.0f 立方厘米），开始玩之后等了 %.0f 秒%@",
                   c.id, model.mesh.tris.count, built.mesh.tris.count, model.volume * 1e6, built.volume * 1e6, CACurrentMediaTime() - t0,
                   now ? "" : "；它现在切开着，复原之后换上"))
        hud.note = now ? tr("已换上精修模型") : tr("精修好了，复原后换上")
        try? await Task.sleep(nanoseconds: 4_000_000_000)
        if !Task.isCancelled, self.play === play { hud.note = "" }
    }

    func rescan() {
        if replay != nil { return }
        enhanceTask?.cancel()
        dropTicket()
        dropPhotos()
        hud.note = ""
        hud.photoNote = ""
        recorder?.finish()
        recorder = nil
        play?.tearDown()
        play = nil
        clearCloud()
        source?.lockExposure(false)
        hud.message = nil
        setPhase(.aim)
    }

    func restore() {
        guard let play, !play.isRestoring else { return }
        recorder?.event("restore", [], stage: stage)
        sound.play("sword_summon", volume: 0.45)
        play.onAssembled = { [weak self] in self?.sound.thump() }
        play.restore()
        log("复原")
        hud.canRestore = false
        // 选中的还是那一样：复原完可以直接再切，想换就点「重新选择」。
        hud.hint = play.selected != nil ? Self.cutHint : tr("点一样东西选中它")
    }

    private static let cutHint = tr("手指划过它，一刀两断")
    private static let holdHint = tr("照片建模中，好了就能切…")
    /// 大件等照片建模：到这个时刻之前划了不算（见 finishProcessing）。
    private var cutHoldUntil: Double?

    private func releaseHold(_ why: String) {
        guard cutHoldUntil != nil else { return }
        cutHoldUntil = nil
        if hud.hint == Self.holdHint { hud.hint = Self.cutHint }
        log("大件：可以切了（\(why)）")
    }

    /// 重新选择：罩层回来，再点一样。（只建了主物件的时候没得换，不管。）
    func reselect() {
        guard let play, !play.isRestoring, play.selected != nil, play.scene.soleID == nil else { return }
        recorder?.event("reselect", [], stage: stage)
        play.select(nil)
        hud.canReselect = false
        hud.hint = tr("点一样东西选中它")
        log("重新选择")
    }

    // MARK: 手势

    func touchMoved(_ points: [CGPoint]) {
        guard hud.phase == .play else { return }
        hud.trail = points
    }

    func touchEnded(_ points: [CGPoint]) {
        hud.trail = []
        guard hud.phase == .play, let a = points.first, let b = points.last else { return }
        var travel: CGFloat = 0
        for i in 1..<max(points.count, 1) { travel += hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y) }
        if travel < 14 { tap(a) } else if hypot(b.x - a.x, b.y - a.y) > 36 { swipe(a, b) }
    }

    func tap(_ p: CGPoint) {
        guard let play else { return }
        recorder?.event("tap", [p], stage: stage)
        if play.selected != nil {
            if !play.isRestoring { hud.hint = play.scene.soleID != nil ? Self.cutHint : tr("想换一样？点「重新选择」") }
            log("已经选中了，这一下不算")
        } else if let id = play.tap(at: p) {
            sound.thump()
            hud.canReselect = true
            hud.hint = Self.cutHint
            log("选中 物体\(id)")
        } else {
            log("点空了")
        }
    }

    func swipe(_ a: CGPoint, _ b: CGPoint) {
        guard let play else { return }
        if let t = cutHoldUntil {
            if CACurrentMediaTime() < t {
                hud.hint = Self.holdHint
                log("还在等照片建模，这一刀不算")
                return
            }
            releaseHold("等太久了，用手机自己的模型")
        }
        recorder?.event("swipe", [a, b], stage: stage)
        hud.slash = (a, b, Date())
        sound.play("sword_thrust", volume: 0.7)
        let r = play.cut(from: a, to: b)
        if r.cutPieces > 0 {
            sound.play(r.cutPieces > 1 ? "sword_hit_heavy" : "sword_hit")
            sound.thump()
            hud.canRestore = true
            hud.hint = tr("还能接着切")
        } else if play.selected == nil && !play.anyCut {
            hud.hint = tr("先点一样东西选中它")
        }
        log("划一刀 (\(Int(a.x)),\(Int(a.y)))→(\(Int(b.x)),\(Int(b.y)))：切开 \(r.cutPieces) 块，多出 \(r.newPieces) 块，现有 \(play.pieces.count) 块" + (r.firstCut ? "（第一刀）" : ""))
    }

    // MARK: 颜色跟随

    private var gainSmoothed = V3(1, 1, 1)
    private var gainFrame = 0
    private weak var gainFor: Play?
    private var gainOff = 0

    /// 相机的曝光、白平衡和扫描时不一样了的话，补丁和碎块的颜色跟着调。
    /// 做法：桌面贴图里挑一些确实拍到过的点，看它们在现在的画面里是什么颜色，取比值的中位数。
    private func updateGain(_ f: CameraFrame) {
        guard let play, !Args.flag("-noGain") else { return }
        gainFrame += 1
        if gainFrame % 3 != 0 { return }
        let table = play.scene.table
        let inv = f.lens.cam.inverse
        let pb = f.pixels
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb)?.assumingMemoryBound(to: UInt8.self) else { return }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), stride = CVPixelBufferGetBytesPerRow(pb)
        func lin(_ c: Float) -> Float { c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4) }
        var ratios: [[Float]] = [[], [], []]
        let n = table.size, step = n / 24
        for gy in Swift.stride(from: step / 2, to: n, by: step) {
            for gx in Swift.stride(from: step / 2, to: n, by: step) {
                let i = gy * n + gx
                // 只用确实拍到过、是桌面、附近没有东西的点。
                guard table.seen[i] > 0, table.table[i] == 1, table.hole[i] == 0 else { continue }
                guard let q = f.lens.project(table.point(gx, gy), inverse: inv), q.u > 4, q.v > 4, q.u < Float(w - 4), q.v < Float(h - 4) else { continue }
                let p = base + Int(q.v) * stride + Int(q.u) * 4
                let live = V3(lin(Float(p[2]) / 255), lin(Float(p[1]) / 255), lin(Float(p[0]) / 255))
                let c = table.color[i]
                let ref = V3(lin(c.x), lin(c.y), lin(c.z))
                for k in 0..<3 where ref[k] > 0.02 && live[k] > 0.01 && live[k] < 0.95 { ratios[k].append(live[k] / ref[k]) }
            }
        }
        // 每样切开了的东西：它的补丁周围那一圈现在比扫描时亮多少，补丁跟着这一圈走。
        let eye = f.lens.cam.position
        for item in play.patchRings {
            var local: [[Float]] = [[], [], []]
            for s in item.ring {
                // 被真东西自己挡住的点不算（它还在原地，只是画面上抹掉了）。
                if Play.blocked(eye, s.p, lo: item.lo, hi: item.hi) { continue }
                guard let q = f.lens.project(s.p, inverse: inv), q.u > 4, q.v > 4, q.u < Float(w - 4), q.v < Float(h - 4) else { continue }
                let p = base + Int(q.v) * stride + Int(q.u) * 4
                let live = V3(lin(Float(p[2]) / 255), lin(Float(p[1]) / 255), lin(Float(p[0]) / 255))
                for k in 0..<3 where s.ref[k] > 0.02 && live[k] > 0.01 && live[k] < 0.95 { local[k].append(live[k] / s.ref[k]) }
            }
            var measured: V3?
            if local.allSatisfy({ $0.count >= 24 }) {
                var m = V3(1, 1, 1)
                for k in 0..<3 { let s = local[k].sorted(); m[k] = min(max(s[s.count / 2], 0.4), 2.5) }
                measured = m
            }
            play.setPatchGain(item.id, measured: measured)
        }
        guard ratios[0].count >= 12 else { return }
        var g = V3(1, 1, 1)
        for k in 0..<3 {
            let s = ratios[k].sorted()
            g[k] = min(max(s[s.count / 2], 0.4), 2.5)
        }
        // 整体的值（碎块表面、切面用）慢慢跟：反光的桌面每一帧量到的值会跳一成多，跟得紧的话颜色就一直在抖。
        // 第一次直接取；偏得多而且一直偏（曝光真的变了）才跟快一点。
        if gainFor !== play {
            gainFor = play
            gainSmoothed = g
            gainOff = 0
        }
        gainOff = simd_reduce_max(simd_abs(g / gainSmoothed - V3(1, 1, 1))) > 0.15 ? gainOff + 1 : 0
        gainSmoothed += (g - gainSmoothed) * (gainOff >= 6 ? 0.2 : 0.03)
        play.setGain(gainSmoothed)
        if Args.flag("-gainLog"), gainFrame % (Args.flag("-gainLogAll") ? 3 : 30) == 0 {
            log(String(format: "颜色跟随 %.3f %.3f %.3f（这一帧量到 %.3f，%d 个点）", gainSmoothed.x, gainSmoothed.y, gainSmoothed.z, g.x, ratios[0].count))
        }
    }

    // MARK: 回放录像里的操作

    private func runSession() {
        guard hud.phase == .play, !sessionEvents.isEmpty, let session = replay?.session else { return }
        let t = session.shown
        while let e = sessionEvents.first, e.t <= t {
            sessionEvents.removeFirst()
            // 录的是世界里的点，按现在这一帧的镜头投回屏幕（窗口大小和手机不一样也对得上）。
            var pts: [CGPoint] = []
            for i in stride(from: 0, to: e.world.count - 2, by: 3) {
                if let p = stage.project(V3(e.world[i], e.world[i + 1], e.world[i + 2])) { pts.append(p) }
            }
            log(String(format: "录像 %.1f 秒：%@", e.t, e.kind))
            switch e.kind {
            case "tap":
                // 老录像（没有版本号）里点别的东西是直接换的。
                if session.meta.version == nil, play?.isRestoring == false { play?.select(nil) }
                if let p = pts.first { tap(p) }
            case "swipe": if pts.count >= 2 { swipe(pts[0], pts[1]) }
            case "restore": restore()
            case "reselect": reselect()
            default: break
            }
        }
    }

    // MARK: 剧本

    private func runScript() {
        guard hud.phase == .play, let play, !script.isEmpty else { return }
        let t = CACurrentMediaTime() - playStart
        while let step = script.first, step.t <= t {
            script.removeFirst()
            let w = step.words
            switch w[0] {
            case "tap":
                // tap 编号（从左到右）| tap main（主物件）
                let i = w.count > 1 && w[1] == "main" ? (play.ordered.firstIndex { play.scene.isMain($0) } ?? 0) : Int(w.count > 1 ? w[1] : "0") ?? 0
                guard i < play.ordered.count, let p = stage.project(play.ordered[i].center) else { log("剧本：没有物体 \(i)"); continue }
                tap(p)
            case "cut":
                // cut v|h|d|u [垂直刀的方向挪多少个半径]
                guard let id = play.selected, let c = play.scene.candidates.first(where: { $0.id == id }), let p = stage.project(c.center) else { log("剧本：还没选中"); continue }
                let dist = simd_distance(stage.view.position, c.center)
                let r = CGFloat(c.radius / dist * stage.focalPoints) * 1.5
                let shift = CGFloat(Float(w.count > 2 ? w[2] : "0") ?? 0) * r / 1.5
                var a = p, b = p
                switch w.count > 1 ? w[1] : "v" {
                case "h": a = CGPoint(x: p.x - r, y: p.y + shift); b = CGPoint(x: p.x + r, y: p.y + shift)
                case "d": a = CGPoint(x: p.x - r + shift, y: p.y - r); b = CGPoint(x: p.x + r + shift, y: p.y + r)
                case "u": a = CGPoint(x: p.x - r + shift, y: p.y + r); b = CGPoint(x: p.x + r + shift, y: p.y - r)
                default: a = CGPoint(x: p.x + shift, y: p.y - r); b = CGPoint(x: p.x + shift, y: p.y + r)
                }
                swipe(a, b)
            case "pick":
                // pick main：不管前面有没有东西挡着，直接选中主物件（调试用）。
                if let c = play.ordered.first(where: { play.scene.isMain($0) }) { play.select(c.id); hud.canReselect = play.scene.soleID == nil; log("选中 物体\(c.id)") }
            case "erase": play.erase(Int(w.count > 1 ? w[1] : "0") ?? 0)
            case "restore": restore()
            case "reselect": reselect()
            case "rescan": rescan()
            case "where": log("碎块：" + play.describe())
            case "show": play.show(turn: Float(w.count > 1 ? w[1] : "0") ?? 0, tilt: Float(w.count > 2 ? w[2] : "0") ?? 0)   // show 转角 [仰角]
            default: log("剧本：不认识 \(w[0])")
            }
        }
    }
}
