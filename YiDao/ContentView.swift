import RealityKit
import SwiftUI

struct GameContainer: UIViewRepresentable {
    let game: Game
    func makeUIView(context: Context) -> ARView { game.arView }
    func updateUIView(_ uiView: ARView, context: Context) {}
}

struct ContentView: View {
    let game: Game
    @ObservedObject var hud: HUDModel
    @Environment(\.scenePhase) private var phase
    @State private var points: [CGPoint] = []

    var body: some View {
        ZStack {
            GameContainer(game: game).ignoresSafeArea()
            // 手势和刀光铺满整个屏幕，坐标和画面是同一套。
            GeometryReader { _ in
                ZStack {
                    Color.clear.contentShape(Rectangle())
                        .gesture(DragGesture(minimumDistance: 0, coordinateSpace: .local)
                            .onChanged { v in
                                points.append(v.location)
                                game.touchMoved(points)
                            }
                            .onEnded { _ in
                                game.touchEnded(points)
                                points = []
                            })
                    Trail(points: hud.trail).allowsHitTesting(false)
                    if let s = hud.slash { Slash(a: s.a, b: s.b, start: s.start).id(s.start).allowsHitTesting(false) }
                }
            }
            .ignoresSafeArea()
            overlay
        }
        .statusBarHidden()
        .persistentSystemOverlays(.hidden)
        .onChange(of: phase) { _, new in
            if new == .active { game.resume() } else if new == .background { game.pause() }
        }
    }

    @ViewBuilder private var overlay: some View {
        VStack(spacing: 12) {
            if !hud.hint.isEmpty {
                Text(hud.hint)
                    .font(.system(size: 16, weight: .semibold))
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 16).padding(.vertical, 9)
                    .background(.black.opacity(0.5), in: Capsule())
                    .padding(.top, 14)
            }
            if let m = hud.message {
                Text(m)
                    .font(.system(size: 14))
                    .foregroundStyle(.white.opacity(0.85))
                    .padding(.horizontal, 14).padding(.vertical, 7)
                    .background(.black.opacity(0.4), in: Capsule())
            }
            Spacer()
            switch hud.phase {
            case .loading:
                ProgressView().tint(.white)
            case .aim:
                rangeControl
                bigButton("开始扫描", enabled: hud.canStart) { game.startScan() }
                if hud.canContinue { smallButton("继续上次", system: "clock.arrow.circlepath") { game.continueLast() } }
            case .scanning:
                ScanDial(covered: hud.covered, heading: hud.heading, mini: hud.mini) { game.miniSpin = $0 }
                    .frame(width: 164, height: 164)
                bigButton("扫好了", enabled: hud.canFinish) { game.finishScan() }
            case .processing:
                ProgressView().tint(.white).scaleEffect(1.3).padding(.bottom, 30)
            case .play:
                HStack {
                    smallButton("重新扫描", system: "arrow.triangle.2.circlepath") { game.rescan() }
                    Spacer()
                    if hud.canReselect { smallButton("重新选择", system: "hand.tap") { game.reselect() } }
                    if hud.canRestore { smallButton("复原", system: "arrow.uturn.backward") { game.restore() } }
                }
                .padding(.horizontal, 22)
            }
            if !hud.photoNote.isEmpty {
                Text(hud.photoNote)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(.white.opacity(0.7))
                    .padding(.horizontal, 10).padding(.vertical, 4)
                    .background(.black.opacity(0.35), in: Capsule())
            }
            if !hud.note.isEmpty {
                Text(hud.note)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(.white.opacity(0.7))
                    .padding(.horizontal, 10).padding(.vertical, 4)
                    .background(.black.opacity(0.35), in: Capsule())
            }
        }
        .foregroundStyle(.white)
        .padding(.bottom, 26)
    }

    /// 扫之前定范围：拖滑条 1～8 米（越往右走得越快），画面里的白框跟着变；「自动」= 按离得多远来定。
    private var rangeControl: some View {
        VStack(spacing: 6) {
            HStack(spacing: 10) {
                Text(tr("范围 %.1f 米见方", hud.rangeEdge) + (hud.rangeAuto ? " · " + tr("自动") : ""))
                    .font(.system(size: 14, weight: .semibold))
                if !hud.rangeAuto {
                    Button { game.setRange(nil) } label: {
                        Text("改回自动")
                            .font(.system(size: 13, weight: .semibold))
                            .padding(.horizontal, 10).padding(.vertical, 4)
                            .background(.white.opacity(0.25), in: Capsule())
                    }
                }
            }
            Slider(value: Binding(get: { log(Double(max(hud.rangeEdge, 1))) / log(Double(Region.maxScale)) },
                                  set: { game.setRange(Float(pow(Double(Region.maxScale), $0))) }), in: 0...1)
                .tint(.white)
                .frame(maxWidth: 300)
        }
        .padding(.horizontal, 16).padding(.vertical, 10)
        .background(.black.opacity(0.45), in: RoundedRectangle(cornerRadius: 16))
    }

    private func bigButton(_ title: LocalizedStringKey, enabled: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: 18, weight: .bold))
                .foregroundStyle(.black)
                .padding(.horizontal, 34).padding(.vertical, 14)
                .background(.white.opacity(enabled ? 0.95 : 0.35), in: Capsule())
        }
        .disabled(!enabled)
    }

    private func smallButton(_ title: LocalizedStringKey, system: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(title, systemImage: system)
                .font(.system(size: 14, weight: .semibold))
                .padding(.horizontal, 14).padding(.vertical, 10)
                .background(.black.opacity(0.5), in: Capsule())
        }
    }
}

/// 扫描进度：中间是主物件的小模型（拍到的地方有颜色，没拍到的是灰的），外面一圈 24 段是绕到过哪些方向。
/// 圈跟着人转：正下方永远是你现在站的地方，上面是对面；哪边还暗着就往哪边走。
/// 在小模型上左右拖能转着看背面，松手转回来。还没认出主物件时中间是个取景框。
struct ScanDial: View {
    let covered: [Bool]
    let heading: Float
    let mini: CGImage?
    let spin: (Float) -> Void

    var body: some View {
        ZStack {
            Circle().fill(.black.opacity(0.42))
            Canvas { ctx, size in
                let n = max(covered.count, 1)
                let c = CGPoint(x: size.width / 2, y: size.height / 2), r = min(size.width, size.height) / 2 - 5
                let step = 2 * Double.pi / Double(n)
                for i in 0..<n {
                    // 扇区 i 在世界里的方位角是 -π + i·step 起的一段；画到「从上往下看、人在正下方」的图上是 π/2 − (方位角 − 人的方位角)。
                    let a0 = -Double.pi + Double(i) * step - Double(heading), a1 = a0 + step
                    var p = Path()
                    p.addArc(center: c, radius: r, startAngle: .radians(.pi / 2 - a1 + 0.03), endAngle: .radians(.pi / 2 - a0 - 0.03), clockwise: false)
                    ctx.stroke(p, with: .color(.white.opacity(covered.indices.contains(i) && covered[i] ? 0.95 : 0.22)),
                               style: StrokeStyle(lineWidth: 6, lineCap: .round))
                }
                // 「你在这」的小三角，指着圈的正下方。
                var tri = Path()
                tri.move(to: CGPoint(x: c.x, y: c.y + r - 9))
                tri.addLine(to: CGPoint(x: c.x - 6, y: c.y + r - 19))
                tri.addLine(to: CGPoint(x: c.x + 6, y: c.y + r - 19))
                tri.closeSubpath()
                ctx.fill(tri, with: .color(.white.opacity(0.9)))
            }
            if let mini {
                Image(decorative: mini, scale: 2).resizable().interpolation(.medium).padding(15)
            } else {
                Image(systemName: "viewfinder").font(.system(size: 34, weight: .light)).foregroundStyle(.white.opacity(0.55))
            }
        }
        .contentShape(Circle())
        .gesture(DragGesture(minimumDistance: 4)
            .onChanged { spin(Float($0.translation.width) / 45) }
            .onEnded { _ in spin(0) })
    }
}

/// 手指正在划的那条线。
struct Trail: View {
    let points: [CGPoint]
    var body: some View {
        Canvas { ctx, _ in
            guard points.count > 1 else { return }
            var p = Path()
            p.move(to: points[0])
            for q in points.dropFirst() { p.addLine(to: q) }
            ctx.stroke(p, with: .color(.white.opacity(0.35)), style: StrokeStyle(lineWidth: 9, lineCap: .round, lineJoin: .round))
            ctx.stroke(p, with: .color(.white.opacity(0.9)), style: StrokeStyle(lineWidth: 3, lineCap: .round, lineJoin: .round))
        }
    }
}

/// 一刀的刀光：一条两头尖的亮线，很快收细、淡掉。
struct Slash: View {
    let a: CGPoint
    let b: CGPoint
    let start: Date

    var body: some View {
        TimelineView(.animation) { tl in
            let t = tl.date.timeIntervalSince(start) / 0.32
            Canvas { ctx, _ in
                guard t < 1 else { return }
                let dx = b.x - a.x, dy = b.y - a.y, len = max(hypot(dx, dy), 1)
                let ux = dx / len, uy = dy / len
                let ext = len * 0.25
                let p0 = CGPoint(x: a.x - ux * ext, y: a.y - uy * ext), p1 = CGPoint(x: b.x + ux * ext, y: b.y + uy * ext)
                let w = 7 * (1 - t)
                let mid = CGPoint(x: (p0.x + p1.x) / 2, y: (p0.y + p1.y) / 2)
                var p = Path()
                p.move(to: p0)
                p.addQuadCurve(to: p1, control: CGPoint(x: mid.x - uy * w, y: mid.y + ux * w))
                p.addQuadCurve(to: p0, control: CGPoint(x: mid.x + uy * w, y: mid.y - ux * w))
                ctx.addFilter(.shadow(color: .white.opacity(0.8), radius: 8))
                ctx.fill(p, with: .color(.white.opacity(1 - t)))
            }
        }
    }
}
